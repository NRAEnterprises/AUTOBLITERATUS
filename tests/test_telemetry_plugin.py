from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("duckdb", reason="DuckDB is an optional observability extra")


def test_opt_in_pytest_plugin_records_redacted_per_test_results(tmp_path):
    project_root = os.path.dirname(os.path.dirname(__file__))
    test_file = tmp_path / "test_sample_private_parameter.py"
    database = tmp_path / "telemetry.duckdb"
    test_file.write_text(
        """import pytest


def test_passed():
    assert 2 + 2 == 4


@pytest.mark.parametrize('credential', ['api_key=example-secret-value'])
def test_failure_fingerprint_only(credential):
    assert False, credential


def test_skipped():
    pytest.skip('skip details must not be persisted')
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(project_root, "src")
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "autobliteratus.observability.pytest_plugin",
            "--autobliteratus-db",
            str(database),
            str(test_file),
        ],
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert process.returncode == 1, process.stdout + process.stderr

    import duckdb

    connection = duckdb.connect(str(database), read_only=True)
    try:
        outcomes = connection.execute(
            "SELECT outcome, COUNT(*) FROM test_results GROUP BY outcome ORDER BY outcome"
        ).fetchall()
        names = connection.execute("SELECT test_id FROM test_results").fetchall()
        combined = " ".join(
            str(row)
            for table in ("pipeline_runs", "test_results", "measurements")
            for row in connection.execute(f"SELECT * FROM {table}").fetchall()
        )
        summary = connection.execute("SELECT passed, failed, skipped, total FROM test_summaries").fetchone()
    finally:
        connection.close()

    assert dict(outcomes) == {"failed": 1, "passed": 1, "skipped": 1}
    assert summary == (1, 1, 1, 3)
    assert len(names) == 3
    assert all(len(row[0]) == 64 for row in names)
    assert "example-secret-value" not in combined
    assert "test_failure_fingerprint_only" not in combined
    assert "skip details must not be persisted" not in combined


def test_xdist_workers_spool_and_controller_collects_once(tmp_path):
    pytest.importorskip("xdist", reason="pytest-xdist is optional")
    project_root = os.path.dirname(os.path.dirname(__file__))
    test_file = tmp_path / "test_distributed_samples.py"
    database = tmp_path / "distributed.duckdb"
    test_file.write_text(
        """import pytest


@pytest.mark.parametrize('value', range(8))
def test_value(value):
    assert value >= 0
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(project_root, "src")
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-n",
            "2",
            "-p",
            "autobliteratus.observability.pytest_plugin",
            "--autobliteratus-db",
            str(database),
            str(test_file),
        ],
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert process.returncode == 0, process.stdout + process.stderr

    import duckdb

    connection = duckdb.connect(str(database), read_only=True)
    try:
        assert connection.execute("SELECT COUNT(*) FROM pipeline_runs").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM test_results").fetchone()[0] == 8
        assert connection.execute(
            "SELECT passed, failed, skipped, total FROM test_summaries"
        ).fetchone() == (8, 0, 0, 8)
        worker_finishes = connection.execute(
            "SELECT COUNT(*) FROM pipeline_events WHERE event_type = 'pytest_worker_finish'"
        ).fetchone()[0]
        assert worker_finishes == 2
    finally:
        connection.close()

    spool_root = database.with_name(database.name + ".spool")
    assert not spool_root.exists() or not any(child.is_dir() for child in spool_root.iterdir())


def test_overlapping_pytest_sessions_share_database_safely(tmp_path):
    project_root = os.path.dirname(os.path.dirname(__file__))
    database = tmp_path / "shared.duckdb"
    test_files = [tmp_path / f"test_parallel_{index}.py" for index in range(2)]
    for index, test_file in enumerate(test_files):
        test_file.write_text(
            f"""import time


def test_sample_{index}():
    time.sleep(0.2)
    assert True


def test_second_{index}():
    time.sleep(0.2)
    assert True
""",
            encoding="utf-8",
        )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(project_root, "src")
    processes = [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "autobliteratus.observability.pytest_plugin",
                "--autobliteratus-db",
                str(database),
                str(test_file),
            ],
            cwd=project_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for test_file in test_files
    ]
    outputs = [process.communicate(timeout=60) for process in processes]
    assert [process.returncode for process in processes] == [0, 0], outputs

    import duckdb

    connection = duckdb.connect(str(database), read_only=True)
    try:
        assert connection.execute("SELECT COUNT(*) FROM pipeline_runs").fetchone()[0] == 2
        assert connection.execute("SELECT COUNT(*) FROM test_results").fetchone()[0] == 4
        assert connection.execute(
            "SELECT COUNT(*) FROM test_summaries WHERE total = 2 AND passed = 2"
        ).fetchone()[0] == 2
    finally:
        connection.close()


def test_unrecoverable_orphan_does_not_block_a_new_session(tmp_path):
    project_root = os.path.dirname(os.path.dirname(__file__))
    database = tmp_path / "recovery.duckdb"
    broken_run = tmp_path / "recovery.duckdb.spool" / "ce75fda0-a5aa-4a31-baf4-bd594670ef3e"
    broken_run.mkdir(parents=True)
    (broken_run / "controller.jsonl").write_bytes(b"not-json\n")
    test_file = tmp_path / "test_after_orphan.py"
    test_file.write_text("def test_runs_after_bad_spool():\n    assert True\n", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(project_root, "src")
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "autobliteratus.observability.pytest_plugin",
            "--autobliteratus-db",
            str(database),
            str(test_file),
        ],
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert "unrecoverable telemetry spool" in process.stderr
    assert broken_run.exists()

    import duckdb

    connection = duckdb.connect(str(database), read_only=True)
    try:
        assert connection.execute("SELECT COUNT(*) FROM pipeline_runs").fetchone()[0] == 1
        assert connection.execute("SELECT passed, total FROM test_summaries").fetchone() == (1, 1)
    finally:
        connection.close()


# Direct hook tests cover parent-process branches that subprocess coverage cannot
# attribute to this module.


def test_plugin_option_and_source_revision_contracts(monkeypatch):
    from autobliteratus.observability import pytest_plugin as plugin

    class Group:
        def __init__(self):
            self.options = []

        def addoption(self, *args, **kwargs):
            self.options.append((args, kwargs))

    group = Group()
    plugin.pytest_addoption(SimpleNamespace(getgroup=lambda name: group))
    assert group.options[0][0] == ("--autobliteratus-db",)
    assert group.options[0][1]["default"] is None
    assert plugin._test_id("private::test") == plugin._test_id("private::test")

    monkeypatch.setattr(plugin.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="a" * 40 + "\n"))
    assert plugin._source_revision() == "a" * 40
    monkeypatch.setattr(plugin.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="not-a-revision\n"))
    assert plugin._source_revision() is None
    monkeypatch.setattr(
        plugin.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("git unavailable")),
    )
    assert plugin._source_revision() is None


def test_configure_disabled_and_worker_boundaries(monkeypatch, tmp_path):
    from autobliteratus.observability import pytest_plugin as plugin

    plugin._ACTIVE_CONFIG = None
    disabled = SimpleNamespace(getoption=lambda option: None)
    plugin.pytest_configure(disabled)
    assert not hasattr(disabled, "_autobliteratus_telemetry")

    missing = SimpleNamespace(
        getoption=lambda option: str(tmp_path / "telemetry.duckdb"),
        workerinput={"workerid": "gw0"},
    )
    with pytest.raises(pytest.UsageError, match="did not receive"):
        plugin.pytest_configure(missing)

    active = {"run_id": "run-1", "db_path": str(tmp_path / "db"), "spool_dir": str(tmp_path / "spool")}
    monkeypatch.setattr(plugin, "acquire_run_lease", lambda *args, **kwargs: 19)
    worker = SimpleNamespace(
        getoption=lambda option: str(tmp_path / "telemetry.duckdb"),
        workerinput={"workerid": "gw1", "autobliteratus_telemetry": active},
    )
    plugin.pytest_configure(worker)
    assert worker._autobliteratus_telemetry == {
        **active,
        "worker_id": "gw1",
        "role": "worker",
        "distributed": True,
        "lease_fd": 19,
    }

    monkeypatch.setattr(
        plugin,
        "acquire_run_lease",
        lambda *args, **kwargs: (_ for _ in ()).throw(plugin.ActiveSpoolError("held")),
    )
    blocked = SimpleNamespace(
        getoption=lambda option: "db.duckdb",
        workerinput={"workerid": "gw2", "autobliteratus_telemetry": active},
    )
    with pytest.raises(pytest.UsageError, match="cannot join"):
        plugin.pytest_configure(blocked)
    plugin._ACTIVE_CONFIG = None


def test_configure_controller_records_start_and_recovers(monkeypatch, tmp_path):
    from autobliteratus.observability import pytest_plugin as plugin

    recovered = SimpleNamespace(run_id="old-run")
    calls = []
    monkeypatch.setattr(plugin, "collect_pending_spools", lambda path: [recovered])
    monkeypatch.setattr(plugin, "cleanup_spool_run", lambda *args: calls.append(("cleanup", args)))
    monkeypatch.setattr(plugin, "ensure_private_spool_directory", lambda *args, **kwargs: calls.append(("mkdir", args)))
    monkeypatch.setattr(plugin, "acquire_run_lease", lambda *args, **kwargs: 23)
    monkeypatch.setattr(plugin, "append_spool_event", lambda *args: calls.append(("append", args)))
    monkeypatch.setattr(plugin, "make_spool_event", lambda *args, **kwargs: {"args": args, **kwargs})
    monkeypatch.setattr(plugin.uuid, "uuid4", lambda: "run-new")
    monkeypatch.setattr(plugin, "_source_revision", lambda: "b" * 40)
    config = SimpleNamespace(getoption=lambda option: str(tmp_path / "telemetry.duckdb"))

    plugin.pytest_configure(config)
    state = config._autobliteratus_telemetry
    assert state["run_id"] == "run-new"
    assert state["role"] == "controller"
    assert state["lease_fd"] == 23
    assert calls[0][0] == "cleanup"
    assert calls[-1][0] == "append"
    assert calls[-1][1][1]["args"][2] == "run_start"
    plugin._ACTIVE_CONFIG = None


def test_configure_node_propagates_only_shared_fields():
    from autobliteratus.observability import pytest_plugin as plugin

    node = SimpleNamespace(
        config=SimpleNamespace(
            _autobliteratus_telemetry={
                "db_path": "db",
                "run_id": "run",
                "spool_dir": "spool",
                "worker_id": "controller",
                "role": "controller",
                "distributed": False,
            }
        ),
        workerinput={},
    )
    plugin.pytest_configure_node(node)
    assert node.config._autobliteratus_telemetry["distributed"] is True
    assert node.workerinput == {"autobliteratus_telemetry": {"db_path": "db", "run_id": "run", "spool_dir": "spool"}}
    plugin.pytest_configure_node(SimpleNamespace(config=SimpleNamespace(), workerinput={}))


def test_report_helpers_and_recording_boundaries(monkeypatch):
    from autobliteratus.observability import pytest_plugin as plugin

    assert plugin._attempt(SimpleNamespace(rerun=2)) == 3
    assert plugin._attempt(SimpleNamespace(rerun=None, attempt=0)) == 1
    assert plugin._attempt(SimpleNamespace(rerun="bad")) == 1
    assert plugin._duration_ms(SimpleNamespace(duration="bad")) == 0.0
    assert plugin._duration_ms(SimpleNamespace(duration=float("inf"))) == 0.0
    assert plugin._duration_ms(SimpleNamespace(duration=-1)) == 0.0
    assert plugin._duration_ms(SimpleNamespace(duration=2)) == 2000.0
    assert plugin._failure_fingerprint(SimpleNamespace(failed=False)) is None
    assert plugin._failure_fingerprint(SimpleNamespace(failed=True, longrepr="secret"))

    telemetry = {
        "run_id": "run",
        "worker_id": "gw0",
        "spool_dir": "spool",
        "role": "worker",
        "distributed": True,
    }
    config = SimpleNamespace(_autobliteratus_telemetry=telemetry)
    events = []
    monkeypatch.setattr(plugin, "append_spool_event", lambda *args: events.append(args))
    monkeypatch.setattr(plugin, "make_spool_event", lambda *args, **kwargs: kwargs | {"event": args[2]})
    plugin._record_report(SimpleNamespace(_autobliteratus_telemetry=None), SimpleNamespace())
    plugin._record_report(SimpleNamespace(_autobliteratus_telemetry={"role": "controller", "distributed": True}), SimpleNamespace())
    plugin._record_report(config, SimpleNamespace(when="collect", outcome="passed"))
    plugin._record_report(config, SimpleNamespace(when="call", outcome="weird", wasxfail=False, nodeid="test", duration=0.01))
    plugin._record_report(config, SimpleNamespace(when="call", outcome="passed", wasxfail=True, nodeid="xfail", duration=0.01))
    plugin._record_report(config, SimpleNamespace(when="teardown", outcome="failed", wasxfail=None, nodeid="failed", duration=0.01, failed=True, longrepr="private"))
    assert [event[1]["outcome"] for event in events] == ["failed", "xpassed", "failed"]
    assert events[-1][1]["complete"] is True

    plugin._ACTIVE_CONFIG = None
    plugin.pytest_runtest_logreport(SimpleNamespace())
    plugin._ACTIVE_CONFIG = config
    plugin.pytest_runtest_logreport(SimpleNamespace(when="call", outcome="passed", nodeid="hook"))
    plugin._ACTIVE_CONFIG = None


def test_collection_session_finish_and_unconfigure(monkeypatch):
    from pathlib import Path

    from autobliteratus.observability import pytest_plugin as plugin

    telemetry = {"run_id": "run", "worker_id": "controller", "spool_dir": "spool", "db_path": "db", "role": "controller", "distributed": False, "lease_fd": 7}
    config = SimpleNamespace(_autobliteratus_telemetry=telemetry)
    plugin._ACTIVE_CONFIG = config
    events = []
    monkeypatch.setattr(plugin, "append_spool_event", lambda *args: events.append(args))
    monkeypatch.setattr(plugin, "make_spool_event", lambda *args, **kwargs: kwargs | {"event": args[2]})
    monkeypatch.setattr(plugin, "release_run_lease", lambda fd: events.append(("release", fd)))
    monkeypatch.setattr(plugin, "spool_root_for", lambda path: Path("root"))
    monkeypatch.setattr(plugin, "collect_pending_spools", lambda path: [SimpleNamespace(run_id="r1")])
    monkeypatch.setattr(plugin, "cleanup_spool_run", lambda *args: events.append(("cleanup", args)))

    plugin.pytest_collectreport(SimpleNamespace(outcome="passed"))
    plugin.pytest_collectreport(SimpleNamespace(outcome="failed", nodeid="bad", failed=True, longrepr="detail"))
    assert events[0][1]["event"] == "collection"

    plugin.pytest_sessionfinish(SimpleNamespace(config=config), 1)
    assert events[-1][0] == "cleanup"
    assert telemetry["lease_fd"] is None
    assert plugin._ACTIVE_CONFIG is None

    worker_events = []
    monkeypatch.setattr(plugin, "append_spool_event", lambda *args: worker_events.append(args))
    worker_telemetry = {"run_id": "run", "worker_id": "gw0", "spool_dir": "spool", "role": "worker", "lease_fd": 4}
    worker_config = SimpleNamespace(_autobliteratus_telemetry=worker_telemetry)
    plugin.pytest_sessionfinish(SimpleNamespace(config=worker_config), 2)
    assert worker_events[0][1]["event"] == "worker_finish"

    plugin._ACTIVE_CONFIG = worker_config
    plugin.pytest_unconfigure(worker_config)
    assert worker_telemetry["lease_fd"] is None
    assert plugin._ACTIVE_CONFIG is None
    plugin.pytest_sessionfinish(SimpleNamespace(config=SimpleNamespace()), 0)
    plugin.pytest_collectreport(SimpleNamespace(outcome="passed"))
