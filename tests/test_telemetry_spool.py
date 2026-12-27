from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import traceback
from pathlib import Path

import pytest

pytest.importorskip("duckdb", reason="DuckDB is an optional observability extra")

from autobliteratus.observability import telemetry_spool as spool_module
from autobliteratus.observability.telemetry_spool import (
    append_spool_event,
    collect_spool_run,
    make_spool_event,
    utc_now,
)


def _run_spool(directory, run_id):
    append_spool_event(
        directory,
        make_spool_event(
            run_id,
            "controller",
            "run_start",
            started_at=utc_now(),
            source_revision="abc1234",
            platform="test-platform",
            python="3.12.0",
        ),
    )


def _phase(directory, run_id, phase, outcome="passed", *, complete=False, duration_ms=1.0):
    append_spool_event(
        directory,
        make_spool_event(
            run_id,
            "gw0",
            "test_phase",
            test_id=hashlib.sha256(b"opaque test id").hexdigest(),
            attempt=1,
            phase=phase,
            outcome=outcome,
            duration_ms=duration_ms,
            failure_fingerprint=None,
            complete=complete,
        ),
    )


def test_collector_is_idempotent_and_deduplicates_replayed_phase_events(tmp_path):
    run_id = "b0c37352-7194-40f0-9768-2c420a86c64d"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    database = tmp_path / "telemetry.duckdb"
    _run_spool(spool, run_id)
    _phase(spool, run_id, "setup", duration_ms=1.5)
    _phase(spool, run_id, "call", duration_ms=2.5)
    # Simulate a repeated delivery of the same report. Its event ID is stable
    # even though the append timestamp differs.
    _phase(spool, run_id, "call", duration_ms=2.5)
    _phase(spool, run_id, "teardown", complete=True, duration_ms=0.5)
    append_spool_event(
        spool,
        make_spool_event(
            run_id,
            "controller",
            "run_finish",
            finished_at=utc_now(),
            exit_status=0,
            run_status="passed",
        ),
    )

    first = collect_spool_run(spool, database)
    second = collect_spool_run(spool, database)
    assert first.events_seen == 5
    assert first.events_inserted == 5
    assert first.tests_written == 1
    assert second.events_inserted == 0
    assert second.run_status == "passed"

    import duckdb

    connection = duckdb.connect(str(database), read_only=True)
    try:
        runs = connection.execute("SELECT COUNT(*) FROM pipeline_runs").fetchone()[0]
        phase_events = connection.execute(
            "SELECT COUNT(*) FROM pipeline_events WHERE event_type = 'pytest_phase'"
        ).fetchone()[0]
        result = connection.execute(
            "SELECT outcome, attempt, duration_ms FROM test_results"
        ).fetchone()
        summary = connection.execute(
            "SELECT passed, failed, skipped, total FROM test_summaries"
        ).fetchone()
    finally:
        connection.close()
    assert runs == 1
    assert phase_events == 3
    assert result[:2] == ("passed", 1)
    assert result[2] == pytest.approx(4.5)
    assert summary == (1, 0, 0, 1)


def test_collector_marks_orphaned_attempt_incomplete_and_ignores_partial_tail(tmp_path):
    run_id = "8a17436a-f63b-4e93-98ca-6451ea74a14b"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    database = tmp_path / "telemetry.duckdb"
    _run_spool(spool, run_id)
    _phase(spool, run_id, "setup")
    _phase(spool, run_id, "call")
    with (spool / "gw0.jsonl").open("ab") as handle:
        handle.write(b'{"partial":')

    result = collect_spool_run(spool, database)
    assert result.run_status == "incomplete"
    assert result.malformed_lines == 1

    import duckdb

    connection = duckdb.connect(str(database), read_only=True)
    try:
        outcome, = connection.execute("SELECT outcome FROM test_results").fetchone()
        status, = connection.execute("SELECT status FROM pipeline_runs").fetchone()
        rejected, = connection.execute(
            "SELECT COUNT(*) FROM pipeline_events WHERE event_type = 'pytest_spool_records_rejected'"
        ).fetchone()
        summary = connection.execute(
            "SELECT passed, failed, skipped, total FROM test_summaries"
        ).fetchone()
    finally:
        connection.close()
    assert outcome == "incomplete"
    assert status == "incomplete"
    assert rejected == 1
    assert summary == (0, 1, 0, 1)


def test_concurrent_collectors_serialize_on_database_lock(tmp_path):
    run_id = "c2b81991-f04e-46b2-9ce0-f41bb1764bc7"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    database = tmp_path / "telemetry.duckdb"
    _run_spool(spool, run_id)
    _phase(spool, run_id, "setup")
    _phase(spool, run_id, "call")
    _phase(spool, run_id, "teardown", complete=True)
    append_spool_event(
        spool,
        make_spool_event(
            run_id,
            "controller",
            "run_finish",
            finished_at=utc_now(),
            exit_status=0,
            run_status="passed",
        ),
    )
    project_root = os.path.dirname(os.path.dirname(__file__))
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(project_root, "src")
    script = (
        "import sys; from autobliteratus.observability.telemetry_spool import "
        "collect_spool_run; collect_spool_run(sys.argv[1], sys.argv[2])"
    )
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(spool), str(database)],
            cwd=project_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    outputs = [process.communicate(timeout=30) for process in processes]
    assert [process.returncode for process in processes] == [0, 0], outputs

    import duckdb

    connection = duckdb.connect(str(database), read_only=True)
    try:
        assert connection.execute("SELECT COUNT(*) FROM pipeline_runs").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM test_results").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM pipeline_events").fetchone()[0] == 5
    finally:
        connection.close()



def test_pytest_hook_tracks_retry_attempts_without_persisting_raw_text(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from autobliteratus.observability import pytest_plugin

    run_id = "f31b03b1-2112-4e5c-a6c3-c9674f44f181"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    database = tmp_path / "telemetry.duckdb"
    _run_spool(spool, run_id)
    config = SimpleNamespace(
        _autobliteratus_telemetry={
            "run_id": run_id,
            "spool_dir": str(spool),
            "worker_id": "gw0",
            "role": "worker",
            "distributed": True,
        }
    )
    monkeypatch.setattr(pytest_plugin, "_ACTIVE_CONFIG", config)

    def report(when, outcome, rerun):
        return SimpleNamespace(
            nodeid="test_private[api_key=do-not-write]",
            when=when,
            outcome=outcome,
            duration=0.001,
            failed=outcome == "failed",
            longrepr="token=do-not-write" if outcome == "failed" else "",
            wasxfail=None,
            rerun=rerun,
        )

    for phase, outcome in (("setup", "passed"), ("call", "failed"), ("teardown", "passed")):
        pytest_plugin.pytest_runtest_logreport(report(phase, outcome, 0))
    for phase, outcome in (("setup", "passed"), ("call", "passed"), ("teardown", "passed")):
        pytest_plugin.pytest_runtest_logreport(report(phase, outcome, 1))
    append_spool_event(
        spool,
        make_spool_event(
            run_id,
            "controller",
            "run_finish",
            finished_at=utc_now(),
            exit_status=0,
            run_status="passed",
        ),
    )

    spool_text = "".join(path.read_text(encoding="utf-8") for path in spool.glob("*.jsonl"))
    assert "do-not-write" not in spool_text
    result = collect_spool_run(spool, database)
    assert result.tests_written == 2

    import duckdb

    connection = duckdb.connect(str(database), read_only=True)
    try:
        rows = connection.execute(
            "SELECT attempt, outcome FROM test_results ORDER BY attempt"
        ).fetchall()
        summary = connection.execute(
            "SELECT passed, failed, skipped, total FROM test_summaries"
        ).fetchone()
        persisted = str(connection.execute("SELECT * FROM pipeline_events").fetchall())
    finally:
        connection.close()
    assert rows == [(1, "failed"), (2, "passed")]
    assert summary == (1, 0, 0, 1)
    assert "do-not-write" not in persisted


def test_collection_failures_are_persisted_only_as_safe_events(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from autobliteratus.observability import pytest_plugin

    run_id = "0c472833-470b-4533-a2f6-9b7469bfc7b0"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    database = tmp_path / "telemetry.duckdb"
    _run_spool(spool, run_id)
    config = SimpleNamespace(
        _autobliteratus_telemetry={
            "run_id": run_id,
            "spool_dir": str(spool),
            "worker_id": "gw0",
            "role": "worker",
            "distributed": True,
        }
    )
    monkeypatch.setattr(pytest_plugin, "_ACTIVE_CONFIG", config)
    report = SimpleNamespace(
        outcome="failed",
        nodeid="test_private_collection::test_secret_parameter",
        failed=True,
        longrepr="OPENAI_API_KEY=collection-canary",
    )
    pytest_plugin.pytest_collectreport(report)
    append_spool_event(
        spool,
        make_spool_event(
            run_id,
            "controller",
            "run_finish",
            finished_at=utc_now(),
            exit_status=2,
            run_status="failed",
        ),
    )

    spool_text = "".join(path.read_text(encoding="utf-8") for path in spool.glob("*.jsonl"))
    assert "collection-canary" not in spool_text
    assert "test_secret_parameter" not in spool_text
    collect_spool_run(spool, database)

    import duckdb

    connection = duckdb.connect(str(database), read_only=True)
    try:
        event = connection.execute(
            "SELECT event_type, severity, message_redacted, attributes FROM pipeline_events "
            "WHERE event_type = 'pytest_collection'"
        ).fetchone()
        results = connection.execute("SELECT COUNT(*) FROM test_results").fetchone()[0]
    finally:
        connection.close()
    assert event[:3] == ("pytest_collection", "error", "Pytest collection issue")
    assert "collection-canary" not in str(event)
    assert "test_secret_parameter" not in str(event)
    assert results == 0


def test_pending_recovery_skips_a_live_worker_lease(tmp_path):
    from autobliteratus.observability.telemetry_spool import (
        acquire_run_lease,
        collect_pending_spools,
        release_run_lease,
        spool_is_active,
    )

    run_id = "a9f4dd33-9912-436d-b44f-9055742a21db"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    database = tmp_path / "telemetry.duckdb"
    _run_spool(spool, run_id)
    append_spool_event(
        spool,
        make_spool_event(
            run_id,
            "controller",
            "run_finish",
            finished_at=utc_now(),
            exit_status=0,
            run_status="passed",
        ),
    )
    controller_lease = acquire_run_lease(spool)
    worker_lease = acquire_run_lease(spool, worker_id="gw0")
    release_run_lease(controller_lease)
    try:
        assert spool_is_active(spool)
        assert collect_pending_spools(database) == []
    finally:
        release_run_lease(worker_lease)

    assert not spool_is_active(spool)
    collected = collect_pending_spools(database)
    assert [item.run_id for item in collected] == [run_id]
    assert collected[0].run_status == "passed"


def test_torn_run_start_does_not_block_other_or_new_spools(tmp_path):
    from autobliteratus.observability.telemetry_spool import collect_pending_spools

    database = tmp_path / "telemetry.duckdb"
    root = tmp_path / "telemetry.duckdb.spool"
    damaged_id = "5d749b27-9eb9-4dd1-8d61-401d83bed9c5"
    damaged = root / damaged_id
    damaged.mkdir(parents=True)
    with (damaged / "controller.jsonl").open("wb") as handle:
        handle.write(b'{"schema_version":1,"event_type":"run_start"')
    _phase(damaged, damaged_id, "setup")
    _phase(damaged, damaged_id, "call")
    _phase(damaged, damaged_id, "teardown", complete=True)

    valid_id = "8cefec72-225c-4f50-9f23-ae71b2ec2870"
    valid = root / valid_id
    valid.mkdir(parents=True)
    _run_spool(valid, valid_id)
    append_spool_event(
        valid,
        make_spool_event(
            valid_id,
            "controller",
            "run_finish",
            finished_at=utc_now(),
            exit_status=0,
            run_status="passed",
        ),
    )

    results = collect_pending_spools(database)
    assert {item.run_id for item in results} == {damaged_id, valid_id}
    damaged_result = next(item for item in results if item.run_id == damaged_id)
    assert damaged_result.run_status == "incomplete"
    assert damaged_result.tests_written == 1
    assert damaged_result.malformed_lines >= 1

    import duckdb

    connection = duckdb.connect(str(database), read_only=True)
    try:
        damaged_row = connection.execute(
            "SELECT status, commit_sha, platform FROM pipeline_runs WHERE run_id = ?",
            [damaged_id],
        ).fetchone()
        run_count = connection.execute("SELECT COUNT(*) FROM pipeline_runs").fetchone()[0]
    finally:
        connection.close()
    assert damaged_row == ("incomplete", None, None)
    assert run_count == 2


def test_oversized_spool_line_is_bounded_and_later_events_survive(tmp_path):
    run_id = "e224fc50-9797-41ac-afb4-b1808b101e07"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    database = tmp_path / "telemetry.duckdb"
    _run_spool(spool, run_id)
    with (spool / "gw0.jsonl").open("wb") as handle:
        handle.write(b"X" * (1024 * 1024) + b"\n")
    _phase(spool, run_id, "setup")
    _phase(spool, run_id, "call")
    _phase(spool, run_id, "teardown", complete=True)

    result = collect_spool_run(spool, database)
    assert result.malformed_lines == 1
    assert result.tests_written == 1


def test_collector_wal_permissions_are_private_during_write(tmp_path, monkeypatch):
    import stat
    from pathlib import Path
    from types import SimpleNamespace

    if os.name == "nt":
        pytest.skip("POSIX file mode bits are not portable to Windows")
    import duckdb

    from autobliteratus.observability import telemetry_spool

    run_id = "c2d705a0-4cbb-4e13-9d9f-b51d81247b13"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    database = tmp_path / "telemetry.duckdb"
    _run_spool(spool, run_id)
    _phase(spool, run_id, "setup")
    _phase(spool, run_id, "call")
    _phase(spool, run_id, "teardown", complete=True)
    append_spool_event(
        spool,
        make_spool_event(
            run_id,
            "controller",
            "run_finish",
            finished_at=utc_now(),
            exit_status=0,
            run_status="passed",
        ),
    )

    observed_wal_modes = []

    class MonitoringConnection:
        def __init__(self, connection):
            self.connection = connection

        def execute(self, *args, **kwargs):
            result = self.connection.execute(*args, **kwargs)
            wal_path = Path(f"{database}.wal")
            if wal_path.exists():
                observed_wal_modes.append(stat.S_IMODE(wal_path.stat().st_mode))
            return result

        def close(self):
            self.connection.close()

    def connect(*args, **kwargs):
        return MonitoringConnection(duckdb.connect(*args, **kwargs))

    monkeypatch.setattr(telemetry_spool, "_duckdb", lambda: SimpleNamespace(connect=connect))
    collect_spool_run(spool, database)

    assert observed_wal_modes
    assert set(observed_wal_modes) == {0o600}


def test_unparseable_json_records_are_counted_without_poisoning_recovery(tmp_path):
    import json

    from autobliteratus.observability import telemetry_spool

    run_id = "da1d3985-cc80-4b54-a0fa-2a3f18e93f50"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    _run_spool(spool, run_id)
    _phase(spool, run_id, "call")
    with (spool / "gw1.jsonl").open("wb") as handle:
        handle.write(b'{"value":' + b"9" * 5000 + b"}\n")
        handle.write(b"[" * 1200 + b"0" + b"]" * 1200 + b"\n")
        handle.write(b'{"event_type": []}\n')
        bad_version = telemetry_spool.make_spool_event(
            run_id,
            "gw1",
            "worker_finish",
            finished_at=utc_now(),
            exit_status=0,
        )
        bad_version["schema_version"] = True
        bad_version["event_id"] = telemetry_spool._canonical_event_id(bad_version)
        handle.write((json.dumps(bad_version, separators=(",", ":")) + "\n").encode())

    events, malformed = telemetry_spool._read_events(spool, run_id)

    assert malformed == 4
    assert {event["event_type"] for event in events} == {"run_start", "test_phase"}


def test_aggregate_spool_byte_limit_preserves_other_small_files(tmp_path, monkeypatch):
    from autobliteratus.observability import telemetry_spool

    run_id = "6f3626c2-53a3-4aa4-9bc2-53d52114aa56"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    _run_spool(spool, run_id)
    _phase(spool, run_id, "call")
    (spool / "a-over-limit.jsonl").write_bytes(b"X" * 1025)
    monkeypatch.setattr(telemetry_spool, "_MAX_SPOOL_BYTES", 1024)

    events, malformed = telemetry_spool._read_events(spool, run_id)

    assert malformed == 1
    assert {event["event_type"] for event in events} == {"run_start", "test_phase"}


def test_actual_bytes_remain_capped_if_a_spool_grows_after_stat(tmp_path, monkeypatch):
    from pathlib import Path

    from autobliteratus.observability import telemetry_spool

    run_id = "3ab01077-f4fc-4fb1-ad10-1bfc18854d79"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    (spool / "a-growing.jsonl").write_bytes(b"X" * 4096)
    _run_spool(spool, run_id)
    _phase(spool, run_id, "call")
    monkeypatch.setattr(telemetry_spool, "_MAX_SPOOL_BYTES", 512)
    original_stat = Path.stat
    original_open = Path.open
    bytes_consumed = 0

    class CountingReader:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.handle.close()

        def readline(self, size=-1):
            nonlocal bytes_consumed
            result = self.handle.readline(size)
            bytes_consumed += len(result)
            return result

        def read(self, size=-1):
            nonlocal bytes_consumed
            result = self.handle.read(size)
            bytes_consumed += len(result)
            return result

        def tell(self):
            return self.handle.tell()

    def smaller_stat(path, *args, **kwargs):
        result = original_stat(path, *args, **kwargs)
        if path.name == "a-growing.jsonl":
            from types import SimpleNamespace

            return SimpleNamespace(st_size=1, st_mode=result.st_mode)
        return result

    def counted_open(path, *args, **kwargs):
        handle = original_open(path, *args, **kwargs)
        return CountingReader(handle) if path.name == "a-growing.jsonl" else handle

    monkeypatch.setattr(Path, "stat", smaller_stat)
    monkeypatch.setattr(Path, "open", counted_open)
    events, malformed = telemetry_spool._read_events(spool, run_id)

    assert events == []
    assert malformed >= 1
    assert bytes_consumed <= 512


def test_spool_directory_permission_failure_fails_closed(tmp_path, monkeypatch):
    from pathlib import Path

    from autobliteratus.observability import telemetry_spool

    if os.name == "nt":
        pytest.skip("POSIX mode enforcement is not portable to Windows")
    target = tmp_path / "private-spool"
    original_chmod = Path.chmod

    def fail_target_chmod(path, mode):
        if path == target:
            raise PermissionError("simulated chmod failure")
        return original_chmod(path, mode)

    monkeypatch.setattr(Path, "chmod", fail_target_chmod)
    with pytest.raises(PermissionError, match="simulated chmod failure"):
        telemetry_spool.ensure_private_spool_directory(target)


# Phase 2 telemetry-spool contract and failure-path coverage.


def _valid_event(run_id, event_type="test_phase", **overrides):
    defaults = {
        "test_id": hashlib.sha256(b"phase2-test").hexdigest(),
        "attempt": 1,
        "phase": "call",
        "outcome": "passed",
        "duration_ms": 1.0,
        "failure_fingerprint": None,
        "complete": True,
    }
    if event_type == "run_start":
        defaults = {
            "started_at": utc_now(),
            "source_revision": "abc1234",
            "platform": "phase2",
            "python": "3.12",
        }
    elif event_type == "run_finish":
        defaults = {"finished_at": utc_now(), "exit_status": 0, "run_status": "passed"}
    elif event_type == "worker_finish":
        defaults = {"finished_at": utc_now(), "exit_status": 0}
    elif event_type == "collection":
        defaults = {
            "test_id": hashlib.sha256(b"phase2-collection").hexdigest(),
            "outcome": "failed",
            "failure_fingerprint": None,
        }
    defaults.update(overrides)
    return make_spool_event(run_id, "gw0", event_type, **defaults)


def _fail_stat_at_line(monkeypatch, source_line, *, target_name=None):
    """Raise only at a guarded reader stat, not through Path.is_file()."""
    original_stat = Path.stat
    hits = {"count": 0}

    def patched(path, *args, **kwargs):
        caller = traceback.extract_stack()[-2]
        if caller.lineno == source_line and (
            target_name is None or path.name == target_name
        ):
            hits["count"] += 1
            raise OSError(f"synthetic stat failure at line {source_line}")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", patched)
    return hits


def test_event_producer_rejects_invalid_identity_contracts(tmp_path):
    run_id = "d8d7e4d5-8f4a-42f9-9fa2-5a3c104a1ef4"
    with pytest.raises(ValueError, match="run identifier"):
        make_spool_event("not-a-uuid", "gw0", "worker_finish", finished_at=utc_now(), exit_status=0)
    with pytest.raises(ValueError, match="Unsupported"):
        make_spool_event(run_id, "gw0", "unknown", value=1)
    with pytest.raises(ValueError, match="fields"):
        make_spool_event(run_id, "gw0", "worker_finish", finished_at=utc_now())
    with pytest.raises(ValueError, match="worker identifier"):
        make_spool_event(run_id, "bad worker", "worker_finish", finished_at=utc_now(), exit_status=0)
    with pytest.raises(ValueError, match="spool directory symlink"):
        target = tmp_path / "target"
        target.mkdir()
        link = tmp_path / "link"
        link.symlink_to(target, target_is_directory=True)
        append_spool_event(link, _valid_event(run_id))


def test_event_validation_rejects_strict_field_boundaries():
    run_id = "f50e7ab8-7b7f-45f4-a22c-18b7eafc4e91"
    base = _valid_event(run_id)
    cases = [({"not": "an event"}, "event_type"), ({**base, 1: "non-string field"}, "field_name")]
    invalid = dict(base)
    invalid["schema_version"] = True
    invalid["event_id"] = spool_module._canonical_event_id(invalid)
    cases.append((invalid, "schema_version"))
    for field, value, reason in (
        ("run_id", "other", "run_id"),
        ("worker_id", "bad worker", "worker_id"),
        ("occurred_at", "local time", "occurred_at"),
        ("event_id", "0" * 64, "event_id_mismatch"),
        ("test_id", "bad", "test_id"),
        ("attempt", 0, "attempt"),
        ("phase", "unknown", "phase_or_outcome"),
        ("duration_ms", "slow", "duration_ms"),
        ("duration_ms", float("inf"), "duration_ms"),
        ("failure_fingerprint", "bad", "failure_fingerprint"),
        ("complete", "yes", "complete"),
    ):
        item = dict(base)
        item[field] = value
        if field != "event_id":
            item["event_id"] = spool_module._canonical_event_id(item)
        cases.append((item, reason))
    for raw, reason in cases:
        assert spool_module._validate_event(raw, run_id) == (None, reason)


def test_event_validation_covers_run_and_collection_boundaries():
    run_id = "8a11ed9b-5f99-4fa9-93f9-8114bc2dc7e8"
    start = _valid_event(run_id, "run_start")
    for field, value, reason in (
        ("started_at", "bad", "started_at"),
        ("source_revision", "not a revision", "source_revision"),
        ("platform", 1, "platform"),
        ("python", "x" * 65, "python"),
    ):
        item = dict(start)
        item[field] = value
        item["event_id"] = spool_module._canonical_event_id(item)
        assert spool_module._validate_event(item, run_id)[1] == reason
    finish = _valid_event(run_id, "run_finish")
    for field, value, reason in (
        ("finished_at", "bad", "finished_at"),
        ("exit_status", True, "exit_status"),
        ("exit_status", 256, "exit_status"),
        ("run_status", "unknown", "run_status"),
    ):
        item = dict(finish)
        item[field] = value
        item["event_id"] = spool_module._canonical_event_id(item)
        assert spool_module._validate_event(item, run_id)[1] == reason
    collection = _valid_event(run_id, "collection")
    for field, value, reason in (
        ("test_id", "bad", "test_id"),
        ("outcome", "passed", "outcome"),
        ("failure_fingerprint", "bad", "failure_fingerprint"),
    ):
        item = dict(collection)
        item[field] = value
        item["event_id"] = spool_module._canonical_event_id(item)
        assert spool_module._validate_event(item, run_id)[1] == reason


def test_fsync_and_append_failure_paths_are_fail_closed(tmp_path, monkeypatch):
    run_id = "0b07a4a2-9af2-4a20-b7be-0c59dbfb0fb0"
    event = _valid_event(run_id)
    with pytest.raises(ValueError, match="record size"):
        monkeypatch.setattr(spool_module, "_MAX_EVENT_BYTES", 1)
        append_spool_event(tmp_path / "spool", event)
    monkeypatch.undo()
    def unsupported_open(*args, **kwargs):
        raise OSError(spool_module.errno.EINVAL, "unsupported")
    monkeypatch.setattr(spool_module.os, "open", unsupported_open)
    spool_module._fsync_directory(tmp_path)
    with pytest.raises(OSError, match="not supported"):
        def hard_open(*args, **kwargs):
            raise OSError(spool_module.errno.EIO, "not supported")
        monkeypatch.setattr(spool_module.os, "open", hard_open)
        spool_module._fsync_directory(tmp_path)
    monkeypatch.undo()
    with pytest.raises(OSError, match="Short"):
        monkeypatch.setattr(spool_module.os, "write", lambda *_args, **_kwargs: 0)
        append_spool_event(tmp_path / "short", event)


def test_bounded_reader_rejects_symlinks_files_and_record_limits(tmp_path, monkeypatch):
    run_id = "ccf46b21-58a1-4d99-9d8c-1a4d0d3023f0"
    spool = tmp_path / "spool"
    spool.mkdir()
    valid = _valid_event(run_id)
    (spool / "real.jsonl").write_text("not-json\n", encoding="utf-8")
    target = tmp_path / "target.jsonl"
    target.write_text("not-json\n", encoding="utf-8")
    (spool / "link.jsonl").symlink_to(target)
    for index in range(4):
        (spool / f"extra{index}.jsonl").write_text("not-json\n", encoding="utf-8")
    monkeypatch.setattr(spool_module, "_MAX_SPOOL_FILES", 2)
    events, malformed = spool_module._read_events(spool, run_id)
    assert events == []
    assert malformed >= 2
    monkeypatch.setattr(spool_module, "_MAX_SPOOL_FILES", 256)
    for path in spool.glob("extra*.jsonl"):
        path.unlink()
    (spool / "link.jsonl").unlink()
    (spool / "real.jsonl").write_text(
        (spool_module.json.dumps(valid, separators=(",", ":")) + "\n") * 3,
        encoding="utf-8",
    )
    monkeypatch.setattr(spool_module, "_MAX_SPOOL_RECORDS", 1)
    events, malformed = spool_module._read_events(spool, run_id)
    assert len(events) == 1
    assert malformed >= 1


def test_lock_timeout_missing_directory_and_dead_controller_are_explicit(tmp_path, monkeypatch):
    with pytest.raises(TimeoutError, match="spool lock"):
        monkeypatch.setattr(spool_module, "_lock_fd", lambda *_args: False)
        spool_module._open_locked_file(tmp_path / "locked", 0)
    monkeypatch.undo()
    with pytest.raises(FileNotFoundError):
        spool_module.acquire_run_lease(tmp_path / "missing", create=False)
    spool = tmp_path / "leases"
    spool.mkdir()
    with pytest.raises(spool_module.ActiveSpoolError, match="no longer active"):
        spool_module.acquire_run_lease(spool, worker_id="gw0")
    assert spool_module.spool_is_active(tmp_path / "missing") is False
    empty = tmp_path / "empty"
    empty.mkdir()
    assert spool_module.spool_is_active(empty) is True


def test_attempt_rows_selects_outcome_precedence_and_failure_metadata():
    rows = []
    test_id = hashlib.sha256(b"attempt").hexdigest()
    for attempt, outcome, complete, failure in (
        (1, "xpassed", True, None),
        (2, "xfail", True, None),
        (3, "skipped", True, None),
        (4, "passed", False, None),
        (5, "passed", True, None),
        (6, "failed", True, "a" * 64),
    ):
        rows.append((spool_module.json.dumps({
            "test_id": test_id,
            "attempt": attempt,
            "phase": "call",
            "outcome": outcome,
            "duration_ms": 1,
            "complete": complete,
            "failure_fingerprint": failure,
        }),))
    class Connection:
        def execute(self, *_args):
            return self
        def fetchall(self):
            return rows
    results = spool_module._attempt_rows(Connection(), "run")
    assert [row["outcome"] for row in results] == ["xpassed", "xfail", "skipped", "incomplete", "passed", "failed"]
    assert results[-1]["failure_type"] == "pytest_failure"


def test_collect_rejects_invalid_or_empty_spools_and_recovers_without_start(tmp_path):
    database = tmp_path / "telemetry.duckdb"
    with pytest.raises(ValueError, match="named with its run UUID"):
        spool_module.collect_spool_run(tmp_path / "not-a-uuid", database)
    empty_id = "0a4d7b91-7c6c-43f9-97d6-15e05f1f9a0a"
    empty = tmp_path / empty_id
    empty.mkdir()
    with pytest.raises(ValueError, match="no recoverable"):
        spool_module.collect_spool_run(empty, database)
    run_id = "81d38e43-6f37-4c44-a50a-80c4e6e0e20b"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    append_spool_event(spool, _valid_event(run_id, "worker_finish"))
    result = spool_module.collect_spool_run(spool, database)
    assert result.run_status == "incomplete"
    assert result.malformed_lines == 1


def test_collect_marks_passed_run_incomplete_when_attempt_lacks_teardown(tmp_path):
    run_id = "d2b6f237-3e75-4388-b9f6-3c39af43bf0d"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    database = tmp_path / "telemetry.duckdb"
    append_spool_event(spool, _valid_event(run_id, "run_start"))
    append_spool_event(spool, _valid_event(run_id, "test_phase", complete=False))
    append_spool_event(spool, _valid_event(run_id, "run_finish"))
    result = spool_module.collect_spool_run(spool, database)
    assert result.run_status == "incomplete"


def test_pending_recovery_skips_invalid_candidates_and_cleanup_is_idempotent(tmp_path, monkeypatch):
    database = tmp_path / "telemetry.duckdb"
    root = spool_module.spool_root_for(database)
    root.mkdir()
    (root / "not-a-run").mkdir()
    (root / "file").write_text("ignored", encoding="utf-8")
    valid_id = "f40baf5c-2e4a-4d7f-993a-c18dd6b5ab5e"
    broken = root / valid_id
    broken.mkdir()
    (broken / "controller.jsonl").write_text("not-json\n", encoding="utf-8")
    assert spool_module.collect_pending_spools(database) == []
    assert broken.exists()
    assert spool_module.cleanup_spool_run(root / "missing", database) is False
    monkeypatch.setattr(spool_module.shutil, "rmtree", lambda *_args: (_ for _ in ()).throw(OSError("busy")))
    assert spool_module.cleanup_spool_run(broken, database) is False
    monkeypatch.undo()
    assert spool_module.cleanup_spool_run(broken, database) is True
    assert spool_module.cleanup_spool_run(broken, database) is False


# Phase B follow-up: exercise bounded malformed-record recovery and hard limits.
def test_malformed_jsonl_recovery_keeps_valid_records_after_truncated_and_oversized_lines(tmp_path, monkeypatch):
    run_id = "c2d3e4f5-6789-4abc-8def-0123456789ab"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    _run_spool(spool, run_id)
    _phase(spool, run_id, "call")
    with (spool / "gw1.jsonl").open("wb") as handle:
        handle.write(b"{not-json}\n")
        handle.write(b"{\"event_type\":\"test_phase\"}")
        handle.write(b"X" * 2048 + b"\n")
        handle.write(b"{\"tail\":")
    monkeypatch.setattr(spool_module, "_MAX_EVENT_BYTES", 1024)

    events, malformed = spool_module._read_events(spool, run_id)

    assert {event["event_type"] for event in events} == {"run_start", "test_phase"}
    assert malformed >= 3


def test_record_limit_marks_unread_records_without_discarding_prior_events(tmp_path, monkeypatch):
    run_id = "d3e4f5a6-7890-4bcd-8efa-1234567890ab"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    _run_spool(spool, run_id)
    _phase(spool, run_id, "setup")
    _phase(spool, run_id, "call")
    monkeypatch.setattr(spool_module, "_MAX_SPOOL_RECORDS", 2)

    events, malformed = spool_module._read_events(spool, run_id)

    assert len(events) == 2
    assert malformed >= 1


def test_spool_byte_limit_stops_after_consumed_bytes_and_retains_other_files(tmp_path, monkeypatch):
    run_id = "e4f5a6b7-8901-4cde-9fab-2345678901bc"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    _run_spool(spool, run_id)
    _phase(spool, run_id, "setup")
    (spool / "later.jsonl").write_bytes(b"{}\n{}\n")
    monkeypatch.setattr(spool_module, "_MAX_SPOOL_BYTES", 1)

    events, malformed = spool_module._read_events(spool, run_id)

    assert events == []
    assert malformed >= 1


def test_validation_exception_is_counted_and_recovery_continues(tmp_path, monkeypatch):
    run_id = "f5a6b7c8-9012-4def-8abc-3456789012cd"
    spool = tmp_path / "telemetry.duckdb.spool" / run_id
    spool.mkdir(parents=True)
    _run_spool(spool, run_id)
    _phase(spool, run_id, "call")
    original_validate = spool_module._validate_event
    calls = 0

    def fail_once(raw, expected_run_id):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("synthetic validation failure")
        return original_validate(raw, expected_run_id)

    monkeypatch.setattr(spool_module, "_validate_event", fail_once)
    events, malformed = spool_module._read_events(spool, run_id)

    assert malformed >= 1
    assert events


def test_record_limit_stat_failure_counts_unread_records(tmp_path, monkeypatch):
    run_id = "11111111-1111-4111-8111-111111111111"
    spool = tmp_path / "spool"
    spool.mkdir()
    (spool / "records.jsonl").write_bytes(
        (spool_module.json.dumps(_valid_event(run_id), separators=(",", ":")) + "\n").encode()
        + (spool_module.json.dumps(_valid_event(run_id, attempt=2), separators=(",", ":")) + "\n").encode()
    )
    monkeypatch.setattr(spool_module, "_MAX_SPOOL_RECORDS", 1)
    hits = _fail_stat_at_line(monkeypatch, 350)

    events, malformed = spool_module._read_events(spool, run_id)

    assert hits["count"] == 1
    assert len(events) == 1
    assert malformed == 1


def test_aggregate_limit_stat_failure_fails_closed(tmp_path, monkeypatch):
    run_id = "22222222-2222-4222-8222-222222222222"
    spool = tmp_path / "spool"
    spool.mkdir()
    payload = (spool_module.json.dumps(_valid_event(run_id), separators=(",", ":")) + "\n").encode() * 2
    (spool / "first.jsonl").write_bytes(payload)
    monkeypatch.setattr(spool_module, "_MAX_SPOOL_BYTES", len(payload))
    hits = _fail_stat_at_line(monkeypatch, 360)

    events, malformed = spool_module._read_events(spool, run_id)

    assert hits["count"] >= 1
    assert events
    assert malformed >= 1


def test_oversized_drain_stat_failure_stops_recovery(tmp_path, monkeypatch):
    run_id = "33333333-3333-4333-8333-333333333333"
    spool = tmp_path / "spool"
    spool.mkdir()
    monkeypatch.setattr(spool_module, "_MAX_EVENT_BYTES", 32)
    prefix = (spool_module.json.dumps(_valid_event(run_id), separators=(",", ":")) + "\n").encode()
    (spool / "worker.jsonl").write_bytes(prefix + b"X" * 4096 + b"\n")
    monkeypatch.setattr(spool_module, "_MAX_SPOOL_BYTES", 33)
    original_stat = Path.stat
    hits = {"count": 0}

    def patched(path, *args, **kwargs):
        caller = traceback.extract_stack()[-2]
        if path.name == "worker.jsonl" and caller.lineno == 342:
            real = original_stat(path, *args, **kwargs)
            return type("Stat", (), {"st_size": 33, "st_mode": real.st_mode})()
        if path.name == "worker.jsonl" and caller.lineno == 378:
            hits["count"] += 1
            raise OSError("synthetic stat failure at line 378")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", patched)
    events, malformed = spool_module._read_events(spool, run_id)

    assert hits["count"] >= 1
    assert events == []
    assert malformed >= 1


def test_candidate_open_oserror_counts_file_and_recovers_later_file(tmp_path, monkeypatch):
    run_id = "44444444-4444-4444-8444-444444444444"
    spool = tmp_path / "spool"
    spool.mkdir()
    bad = spool / "a-bad.jsonl"
    good = spool / "b-good.jsonl"
    bad.write_bytes(b"not-used\n")
    good.write_bytes(
        (spool_module.json.dumps(_valid_event(run_id), separators=(",", ":")) + "\n").encode()
    )
    original_open = Path.open

    def fail_bad_open(path, *args, **kwargs):
        if path == bad:
            raise OSError("synthetic open failure")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_bad_open)
    events, malformed = spool_module._read_events(spool, run_id)

    assert len(events) == 1
    assert malformed == 1


def test_admission_stat_oserror_recovers_other_files(tmp_path, monkeypatch):
    run_id = "55555555-5555-4555-8555-555555555555"
    spool = tmp_path / "spool"
    spool.mkdir()
    (spool / "a-race.jsonl").write_bytes(b"ignored\n")
    (spool / "b-valid.jsonl").write_bytes(
        (spool_module.json.dumps(_valid_event(run_id), separators=(",", ":")) + "\n").encode()
    )
    hits = _fail_stat_at_line(monkeypatch, 342, target_name="a-race.jsonl")

    events, malformed = spool_module._read_events(spool, run_id)

    assert hits["count"] == 1
    assert len(events) == 1
    assert malformed == 1
