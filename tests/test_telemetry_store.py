from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

pytest.importorskip("duckdb", reason="DuckDB is an optional observability extra")

from autobliteratus.observability import telemetry_store
from autobliteratus.observability.telemetry_store import (
    _benchmark_integer,
    _benchmark_number,
    _benchmark_text,
    _resource_double,
    _resource_integer,
    _resource_number,
    _safe_resource_failure_metadata,
    _validate_resource_budget_report,
    database_writer_lock,
    import_benchmark_report,
    import_resource_budget_report,
    import_results_csv,
    initialize_database,
    redact_text,
    summarize_database,
)


def _write_ledger(path, rows):
    fields = ["date", "commit", "platform", "command", "passed", "failed", "skipped", "notes"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_initialize_database_creates_schema(tmp_path):
    path = tmp_path / "telemetry.duckdb"

    assert initialize_database(path) == path
    assert path.exists()


def test_csv_import_is_idempotent_and_redacts_secrets(tmp_path):
    source = tmp_path / "results.csv"
    database = tmp_path / "telemetry.duckdb"
    _write_ledger(
        source,
        [
            {
                "date": "2026-11-22",
                "commit": "abc123",
                "platform": "linux-x86_64 token=platform-secret",
                "command": (
                    "pytest --token=command-secret Authorization: Bearer header-secret "
                    "ghp_BENCHMARK_FAKE_SECRET OPENAI_API_KEY=env-secret "
                    "GITHUB_TOKEN=github-env-secret"
                ),
                "passed": "7",
                "failed": "1",
                "skipped": "2",
                "notes": (
                    'api_key=secret-value; password="password with spaces"; '
                    'token=note-secret; {"client_secret": "json-secret"}; failure=assertion'
                ),
            }
        ],
    )

    first = import_results_csv(source, database)
    second = import_results_csv(source, database)

    assert first.rows_seen == 1
    assert first.rows_inserted == 1
    assert second.rows_seen == 1
    assert second.rows_inserted == 0
    assert first.source_sha256 == second.source_sha256
    assert summarize_database(database) == {"runs": 1, "tests": 10, "failed": 1, "skipped": 2}

    import duckdb

    connection = duckdb.connect(str(database), read_only=True)
    try:
        command, platform, note = connection.execute(
            "SELECT command, platform, notes_redacted FROM pipeline_runs"
        ).fetchone()
    finally:
        connection.close()
    persisted = f"{command} {platform} {note}"
    for canary in (
        "command-secret",
        "header-secret",
        "BENCHMARK_FAKE_SECRET",
        "env-secret",
        "github-env-secret",
        "platform-secret",
        "secret-value",
        "password with spaces",
        "note-secret",
        "json-secret",
    ):
        assert canary not in persisted
    assert persisted.count("[REDACTED]") >= 8


@pytest.mark.parametrize(
    ("sample", "canary"),
    [
        ("Authorization: Bearer auth-header-secret", "auth-header-secret"),
        ('"Authorization": "Basic basic-header-secret"', "basic-header-secret"),
        ("token=assignment-secret", "assignment-secret"),
        ("OPENAI_API_KEY=environment-secret", "environment-secret"),
        ("AWS_SECRET_ACCESS_KEY=aws-secret", "aws-secret"),
        ("--access-token cli-secret", "cli-secret"),
        ('{"client_secret": "json secret"}', "json secret"),
        (r'{"token": "prefix \" escaped-secret suffix"}', "escaped-secret"),
        ("Bearer standalone-secret", "standalone-secret"),
        ("ghp_BENCHMARK_FAKE_SECRET", "BENCHMARK_FAKE_SECRET"),
        ("github_pat_BENCHMARK_FAKE_SECRET", "BENCHMARK_FAKE_SECRET"),
    ],
)
def test_redact_text_covers_common_credential_shapes(sample, canary):
    assert canary not in redact_text(sample)


def test_import_rejects_bad_counts_without_silently_coercing(tmp_path):
    source = tmp_path / "results.csv"
    _write_ledger(
        source,
        [
            {
                "date": "2026-11-22",
                "commit": "valid-row",
                "platform": "linux-x86_64",
                "command": "pytest -q",
                "passed": "1",
                "failed": "0",
                "skipped": "0",
                "notes": "valid row must roll back",
            },
            {
                "date": "2026-11-22",
                "commit": "abc123",
                "platform": "linux-x86_64",
                "command": "pytest -q",
                "passed": "not-a-number",
                "failed": "0",
                "skipped": "0",
                "notes": "",
            }
        ],
    )

    with pytest.raises(ValueError, match="Invalid date or test count"):
        import_results_csv(source, tmp_path / "telemetry.duckdb")

    assert summarize_database(tmp_path / "telemetry.duckdb") == {
        "runs": 0,
        "tests": 0,
        "failed": 0,
        "skipped": 0,
    }


def test_import_rejects_oversized_legacy_csv_before_database_creation(tmp_path):
    source = tmp_path / "oversized-results.csv"
    with source.open("wb") as stream:
        stream.truncate(64 * 1024 * 1024 + 1)

    with pytest.raises(ValueError, match="64 MiB"):
        import_results_csv(source, tmp_path / "telemetry.duckdb")

    assert not (tmp_path / "telemetry.duckdb").exists()


def test_initialize_database_restricts_local_file_permissions(tmp_path):
    import os
    import stat

    if os.name == "nt":
        pytest.skip("POSIX file mode bits are not portable to Windows")
    path = tmp_path / "private-telemetry.duckdb"
    initialize_database(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600

    path.chmod(0o644)
    initialize_database(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def _resource_report_for_store_tests():
    return {
        "stage_id": "tuning.resource_budget_gate",
        "schema_version": 1,
        "status": "within_budget",
        "budget": {"max_latency_ms": 250.0},
        "observations": [{
            "candidate_index": 0,
            "batch_size": 1,
            "sequence_length": 32,
            "tokens_per_second": 10.0,
            "latency_ms": 100.0,
            "host_rss_bytes": None,
            "accelerator_allocated_bytes": None,
        }],
        "candidate_outcomes": [],
        "violations": [],
        "missing_metrics": [],
        "optimization_performed": False,
        "model_modified": False,
        "artifacts": [],
        "warnings": [],
    }


def _write_json(path: Path, payload):
    path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"stage_id": "wrong.stage"}, "Unsupported resource-budget stage"),
        ({"budget": {"unknown": 1}}, "unknown budget keys"),
        ({"optimization_performed": True}, "must remain report-only"),
        ({"artifacts": ["artifact"]}, "cannot publish artifacts"),
        ({"warnings": [1]}, "warnings must be strings"),
        ({"observations": ["bad"]}, "invalid observation"),
        ({"candidate_outcomes": [{"status": "bad"}]}, "status is unsupported"),
        ({"violations": [{"budget": "max_latency_ms"}]}, "metadata does not match"),
        ({"missing_metrics": [{"reason": "unsupported"}]}, "unsupported missing-metric"),
    ],
)
def test_resource_report_rejects_invalid_normalized_contract(tmp_path, change, message):
    report = _resource_report_for_store_tests()
    report.update(change)
    path = tmp_path / "invalid-resource.json"
    _write_json(path, report)
    with pytest.raises((TypeError, ValueError), match=message):
        import_resource_budget_report(path, tmp_path / "telemetry.duckdb")


def test_resource_report_rejects_invalid_failure_metadata_and_unmatched_evidence(tmp_path):
    report = _resource_report_for_store_tests()
    report["candidate_outcomes"] = [{
        "candidate_index": 1,
        "status": "failed",
        "batch_size": None,
        "sequence_length": None,
        "failure_metadata": "not-an-object",
    }]
    report["status"] = "incomplete"
    path = tmp_path / "bad-failure-metadata.json"
    _write_json(path, report)
    with pytest.raises(TypeError, match="failure_metadata must be an object"):
        import_resource_budget_report(path, tmp_path / "telemetry.duckdb")

    report = _resource_report_for_store_tests()
    report["missing_metrics"] = [{
        "reason": "measurement_unavailable",
        "budget": "max_latency_ms",
        "metric": "latency_ms",
        "observation_index": 0,
    }]
    report["status"] = "incomplete"
    path = tmp_path / "present-metric-marked-missing.json"
    _write_json(path, report)
    with pytest.raises(ValueError, match="does not match its observation"):
        import_resource_budget_report(path, tmp_path / "telemetry.duckdb")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("budget", {"max_latency_ms": True}, "invalid budget.max_latency_ms"),
        ("budget", {"max_latency_ms": -1}, "invalid budget.max_latency_ms"),
        ("observations", [{"candidate_index": 0, "batch_size": "bad", "sequence_length": 32}], "invalid batch_size"),
        ("observations", [{
            "candidate_index": 0, "batch_size": 1, "sequence_length": 32,
            "tokens_per_second": "bad", "latency_ms": 100.0,
            "host_rss_bytes": None, "accelerator_allocated_bytes": None,
        }], "invalid tokens_per_second"),
        ("candidate_outcomes", [{"status": "oom", "candidate_index": 0, "batch_size": 1, "sequence_length": 1, "elapsed_seconds": -1}], "invalid elapsed_seconds"),
        ("violations", [{"observation_index": 4, "candidate_index": 0, "metric": "latency_ms", "budget": "max_latency_ms", "observed": 300.0, "limit": 250.0, "operator": "<=", "unit": "milliseconds"}], "missing observation"),
        ("missing_metrics", [{"reason": "report_unavailable", "report": "unknown_report"}], "unsupported missing-metric"),
    ],
)
def test_resource_report_rejects_invalid_numeric_and_evidence_shapes(tmp_path, field, value, message):
    report = _resource_report_for_store_tests()
    report[field] = value
    if field == "candidate_outcomes":
        report["status"] = "incomplete"
    path = tmp_path / "invalid-shape.json"
    _write_json(path, report)
    with pytest.raises((TypeError, ValueError), match=message):
        import_resource_budget_report(path, tmp_path / "telemetry.duckdb")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"latency_ms": "not-a-number"}, "invalid latency_ms"),
        ({"rows_returned": "-1"}, "non-negative integer"),
        ({"engine": "bad engine"}, "unsupported characters"),
        ({"result_sha256": "ABC"}, "lowercase SHA-256"),
        ({"cache_state": "invalid"}, "cache_state"),
        ({"measured_at_utc": "not-a-timestamp"}, "ISO-8601"),
    ],
)
def test_benchmark_csv_rejects_invalid_normalized_fields(tmp_path, change, message):
    fields = [
        "schema_version", "workload_id", "engine", "query_id",
        "latency_statistic", "correct", "latency_ms", "rows_returned",
        "result_sha256", "cache_state", "measured_at_utc",
    ]
    values = {
        "schema_version": "1", "workload_id": "workload",
        "engine": "duckdb", "query_id": "q1", "latency_statistic": "observed",
        "correct": "true", "latency_ms": "1.0", "rows_returned": "1",
    }
    values.update(change)
    source = tmp_path / "invalid-benchmark.csv"
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(values)
    with pytest.raises(ValueError, match=message):
        import_benchmark_report(source, tmp_path / "telemetry.duckdb")


def test_benchmark_json_rejects_unsupported_and_incomplete_reports(tmp_path):
    cases = [
        ({"benchmark": "other"}, "Unsupported benchmark JSON"),
        ({"benchmark": "autobliteratus_real_telemetry_ledger_parity_comparison", "status": "running"}, "not a completed"),
        ({
            "benchmark": "autobliteratus_real_telemetry_ledger_parity_comparison",
            "status": "completed_parity_checked_smoke_scale",
            "parity": {"all_engines_match": True, "all_timed_executions_checked": True},
            "engines": {"duckdb": {"queries": {}}},
        }, "missing engines or parity hashes"),
        ({
            "benchmark": "autobliteratus_real_telemetry_ledger_parity_comparison",
            "status": "completed_parity_checked_smoke_scale",
            "parity": {"all_engines_match": True, "all_timed_executions_checked": True, "result_hashes": {"q1": "0" * 64}},
            "engines": {"duckdb": {"queries": {"q1": "bad"}}},
        }, "query failed parity"),
    ]
    for index, (payload, message) in enumerate(cases):
        path = tmp_path / f"invalid-{index}.json"
        _write_json(path, payload)
        with pytest.raises(ValueError, match=message):
            import_benchmark_report(path, tmp_path / f"invalid-{index}.duckdb")


def test_benchmark_csv_rejects_invalid_encoding_duplicate_columns_and_empty_rows(tmp_path):
    invalid_utf8 = tmp_path / "invalid.csv"
    invalid_utf8.write_bytes(b"schema_version,workload_id,engine,query_id,latency_statistic,correct,latency_ms,rows_returned\n\xff")
    with pytest.raises(ValueError, match="must be UTF-8"):
        import_benchmark_report(invalid_utf8, tmp_path / "invalid.duckdb")

    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text(
        "schema_version,workload_id,engine,query_id,query_id,latency_statistic,correct,latency_ms,rows_returned\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate columns"):
        import_benchmark_report(duplicate, tmp_path / "duplicate.duckdb")

    empty = tmp_path / "empty.csv"
    empty.write_text(
        "schema_version,workload_id,engine,query_id,latency_statistic,correct,latency_ms,rows_returned\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="contains no measurements"):
        import_benchmark_report(empty, tmp_path / "empty.duckdb")


@pytest.mark.parametrize(
    ("function", "value", "message"),
    [
        (_benchmark_text, "", "non-empty string"),
        (_benchmark_text, "bad value", "unsupported characters"),
        (_benchmark_integer, True, "non-negative integer"),
        (_benchmark_integer, -1, "non-negative integer"),
        (_benchmark_number, True, "finite non-negative number"),
        (_benchmark_number, float("inf"), "finite non-negative number"),
        (_resource_integer, True, "invalid index"),
        (_resource_number, float("nan"), "invalid metric"),
        (_resource_double, 10**400, "out-of-range metric"),
    ],
)
def test_telemetry_scalar_validators_fail_closed(function, value, message):
    field = "index" if function is _resource_integer else "metric"
    with pytest.raises((TypeError, ValueError), match=message):
        function(value, field)


@pytest.mark.parametrize(
    ("function", "value", "message"),
    [
        (_resource_number, "bad", "invalid metric"),
        (_resource_number, -1, "invalid metric"),
        (_resource_double, float("inf"), "invalid metric"),
        (_safe_resource_failure_metadata, "bad", "must be an object"),
    ],
)
def test_resource_validators_reject_invalid_numbers_and_metadata(function, value, message):
    if function is _safe_resource_failure_metadata:
        with pytest.raises(TypeError, match=message):
            function(value)
    else:
        with pytest.raises((TypeError, ValueError), match=message):
            function(value, "metric")


def test_resource_failure_metadata_allowlists_safe_fields():
    normalized = _safe_resource_failure_metadata({
        "kind": "timeout",
        "backend": "CUDA:0",
        "reason": "requested",
        "duration_seconds": 1.5,
        "limit_seconds": 2,
        "cleanup": {"attempted": True, "succeeded": False, "action": "cuda.empty_cache", "secret": "omit"},
        "secret": "omit",
    })
    assert normalized == {
        "kind": "timeout", "backend": "cuda:0", "reason": "requested",
        "duration_seconds": 1.5, "limit_seconds": 2.0,
        "cleanup": {"attempted": True, "succeeded": False, "action": "cuda.empty_cache"},
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"stage_id": "missing"}, "Unsupported resource-budget stage"),
        ({"status": "bad"}, "invalid status"),
        ({"optimization_performed": True}, "report-only"),
        ({"artifacts": ["x"]}, "cannot publish"),
        ({"warnings": "bad"}, "warnings must be strings"),
        ({"observations": "bad"}, "evidence fields must be arrays"),
        ({"observations": [{}]}, "invalid candidate_index"),
        ({"candidate_outcomes": ["bad"]}, "invalid candidate outcome"),
        ({"violations": ["bad"]}, "invalid violation"),
        ({"missing_metrics": ["bad"]}, "invalid missing-metric"),
    ],
)
def test_resource_validator_rejects_top_level_and_evidence_shape_errors(change, message):
    report = _resource_report_for_store_tests()
    report.update(change)
    with pytest.raises((TypeError, ValueError), match=message):
        _validate_resource_budget_report(report)


def test_benchmark_import_rejects_unsupported_extension(tmp_path):
    source = tmp_path / "benchmark.txt"
    source.write_text("not a supported report", encoding="utf-8")
    with pytest.raises(ValueError, match="must have a .json or .csv extension"):
        import_benchmark_report(source, tmp_path / "telemetry.duckdb")


def test_benchmark_import_rolls_back_when_measurement_persistence_fails(tmp_path, monkeypatch):
    source = tmp_path / "benchmark.csv"
    source.write_text(
        "schema_version,workload_id,engine,query_id,latency_statistic,correct,latency_ms,rows_returned\n"
        "1,workload,duckdb,q1,observed,true,1.0,1\n",
        encoding="utf-8",
    )
    database = tmp_path / "telemetry.duckdb"
    initialize_database(database)
    real_duckdb = telemetry_store._duckdb()

    class FailingConnection:
        def __init__(self, connection):
            self._connection = connection

        def execute(self, sql, *args):
            if "INSERT INTO benchmark_measurements" in sql:
                raise RuntimeError("injected benchmark insert failure")
            return self._connection.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._connection, name)

    class FailingDuckDB:
        def connect(self, *args, **kwargs):
            return FailingConnection(real_duckdb.connect(*args, **kwargs))

    monkeypatch.setattr(telemetry_store, "_duckdb", lambda: FailingDuckDB())
    with pytest.raises(RuntimeError, match="injected benchmark insert failure"):
        import_benchmark_report(source, database)
    connection = real_duckdb.connect(str(database), read_only=True)
    try:
        assert connection.execute("SELECT COUNT(*) FROM benchmark_imports").fetchone()[0] == 0
    finally:
        connection.close()


def test_initialize_database_rejects_symlink_directory_and_missing_schema(tmp_path, monkeypatch):
    target = tmp_path / "target.duckdb"
    target.write_bytes(b"not a database")
    link = tmp_path / "link.duckdb"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        initialize_database(link)

    directory = tmp_path / "directory.duckdb"
    directory.mkdir()
    with pytest.raises(IsADirectoryError):
        initialize_database(directory)

    schema = tmp_path / "missing-schema.sql"
    monkeypatch.setattr(telemetry_store, "_SCHEMA_PATH", schema)
    with pytest.raises(FileNotFoundError, match="Telemetry schema not found"):
        initialize_database(tmp_path / "missing-schema.duckdb")


def test_legacy_import_rejects_missing_columns_negative_counts_and_bad_utf8(tmp_path):
    missing = tmp_path / "missing.csv"
    missing.write_text("date,commit\n2026-11-22,abc\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        import_results_csv(missing, tmp_path / "missing.duckdb")

    negative = tmp_path / "negative.csv"
    _write_ledger(negative, [{
        "date": "2026-11-22", "commit": "abc", "platform": "linux",
        "command": "pytest", "passed": "-1", "failed": "0", "skipped": "0", "notes": "",
    }])
    with pytest.raises(ValueError, match="Negative test count"):
        import_results_csv(negative, tmp_path / "negative.duckdb")

    invalid_utf8 = tmp_path / "invalid-utf8.csv"
    invalid_utf8.write_bytes(b"date,commit,platform,command,passed,failed,skipped,notes\n\xff")
    with pytest.raises(UnicodeDecodeError):
        import_results_csv(invalid_utf8, tmp_path / "invalid-utf8.duckdb")


def test_database_writer_lock_is_reentrant_and_cleans_up(tmp_path):
    database = tmp_path / "telemetry.duckdb"
    with database_writer_lock(database, timeout_seconds=0.1), database_writer_lock(
        database, timeout_seconds=0.1
    ):
        assert database.with_name("telemetry.duckdb.collector.lock").exists()
    assert database.with_name("telemetry.duckdb.collector.lock").exists()


def test_resource_import_rolls_back_when_persistence_fails(tmp_path, monkeypatch):
    report_path = tmp_path / "resource.json"
    _write_json(report_path, _resource_report_for_store_tests())
    database = tmp_path / "telemetry.duckdb"
    initialize_database(database)
    real_duckdb = telemetry_store._duckdb()

    class FailingConnection:
        def __init__(self, connection):
            self._connection = connection

        def execute(self, sql, *args):
            if "INSERT INTO resource_budget_reports" in sql:
                raise RuntimeError("injected resource insert failure")
            return self._connection.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._connection, name)

    class FailingDuckDB:
        def connect(self, *args, **kwargs):
            return FailingConnection(real_duckdb.connect(*args, **kwargs))

    monkeypatch.setattr(telemetry_store, "_duckdb", lambda: FailingDuckDB())
    with pytest.raises(RuntimeError, match="injected resource insert failure"):
        import_resource_budget_report(report_path, database)
    connection = real_duckdb.connect(str(database), read_only=True)
    try:
        assert connection.execute("SELECT COUNT(*) FROM resource_budget_reports").fetchone()[0] == 0
    finally:
        connection.close()


@pytest.mark.parametrize(
    ("data_row", "message"),
    [
        ("1,workload,duckdb,q1,observed,true,1.0", "inconsistent columns"),
        ("1,workload,duckdb,q1,observed,true,1.0,1,extra", "inconsistent columns"),
        ('1,workload,duckdb,q1,observed,true,"1.0,1', "Benchmark CSV is malformed"),
    ],
)
def test_benchmark_csv_rejects_inconsistent_rows_and_malformed_quoting(
    tmp_path, data_row, message
):
    source = tmp_path / "malformed-benchmark.csv"
    source.write_text(
        "schema_version,workload_id,engine,query_id,latency_statistic,correct,latency_ms,rows_returned\n"
        f"{data_row}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        import_benchmark_report(source, tmp_path / "telemetry.duckdb")

    assert not (tmp_path / "telemetry.duckdb").exists()
