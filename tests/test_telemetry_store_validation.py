from __future__ import annotations

from datetime import datetime, timezone

import pytest

from autobliteratus.observability import telemetry_store


@pytest.mark.parametrize(
    ("value", "kwargs", "expected"),
    [
        (None, {"nullable": True}, None),
        (0, {}, 0),
        (2**31 - 1, {"maximum": 2**31 - 1}, 2**31 - 1),
    ],
)
def test_resource_integer_accepts_nullable_and_bounded_values(value, kwargs, expected):
    assert telemetry_store._resource_integer(value, "candidate_index", **kwargs) == expected


@pytest.mark.parametrize("value", [True, False, 1.0, "1", -1, 2**31])
def test_resource_integer_rejects_boolean_non_integer_and_out_of_range_values(value):
    with pytest.raises(ValueError, match="candidate_index"):
        telemetry_store._resource_integer(value, "candidate_index", maximum=2**31 - 1)


@pytest.mark.parametrize("value", [None, 0, 3, 2.5])
def test_resource_number_accepts_nullable_and_finite_non_negative_values(value):
    expected = value
    assert telemetry_store._resource_number(value, "latency_ms", nullable=value is None) == expected


@pytest.mark.parametrize("value", [True, "1", -0.1, float("nan"), float("inf")])
def test_resource_number_rejects_invalid_numeric_values(value):
    with pytest.raises((TypeError, ValueError), match="latency_ms"):
        telemetry_store._resource_number(value, "latency_ms")


def test_resource_double_converts_numbers_and_rejects_overflow_or_non_finite_results():
    assert telemetry_store._resource_double(3, "latency_ms") == 3.0
    assert telemetry_store._resource_double(None, "latency_ms", nullable=True) is None
    with pytest.raises(ValueError, match="out-of-range latency_ms"):
        telemetry_store._resource_double(10**400, "latency_ms")
    with pytest.raises(ValueError, match="invalid latency_ms"):
        telemetry_store._resource_double(float("inf"), "latency_ms")


def test_resource_failure_metadata_allowlists_and_normalizes_nested_fields():
    value = {
        "kind": "out_of_memory",
        "backend": "CUDA:0",
        "reason": "requested",
        "duration_seconds": 2,
        "limit_seconds": 3.5,
        "cleanup": {
            "attempted": True,
            "succeeded": False,
            "action": "cuda.empty_cache",
            "secret": "must not persist",
        },
        "unknown": "ignored",
    }
    assert telemetry_store._safe_resource_failure_metadata(value) == {
        "kind": "out_of_memory",
        "backend": "cuda:0",
        "reason": "requested",
        "duration_seconds": 2.0,
        "limit_seconds": 3.5,
        "cleanup": {
            "attempted": True,
            "succeeded": False,
            "action": "cuda.empty_cache",
        },
    }
    assert telemetry_store._safe_resource_failure_metadata(None) is None


def test_resource_failure_metadata_rejects_non_object_and_invalid_numeric_fields():
    with pytest.raises(TypeError, match="failure_metadata"):
        telemetry_store._safe_resource_failure_metadata("not-an-object")
    with pytest.raises(ValueError, match="failure_metadata.duration_seconds"):
        telemetry_store._safe_resource_failure_metadata({"duration_seconds": -1})


@pytest.mark.parametrize("value", [None, "workload-a", "engine_1", "query.summary"])
def test_benchmark_text_accepts_optional_and_allowlisted_identifiers(value):
    assert telemetry_store._benchmark_text(value, "run_id", optional=value is None) == value


@pytest.mark.parametrize("value", ["", " padded ", "bad/value", 1])
def test_benchmark_text_rejects_invalid_identifiers(value):
    with pytest.raises(ValueError, match="Benchmark run_id"):
        telemetry_store._benchmark_text(value, "run_id")


@pytest.mark.parametrize("value", [None, 0, 2**63 - 1])
def test_benchmark_integer_accepts_optional_and_bounded_values(value):
    assert telemetry_store._benchmark_integer(value, "input_tokens", optional=value is None) == value


@pytest.mark.parametrize("value", [True, -1, 2**63, "1"])
def test_benchmark_integer_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="Benchmark input_tokens"):
        telemetry_store._benchmark_integer(value, "input_tokens")


@pytest.mark.parametrize("value", [0, 2.5, 10**300])
def test_benchmark_number_accepts_finite_non_negative_values(value):
    assert telemetry_store._benchmark_number(value, "latency_ms") >= 0


@pytest.mark.parametrize("value", [True, -1, float("nan"), float("inf"), "1"])
def test_benchmark_number_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="Benchmark latency_ms"):
        telemetry_store._benchmark_number(value, "latency_ms")


def test_benchmark_timestamp_normalizes_aware_values_and_rejects_naive_values():
    assert telemetry_store._benchmark_timestamp(None) is None
    assert telemetry_store._benchmark_timestamp("") is None
    assert telemetry_store._benchmark_timestamp("2026-12-27T12:00:00Z") == datetime(
        2026, 12, 27, 12, tzinfo=timezone.utc
    )
    assert telemetry_store._benchmark_timestamp(datetime(2026, 12, 27, 7, tzinfo=timezone.utc))
    with pytest.raises(ValueError, match="include a timezone"):
        telemetry_store._benchmark_timestamp("2026-12-27T12:00:00")
    with pytest.raises(ValueError, match="ISO-8601"):
        telemetry_store._benchmark_timestamp(123)
    with pytest.raises(ValueError, match="ISO-8601"):
        telemetry_store._benchmark_timestamp("not-a-timestamp")


def test_benchmark_record_applies_defaults_and_preserves_optional_metadata():
    record = telemetry_store._benchmark_record(
        workload_id="workload-a",
        engine="duckdb",
        engine_version="2.0.1",
        query_id="q1",
        statistic="first_after_parity",
        correct=True,
        latency_ms=2,
        rows_returned=3,
        result_sha256="a" * 64,
        input_tokens=None,
        output_tokens=4,
        context_bytes=128,
        hardware_fingerprint="cpu-x86",
        run_id="run-1",
        measured_at="2026-12-27T12:00:00Z",
    )
    assert record["cache_state"] == "after_parity"
    assert record["latency_ms"] == 2.0
    assert record["output_tokens"] == 4
    assert record["measured_at"].tzinfo == timezone.utc


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"statistic": "cold"}, "latency_statistic"),
        ({"correct": 1}, "correct"),
        ({"result_sha256": "A" * 64}, "result_sha256"),
        ({"cache_state": "unknown-state"}, "cache_state"),
    ],
)
def test_benchmark_record_rejects_invalid_contract_fields(changes, message):
    values = {
        "workload_id": "workload-a",
        "engine": "duckdb",
        "engine_version": None,
        "query_id": "q1",
        "statistic": "median",
        "correct": True,
        "latency_ms": 2,
        "rows_returned": 3,
    }
    values.update(changes)
    with pytest.raises(ValueError, match=message):
        telemetry_store._benchmark_record(**values)
