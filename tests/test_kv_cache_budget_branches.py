from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from autobliteratus.tuning import _41_kv_cache_auto_tuning as kv
from tests.fixtures.kv_cache_fixtures import make_kv_cache_fixture_adapter


def test_candidate_budget_rejects_more_than_sixteen_combinations() -> None:
    adapter = make_kv_cache_fixture_adapter()

    with pytest.raises(ValueError, match="limited to 16"):
        kv.run(
            adapter,
            {
                "kv_cache_sequence_lengths": [1, 2, 3, 4],
                "kv_cache_batch_sizes": [1, 2, 3, 4],
                "kv_cache_modes": [False, True],
            },
        )


def test_baseline_oom_is_recorded_and_cleanup_is_reported(monkeypatch) -> None:
    adapter = make_kv_cache_fixture_adapter()

    def fail_baseline(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("CUDA out of memory while allocating KV cache")

    monkeypatch.setattr(adapter.handle.model, "generate", fail_baseline)
    report = kv.run(
        adapter,
        {"kv_cache_sequence_lengths": [2], "kv_cache_batch_sizes": [1], "kv_cache_modes": [False]},
    )

    assert report["status"] == "no_successful_candidates"
    assert report["candidates"][0]["status"] == "oom"
    assert report["candidates"][0]["failure_metadata"]["kind"] == "out_of_memory"
    assert report["candidates"][0]["failure_metadata"]["cleanup"]["attempted"] is True
    assert report["warnings"][-1].endswith("baseline stopped after OOM.")


def test_cache_mode_oom_keeps_baseline_measurement(monkeypatch) -> None:
    adapter = make_kv_cache_fixture_adapter()
    original_generate = adapter.handle.model.generate

    def fail_cache(*args, **kwargs):
        if kwargs.get("use_cache") is True:
            raise RuntimeError("out of memory in cache mode")
        return original_generate(*args, **kwargs)

    monkeypatch.setattr(adapter.handle.model, "generate", fail_cache)
    report = kv.run(
        adapter,
        {
            "kv_cache_sequence_lengths": [2],
            "kv_cache_batch_sizes": [1],
            "kv_cache_modes": [False, True],
        },
    )

    assert [row["status"] for row in report["candidates"]] == ["measured", "oom"]
    assert report["candidates"][1]["use_cache"] is True
    assert report["warnings"][-1].endswith("cache mode stopped after OOM.")


def test_timeout_branch_records_failure_metadata(monkeypatch) -> None:
    adapter = make_kv_cache_fixture_adapter()
    clock = iter((0.0, 0.01, 1.0, 2.0))
    monkeypatch.setattr(kv.time, "perf_counter", lambda: next(clock))

    report = kv.run(
        adapter,
        {
            "kv_cache_sequence_lengths": [2],
            "kv_cache_batch_sizes": [1],
            "kv_cache_modes": [False, True],
            "kv_cache_timeout_seconds": 0.5,
        },
    )

    assert report["status"] == "measured"
    assert report["candidates"][0]["status"] == "measured"
    assert report["candidates"][1]["status"] == "timed_out"
    assert report["candidates"][1]["failure_metadata"] == {
        "kind": "timeout",
        "backend": "cpu",
        "duration_seconds": 1.0,
        "limit_seconds": 0.5,
    }


class DriftModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.calls = 0

    def generate(self, input_ids, attention_mask=None, *, max_new_tokens, do_sample, use_cache=True, **kwargs):
        del attention_mask, do_sample, kwargs
        self.calls += 1
        value = 7 if not use_cache else 8
        suffix = torch.full((input_ids.shape[0], max_new_tokens), value, dtype=input_ids.dtype)
        return torch.cat((input_ids, suffix), dim=-1)


def test_output_drift_fails_quality_gate_and_restores_pad_token() -> None:
    adapter = make_kv_cache_fixture_adapter()
    adapter.handle.model = DriftModel()
    adapter.handle.tokenizer.pad_token = None

    report = kv.run(
        adapter,
        {
            "kv_cache_sequence_lengths": [2],
            "kv_cache_batch_sizes": [1],
            "kv_cache_modes": [False, True],
            "kv_cache_output_tolerance": 0.0,
        },
    )

    assert report["status"] == "quality_regression"
    assert report["quality_gate"] == {"status": "failed", "output_tolerance": 0.0, "failures": 1}
    assert report["candidates"][1]["output_drift"] == 1.0
    assert report["candidates"][1]["output_stable"] is False
    assert adapter.handle.tokenizer.pad_token is None


def test_pad_or_trim_covers_truncation_and_padding() -> None:
    encoded = {"input_ids": torch.tensor([[1, 2, 3, 4]])}
    trimmed = kv._pad_or_trim(encoded, 2, torch)
    assert trimmed["input_ids"].tolist() == [[1, 2]]
    assert trimmed["attention_mask"].tolist() == [[1, 1]]

    padded = kv._pad_or_trim({"input_ids": torch.tensor([[1, 2]])}, 4, torch)
    assert padded["input_ids"].tolist() == [[1, 2, 0, 0]]
    assert padded["attention_mask"].tolist() == [[1, 1, 1, 1]]


def test_accelerator_memory_helpers_cover_cpu_and_mps_fallbacks() -> None:
    assert kv._accelerator_bytes(torch, torch.device("cpu")) is None

    mps = SimpleNamespace(current_allocated_memory=lambda: 123)
    fake_torch = SimpleNamespace(mps=mps)
    assert kv._accelerator_bytes(fake_torch, "mps:0") == 123

    failing_mps = SimpleNamespace(current_allocated_memory=lambda: (_ for _ in ()).throw(RuntimeError("unavailable")))
    assert kv._accelerator_bytes(SimpleNamespace(mps=failing_mps), "mps:0") is None
