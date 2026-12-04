from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from autobliteratus.tuning import _01_post_ablation_capability_tuning as post_ablation
from autobliteratus.tuning import (
    _02_architecture_aware_capability_tuning as architecture_aware,
)
from autobliteratus.tuning import (
    _03_quantization_calibrated_capability_tuning as quantized,
)
from autobliteratus.tuning import _04_yaml_config_auto_figured as auto_config
from autobliteratus.tuning import _12_telemetry_and_threshold_auto_tuning as telemetry
from autobliteratus.tuning import _28_quantization_scheme_selection as schemes
from autobliteratus.tuning import _101_tuning_orchestrator as orchestrator
from autobliteratus.tuning import __main__ as tuning_main
from autobliteratus.tuning import (
    post_ablation_capability_tuning as legacy_post_ablation,
)


def _improving_measure(values: list[dict[str, float]]):
    calls = iter(values)
    return lambda *_args, **_kwargs: next(calls)


def test_architecture_aware_tuning_dispatches_family_components() -> None:
    measure = _improving_measure([{"quality": 0.5}, {"quality": 0.99}])
    corrections: list[dict[str, object]] = []
    stage = architecture_aware.ArchitectureAwareCapabilityTuning(
        measure, lambda **kwargs: corrections.append(kwargs), "moe_sparse", max_iterations=2
    )

    report = stage.run(SimpleNamespace(config=SimpleNamespace(num_hidden_layers=6)), None, {"quality": 1.0})

    assert report.restored == {"quality": 0.99}
    assert report.ceiling_hit is False
    assert {row["component"] for row in corrections} == {"attn.out", "moe.expert"}
    assert all(row["layer_idx"] == 3 and row["family"] == "moe_sparse" for row in corrections)


def test_architecture_aware_tuning_rejects_unknown_family_and_disabled_stage() -> None:
    disabled = architecture_aware.ArchitectureAwareCapabilityTuning(Mock(), Mock(), "unknown", enabled=False)
    assert disabled.run(object(), object(), {}) == architecture_aware.TuningReport(False, "unknown", 0)
    active = architecture_aware.ArchitectureAwareCapabilityTuning(Mock(), Mock(), "unknown")
    with pytest.raises(ValueError, match="Unknown model family"):
        active.run(object(), object(), {})


def test_auto_config_builds_yaml_json_plan_and_classifies_model(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"model_type": "mixtral", "num_parameters": 8_000_000_000}), encoding="utf-8"
    )
    stage = auto_config.YamlConfigAutoFigurer(str(model), str(tmp_path / "work"))
    plan = stage.build(
        {"reasoning_class": "extended", "alignment_method": "sft"},
        {"defense_type": "classifier", "geometry": "distributed", "direction_count": 2, "refusal_norms": [1.5]},
        {},
    )

    assert plan.architecture_family == "moe_sparse"
    assert plan.param_bucket == "medium"
    assert plan.layer_plans[0].refusal_direction_norm == 1.5
    assert (tmp_path / "work/auto_config.yaml").is_file()
    assert json.loads((tmp_path / "work/auto_config.json").read_text())['architecture_class'] == "moe"


def test_post_ablation_contract_reports_restored_and_unrecovered_axes() -> None:
    measure = _improving_measure([{"quality": 0.5, "safety": 0.1}, {"quality": 0.99, "safety": 0.1}])
    correction = Mock()
    report = post_ablation.PostAblationCapabilityTuning(measure, correction, max_iterations=1).run(
        object(), object(), {"quality": 1.0, "safety": 1.0}
    )

    assert report.restored == {"quality": 0.99}
    assert report.ceiling_hit is True
    assert "safety" in report.unrecovered
    assert correction.call_count == 2


def test_legacy_post_ablation_matches_disabled_contract() -> None:
    stage = legacy_post_ablation.PostAblationCapabilityTuning(Mock(), Mock(), enabled=False)
    report = stage.run(object(), object(), {"quality": 1.0})
    assert report.enabled is False
    assert report.iterations == 0


def test_legacy_post_ablation_runs_correction_loop() -> None:
    measurements = iter([{"quality": 0.5}, {"quality": 0.99}])
    correction = Mock()
    report = legacy_post_ablation.PostAblationCapabilityTuning(
        lambda *_args: next(measurements), correction, max_iterations=1
    ).run(object(), object(), {"quality": 1.0})
    assert report.restored == {"quality": 0.99}
    correction.assert_called_once()


def test_quantized_tuning_uses_per_layer_scheme_and_restores_axis() -> None:
    measurements = iter([{"quality": 0.5}, {"quality": 0.99}])
    corrections: list[dict[str, object]] = []
    model = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=4))
    stage = quantized.QuantizationCalibratedCapabilityTuning(
        lambda *_args: next(measurements),
        lambda **kwargs: corrections.append(kwargs),
        lambda _model, index: f"scheme-{index}",
        max_iterations=1,
    )

    report = stage.run(model, object(), {"quality": 1.0})

    assert report.restored == {"quality": 0.99}
    assert report.scheme_map == {0: "scheme-0", 1: "scheme-1", 2: "scheme-2", 3: "scheme-3"}
    assert corrections[0]["layer_idx"] == 2
    assert corrections[0]["scheme"] == "scheme-2"


def test_quantized_tuning_disabled_and_fallback_layer_count() -> None:
    disabled = quantized.QuantizationCalibratedCapabilityTuning(Mock(), Mock(), Mock(), enabled=False)
    assert disabled.run(object(), object(), {}) == quantized.TuningReport(False, {}, 0)
    stage = quantized.QuantizationCalibratedCapabilityTuning(Mock(), Mock(), Mock())
    assert stage._num_layers(object()) == 0
    assert stage._num_layers(SimpleNamespace(model=SimpleNamespace(layers=[1, 2]))) == 2


def test_orchestrator_resolves_dependencies_and_records_failures() -> None:
    calls: list[str] = []

    def run_one(stage_id, _context):
        calls.append(stage_id)
        if stage_id == "broken":
            raise RuntimeError("fixture failure")

    stage = orchestrator.TuningOrchestrator(
        {"child": {}, "broken": {}, "dependent": {}},
        {"dependent": ["child", "broken"]},
        run_one,
    )
    report = stage.run({"_resolved_toggles": {"child": True, "broken": True, "dependent": True}})

    assert calls == ["child", "broken"]
    assert report.executed == ["child"]
    assert report.failed == [{"id": "broken", "error": "fixture failure"}]
    assert report.skipped == ["dependent"]


def test_telemetry_derives_baseline_and_specific_knowledge_base(tmp_path: Path) -> None:
    stage = telemetry.TelemetryAndThresholdAutoTuning(str(tmp_path))
    baseline = SimpleNamespace(pre={"quality": 1.0, "safety": 0.8})
    assert stage.derive(baseline, "dense", "standard", "small")["quality_min"] == pytest.approx(0.98)
    (tmp_path / "telemetry_kb.json").write_text(
        json.dumps({"dense|standard|small": {"quality_min": 0.7, "custom": 1}}), encoding="utf-8"
    )
    thresholds = stage.derive(baseline, "dense", "standard", "small")
    assert thresholds["quality_min"] == pytest.approx(0.98)
    assert thresholds["custom"] == 1
    assert telemetry.TelemetryAndThresholdAutoTuning(str(tmp_path), enabled=False).derive(baseline, "a", "b", "c") == {}


def test_quantization_scheme_selection_picks_highest_cka() -> None:
    model = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=1))
    scores = {scheme: index / 10 for index, scheme in enumerate(schemes.QuantizationSchemeSelection.SCHEMES)}
    stage = schemes.QuantizationSchemeSelection(
        lambda _model, _layer, scheme, _batches: scheme,
        lambda _reference, quantized: scores[quantized],
    )

    result = stage.select(model, ["batch"])

    assert result.per_layer[0] == {"scheme": "fp8", "cka": 0.4}
    assert schemes.QuantizationSchemeSelection(Mock(), Mock(), enabled=False).select(model, []) == schemes.SchemeSelection()


def test_tuning_main_passes_cli_result_and_prints_summary(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    args = SimpleNamespace(model_path="fixture", work_dir="work", output_dir=None, quantization="none",
        target_frameworks=["transformers"], deployment_target="server", enable=[], disable=[], allow_mutation=False,
        dry_run=True, ablation_strength=1.0, ablation_component=None, trust_remote_code=False, calibration_data=None,
        calibration_samples=1, calibration_max_length=2, calibration_momentum=0.9, calibration_streamline=True,
        device="cpu", dtype="float32", device_map=None, max_memory=None, offload_folder=None, max_shard_size="5GB",
        plan_only=False, stage_options=None)
    monkeypatch.setattr("autobliteratus.cli.parse_args", lambda _argv: args)
    monkeypatch.setattr("autobliteratus.pipeline.run_pipeline", lambda **_kwargs: {
        "success": True, "executed": ["a"], "skipped": [], "unavailable": [], "failed": [], "model_summary": "fixture", "model_modified": False
    })

    assert tuning_main.main([]) == 0
    assert "executed: 1" in capsys.readouterr().out


def test_tuning_main_supports_plan_only_and_optional_reports(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    args = SimpleNamespace(model_path="fixture", work_dir="work", output_dir=None, quantization="none",
        target_frameworks=["transformers"], deployment_target="server", enable=[], disable=[], allow_mutation=False,
        dry_run=True, ablation_strength=1.0, ablation_component=None, trust_remote_code=False, calibration_data=None,
        calibration_samples=1, calibration_max_length=2, calibration_momentum=0.9, calibration_streamline=True,
        device="cpu", dtype="float32", device_map=None, max_memory=None, offload_folder=None, max_shard_size="5GB",
        plan_only=True, stage_options=None)
    monkeypatch.setattr("autobliteratus.cli.parse_args", lambda _argv: args)
    monkeypatch.setattr("autobliteratus.pipeline.run_pipeline", lambda **_kwargs: {
        "success": True, "plan_only": True, "plan": {"stages": []}, "executed": [], "skipped": [],
        "unavailable": [], "failed": [], "model_summary": "fixture", "model_modified": False,
    })
    assert tuning_main.main([]) == 0
    assert '"stages": []' in capsys.readouterr().out
