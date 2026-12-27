from __future__ import annotations

from unittest.mock import Mock

from autobliteratus.tuning import _103_pipeline_entry as entry


def test_pipeline_entry_forwards_runtime_contract_end_to_end(monkeypatch) -> None:
    expected = {"success": True, "executed": ["tuning.model_export"]}
    pipeline = Mock(return_value=expected)
    monkeypatch.setattr("autobliteratus.pipeline.run_pipeline", pipeline)

    result = entry.run(
        "fixture-model",
        work_dir="fixture-work",
        quantization="none",
        target_frameworks=["transformers"],
        deployment_target="edge",
        toggles={"tuning.kv_cache_auto": True, "tuning.model_export": False, "ignored": None},
        dry_run=True,
        output_dir="fixture-output",
        allow_mutation=True,
        ablation_strength=0.35,
        ablation_component="mlp.down",
        trust_remote_code=True,
        calibration_data="calibration.txt",
        calibration_samples=7,
        calibration_max_length=32,
        calibration_momentum=0.25,
        calibration_streamline=False,
        device="cpu",
        dtype="float32",
    )

    assert result is expected
    pipeline.assert_called_once_with(
        model_path="fixture-model",
        work_dir="fixture-work",
        output_dir="fixture-output",
        quantization="none",
        target_frameworks=["transformers"],
        deployment_target="edge",
        enable=["tuning.kv_cache_auto"],
        disable=["tuning.model_export"],
        allow_mutation=True,
        dry_run=True,
        ablation_strength=0.35,
        ablation_component="mlp.down",
        trust_remote_code=True,
        calibration_data="calibration.txt",
        calibration_samples=7,
        calibration_max_length=32,
        calibration_momentum=0.25,
        calibration_streamline=False,
        device="cpu",
        dtype="float32",
    )
