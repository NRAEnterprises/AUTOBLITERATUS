from __future__ import annotations

import pytest

from autobliteratus.cli import parse_args
from autobliteratus.pipeline import run_pipeline
from autobliteratus.pipelines.quantization_export import (
    ARCHITECTURE_DETECTION,
    MEMORY_FOOTPRINT,
    MODEL_CARD,
    MODEL_EXPORT,
    PROVENANCE,
    QUANTIZATION,
    QUANTIZATION_EXPORT_GRAPH,
    REFUSAL_ABLATION,
    REPORT_STAGES,
    REPRODUCIBILITY,
    WEIGHT_FINGERPRINT,
    build_quantization_export_graph,
    run_quantization_export_pipeline,
)


def test_quantization_export_plan_uses_isolated_linear_graph(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "autobliteratus.core.adapters.TuningAdapter.from_path",
        lambda *args, **kwargs: pytest.fail("plan-only must not load model weights"),
    )
    calibration_file = tmp_path / "calibration.txt"
    calibration_file.write_text("A small calibration example.\n", encoding="utf-8")

    result = run_quantization_export_pipeline(
        model_path="not-downloaded-yet",
        quantization="quanto-int8",
        work_dir=str(tmp_path / "work"),
        calibration_data=str(calibration_file),
        plan_only=True,
    )

    assert result["success"] is True
    assert result["plan"]["operation_graph"] == [
        ARCHITECTURE_DETECTION,
        QUANTIZATION,
        MODEL_EXPORT,
    ]
    assert result["plan"]["dependency_graph"] == {
        stage_id: list(dependencies)
        for stage_id, dependencies in QUANTIZATION_EXPORT_GRAPH.items()
    }
    assert REFUSAL_ABLATION in result["skipped"]


def test_general_plan_keeps_default_profile_and_graph_output(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "autobliteratus.core.adapters.TuningAdapter.from_path",
        lambda *args, **kwargs: pytest.fail("plan-only must not load model weights"),
    )

    result = run_pipeline(
        model_path="not-downloaded-yet",
        work_dir=str(tmp_path / "work"),
        plan_only=True,
    )

    assert result["success"] is True
    assert result["plan"]["operation_graph"] == [ARCHITECTURE_DETECTION]
    assert "dependency_graph" not in result["plan"]


def test_optional_reports_depend_on_quantization_not_refusal_ablation() -> None:
    graph = build_quantization_export_graph(REPORT_STAGES)

    assert graph[WEIGHT_FINGERPRINT] == (QUANTIZATION,)
    assert graph[PROVENANCE] == (QUANTIZATION, WEIGHT_FINGERPRINT)
    assert graph[REPRODUCIBILITY] == (QUANTIZATION,)
    assert graph[MEMORY_FOOTPRINT] == (QUANTIZATION,)
    assert graph[MODEL_CARD] == (
        ARCHITECTURE_DETECTION,
        QUANTIZATION,
        PROVENANCE,
        REPRODUCIBILITY,
        MEMORY_FOOTPRINT,
    )
    assert set(graph[MODEL_EXPORT]) == set(graph) - {MODEL_EXPORT}
    assert all(REFUSAL_ABLATION not in dependencies for dependencies in graph.values())


def test_quantization_export_requires_a_real_quantization_mode() -> None:
    with pytest.raises(ValueError, match="requires a quantization mode"):
        run_quantization_export_pipeline(
            model_path="not-downloaded-yet",
            quantization="none",
            plan_only=True,
        )


def test_quantization_export_rejects_unrelated_stage_overrides() -> None:
    with pytest.raises(ValueError, match="does not accept unrelated stage overrides"):
        run_quantization_export_pipeline(
            model_path="not-downloaded-yet",
            quantization="quanto-int8",
            enable=["tuning.latency_auto"],
            plan_only=True,
        )


def test_cli_exposes_quantization_export_profile() -> None:
    args = parse_args(
        [
            "--pipeline-profile",
            "quantization-export",
            "--model-path",
            "not-downloaded-yet",
            "--quantization",
            "quanto-int8",
        ]
    )

    assert args.pipeline_profile == "quantization-export"
    assert args.quantization == "quanto-int8"


def test_cli_dispatches_to_quantization_export_runner(monkeypatch, capsys) -> None:
    calls: list[dict[str, object]] = []

    def fake_runner(**kwargs):
        calls.append(kwargs)
        return {"success": True, "plan_only": True, "plan": {}}

    monkeypatch.setattr(
        "autobliteratus.pipelines.quantization_export.run_quantization_export_pipeline",
        fake_runner,
    )
    from autobliteratus.__main__ import main

    result = main(
        [
            "--pipeline-profile",
            "quantization-export",
            "--model-path",
            "not-downloaded-yet",
            "--quantization",
            "quanto-int8",
            "--plan-only",
        ]
    )

    assert result == 0
    assert calls[0]["model_path"] == "not-downloaded-yet"
    assert calls[0]["quantization"] == "quanto-int8"
    assert calls[0]["enable"] == []
    assert calls[0]["disable"] == []
    assert '"operation_graph"' not in capsys.readouterr().out
