"""Specialty pipeline for quantization without refusal-direction ablation."""

from __future__ import annotations

from typing import Any

ARCHITECTURE_DETECTION = "tuning.architecture_detection"
QUANTIZATION = "tuning.calibrated_quantization"
MODEL_EXPORT = "tuning.model_export"
REFUSAL_ABLATION = "tuning.refusal_direction_ablation"
WEIGHT_FINGERPRINT = "tuning.weight_fingerprint_auto"
PROVENANCE = "tuning.provenance_recording_auto"
REPRODUCIBILITY = "tuning.reproducibility_auto"
MEMORY_FOOTPRINT = "tuning.memory_footprint_auto"
MODEL_CARD = "tuning.model_card_generation_auto"

REPORT_STAGES = (
    WEIGHT_FINGERPRINT,
    PROVENANCE,
    REPRODUCIBILITY,
    MEMORY_FOOTPRINT,
    MODEL_CARD,
)


def build_quantization_export_graph(
    enabled_stages: set[str] | tuple[str, ...] | list[str] = (),
) -> dict[str, tuple[str, ...]]:
    """Build the specialty DAG for the selected optional report stages."""
    allowed_stages = {
        ARCHITECTURE_DETECTION,
        QUANTIZATION,
        MODEL_EXPORT,
        *REPORT_STAGES,
    }
    requested = set(enabled_stages)
    unsupported = sorted(requested - allowed_stages)
    if unsupported:
        raise ValueError(f"Unsupported quantization/export stage(s): {unsupported}.")

    selected = requested | {ARCHITECTURE_DETECTION, QUANTIZATION, MODEL_EXPORT}
    graph: dict[str, tuple[str, ...]] = {
        ARCHITECTURE_DETECTION: (),
        QUANTIZATION: (ARCHITECTURE_DETECTION,),
    }
    if WEIGHT_FINGERPRINT in selected:
        graph[WEIGHT_FINGERPRINT] = (QUANTIZATION,)
    if PROVENANCE in selected:
        provenance_dependencies = [QUANTIZATION]
        if WEIGHT_FINGERPRINT in selected:
            provenance_dependencies.append(WEIGHT_FINGERPRINT)
        graph[PROVENANCE] = tuple(provenance_dependencies)
    if REPRODUCIBILITY in selected:
        graph[REPRODUCIBILITY] = (QUANTIZATION,)
    if MEMORY_FOOTPRINT in selected:
        graph[MEMORY_FOOTPRINT] = (QUANTIZATION,)
    if MODEL_CARD in selected:
        card_dependencies = [ARCHITECTURE_DETECTION, QUANTIZATION]
        card_dependencies.extend(
            stage_id
            for stage_id in (PROVENANCE, REPRODUCIBILITY, MEMORY_FOOTPRINT)
            if stage_id in selected
        )
        graph[MODEL_CARD] = tuple(card_dependencies)
    graph[MODEL_EXPORT] = tuple(graph)
    return graph


QUANTIZATION_EXPORT_GRAPH = build_quantization_export_graph()


def run_quantization_export_pipeline(
    model_path: str,
    quantization: str,
    *,
    enable: list[str] | None = None,
    disable: list[str] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Quantize and export a separate model copy without running ablation.

    Optional fingerprint, provenance, reproducibility, memory, and model-card
    stages describe the post-quantization artifact. The common pipeline runner
    continues to own model loading, mutation authorization, the transaction,
    stage execution, export validation, and result construction.
    """
    if quantization == "none":
        raise ValueError("The quantization/export pipeline requires a quantization mode.")

    requested_enable = set(enable or ())
    requested_disable = set(disable or ())
    if REFUSAL_ABLATION in requested_enable:
        raise ValueError("The quantization/export pipeline does not run refusal-direction ablation.")

    allowed_enable = {
        ARCHITECTURE_DETECTION,
        QUANTIZATION,
        MODEL_EXPORT,
        *REPORT_STAGES,
    }
    allowed_disable = {REFUSAL_ABLATION}
    unsupported_enable = sorted(requested_enable - allowed_enable)
    unsupported_disable = sorted(requested_disable - allowed_disable)
    if unsupported_enable or unsupported_disable:
        raise ValueError(
            "The quantization/export pipeline does not accept unrelated stage overrides; "
            f"unsupported enable={unsupported_enable}, disable={unsupported_disable}."
        )

    graph = build_quantization_export_graph(requested_enable)
    forced_enabled = [stage_id for stage_id in graph if stage_id in requested_enable or stage_id == MODEL_EXPORT]
    forced_disabled = [REFUSAL_ABLATION]

    from autobliteratus.pipeline import run_pipeline

    return run_pipeline(
        model_path=model_path,
        quantization=quantization,
        enable=forced_enabled,
        disable=forced_disabled,
        _pipeline_graph=graph,
        **options,
    )
