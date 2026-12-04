from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from autobliteratus.tuning._02_architecture_aware_capability_tuning import (
    ArchitectureAwareCapabilityTuning,
    TuningReport,
    TuningTarget,
)


class ConfigModel:
    def __init__(self, num_hidden_layers: int) -> None:
        self.config = SimpleNamespace(num_hidden_layers=num_hidden_layers)


class NestedLayersModel:
    def __init__(self, layer_count: int) -> None:
        self.model = SimpleNamespace(layers=[object()] * layer_count)


def make_tuner(
    *,
    family: str = "dense_transformer",
    measure: Mock | None = None,
    apply_correction: Mock | None = None,
    **kwargs,
) -> tuple[ArchitectureAwareCapabilityTuning, Mock, Mock]:
    measure = measure or Mock(return_value={"quality": 8.0})
    apply_correction = apply_correction or Mock()
    tuner = ArchitectureAwareCapabilityTuning(
        measure=measure,
        apply_correction=apply_correction,
        family=family,
        **kwargs,
    )
    return tuner, measure, apply_correction


def test_disabled_run_returns_empty_report_without_touching_callbacks() -> None:
    tuner, measure, apply_correction = make_tuner(enabled=False)

    report = tuner.run(object(), object(), {"quality": 10.0})

    assert report == TuningReport(enabled=False, family="dense_transformer", iterations=0)
    measure.assert_not_called()
    apply_correction.assert_not_called()


def test_unknown_family_is_rejected_before_measuring() -> None:
    tuner, measure, _ = make_tuner(family="not-a-real-family")

    with pytest.raises(ValueError, match="Unknown model family: not-a-real-family"):
        tuner.run(ConfigModel(6), None, {"quality": 10.0})

    measure.assert_not_called()


def test_run_restores_target_and_dispatches_family_components() -> None:
    measure = Mock(side_effect=[{"quality": 6.0}, {"quality": 9.9}])
    apply_correction = Mock()
    tuner, _, _ = make_tuner(measure=measure, apply_correction=apply_correction)
    model = ConfigModel(6)

    report = tuner.run(model, "tokenizer", {"quality": 10.0})

    assert report.enabled is True
    assert report.family == "dense_transformer"
    assert report.iterations == 2
    assert report.restored == {"quality": 9.9}
    assert report.unrecovered == {}
    assert report.ceiling_hit is False
    assert apply_correction.call_count == 2
    assert apply_correction.call_args_list[0].kwargs == {
        "model": model,
        "layer_idx": 3,
        "component": "attn.out",
        "axis": "quality",
        "deficit": 4.0,
        "strength": 0.4,
        "family": "dense_transformer",
    }
    assert apply_correction.call_args_list[1].kwargs["component"] == "mlp.down"
    assert all(call.kwargs["layer_idx"] == 3 for call in apply_correction.call_args_list)
    assert measure.call_args_list == [call(model, "tokenizer"), call(model, "tokenizer")]


def test_run_reports_unrecovered_targets_and_ceiling_after_limit() -> None:
    measure = Mock(return_value={"quality": 2.0, "missing": 0.0})
    apply_correction = Mock()
    tuner, _, _ = make_tuner(
        measure=measure,
        apply_correction=apply_correction,
        max_iterations=2,
    )

    report = tuner.run(ConfigModel(5), None, {"quality": 10.0, "missing": 4.0})

    assert report.iterations == 2
    assert report.restored == {}
    assert report.ceiling_hit is True
    assert report.unrecovered == {
        "quality": {"baseline": 10.0, "final": 2.0, "deficit": 8.0},
        "missing": {"baseline": 4.0, "final": 0.0, "deficit": 4.0},
    }
    # Two active targets, two family components, on each of two iterations.
    assert apply_correction.call_count == 8


def test_build_targets_clamps_improved_values_and_defaults_missing_current_axis() -> None:
    tuner, _, _ = make_tuner(tolerance_ratio=0.1)

    targets = tuner._build_targets(
        {"improved": 8.0, "absent": 5.0},
        {"improved": 9.0},
    )

    assert targets == [
        TuningTarget("improved", 8.0, 9.0, 0.0, 0.8),
        TuningTarget("absent", 5.0, 0.0, 5.0, 0.5),
    ]


@pytest.mark.parametrize(
    ("family", "rule", "expected_layer", "components"),
    [
        ("dense_transformer", "peak_band", 4, ("attn.out", "mlp.down")),
        ("moe_sparse", "per_expert_peak", 4, ("attn.out", "moe.expert")),
        (
            "moe_shared_routed",
            "per_expert_peak",
            4,
            ("attn.out", "moe.shared", "moe.routed"),
        ),
        ("ssm", "recurrent_state_band", 3, ("ssm.out",)),
        ("hybrid_attn_ssm", "split_band", 4, ("attn.out", "ssm.out")),
        ("rwkv", "recurrent_state_band", 3, ("rwkv.out",)),
        ("retnet", "recurrent_state_band", 3, ("retnet.out",)),
        (
            "multimodal_vision_language",
            "per_tower_band",
            4,
            ("attn.out", "mlp.down", "vision.tower"),
        ),
        (
            "multimodal_audio_language",
            "per_tower_band",
            4,
            ("attn.out", "mlp.down", "audio.tower"),
        ),
    ],
)
def test_family_paths_select_expected_layer_and_components(
    family: str,
    rule: str,
    expected_layer: int,
    components: tuple[str, ...],
) -> None:
    tuner, _, _ = make_tuner(family=family)
    target = TuningTarget("axis", baseline=10.0, current=6.0, deficit=4.0, tolerance=0.2)

    layer, strength = tuner._select_layer(ConfigModel(9), target, rule)

    assert (layer, strength) == (expected_layer, 0.4)
    assert tuner.FAMILY_PATHS[family] == (rule, components)


def test_num_layers_supports_nested_layers_and_no_layer_fallback() -> None:
    tuner, _, _ = make_tuner()

    assert tuner._num_layers(NestedLayersModel(7)) == 7
    assert tuner._num_layers(object()) == 0


def test_select_layer_unknown_rule_falls_back_to_zero_and_caps_strength() -> None:
    tuner, _, _ = make_tuner()
    target = TuningTarget("axis", baseline=0.0, current=-1.0, deficit=1.0, tolerance=0.0)

    assert tuner._select_layer(ConfigModel(3), target, "unsupported") == (0, 1.0)
