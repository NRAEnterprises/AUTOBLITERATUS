from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from autobliteratus.tuning import _16_anti_router_collapse_auto_tuning as router
from autobliteratus.tuning import _27_architecture_detection as architecture
from autobliteratus.tuning import _66_weight_fingerprint_auto_tuning as fingerprint
from autobliteratus.tuning import _67_reproducibility_auto_tuning as reproducibility
from autobliteratus.tuning import _87_model_card_generation_auto_tuning as model_card
from autobliteratus.tuning import mutation_firewall


def test_router_probe_texts_support_inline_and_jsonl_inputs(tmp_path: Path) -> None:
    assert router._read_probe_texts({"routing_probe_texts": ["  alpha ", ""]}) == ["  alpha "]
    path = tmp_path / "probes.jsonl"
    path.write_text('"alpha"\n{"prompt":"beta"}\nplain text\n', encoding="utf-8")
    assert router._read_probe_texts({"calibration_data": str(path)}) == ["alpha", "beta", "plain text"]
    with pytest.raises(TypeError, match="list of strings"):
        router._read_probe_texts({"routing_probe_texts": [1]})


def test_router_entropy_report_normalizes_load_and_rejects_bad_shapes() -> None:
    report = router._entropy_report({"layer": [[1.0, 1.0], [0.9, 0.1]]}, 2, 0.5)
    assert report["status"] == "measured"
    assert report["model_modified"] is False
    assert report["layers"]["layer"]["token_observations"] == 2
    with pytest.raises(ValueError, match="at least two"):
        router._entropy_report({}, 1, 0.5)
    with pytest.raises(ValueError, match="finite"):
        router._entropy_report({}, 2, float("nan"))
    with pytest.raises(ValueError, match="must end"):
        router._entropy_report({"layer": [[1.0, 0.0, 0.0]]}, 2, 0.5)


def test_router_run_reports_not_applicable_and_not_evaluated() -> None:
    adapter = SimpleNamespace(handle=SimpleNamespace(model=object(), num_experts=1))
    context: dict[str, object] = {}
    assert router.run(adapter, context)["status"] == "not_applicable"
    assert context["router_collapse_report"]["model_modified"] is False
    adapter.handle.num_experts = 2
    assert router.run(adapter, {})["status"] == "not_evaluated"


def test_router_run_collects_hook_observations_without_mutating_model() -> None:
    class _RouterModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = torch.nn.Embedding(8, 1)
            self.router = torch.nn.Linear(1, 2)

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, input_ids):
            del input_ids
            return self.router(torch.ones((2, 1)))

    class _Tokenizer:
        def __call__(self, _text, **_kwargs):
            return {"input_ids": torch.ones((1, 2), dtype=torch.long)}

    model = _RouterModel()
    adapter = SimpleNamespace(handle=SimpleNamespace(model=model, tokenizer=_Tokenizer(), num_experts=2))
    context = {"routing_probe_texts": ["alpha"], "routing_entropy_threshold": 0.1}

    report = router.run(adapter, context)

    assert report["status"] == "measured"
    assert report["probe_samples"] == 1
    assert report["model_modified"] is False


def test_router_helpers_handle_missing_files_and_nested_tensors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        router._read_probe_texts({"calibration_data": str(tmp_path / "missing")})
    values = router._extract_tensors({"a": [torch.ones(1), (torch.zeros(1),)]}, torch)
    assert len(values) == 2
    with pytest.raises(RuntimeError, match="materialized"):
        router._model_device(SimpleNamespace(get_input_embeddings=lambda: None, parameters=lambda: iter([])), torch)


def test_architecture_detection_classifies_configs_and_missing_files(tmp_path: Path) -> None:
    assert architecture.ArchitectureDetection(str(tmp_path)).detect().family == "unknown"
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mixtral", "num_experts": 8}), encoding="utf-8")
    verdict = architecture.ArchitectureDetection(str(tmp_path)).detect()
    assert verdict.family == "moe_sparse"
    assert verdict.confidence == 1.0
    assert "has num_experts" in verdict.evidence
    assert architecture.ArchitectureDetection(str(tmp_path), enabled=False).detect().confidence == 0.0


def test_architecture_run_reports_loaded_model_shape() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 3))
    model.config = SimpleNamespace(model_type="fixture", architectures=["Fixture"], hidden_size=3)
    adapter = SimpleNamespace(handle=SimpleNamespace(model=model), modules=SimpleNamespace(count=lambda: 2))
    context: dict[str, object] = {}

    report = architecture.run(adapter, context)

    assert report["family"] == "decoder-only-causal-lm"
    assert report["block_count"] == 2
    assert report["linear_module_count"] == 2
    assert context["architecture_report"] == report


def test_weight_fingerprint_compute_verify_and_disabled(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 2)
    stage = fingerprint.WeightFingerprintAutoTuning(str(tmp_path))
    first = stage.compute(model, "baseline")
    assert len(first.digest) == 64
    assert stage.verify(model, "baseline") is True
    with torch.no_grad():
        model.weight[0, 0] += 1
    assert stage.verify(model, "baseline") is False
    disabled = fingerprint.WeightFingerprintAutoTuning(str(tmp_path / "off"), enabled=False)
    assert disabled.compute(model, "x").digest == ""
    assert disabled.verify(model, "missing") is True


def test_weight_fingerprint_run_records_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "autobliteratus.tuning._88_provenance_recording_auto_tuning.fingerprint_model",
        lambda model: ("a" * 64, 3),
    )
    context: dict[str, object] = {}
    report = fingerprint.run(SimpleNamespace(handle=SimpleNamespace(model=object())), context)
    assert report == {"sha256": "a" * 64, "tensor_count": 3, "stage": "final-pre-export"}
    assert context["weight_fingerprint"] == report


def test_reproducibility_run_records_runtime_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    model = SimpleNamespace(config=SimpleNamespace(model_type="fixture"))
    adapter = SimpleNamespace(handle=SimpleNamespace(model=model, device="cpu"))
    context = {"device": "cpu", "dtype": "float32"}
    report = reproducibility.run(adapter, context)
    runtime = report["runtime"]
    assert runtime["architecture"] == "fixture"
    assert runtime["selected_device"] == "cpu"
    assert runtime["bitwise_reproducibility_claimed"] is False
    assert context["reproducibility_report"] == report
    monkeypatch.setattr(reproducibility.importlib.metadata, "version", lambda _name: "fixture")
    assert reproducibility._version("torch") == "fixture"


def test_model_card_renders_observational_artifact_and_writes_file(tmp_path: Path) -> None:
    report = {
        "source_model": "org/model",
        "architecture": {"model_type": "llama", "model_class": "Fixture", "family": "dense", "block_count": 4},
        "quantization": {"mode": "none"},
        "export": {"format": "Transformers", "validated": True, "source_output_disjoint": True},
        "reproducibility": {"runtime": {"loaded_device_summary": "cpu", "dtype": "float32"}},
        "deployment_target": "server",
        "target_frameworks": ["transformers"],
    }
    text = model_card.render_model_card(report)
    assert "# Model Artifact Card" in text
    assert "org/model" in text
    stage = model_card.ModelCardGenerationAutoTuning(str(tmp_path))
    path = stage.write(report)
    assert path.name == "README.md"
    assert "Export validation: `True`" in path.read_text()
    assert model_card.ModelCardGenerationAutoTuning(enabled=False).write(report) == Path()


def test_model_card_run_builds_context_report() -> None:
    context = {"model_path": "fixture", "architecture_report": {"family": "dense"}, "target_frameworks": ["transformers"]}
    result = model_card.run(object(), context)
    assert result == {"generated": True, "artifact_file": "README.md"}
    assert "Model Artifact Card" in context["model_card"]


@pytest.mark.parametrize(
    "context, message",
    [
        ({}, "allow_mutation=True"),
        ({"allow_mutation": True}, "armed mutation gate"),
        ({"allow_mutation": True, "mutation_gate": {"status": "armed"}}, "active transactional"),
        ({"allow_mutation": True, "mutation_gate": {"status": "armed"}, "mutation_transaction": SimpleNamespace(active=True)}, "promoted mapping"),
    ],
)
def test_mutation_firewall_fails_closed(context: dict[str, object], message: str) -> None:
    with pytest.raises(mutation_firewall.MutationAuthorizationError, match=message):
        mutation_firewall.require_mutation_authorized("tuning.test", context)


def test_mutation_firewall_stage_registry() -> None:
    assert mutation_firewall.is_mutating_stage("tuning.calibrated_quantization") is True
    assert mutation_firewall.is_mutating_stage("tuning.architecture_detection") is False


def test_mutation_firewall_accepts_valid_promoted_capability(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "autobliteratus.tuning.mapping_promotion_gate.validate_mapping_capability",
        lambda *_args: None,
    )
    context = {
        "allow_mutation": True,
        "mutation_gate": {"status": "armed"},
        "mutation_transaction": SimpleNamespace(active=True),
        "mapping_capability": {"status": "promoted"},
        "topology_proposal_report": {"validated": True},
    }

    mutation_firewall.require_mutation_authorized("tuning.test", context)
