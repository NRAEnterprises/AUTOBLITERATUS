from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from autobliteratus.tuning import _97_calibrated_quantization as calibrated
from autobliteratus.tuning import mutation_firewall


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 4)
        self.lm_head = torch.nn.Linear(4, 8)
        self.calls: list[dict[str, object]] = []

    def get_input_embeddings(self):
        return self.embedding

    def __call__(self, *args, **kwargs):
        self.calls.append(kwargs)


class _Tokenizer:
    def __init__(self, lengths: list[int]) -> None:
        self.lengths = lengths
        self.calls: list[tuple[str, dict[str, object]]] = []

    def __call__(self, text: str, **kwargs):
        self.calls.append((text, kwargs))
        length = self.lengths[len(self.calls) - 1]
        return {"input_ids": torch.ones((1, length), dtype=torch.long)}


class _Adapter:
    def __init__(self, *, lengths: list[int] | None = None) -> None:
        model = _Model()
        self.handle = SimpleNamespace(
            model=model,
            tokenizer=_Tokenizer(lengths or [2]),
        )
        self.modules = SimpleNamespace(model=model)


def _context(tmp_path: Path, **overrides: object) -> dict[str, object]:
    calibration = tmp_path / "calibration.txt"
    calibration.write_text("first sample\nsecond sample\n", encoding="utf-8")
    context: dict[str, object] = {
        "allow_mutation": True,
        "mutation_gate": {"status": "armed"},
        "mutation_transaction": SimpleNamespace(active=True),
        "mapping_capability": {"status": "promoted"},
        "quantization": "quanto-int8-weight-only",
        "calibration_data": str(calibration),
    }
    context.update(overrides)
    return context


def _install_fake_quanto(monkeypatch: pytest.MonkeyPatch, qmap: dict[str, object]):
    torch_module = types.ModuleType("torch")
    torch_module.no_grad = torch.no_grad

    quanto = types.ModuleType("optimum.quanto")
    calls: dict[str, object] = {"quantize": [], "freeze": 0}
    quanto.qint4 = "qint4"
    quanto.qint8 = "qint8"

    class _Calibration:
        def __init__(self, **kwargs):
            calls["calibration"] = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class _Wrapped:
        def __init__(self, model):
            self.model = model

        def __call__(self, *args, **kwargs):
            return self.model(*args, **kwargs)

    quanto.Calibration = _Calibration
    quanto.QuantizedModelForCausalLM = _Wrapped
    quanto.quantize = lambda model, **kwargs: calls["quantize"].append((model, kwargs))
    quanto.freeze = lambda _model: calls.__setitem__("freeze", int(calls["freeze"]) + 1)
    quanto.quantization_map = lambda _model: qmap
    optimum = types.ModuleType("optimum")
    optimum.quanto = quanto
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    monkeypatch.setitem(sys.modules, "optimum", optimum)
    monkeypatch.setitem(sys.modules, "optimum.quanto", quanto)
    return calls


def test_read_calibration_texts_supports_json_rows_and_limit(tmp_path: Path) -> None:
    path = tmp_path / "samples.json"
    path.write_text(
        json.dumps([" first ", {"prompt": "second"}, {"text": "third"}]),
        encoding="utf-8",
    )

    assert calibrated._read_calibration_texts(path, 2) == ["first", "second"]


def test_read_calibration_texts_supports_json_data_and_jsonl(tmp_path: Path) -> None:
    json_path = tmp_path / "samples.json"
    json_path.write_text(json.dumps({"data": [{"text": "alpha"}, {"prompt": "beta"}]}), encoding="utf-8")
    jsonl_path = tmp_path / "samples.jsonl"
    jsonl_path.write_text('" gamma "\n{"prompt":"delta"}\n', encoding="utf-8")

    assert calibrated._read_calibration_texts(json_path, 10) == ["alpha", "beta"]
    assert calibrated._read_calibration_texts(jsonl_path, 10) == ["gamma", "delta"]


def test_read_calibration_texts_ignores_non_text_records(tmp_path: Path) -> None:
    json_path = tmp_path / "non-text.json"
    json_path.write_text(json.dumps([None, 7, {"other": "ignored"}, "usable"]), encoding="utf-8")
    jsonl_path = tmp_path / "non-text.jsonl"
    jsonl_path.write_text("7\n{\"other\": \"ignored\"}\n\"usable\"\n", encoding="utf-8")

    assert calibrated._read_calibration_texts(json_path, 10) == ["usable"]
    assert calibrated._read_calibration_texts(jsonl_path, 10) == ["usable"]


@pytest.mark.parametrize(
    ("path_kind", "limit", "message"),
    [
        ("missing", 1, "does not exist"),
        ("empty", 1, "No usable text samples"),
        ("text", 0, "at least 1"),
    ],
)
def test_read_calibration_texts_rejects_invalid_inputs(
    tmp_path: Path, path_kind: str, limit: int, message: str
) -> None:
    path = tmp_path / "samples.txt"
    if path_kind == "empty":
        path.write_text("\n  \n", encoding="utf-8")
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        calibrated._read_calibration_texts(path, limit)


def test_run_rejects_unsupported_mode_before_optional_import(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(mutation_firewall, "require_mutation_authorized", lambda *_args: None)
    with pytest.raises(ValueError, match="Unsupported calibrated quantization mode"):
        calibrated.run(_Adapter(), _context(tmp_path, quantization="none"))


def test_run_requires_activation_parameter_bounds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(mutation_firewall, "require_mutation_authorized", lambda *_args: None)
    with pytest.raises(ValueError, match="max_length"):
        calibrated.run(_Adapter(), _context(tmp_path, quantization="quanto-int8", calibration_max_length=1))
    with pytest.raises(ValueError, match="momentum"):
        calibrated.run(_Adapter(), _context(tmp_path, quantization="quanto-int8", calibration_momentum=1.1))


def test_run_reports_missing_quantization_extra(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(mutation_firewall, "require_mutation_authorized", lambda *_args: None)
    monkeypatch.setitem(sys.modules, "optimum.quanto", None)

    with pytest.raises(RuntimeError, match="quantization.*extra"):
        calibrated.run(_Adapter(), _context(tmp_path))


def test_run_completes_weight_only_quantization_and_records_provenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(mutation_firewall, "require_mutation_authorized", lambda *_args: None)
    qmap = {"layer": {"weights": "qint4", "activations": "none"}}
    calls = _install_fake_quanto(monkeypatch, qmap)
    adapter = _Adapter()
    context = _context(tmp_path, quantization="quanto-int4-weight-only")

    result = calibrated.run(adapter, context)

    assert result["mode"] == "quanto-int4-weight-only"
    assert result["weight_type"] == "qint4"
    assert result["activation_type"] is None
    assert result["calibration_samples"] == 0
    assert result["calibration_file"] is None
    assert result["weight_quantized_modules"] == ["layer"]
    assert context["model_modified"] is True
    assert context["quantization_report"] == result
    assert calls["freeze"] == 1
    assert calls["quantize"][0][1] == {"weights": "qint4", "activations": None, "exclude": ["lm_head"]}
    assert adapter.modules.model is adapter.handle.model


def test_run_calibrates_only_sequences_with_two_or_more_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(mutation_firewall, "require_mutation_authorized", lambda *_args: None)
    qmap = {"layer": {"weights": "qint8", "activations": "qint8"}}
    calls = _install_fake_quanto(monkeypatch, qmap)
    adapter = _Adapter(lengths=[1, 3])
    context = _context(tmp_path, quantization="quanto-int8", calibration_samples=2, calibration_max_length=32)

    result = calibrated.run(adapter, context)

    assert result["calibration_samples"] == 1
    assert result["calibration_file_sha256"]
    assert calls["calibration"] == {"momentum": 0.9, "streamline": True}
    assert len(adapter.handle.tokenizer.calls) == 2
    assert len(adapter.handle.model.model.calls) == 1


def test_run_rejects_calibration_without_valid_sequences(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(mutation_firewall, "require_mutation_authorized", lambda *_args: None)
    _install_fake_quanto(monkeypatch, {"layer": {"weights": "qint8", "activations": "qint8"}})

    with pytest.raises(ValueError, match="no sequences with at least two tokens"):
        calibrated.run(_Adapter(lengths=[1, 1]), _context(tmp_path, quantization="quanto-int8", calibration_samples=2))


def test_run_rejects_empty_or_incomplete_quantization_maps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(mutation_firewall, "require_mutation_authorized", lambda *_args: None)
    for qmap, message in [
        ({}, "did not quantize any supported modules"),
        ({"layer": {"weights": "none", "activations": "none"}}, "no supported model weights"),
        ({"layer": {"weights": "qint8", "activations": "none"}}, "no supported activations"),
        ({"layer": {"weights": "qint4", "activations": "qint8"}}, "requested qint8 weight type"),
    ]:
        _install_fake_quanto(monkeypatch, qmap)
        mode = "quanto-int8"
        if "qint4" in str(qmap):
            mode = "quanto-int8"
        with pytest.raises(RuntimeError, match=message):
            calibrated.run(_Adapter(lengths=[2, 2]), _context(tmp_path, quantization=mode))


def test_file_sha256_is_stable_for_binary_content(tmp_path: Path) -> None:
    path = tmp_path / "payload.bin"
    path.write_bytes(b"fixture")

    assert calibrated._file_sha256(path) == 'f16d05ec6b29248d2c61adb1e9263f78e4f7bace1b955014a2d17872cfe4064d'
