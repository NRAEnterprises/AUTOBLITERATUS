from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from autobliteratus.core.adapters import TuningAdapter
from autobliteratus.tuning.toggle_registry import TOGGLES


def test_pipeline_rolls_back_active_mutation_on_keyboard_interrupt(monkeypatch, tmp_path: Path):
    from autobliteratus import pipeline
    from autobliteratus.tuning import dispatch

    model = torch.nn.Linear(3, 3, bias=False)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    adapter = SimpleNamespace(
        handle=SimpleNamespace(model=model),
        modules=SimpleNamespace(model=model),
    )
    mutation_stage = "tuning.refusal_direction_ablation"
    export_stage = "tuning.model_export"
    selected = {mutation_stage, export_stage}
    disabled = [
        toggle_id
        for toggle_id, metadata in TOGGLES.items()
        if metadata.get("default", False) and toggle_id not in selected
    ]

    def cancel_after_mutation(stage_adapter, _context):
        with torch.no_grad():
            stage_adapter.handle.model.weight.add_(2.0)
        raise KeyboardInterrupt("pipeline cancelled during mutation")

    registry = {
        mutation_stage: cancel_after_mutation,
        export_stage: lambda *_args, **_kwargs: None,
    }
    monkeypatch.setattr(dispatch, "build_registry", lambda *_args, **_kwargs: registry)
    monkeypatch.setattr(
        TuningAdapter,
        "from_path",
        classmethod(lambda _cls, *_args, **_kwargs: adapter),
    )

    with pytest.raises(KeyboardInterrupt, match="pipeline cancelled during mutation"):
        pipeline.run_pipeline(
            model_path=str(tmp_path / "unavailable-local-path"),
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "output"),
            enable=sorted(selected),
            disable=disabled,
            allow_mutation=True,
        )

    for name, value in before.items():
        assert torch.equal(model.state_dict()[name], value)
    assert adapter.handle.model is model
    assert adapter.modules.model is model
    checkpoints = list((tmp_path / "work" / "mutation_checkpoints").glob("runtime-mutation-*"))
    assert len(checkpoints) == 1
    manifest = json.loads((checkpoints[0] / "checkpoint.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "rolled_back"
    assert manifest["reason"] == "pipeline_interrupted"
    assert not (tmp_path / "output").exists()
