from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from autobliteratus.tuning.mutation_transaction import (
    MutationTransaction,
    fingerprint_model,
)


def test_simulated_mutation_stage_failure_rolls_back_checkpoint(tmp_path) -> None:
    model = torch.nn.Linear(3, 3, bias=False)
    adapter = SimpleNamespace(handle=SimpleNamespace(model=model), modules=SimpleNamespace(model=model))
    transaction = MutationTransaction.begin(adapter, tmp_path, stage="simulated-stage")
    before = transaction.before_fingerprint

    try:
        with torch.no_grad():
            model.weight.mul_(0.0)
        raise RuntimeError("simulated downstream quality-gate failure")
    except RuntimeError as exc:
        rollback = transaction.rollback(str(exc))

    assert rollback["status"] == "rolled_back"
    assert fingerprint_model(model) == before
    manifest = json.loads((transaction.checkpoint_dir / "checkpoint.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "rolled_back"
    assert "simulated downstream quality-gate failure" in manifest["reason"]


def test_checkpoint_creation_interruption_removes_staging_directory(tmp_path, monkeypatch):
    import autobliteratus.tuning.mutation_transaction as transaction_module

    model = torch.nn.Linear(3, 3, bias=False)
    adapter = SimpleNamespace(handle=SimpleNamespace(model=model), modules=SimpleNamespace(model=model))
    checkpoint_root = tmp_path / "mutation_checkpoints"

    def interrupt_save(*_args, **_kwargs):
        raise KeyboardInterrupt("checkpoint cancelled")

    monkeypatch.setattr(torch, "save", interrupt_save)
    try:
        transaction_module.MutationTransaction.begin(adapter, tmp_path, stage="interrupted")
    except KeyboardInterrupt as exc:
        assert str(exc) == "checkpoint cancelled"
    else:
        raise AssertionError("checkpoint interruption was not propagated")

    assert checkpoint_root.is_dir()
    assert list(checkpoint_root.iterdir()) == []


def test_failed_commit_manifest_write_keeps_transaction_rollback_capable(tmp_path, monkeypatch):
    import autobliteratus.tuning.mutation_transaction as transaction_module

    model = torch.nn.Linear(3, 3, bias=False)
    adapter = SimpleNamespace(handle=SimpleNamespace(model=model), modules=SimpleNamespace(model=model))
    transaction = MutationTransaction.begin(adapter, tmp_path, stage="commit-write-failure")
    before = transaction.before_fingerprint
    with torch.no_grad():
        model.weight.add_(1.0)
    original_replace = transaction_module.os.replace

    def fail_replace(_source, _target):
        raise OSError("synthetic manifest replace failure")

    with monkeypatch.context() as patch:
        patch.setattr(transaction_module.os, "replace", fail_replace)
        try:
            transaction.commit()
        except OSError as exc:
            assert "synthetic manifest replace failure" in str(exc)
        else:
            raise AssertionError("commit manifest failure was not propagated")

    assert transaction.active is True
    assert transaction.committed is False
    assert json.loads((transaction.checkpoint_dir / "checkpoint.json").read_text())[
        "status"
    ] == "armed"
    assert sorted(path.name for path in transaction.checkpoint_dir.iterdir()) == [
        "checkpoint.json",
        "state.pt",
    ]
    assert transaction_module.os.replace is original_replace

    rollback = transaction.rollback("commit_manifest_failure")
    assert rollback["status"] == "rolled_back"
    assert transaction.active is False
    assert transaction.rolled_back is True
    assert fingerprint_model(model) == before
    assert json.loads((transaction.checkpoint_dir / "checkpoint.json").read_text())[
        "status"
    ] == "rolled_back"


def test_failed_rollback_manifest_write_leaves_transaction_retryable(tmp_path, monkeypatch):
    import autobliteratus.tuning.mutation_transaction as transaction_module

    model = torch.nn.Linear(3, 3, bias=False)
    adapter = SimpleNamespace(handle=SimpleNamespace(model=model), modules=SimpleNamespace(model=model))
    transaction = MutationTransaction.begin(adapter, tmp_path, stage="rollback-write-failure")
    before = transaction.before_fingerprint
    with torch.no_grad():
        model.weight.mul_(0.0)
    original_atomic_json = transaction_module._atomic_json

    with monkeypatch.context() as patch:
        patch.setattr(
            transaction_module,
            "_atomic_json",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("synthetic rollback manifest failure")),
        )
        try:
            transaction.rollback("first_attempt")
        except OSError as exc:
            assert "synthetic rollback manifest failure" in str(exc)
        else:
            raise AssertionError("rollback manifest failure was not propagated")

    assert transaction.active is True
    assert transaction.rolled_back is False
    assert fingerprint_model(model) == before
    assert json.loads((transaction.checkpoint_dir / "checkpoint.json").read_text())[
        "status"
    ] == "armed"

    monkeypatch.setattr(transaction_module, "_atomic_json", original_atomic_json)
    retry = transaction.rollback("retry_after_manifest_failure")
    assert retry["status"] == "rolled_back"
    assert transaction.active is False
    assert transaction.rolled_back is True


def test_checkpoint_directory_replace_failure_removes_staging(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    import autobliteratus.tuning.mutation_transaction as transaction_module

    model = torch.nn.Linear(3, 3, bias=False)
    adapter = SimpleNamespace(handle=SimpleNamespace(model=model), modules=SimpleNamespace(model=model))
    checkpoint_root = tmp_path / "mutation_checkpoints"
    original_replace = os.replace

    def fail_directory_publish(source, target):
        if Path(source).is_dir():
            raise OSError("synthetic checkpoint publish failure")
        return original_replace(source, target)

    monkeypatch.setattr(transaction_module.os, "replace", fail_directory_publish)
    with pytest.raises(OSError, match="synthetic checkpoint publish failure"):
        MutationTransaction.begin(adapter, tmp_path, stage="publish-failure")

    assert checkpoint_root.is_dir()
    assert list(checkpoint_root.iterdir()) == []
