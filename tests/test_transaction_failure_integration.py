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


def test_checkpoint_staging_cleanup_covers_transaction_setup_failure(tmp_path, monkeypatch):
    model = torch.nn.Linear(3, 3, bias=False)
    adapter = SimpleNamespace(handle=SimpleNamespace(model=model), modules=SimpleNamespace(model=model))

    def fail_transaction_init(self, **_kwargs):
        raise RuntimeError("synthetic transaction initialization failure")

    monkeypatch.setattr(MutationTransaction, "__init__", fail_transaction_init)
    with pytest.raises(RuntimeError, match="transaction initialization failure"):
        MutationTransaction.begin(adapter, tmp_path, stage="setup-failure")

    checkpoint_root = tmp_path / "mutation_checkpoints"
    assert checkpoint_root.is_dir()
    assert list(checkpoint_root.iterdir()) == []


def test_atomic_json_fsyncs_file_then_parent_directory(tmp_path, monkeypatch):
    import os
    import stat

    import autobliteratus.tuning.mutation_transaction as transaction_module

    events: list[str] = []
    original_fsync = os.fsync
    original_replace = os.replace

    def record_fsync(descriptor: int) -> None:
        mode = os.fstat(descriptor).st_mode
        events.append("directory_fsync" if stat.S_ISDIR(mode) else "file_fsync")
        original_fsync(descriptor)

    def record_replace(source, target) -> None:
        events.append("replace")
        original_replace(source, target)

    monkeypatch.setattr(transaction_module.os, "fsync", record_fsync)
    monkeypatch.setattr(transaction_module.os, "replace", record_replace)
    manifest = tmp_path / "manifest.json"

    transaction_module._atomic_json(manifest, {"status": "armed"})

    assert events == ["file_fsync", "replace", "directory_fsync"]
    assert json.loads(manifest.read_text(encoding="utf-8")) == {"status": "armed"}


def test_register_published_artifact_rejects_symlink_without_resolving_target(tmp_path):
    model = torch.nn.Linear(3, 3, bias=False)
    adapter = SimpleNamespace(handle=SimpleNamespace(model=model), modules=SimpleNamespace(model=model))
    transaction = MutationTransaction.begin(adapter, tmp_path, stage="symlink-registration")
    external = tmp_path / "external-directory"
    external.mkdir()
    sentinel = external / "keep.txt"
    sentinel.write_text("must not be removed", encoding="utf-8")
    link = tmp_path / "published-link"
    link.symlink_to(external, target_is_directory=True)

    with pytest.raises(ValueError, match="non-symlink directory"):
        transaction.register_published_artifact(link, kind="transformers_model_export")

    transaction.rollback("rejected_symlink")
    assert sentinel.read_text(encoding="utf-8") == "must not be removed"


def test_rollback_refuses_to_remove_replaced_artifact_directory(tmp_path):
    model = torch.nn.Linear(3, 3, bias=False)
    adapter = SimpleNamespace(handle=SimpleNamespace(model=model), modules=SimpleNamespace(model=model))
    transaction = MutationTransaction.begin(adapter, tmp_path, stage="artifact-replacement")
    artifact = tmp_path / "published-artifact"
    artifact.mkdir()
    transaction.register_published_artifact(artifact, kind="transformers_model_export")
    replacement = tmp_path / "replacement-artifact"
    replacement.mkdir()
    sentinel = replacement / "keep.txt"
    sentinel.write_text("belongs to replacement", encoding="utf-8")
    artifact.rmdir()
    replacement.rename(artifact)
    sentinel = artifact / "keep.txt"

    with pytest.raises(RuntimeError, match="replaced transaction artifact"):
        transaction.rollback("artifact_replaced")

    assert sentinel.read_text(encoding="utf-8") == "belongs to replacement"


def test_owned_directory_cleanup_restores_replacement_won_before_quarantine(
    tmp_path, monkeypatch
):
    import os
    from pathlib import Path

    import autobliteratus.tuning.mutation_transaction as transaction_module

    target = tmp_path / "owned-artifact"
    target.mkdir()
    expected_stat = target.lstat()
    expected_identity = (expected_stat.st_dev, expected_stat.st_ino)
    replacement = tmp_path / "replacement-artifact"
    replacement.mkdir()
    sentinel = replacement / "keep.txt"
    sentinel.write_text("belongs to concurrent publisher", encoding="utf-8")
    original_rename = os.rename
    replaced = False

    def race_before_quarantine(source, destination):
        nonlocal replaced
        if Path(source) == target and not replaced:
            target.rmdir()
            original_rename(replacement, target)
            replaced = True
        return original_rename(source, destination)

    monkeypatch.setattr(transaction_module.os, "rename", race_before_quarantine)

    removed = transaction_module._remove_owned_directory(target, expected_identity)

    assert removed is False
    assert (target / "keep.txt").read_text(encoding="utf-8") == "belongs to concurrent publisher"
    assert list(tmp_path.glob(".owned-artifact.cleanup-*")) == []


def test_fsync_tree_syncs_files_before_directories(tmp_path, monkeypatch):
    import os
    import stat

    import autobliteratus.tuning.mutation_transaction as transaction_module

    (tmp_path / "root.txt").write_text("root", encoding="utf-8")
    child = tmp_path / "nested"
    child.mkdir()
    (child / "child.txt").write_text("child", encoding="utf-8")
    events: list[str] = []
    original_fsync = os.fsync

    def record_fsync(descriptor: int) -> None:
        mode = os.fstat(descriptor).st_mode
        events.append("directory" if stat.S_ISDIR(mode) else "file")
        original_fsync(descriptor)

    monkeypatch.setattr(transaction_module.os, "fsync", record_fsync)
    transaction_module._fsync_tree(tmp_path)

    assert events.count("file") == 2
    assert events[-2:] == ["directory", "directory"]
    assert events[:2] == ["file", "file"]
