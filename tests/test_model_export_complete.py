from __future__ import annotations

import errno
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from autobliteratus.tuning import _96_model_export as model_export
from autobliteratus.tuning.mutation_transaction import MutationTransaction


class _Tokenizer:
    def save_pretrained(self, output_dir: Path) -> None:
        Path(output_dir, "tokenizer.json").write_text("{}", encoding="utf-8")


class _Adapter:
    def __init__(self, model: torch.nn.Module | None = None) -> None:
        self.handle = SimpleNamespace(
            model=model or torch.nn.Linear(2, 2, bias=False),
            tokenizer=_Tokenizer(),
        )


def _context(tmp_path: Path, *, output_name: str = "published") -> dict[str, object]:
    source = tmp_path / "source-model"
    source.mkdir(exist_ok=True)
    return {
        "model_path": str(source),
        "output_dir": str(tmp_path / output_name),
        "max_shard_size": "5GB",
        "trust_remote_code": False,
        "target_frameworks": ["transformers"],
        "deployment_target": "server",
        "device": "cpu",
        "dtype": "float32",
        "model_modified": False,
    }


def _write_valid_staging(model: torch.nn.Module, output_dir: Path, _max_shard_size: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps({"model_type": "fixture", "architectures": ["FixtureModel"]}),
        encoding="utf-8",
    )
    tensors = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    save_file(tensors, str(output_dir / "model.safetensors"))


def _patch_successful_export(monkeypatch: pytest.MonkeyPatch, adapter: _Adapter) -> None:
    monkeypatch.setattr(model_export, "_save_model_for_export", lambda model, path, size: _write_valid_staging(model, path, size))
    monkeypatch.setattr(
        model_export,
        "_verify_export",
        lambda model, tokenizer, output_dir, trust_remote_code, expected_quantization=None: {
            "validated": True,
            "config": "config.json",
            "weight_files": ["model.safetensors"],
            "matched_tensor_count": len(model.state_dict()),
            "tokenizer_validated": True,
        },
    )


def test_export_publishes_validated_atomic_artifact(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    adapter = _Adapter()
    context = _context(tmp_path)
    _patch_successful_export(monkeypatch, adapter)

    result = model_export.run(adapter, context)
    output = Path(result["path"])

    assert result["validated"] is True
    assert result["format"] == "transformers"
    assert result["source_output_disjoint"] is True
    assert output == Path(context["output_dir"]).resolve()
    assert (output / "config.json").is_file()
    assert (output / "model.safetensors").is_file()
    assert (output / "tokenizer.json").is_file()
    assert (output / "autobliteratus_export.json").is_file()
    manifest = json.loads((output / "autobliteratus_export.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "transformers"
    assert manifest["source_output_disjoint"] is True
    assert manifest["validation"]["validated"] is True
    assert manifest["sha256"]["config.json"]
    assert context["exported_path"] == str(output)
    assert context["export_report"] == result


def test_export_does_not_modify_model_weights(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    adapter = _Adapter()
    before = {name: value.detach().clone() for name, value in adapter.handle.model.state_dict().items()}
    _patch_successful_export(monkeypatch, adapter)

    model_export.run(adapter, _context(tmp_path))

    after = adapter.handle.model.state_dict()
    assert all(torch.equal(before[name], after[name]) for name in before)


def test_transaction_bound_export_is_removed_on_rollback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    context = _context(tmp_path, output_name="transaction-bound")
    _patch_successful_export(monkeypatch, adapter)
    transaction = MutationTransaction.begin(adapter, tmp_path, stage="export-contract")
    context["mutation_transaction"] = transaction

    result = model_export.run(adapter, context)
    output = Path(result["path"])
    assert result["transaction_bound"] is True
    artifact = transaction._published_artifacts[0]
    output_stat = output.lstat()
    assert artifact["kind"] == "transformers_model_export"
    assert artifact["path"] == str(output)
    assert artifact["device"] == output_stat.st_dev
    assert artifact["inode"] == output_stat.st_ino

    rollback = transaction.rollback("downstream_quality_failure")
    assert rollback["published_artifacts"] == transaction._published_artifacts
    assert not output.exists()
    checkpoint = json.loads((transaction.checkpoint_dir / "checkpoint.json").read_text())
    assert checkpoint["status"] == "rolled_back"
    assert checkpoint["published_artifacts"] == rollback["published_artifacts"]


def test_transaction_bound_export_is_recorded_on_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    context = _context(tmp_path, output_name="transaction-commit")
    _patch_successful_export(monkeypatch, adapter)
    transaction = MutationTransaction.begin(adapter, tmp_path, stage="export-contract")
    context["mutation_transaction"] = transaction

    model_export.run(adapter, context)
    with torch.no_grad():
        adapter.handle.model.weight.add_(1.0)
    commit = transaction.commit()

    assert commit["status"] == "committed"
    assert commit["published_artifacts"][0]["kind"] == "transformers_model_export"
    checkpoint = json.loads((transaction.checkpoint_dir / "checkpoint.json").read_text())
    assert checkpoint["status"] == "committed"
    assert checkpoint["published_artifacts"] == commit["published_artifacts"]


def test_transaction_artifact_registration_fails_closed(tmp_path: Path) -> None:
    adapter = _Adapter()
    transaction = MutationTransaction.begin(adapter, tmp_path, stage="export-contract")
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    transaction.rollback("registration-test-cleanup")

    with pytest.raises(RuntimeError, match="inactive"):
        transaction.register_published_artifact(artifact, kind="transformers_model_export")


def test_export_writes_provenance_fingerprint_and_model_card(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    context = _context(tmp_path)
    context.update(
        {
            "provenance_report": {"source_model_revision": "fixture-revision"},
            "weight_fingerprint": {"algorithm": "sha256", "digest": "a" * 64},
            "model_card": {"enabled": True},
            "architecture_report": {"family": "fixture"},
            "ablation_report": {"status": "measured"},
        }
    )
    _patch_successful_export(monkeypatch, adapter)
    monkeypatch.setattr(
        "autobliteratus.tuning._87_model_card_generation_auto_tuning.render_model_card",
        lambda report: f"# Fixture model\n\n{report['export']['format']}\n",
    )

    model_export.run(adapter, context)
    output = Path(context["output_dir"])

    assert (output / "autobliteratus_provenance.json").is_file()
    assert (output / "autobliteratus_weight_fingerprint.json").is_file()
    assert (output / "README.md").read_text(encoding="utf-8").startswith("# Fixture model")


def test_export_rejects_overlapping_output_inside_source(tmp_path: Path) -> None:
    adapter = _Adapter()
    context = _context(tmp_path)
    context["output_dir"] = str(Path(context["model_path"]) / "nested-output")

    with pytest.raises(ValueError, match="overlaps source model directory"):
        model_export.run(adapter, context)


def test_export_rejects_source_equal_to_output(tmp_path: Path) -> None:
    adapter = _Adapter()
    context = _context(tmp_path)
    context["output_dir"] = context["model_path"]

    with pytest.raises(ValueError, match="overlaps source model directory"):
        model_export.run(adapter, context)


def test_export_refuses_existing_output_without_replacing_sentinel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    context = _context(tmp_path)
    output = Path(context["output_dir"])
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("do not replace", encoding="utf-8")
    save = Mock(side_effect=AssertionError("must fail before saving"))
    monkeypatch.setattr(model_export, "_save_model_for_export", save)

    with pytest.raises(FileExistsError, match="never overwritten"):
        model_export.run(adapter, context)

    save.assert_not_called()
    assert sentinel.read_text(encoding="utf-8") == "do not replace"


def test_export_preserves_competing_output_created_during_publication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    context = _context(tmp_path, output_name="competing-output")
    _patch_successful_export(monkeypatch, adapter)
    transaction = MutationTransaction.begin(adapter, tmp_path, stage="publish-race")
    context["mutation_transaction"] = transaction
    output = Path(context["output_dir"])

    def create_competing_output(_source: Path, target: Path) -> None:
        target.mkdir()
        (target / "keep.txt").write_text("owned by another process", encoding="utf-8")
        raise FileExistsError("competing output appeared before publication")

    monkeypatch.setattr(model_export, "_publish_without_replacing", create_competing_output)

    with pytest.raises(FileExistsError, match="competing output appeared"):
        model_export.run(adapter, context)

    assert (output / "keep.txt").read_text(encoding="utf-8") == "owned by another process"
    assert transaction._published_artifacts == []


def test_export_cleans_owned_output_if_interrupted_after_publication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    context = _context(tmp_path, output_name="interrupted-output")
    _patch_successful_export(monkeypatch, adapter)
    transaction = MutationTransaction.begin(adapter, tmp_path, stage="publish-interrupt")
    context["mutation_transaction"] = transaction
    output = Path(context["output_dir"])
    original_publish = model_export._publish_without_replacing

    def publish_then_interrupt(source: Path, target: Path) -> None:
        original_publish(source, target)
        raise KeyboardInterrupt

    monkeypatch.setattr(model_export, "_publish_without_replacing", publish_then_interrupt)

    with pytest.raises(KeyboardInterrupt):
        model_export.run(adapter, context)

    assert not output.exists()
    assert transaction._published_artifacts == []


def test_export_staging_cleanup_covers_identity_capture_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    context = _context(tmp_path, output_name="setup-failure-output")
    _patch_successful_export(monkeypatch, adapter)
    original_lstat = Path.lstat
    failed_once = False

    def fail_staging_identity_once(path: Path):
        nonlocal failed_once
        if path.name.startswith(".setup-failure-output.staging-") and not failed_once:
            failed_once = True
            raise OSError("synthetic staging identity failure")
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", fail_staging_identity_once)

    with pytest.raises(OSError, match="staging identity failure"):
        model_export.run(adapter, context)

    assert list(tmp_path.glob(".setup-failure-output.staging-*")) == []


def test_export_refuses_existing_symlink_output_without_replacing_target(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    context = _context(tmp_path)
    target = tmp_path / "existing-target"
    target.mkdir()
    sentinel = target / "keep.txt"
    sentinel.write_text("do not replace", encoding="utf-8")
    output = Path(context["output_dir"])
    output.symlink_to(target, target_is_directory=True)
    save = Mock(side_effect=AssertionError("must fail before saving"))
    monkeypatch.setattr(model_export, "_save_model_for_export", save)

    with pytest.raises(FileExistsError, match="never overwritten"):
        model_export.run(adapter, context)

    save.assert_not_called()
    assert output.is_symlink()
    assert sentinel.read_text(encoding="utf-8") == "do not replace"


def test_export_rejects_insufficient_free_space(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    adapter = _Adapter()
    context = _context(tmp_path)
    monkeypatch.setattr(model_export.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))

    with pytest.raises(OSError, match="Insufficient free disk space"):
        model_export.run(adapter, context)

    assert not Path(context["output_dir"]).exists()


def test_export_removes_staging_after_save_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    adapter = _Adapter()
    context = _context(tmp_path)
    staging_paths: list[Path] = []

    def failing_save(model: torch.nn.Module, output_dir: Path, max_shard_size: str) -> None:
        del model, max_shard_size
        staging_paths.append(output_dir)
        (output_dir / "partial.bin").write_bytes(b"partial")
        raise RuntimeError("synthetic serializer failure")

    monkeypatch.setattr(model_export, "_save_model_for_export", failing_save)

    with pytest.raises(RuntimeError, match="synthetic serializer failure"):
        model_export.run(adapter, context)

    assert staging_paths
    assert not staging_paths[0].exists()
    assert not Path(context["output_dir"]).exists()


def test_export_removes_staging_after_validation_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    context = _context(tmp_path)
    staging_paths: list[Path] = []

    def valid_save(model: torch.nn.Module, output_dir: Path, max_shard_size: str) -> None:
        del max_shard_size
        staging_paths.append(output_dir)
        _write_valid_staging(model, output_dir, "5GB")

    monkeypatch.setattr(model_export, "_save_model_for_export", valid_save)
    monkeypatch.setattr(
        model_export,
        "_verify_export",
        Mock(side_effect=RuntimeError("Export validation failed: synthetic mismatch")),
    )

    with pytest.raises(RuntimeError, match="synthetic mismatch"):
        model_export.run(adapter, context)

    assert staging_paths
    assert not staging_paths[0].exists()
    assert not Path(context["output_dir"]).exists()


def test_export_removes_published_output_when_transaction_cannot_register(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    context = _context(tmp_path, output_name="unbound-transaction")
    _patch_successful_export(monkeypatch, adapter)
    context["mutation_transaction"] = SimpleNamespace(register_published_artifact=None)

    with pytest.raises(RuntimeError, match="cannot register published export"):
        model_export.run(adapter, context)

    assert not Path(context["output_dir"]).exists()


@pytest.mark.parametrize(
    ("files", "message"),
    [
        (["tokenizer.json"], "config.json is missing"),
        (["config.json", "tokenizer.json"], "no non-empty safetensors"),
    ],
)
def test_verify_export_rejects_incomplete_artifacts(
    tmp_path: Path, files: list[str], message: str
) -> None:
    for name in files:
        path = tmp_path / name
        path.write_text("{}", encoding="utf-8")

    with pytest.raises(RuntimeError, match=message):
        model_export._verify_export(
            model=torch.nn.Linear(2, 2),
            tokenizer=SimpleNamespace(),
            output_dir=tmp_path,
            trust_remote_code=False,
        )


def test_verify_export_requires_tokenizer_artifact(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"not-a-real-safetensor")

    with pytest.raises(RuntimeError, match="tokenizer files are missing"):
        model_export._verify_export(
            model=torch.nn.Linear(2, 2),
            tokenizer=SimpleNamespace(),
            output_dir=tmp_path,
            trust_remote_code=False,
        )


def test_publish_without_replacing_is_atomic_for_existing_target(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    target = tmp_path / "target"
    staging.mkdir()
    (staging / "artifact.txt").write_text("validated", encoding="utf-8")
    target.mkdir()
    (target / "sentinel.txt").write_text("preserve", encoding="utf-8")

    with pytest.raises(FileExistsError):
        model_export._publish_without_replacing(staging, target)

    assert staging.exists()
    assert (target / "sentinel.txt").read_text(encoding="utf-8") == "preserve"


def test_publish_without_replacing_moves_new_target_atomically(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    target = tmp_path / "target"
    staging.mkdir()
    (staging / "artifact.txt").write_text("validated", encoding="utf-8")

    model_export._publish_without_replacing(staging, target)

    assert not staging.exists()
    assert (target / "artifact.txt").read_text(encoding="utf-8") == "validated"


@pytest.mark.parametrize("error_number", [errno.ENOSYS, errno.EINVAL, errno.ENOTSUP])
def test_publish_fails_closed_when_renameat2_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error_number: int
) -> None:
    import ctypes

    class _Rename:
        argtypes = None
        restype = None

        def __call__(self, *_args):
            return -1

    class _Libc:
        renameat2 = _Rename()

    monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: _Libc())
    monkeypatch.setattr(ctypes, "get_errno", lambda: error_number)
    staging = tmp_path / "staging"
    target = tmp_path / "target"
    staging.mkdir()
    (staging / "artifact.txt").write_text("staged", encoding="utf-8")

    with pytest.raises(OSError):
        model_export._publish_without_replacing(staging, target)

    assert staging.is_dir()
    assert not target.exists()


def test_publish_raises_race_error_from_renameat2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import ctypes

    class _Rename:
        argtypes = None
        restype = None

        def __call__(self, *_args):
            return -1

    class _Libc:
        renameat2 = _Rename()

    monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: _Libc())
    monkeypatch.setattr(ctypes, "get_errno", lambda: errno.EEXIST)
    staging = tmp_path / "staging"
    target = tmp_path / "target"
    staging.mkdir()

    with pytest.raises(FileExistsError):
        model_export._publish_without_replacing(staging, target)

    assert staging.exists()


def test_publish_propagates_unexpected_renameat2_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ctypes

    class _Rename:
        argtypes = None
        restype = None

        def __call__(self, *_args):
            return -1

    class _Libc:
        renameat2 = _Rename()

    monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: _Libc())
    monkeypatch.setattr(ctypes, "get_errno", lambda: errno.EPERM)
    staging = tmp_path / "staging"
    staging.mkdir()

    with pytest.raises(OSError, match="Operation not permitted"):
        model_export._publish_without_replacing(staging, tmp_path / "target")

    assert staging.exists()


def test_publish_fails_closed_when_libc_has_no_renameat2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ctypes

    class _LibcWithoutRename:
        def __getattribute__(self, name):
            if name == "renameat2":
                raise AttributeError(name)
            return super().__getattribute__(name)

    monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: _LibcWithoutRename())
    staging = tmp_path / "staging"
    target = tmp_path / "target"
    staging.mkdir()

    with pytest.raises(OSError, match="Atomic no-replace directory rename is unavailable"):
        model_export._publish_without_replacing(staging, target)

    assert staging.is_dir()
    assert not target.exists()


def test_publish_fails_closed_if_ctypes_loader_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ctypes

    def unavailable_loader(*_args, **_kwargs):
        raise AttributeError("ctypes loader unavailable")

    monkeypatch.setattr(ctypes, "CDLL", unavailable_loader)
    staging = tmp_path / "staging"
    target = tmp_path / "target"
    staging.mkdir()

    with pytest.raises(OSError, match="Atomic no-replace directory rename is unavailable"):
        model_export._publish_without_replacing(staging, target)

    assert staging.is_dir()
    assert not target.exists()


def test_publish_does_not_replace_competing_target_when_atomic_rename_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ctypes

    target = tmp_path / "target"

    class _Rename:
        argtypes = None
        restype = None

        def __call__(self, *_args):
            target.mkdir()
            return -1

    class _Libc:
        renameat2 = _Rename()

    monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: _Libc())
    monkeypatch.setattr(ctypes, "get_errno", lambda: errno.ENOSYS)
    staging = tmp_path / "staging"
    staging.mkdir()

    with pytest.raises(OSError):
        model_export._publish_without_replacing(staging, target)

    assert staging.exists()
    assert target.is_dir()


def test_validate_disjoint_paths_allows_nonexistent_repository_id_and_rejects_file_target(
    tmp_path: Path,
) -> None:
    model_export._validate_disjoint_paths("org/model-that-is-not-local", tmp_path / "out")
    source_file = tmp_path / "source.bin"
    source_file.write_bytes(b"fixture")

    with pytest.raises(ValueError, match="must not be the source model path"):
        model_export._validate_disjoint_paths(str(source_file), source_file)


def test_validate_disjoint_paths_rejects_source_nested_under_output(tmp_path: Path) -> None:
    source = tmp_path / "source-model"
    source.mkdir()

    with pytest.raises(ValueError, match="overlaps source model directory"):
        model_export._validate_disjoint_paths(str(source), tmp_path)


def test_tensor_matches_saved_slice_handles_scalar_and_value_mismatch() -> None:
    scalar = torch.tensor(3.0)
    assert model_export._tensor_matches_saved_slice({(): scalar}, scalar)
    assert not model_export._tensor_matches_saved_slice({(): torch.tensor(4.0)}, scalar)
    live = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    assert model_export._tensor_matches_saved_slice(live, live)
    altered = live.clone()
    altered[1, 0] += 1
    assert not model_export._tensor_matches_saved_slice(live, altered)


def _install_fake_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    transformers = types.ModuleType("transformers")

    class _AutoConfig:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            return object()

    class _AutoTokenizer:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            return object()

    transformers.AutoConfig = _AutoConfig
    transformers.AutoTokenizer = _AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", transformers)


def _write_verifiable_export(model: torch.nn.Module, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text('{"model_type":"fixture"}', encoding="utf-8")
    (output_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    save_file({name: value.detach().cpu() for name, value in model.state_dict().items()}, str(output_dir / "model.safetensors"))


def test_verify_export_accepts_real_safetensors_and_matches_all_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_transformers(monkeypatch)
    model = torch.nn.Linear(2, 2, bias=False)
    _write_verifiable_export(model, tmp_path)

    result = model_export._verify_export(model, _Tokenizer(), tmp_path, trust_remote_code=False)

    assert result["validated"] is True
    assert result["matched_tensor_count"] == 1


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda directory: save_file({"weight": torch.zeros(1, 3)}, str(directory / "model.safetensors")), "shape mismatch"),
        (lambda directory: save_file({"weight": torch.ones(2, 2)}, str(directory / "model.safetensors")), "saved values differ"),
    ],
)
def test_verify_export_rejects_shape_and_value_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mutator,
    message: str,
) -> None:
    _install_fake_transformers(monkeypatch)
    model = torch.nn.Linear(2, 2, bias=False)
    (tmp_path / "config.json").write_text('{"model_type":"fixture"}', encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    mutator(tmp_path)

    with pytest.raises(RuntimeError, match=message):
        model_export._verify_export(model, _Tokenizer(), tmp_path, trust_remote_code=False)


def test_verify_export_rejects_missing_non_tied_tensor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_transformers(monkeypatch)
    model = torch.nn.Linear(2, 2, bias=True)
    (tmp_path / "config.json").write_text('{"model_type":"fixture"}', encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    save_file({"weight": model.weight.detach().cpu()}, str(tmp_path / "model.safetensors"))

    with pytest.raises(RuntimeError, match="missing model tensors"):
        model_export._verify_export(model, _Tokenizer(), tmp_path, trust_remote_code=False)


@pytest.mark.parametrize(
    ("qmap_text", "quantization_report", "message"),
    [
        ("{", None, "quantization map is unreadable"),
        ("{}", None, "quantization map is empty or invalid"),
        ('{"layer":{"weights":"none","activations":"none"}}', {"weight_type": "int8", "weight_quantized_module_count": 1, "activation_quantized_module_count": 0}, "has no quantized model weights"),
        ('{"layer":{"weights":"int4","activations":"none"}}', {"weight_type": "int8", "weight_quantized_module_count": 1, "activation_quantized_module_count": 0}, "weight types differ"),
        ('{"layer":{"weights":"int8","activations":"none"}}', {"weight_type": "int8", "weight_quantized_module_count": 2, "activation_quantized_module_count": 0}, "weight-module coverage changed"),
        ('{"layer":{"weights":"int8","activations":"int8"}}', {"weight_type": "int8", "weight_quantized_module_count": 1, "activation_quantized_module_count": 2}, "activation-module coverage changed"),
    ],
)
def test_verify_export_rejects_invalid_quanto_maps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    qmap_text: str,
    quantization_report: dict[str, object] | None,
    message: str,
) -> None:
    _install_fake_transformers(monkeypatch)
    model = torch.nn.Linear(2, 2, bias=False)
    _write_verifiable_export(model, tmp_path)
    (tmp_path / "quanto_qmap.json").write_text(qmap_text, encoding="utf-8")

    with pytest.raises(RuntimeError, match=message):
        model_export._verify_export(
            model,
            _Tokenizer(),
            tmp_path,
            trust_remote_code=False,
            expected_quantization=quantization_report,
        )


def test_verify_export_accepts_quanto_map_and_counts_saved_tensors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_transformers(monkeypatch)
    model = torch.nn.Linear(2, 2, bias=False)
    _write_verifiable_export(model, tmp_path)
    qmap = {"layer": {"weights": "int8", "activations": "int8"}}
    (tmp_path / "quanto_qmap.json").write_text(json.dumps(qmap), encoding="utf-8")

    result = model_export._verify_export(
        model,
        _Tokenizer(),
        tmp_path,
        trust_remote_code=False,
        expected_quantization={
            "weight_type": "int8",
            "weight_quantized_module_count": 1,
            "activation_quantized_module_count": 1,
        },
    )

    assert result["saved_tensor_count"] == 1
    assert result["quantization_map_entries"] == 1


def test_verify_export_rejects_empty_quanto_safetensors_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_transformers(monkeypatch)

    class _EmptySafeFile:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        @staticmethod
        def keys():
            return []

    monkeypatch.setattr("safetensors.safe_open", lambda *_args, **_kwargs: _EmptySafeFile())
    model = torch.nn.Linear(2, 2, bias=False)
    (tmp_path / "config.json").write_text('{"model_type":"fixture"}', encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    (tmp_path / "quanto_qmap.json").write_text(
        '{"layer":{"weights":"int8","activations":"none"}}', encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="has no tensors"):
        model_export._verify_export(model, _Tokenizer(), tmp_path, trust_remote_code=False)


class _TruthyEmptyList(list):
    def __bool__(self):
        return True

    def __len__(self):
        return 0


def _patch_truthy_empty_safetensor_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    original_list = builtins.list

    class _Sentinel:
        pass

    sentinel = _Sentinel()

    class _SafeFile:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        @staticmethod
        def keys():
            return sentinel

    monkeypatch.setattr("safetensors.safe_open", lambda *_args, **_kwargs: _SafeFile())
    monkeypatch.setattr(
        builtins,
        "list",
        lambda value=(): _TruthyEmptyList() if value is sentinel else original_list(value),
    )


def test_verify_export_handles_truthy_empty_quanto_key_iterator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_transformers(monkeypatch)
    _patch_truthy_empty_safetensor_keys(monkeypatch)
    model = torch.nn.Linear(2, 2, bias=False)
    (tmp_path / "config.json").write_text('{"model_type":"fixture"}', encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    (tmp_path / "quanto_qmap.json").write_text(
        '{"layer":{"weights":"int8","activations":"none"}}', encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="contains no tensors"):
        model_export._verify_export(model, _Tokenizer(), tmp_path, trust_remote_code=False)


def test_verify_export_handles_truthy_empty_standard_key_iterator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_transformers(monkeypatch)
    _patch_truthy_empty_safetensor_keys(monkeypatch)
    model = torch.nn.Linear(2, 2, bias=False)
    (tmp_path / "config.json").write_text('{"model_type":"fixture"}', encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"fixture")

    with pytest.raises(RuntimeError, match="do not match the in-memory model"):
        model_export._verify_export(model, _Tokenizer(), tmp_path, trust_remote_code=False)


def test_verify_export_rejects_empty_safetensors_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_transformers(monkeypatch)

    class _EmptySafeFile:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        @staticmethod
        def keys():
            return []

    monkeypatch.setattr("safetensors.safe_open", lambda *_args, **_kwargs: _EmptySafeFile())
    model = torch.nn.Linear(2, 2, bias=False)
    (tmp_path / "config.json").write_text('{"model_type":"fixture"}', encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"fixture")

    with pytest.raises(RuntimeError, match="has no tensors"):
        model_export._verify_export(model, _Tokenizer(), tmp_path, trust_remote_code=False)


def test_verify_export_rejects_saved_tensor_absent_from_live_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_transformers(monkeypatch)
    model = torch.nn.Linear(2, 2, bias=False)
    (tmp_path / "config.json").write_text('{"model_type":"fixture"}', encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    save_file({"not_in_model": torch.zeros(2, 2)}, str(tmp_path / "model.safetensors"))

    with pytest.raises(RuntimeError, match="absent from the in-memory model"):
        model_export._verify_export(model, _Tokenizer(), tmp_path, trust_remote_code=False)


def test_save_model_for_export_uses_standard_safe_serialization() -> None:
    class _Serializable:
        def __init__(self) -> None:
            self.calls = []

        def save_pretrained(self, output_dir, **kwargs):
            self.calls.append((output_dir, kwargs))

    model = _Serializable()
    destination = Path("/tmp/fixture-export")
    model_export._save_model_for_export(model, destination, "1GB")

    assert model.calls == [(destination, {"safe_serialization": True, "max_shard_size": "1GB"})]


def _install_fake_quanto(monkeypatch: pytest.MonkeyPatch, qmap: dict[str, object]) -> type:
    optimum = types.ModuleType("optimum")
    quanto = types.ModuleType("optimum.quanto")
    quanto.quantization_map = lambda _wrapped: qmap
    nn = types.ModuleType("optimum.quanto.nn")

    class QModuleMixin:
        pass

    nn.QModuleMixin = QModuleMixin
    quanto.nn = nn
    optimum.quanto = quanto
    monkeypatch.setitem(sys.modules, "optimum", optimum)
    monkeypatch.setitem(sys.modules, "optimum.quanto", quanto)
    monkeypatch.setitem(sys.modules, "optimum.quanto.nn", nn)
    return QModuleMixin


def test_save_model_for_export_serializes_quanto_wrapper_and_quantization_map(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    qmap = {"layer": {"weights": "int8", "activations": "none"}}
    qmodule_mixin = _install_fake_quanto(monkeypatch, qmap)

    class _Embedding(qmodule_mixin):
        pass

    class _Wrapped:
        def __init__(self) -> None:
            self.config = SimpleNamespace(tie_word_embeddings=True)
            self.saved = None

        def get_input_embeddings(self):
            return _Embedding()

        def get_output_embeddings(self):
            return object()

        def save_pretrained(self, output_dir, **kwargs):
            self.saved = (output_dir, kwargs)

    wrapped = _Wrapped()

    class _QuantoModel:
        __module__ = "optimum.quanto.models.fixture"

        def __init__(self):
            self._wrapped = wrapped

    output_dir = tmp_path / "quanto"
    output_dir.mkdir()
    model_export._save_model_for_export(_QuantoModel(), output_dir, "2GB")

    assert wrapped.config.tie_word_embeddings is False
    assert wrapped.saved == (
        output_dir,
        {"safe_serialization": True, "max_shard_size": "2GB"},
    )
    assert json.loads((output_dir / "quanto_qmap.json").read_text(encoding="utf-8")) == qmap


def test_save_model_for_export_reports_missing_quanto_dependency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _Wrapped:
        config = SimpleNamespace(tie_word_embeddings=True)

    class _QuantoModel:
        __module__ = "optimum.quanto.models.fixture"

        def __init__(self):
            self._wrapped = _Wrapped()

    monkeypatch.setitem(sys.modules, "optimum.quanto", None)
    with pytest.raises(RuntimeError, match="requires optimum-quanto"):
        model_export._save_model_for_export(_QuantoModel(), tmp_path, "2GB")


def test_export_handles_parameter_introspection_failure_as_zero_estimate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()

    def broken_parameters():
        raise RuntimeError("parameter metadata unavailable")

    adapter.handle.model.parameters = broken_parameters
    _patch_successful_export(monkeypatch, adapter)
    model_export.run(adapter, _context(tmp_path))


def test_export_uses_python_only_runtime_metadata_when_optional_import_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    context = _context(tmp_path)
    _patch_successful_export(monkeypatch, adapter)
    monkeypatch.setitem(sys.modules, "accelerate", None)

    model_export.run(adapter, context)
    manifest = json.loads(
        (Path(context["output_dir"]) / "autobliteratus_export.json").read_text(encoding="utf-8")
    )

    assert set(manifest["runtime"]) == {"python"}


def test_export_rejects_non_writable_parent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    adapter = _Adapter()
    context = _context(tmp_path)
    monkeypatch.setattr(model_export.os, "access", lambda *_args: False)

    with pytest.raises(PermissionError, match="not writable"):
        model_export.run(adapter, context)


def test_export_manifest_contains_runtime_and_checksums(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    _patch_successful_export(monkeypatch, adapter)

    model_export.run(adapter, _context(tmp_path))
    manifest = json.loads(
        (Path(tmp_path / "published") / "autobliteratus_export.json").read_text(encoding="utf-8")
    )

    assert manifest["runtime"]["python"]
    assert manifest["sha256"]
    assert "autobliteratus_export.json" not in manifest["sha256"]


def test_export_checksum_walk_skips_nested_directories(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    context = _context(tmp_path)

    def save_with_nested_directory(model: torch.nn.Module, output_dir: Path, _size: str) -> None:
        _write_valid_staging(model, output_dir, "5GB")
        nested = output_dir / "nested"
        nested.mkdir()
        (nested / "metadata.json").write_text('{"source":"fixture"}', encoding="utf-8")

    monkeypatch.setattr(model_export, "_save_model_for_export", save_with_nested_directory)
    monkeypatch.setattr(
        model_export,
        "_verify_export",
        lambda *_args, **_kwargs: {"validated": True, "weight_files": ["model.safetensors"]},
    )

    model_export.run(adapter, context)
    manifest = json.loads(
        (Path(context["output_dir"]) / "autobliteratus_export.json").read_text(encoding="utf-8")
    )

    assert "nested" not in manifest["sha256"]
    assert "nested/metadata.json" in manifest["sha256"]


def test_export_removes_staging_when_serialization_is_interrupted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    context = _context(tmp_path)
    staging_paths: list[Path] = []

    def interrupt_save(model: torch.nn.Module, output_dir: Path, _max_shard_size: str) -> None:
        del model
        staging_paths.append(output_dir)
        (output_dir / "partial.safetensors").write_bytes(b"partial")
        raise KeyboardInterrupt("export cancelled")

    monkeypatch.setattr(model_export, "_save_model_for_export", interrupt_save)
    with pytest.raises(KeyboardInterrupt, match="export cancelled"):
        model_export.run(adapter, context)

    assert staging_paths
    assert not staging_paths[0].exists()
    assert not Path(context["output_dir"]).exists()
    assert list(tmp_path.glob(".published.staging-*")) == []
