"""Transactional in-memory model checkpointing for mutation pipelines."""

from __future__ import annotations

import copy
import errno
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def fingerprint_model(model: Any) -> str:
    """Hash ordered state-dict names, shapes, dtypes, and tensor bytes."""
    state_dict = model.state_dict()
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        value = state_dict[name]
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        shape = tuple(getattr(value, "shape", ()))
        digest.update(repr(shape).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(getattr(value, "dtype", "unknown")).encode("ascii"))
        digest.update(b"\0")
        try:
            payload = value.detach().to(device="cpu").contiguous().numpy().tobytes()
        except AttributeError:
            payload = repr(value).encode("utf-8")
        digest.update(payload)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent), text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _fsync_directory(directory: Path) -> None:
    """Persist directory-entry changes on POSIX filesystems."""
    if os.name != "posix":
        return
    descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _rename_without_replacing(source: Path, target: Path) -> None:
    """Atomically rename without replacing a path, or fail closed if unsupported."""
    source = Path(source)
    target = Path(target)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Destination already exists: {target}")

    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        move_file = kernel32.MoveFileW
        move_file.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
        move_file.restype = ctypes.c_int
        if move_file(str(source), str(target)):
            return
        error_number = ctypes.get_last_error()
        if error_number in (80, 183):
            raise FileExistsError(error_number, "Destination already exists", str(target))
        raise OSError(error_number, ctypes.FormatError(error_number), str(target))

    import ctypes

    try:
        libc = ctypes.CDLL(None, use_errno=True)
    except (AttributeError, OSError):
        libc = None
    if libc is not None and sys.platform.startswith("linux"):
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is not None:
            renameat2.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            ]
            renameat2.restype = ctypes.c_int
            result = renameat2(-100, os.fsencode(source), -100, os.fsencode(target), 1)
            if result == 0:
                return
            error_number = ctypes.get_errno()
            if error_number == errno.EEXIST:
                raise FileExistsError(error_number, os.strerror(error_number), str(target))
            raise OSError(error_number, os.strerror(error_number), str(target))
    if libc is not None and sys.platform == "darwin":
        renameatx_np = getattr(libc, "renameatx_np", None)
        if renameatx_np is not None:
            renameatx_np.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            ]
            renameatx_np.restype = ctypes.c_int
            result = renameatx_np(-2, os.fsencode(source), -2, os.fsencode(target), 0x0004)
            if result == 0:
                return
            error_number = ctypes.get_errno()
            if error_number == errno.EEXIST:
                raise FileExistsError(error_number, os.strerror(error_number), str(target))
            raise OSError(error_number, os.strerror(error_number), str(target))
    raise OSError(
        errno.ENOTSUP,
        "Atomic no-replace directory rename is unavailable on this platform",
        str(target),
    )


def _remove_owned_directory(
    path: str | os.PathLike[str], expected_identity: tuple[int, int]
) -> bool:
    """Remove only the expected directory, quarantining it before deletion.

    Moving the entry into a private sibling directory closes the check/delete
    window: if the source was replaced just before the rename, its identity is
    checked in quarantine and the replacement is restored without deletion.
    """
    target = Path(path)
    try:
        initial = target.lstat()
    except FileNotFoundError:
        return True
    if not stat.S_ISDIR(initial.st_mode) or (initial.st_dev, initial.st_ino) != expected_identity:
        return False

    quarantine_root = Path(tempfile.mkdtemp(prefix=f".{target.name}.cleanup-", dir=target.parent))
    quarantine = quarantine_root / "artifact"
    try:
        # The quarantine parent is private (0700); os.rename cannot replace its
        # newly-created child, and the moved inode is checked before deletion.
        os.rename(target, quarantine)
        try:
            quarantined_stat = quarantine.lstat()
        except FileNotFoundError as exc:
            raise RuntimeError(f"Artifact disappeared while being quarantined: {target}") from exc
        quarantined_identity = (quarantined_stat.st_dev, quarantined_stat.st_ino)
        if not stat.S_ISDIR(quarantined_stat.st_mode) or quarantined_identity != expected_identity:
            try:
                _rename_without_replacing(quarantine, target)
            except OSError as exc:
                raise RuntimeError(
                    f"Refusing to delete a replaced artifact; preserved directory is at {quarantine}"
                ) from exc
            quarantine_root.rmdir()
            _fsync_directory(target.parent)
            return False

        shutil.rmtree(quarantine)
        quarantine_root.rmdir()
        _fsync_directory(target.parent)
        return True
    except BaseException:
        # Never delete a path whose identity has not been established. If
        # cleanup failed after the move, retain the private quarantine for
        # recovery rather than risking deletion of a replacement.
        if not quarantine.exists() and not quarantine.is_symlink():
            try:
                quarantine_root.rmdir()
            except OSError:
                pass
        raise


def _fsync_tree(directory: Path) -> None:
    """Persist regular files and directory entries in a completed export tree."""
    directories = [Path(directory)]
    for path in Path(directory).rglob("*"):
        entry_stat = path.lstat()
        if stat.S_ISLNK(entry_stat.st_mode):
            raise RuntimeError(f"Export durability check refuses a symlink: {path}")
        if stat.S_ISDIR(entry_stat.st_mode):
            directories.append(path)
        elif stat.S_ISREG(entry_stat.st_mode):
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            try:
                opened_stat = os.fstat(descriptor)
                if (opened_stat.st_dev, opened_stat.st_ino) != (entry_stat.st_dev, entry_stat.st_ino):
                    raise RuntimeError(f"Export file changed during durability sync: {path}")
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    for path in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        _fsync_directory(path)


@dataclass
class MutationTransaction:
    """Hold an exact pre-mutation model snapshot and durable checkpoint."""

    adapter: Any
    checkpoint_dir: Path
    stage: str = "mutation"
    active: bool = False
    committed: bool = False
    rolled_back: bool = False
    before_fingerprint: str = ""
    after_fingerprint: str | None = None
    _original_model: Any = None
    _state_snapshot: Any = None
    _published_artifacts: list[dict[str, Any]] | None = None

    @classmethod
    def begin(
        cls,
        adapter: Any,
        work_dir: str | os.PathLike[str],
        *,
        stage: str = "mutation",
        model_revision: str | None = None,
    ) -> MutationTransaction:
        model = adapter.handle.model
        root = Path(work_dir).expanduser().resolve() / "mutation_checkpoints"
        root.mkdir(parents=True, exist_ok=True)
        _fsync_directory(root.parent)
        checkpoint_id = uuid.uuid4().hex
        target = root / f"{stage}-{checkpoint_id}"
        before_fingerprint = fingerprint_model(model)
        state_snapshot = copy.deepcopy(model.state_dict())
        staging: Path | None = None
        staging_identity: tuple[int, int] | None = None
        try:
            staging = Path(tempfile.mkdtemp(prefix=f".{stage}-{checkpoint_id}.", dir=str(root)))
            staging_stat = staging.lstat()
            staging_identity = (staging_stat.st_dev, staging_stat.st_ino)
            transaction = cls(
                adapter=adapter,
                checkpoint_dir=staging,
                stage=stage,
                active=True,
                before_fingerprint=before_fingerprint,
                _original_model=model,
                _state_snapshot=state_snapshot,
                _published_artifacts=[],
            )
            manifest = {
                "schema_version": 1,
                "stage": stage,
                "status": "armed",
                "model_revision": model_revision,
                "before_fingerprint": transaction.before_fingerprint,
            }
            import torch

            with (staging / "state.pt").open("wb") as stream:
                torch.save(transaction._state_snapshot, stream)
                stream.flush()
                os.fsync(stream.fileno())
            _atomic_json(staging / "checkpoint.json", manifest)
            os.replace(staging, target)
            _fsync_directory(root)
            transaction.checkpoint_dir = target
        except BaseException as begin_error:
            # A signal can arrive immediately after the directory rename but
            # before checkpoint_dir is updated; clean only the staged inode.
            if staging is not None and staging_identity is None:
                try:
                    staging_stat = staging.lstat()
                    if stat.S_ISDIR(staging_stat.st_mode):
                        staging_identity = (staging_stat.st_dev, staging_stat.st_ino)
                except (OSError, RuntimeError) as cleanup_error:
                    begin_error.add_note(f"Checkpoint cleanup failed safely: {cleanup_error!r}")
            if staging_identity is not None:
                for candidate in (staging, target):
                    try:
                        if not _remove_owned_directory(candidate, staging_identity):
                            begin_error.add_note(
                                f"Checkpoint cleanup preserved a path with changed identity: {candidate}."
                            )
                    except (OSError, RuntimeError) as cleanup_error:
                        begin_error.add_note(f"Checkpoint cleanup failed safely: {cleanup_error!r}")
            raise
        return transaction

    def register_published_artifact(
        self,
        path: str | os.PathLike[str],
        *,
        kind: str,
        expected_identity: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Bind a newly published artifact to this active transaction.

        Registration is deliberately explicit and fail-closed: only an active
        transaction may claim an existing directory, and rollback owns removal
        of every path registered here. Callers must register immediately after
        atomic publication and before any later pipeline stage can fail.
        """
        if not self.active:
            raise RuntimeError("Cannot register an artifact on an inactive mutation transaction.")
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("Published artifact kind must be a non-empty string.")
        target = Path(os.path.abspath(os.fspath(Path(path).expanduser())))
        try:
            target_stat = target.lstat()
        except FileNotFoundError as exc:
            raise ValueError("Published artifact must be an existing, non-symlink directory.") from exc
        if not stat.S_ISDIR(target_stat.st_mode):
            raise ValueError("Published artifact must be an existing, non-symlink directory.")
        identity = (target_stat.st_dev, target_stat.st_ino)
        if expected_identity is not None and identity != expected_identity:
            raise ValueError("Published artifact changed before transaction registration.")
        resolved_target = target.resolve(strict=True)
        confirmed_stat = target.lstat()
        if (
            not stat.S_ISDIR(confirmed_stat.st_mode)
            or (confirmed_stat.st_dev, confirmed_stat.st_ino) != identity
        ):
            raise ValueError("Published artifact changed during transaction registration.")
        checkpoint = self.checkpoint_dir.resolve()
        if resolved_target == checkpoint or resolved_target.is_relative_to(checkpoint):
            raise ValueError("Published artifact cannot be inside the transaction checkpoint.")
        artifacts = self._published_artifacts
        if artifacts is None:
            raise RuntimeError("Mutation transaction artifact registry is unavailable.")
        if any(item["path"] == str(target) for item in artifacts):
            raise FileExistsError(f"Published artifact is already registered: {target}")
        record = {
            "kind": kind,
            "path": str(target),
            "device": identity[0],
            "inode": identity[1],
        }
        artifacts.append(record)
        return dict(record)

    def rollback(self, reason: str = "stage_failure") -> dict[str, Any]:
        if not self.active:
            return {
                "status": "not_active",
                "rolled_back": self.rolled_back,
                "before_fingerprint": self.before_fingerprint,
                "after_fingerprint": self.after_fingerprint,
            }
        original_model = self._original_model
        self.adapter.handle.model = original_model
        modules = getattr(self.adapter, "modules", None)
        if modules is not None and hasattr(modules, "model"):
            modules.model = original_model
        original_model.load_state_dict(self._state_snapshot, strict=True)
        restored = fingerprint_model(original_model)
        if restored != self.before_fingerprint:
            raise RuntimeError(
                "Mutation rollback fingerprint mismatch: "
                f"expected {self.before_fingerprint}, restored {restored}."
            )
        self.after_fingerprint = restored
        artifacts = list(self._published_artifacts or [])
        for artifact in artifacts:
            target = Path(artifact["path"])
            try:
                target_stat = target.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISDIR(target_stat.st_mode):
                raise RuntimeError(f"Refusing to remove non-directory transaction artifact: {target}")
            expected_identity = (artifact.get("device"), artifact.get("inode"))
            current_identity = (target_stat.st_dev, target_stat.st_ino)
            if None in expected_identity or current_identity != expected_identity:
                raise RuntimeError(f"Refusing to remove replaced transaction artifact: {target}")
            if not _remove_owned_directory(target, expected_identity):
                raise RuntimeError(f"Refusing to remove replaced transaction artifact: {target}")
        _atomic_json(
            self.checkpoint_dir / "checkpoint.json",
            {
                "schema_version": 1,
                "stage": self.stage,
                "status": "rolled_back",
                "reason": reason,
                "before_fingerprint": self.before_fingerprint,
                "restored_fingerprint": restored,
                "published_artifacts": artifacts,
            },
        )
        self.active = False
        self.rolled_back = True
        return {
            "status": "rolled_back",
            "rolled_back": True,
            "reason": reason,
            "before_fingerprint": self.before_fingerprint,
            "restored_fingerprint": restored,
            "published_artifacts": artifacts,
        }

    def commit(self) -> dict[str, Any]:
        if not self.active:
            if self.committed:
                return {"status": "committed", "after_fingerprint": self.after_fingerprint}
            raise RuntimeError("Cannot commit an inactive mutation transaction.")
        self.after_fingerprint = fingerprint_model(self.adapter.handle.model)
        if self.after_fingerprint == self.before_fingerprint:
            raise RuntimeError("Mutation transaction produced no state change; refusing to commit.")
        _atomic_json(
            self.checkpoint_dir / "checkpoint.json",
            {
                "schema_version": 1,
                "stage": self.stage,
                "status": "committed",
                "before_fingerprint": self.before_fingerprint,
                "after_fingerprint": self.after_fingerprint,
                "published_artifacts": list(self._published_artifacts or []),
            },
        )
        self.active = False
        self.committed = True
        return {
            "status": "committed",
            "before_fingerprint": self.before_fingerprint,
            "after_fingerprint": self.after_fingerprint,
            "published_artifacts": list(self._published_artifacts or []),
        }

    def _cleanup(self) -> None:
        for path in sorted(self.checkpoint_dir.rglob("*"), reverse=True):
            if path.is_file() or path.is_symlink():
                path.unlink(missing_ok=True)
            elif path.is_dir():
                path.rmdir()
        self.checkpoint_dir.rmdir()
