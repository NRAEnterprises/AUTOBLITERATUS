"""Integrity checks for AUTOBLITERATUS model export manifests."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

_MANIFEST_NAME = "autobliteratus_export.json"
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


def verify_export_manifest(model_path: str | Path) -> dict[str, Any] | None:
    """Verify every file listed in a local AUTOBLITERATUS export manifest.

    Directories without the manifest remain valid ordinary Transformers model
    directories. The manifest itself is intentionally not hashed because a
    manifest cannot contain its own stable digest.
    """
    root = Path(model_path).expanduser()
    manifest_path = root / _MANIFEST_NAME
    if not manifest_path.exists() and not manifest_path.is_symlink():
        return None
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise RuntimeError("Export integrity validation failed: manifest is not a regular file.")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Export integrity validation failed: manifest is unreadable JSON.") from exc
    if not isinstance(manifest, dict):
        raise TypeError("Export integrity validation failed: manifest root must be an object.")

    checksums = manifest.get("sha256")
    if not isinstance(checksums, dict) or not checksums:
        raise RuntimeError("Export integrity validation failed: manifest has no SHA-256 file entries.")

    resolved_root = root.resolve()
    for relative_name, expected_digest in checksums.items():
        if not isinstance(relative_name, str) or not relative_name:
            raise RuntimeError("Export integrity validation failed: artifact paths must be non-empty strings.")
        relative_path = PurePosixPath(relative_name)
        if (
            relative_path.is_absolute()
            or "\\" in relative_name
            or any(part in {"", ".", ".."} for part in relative_path.parts)
            or relative_path.as_posix() != relative_name
        ):
            raise RuntimeError(
                f"Export integrity validation failed: unsafe artifact path {relative_name!r}."
            )
        if relative_name == _MANIFEST_NAME:
            raise RuntimeError("Export integrity validation failed: manifest cannot hash itself.")
        if not isinstance(expected_digest, str) or not _SHA256_PATTERN.fullmatch(expected_digest):
            raise RuntimeError(
                f"Export integrity validation failed: invalid SHA-256 digest for {relative_name!r}."
            )

        artifact = root.joinpath(*relative_path.parts)
        current = root
        for part in relative_path.parts:
            current = current / part
            if current.is_symlink():
                raise RuntimeError(
                    f"Export integrity validation failed: symlink artifact {relative_name!r} is not allowed."
                )
        if not artifact.is_file() or not artifact.resolve().is_relative_to(resolved_root):
            raise RuntimeError(
                f"Export integrity validation failed: artifact {relative_name!r} is missing or unsafe."
            )

        digest = hashlib.sha256()
        try:
            with artifact.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError as exc:
            raise RuntimeError(
                f"Export integrity validation failed: artifact {relative_name!r} cannot be read."
            ) from exc
        if digest.hexdigest() != expected_digest:
            raise RuntimeError(
                f"Export integrity validation failed: SHA-256 mismatch for {relative_name!r}."
            )

    return manifest
