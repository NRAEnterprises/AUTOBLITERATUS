from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from autobliteratus.core.artifact_integrity import verify_export_manifest


def _write_manifest(root: Path, hashes: dict[str, str]) -> None:
    (root / "autobliteratus_export.json").write_text(
        json.dumps({"sha256": hashes}),
        encoding="utf-8",
    )


def test_unmanifested_local_model_directory_remains_supported(tmp_path: Path) -> None:
    assert verify_export_manifest(tmp_path) is None


def test_verifier_accepts_matching_artifact_digest(tmp_path: Path) -> None:
    artifact = tmp_path / "nested" / "config.json"
    artifact.parent.mkdir()
    artifact.write_text("{}", encoding="utf-8")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    _write_manifest(tmp_path, {"nested/config.json": digest})

    verified = verify_export_manifest(tmp_path)

    assert verified == {"sha256": {"nested/config.json": digest}}


@pytest.mark.parametrize("artifact_path", ["../outside.json", "/tmp/outside.json", "nested\\outside.json"])
def test_verifier_rejects_unsafe_manifest_paths(tmp_path: Path, artifact_path: str) -> None:
    _write_manifest(tmp_path, {artifact_path: "0" * 64})

    with pytest.raises(RuntimeError, match="unsafe artifact path"):
        verify_export_manifest(tmp_path)


def test_verifier_rejects_missing_manifested_artifact(tmp_path: Path) -> None:
    _write_manifest(tmp_path, {"missing.safetensors": "0" * 64})

    with pytest.raises(RuntimeError, match="is missing or unsafe"):
        verify_export_manifest(tmp_path)


def test_verifier_rejects_manifest_without_hash_entries(tmp_path: Path) -> None:
    _write_manifest(tmp_path, {})

    with pytest.raises(RuntimeError, match="no SHA-256 file entries"):
        verify_export_manifest(tmp_path)
