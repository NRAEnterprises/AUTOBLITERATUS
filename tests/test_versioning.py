from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "bump_version.py"
SPEC = importlib.util.spec_from_file_location("autobliteratus_bump_version", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
VERSIONING = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERSIONING)


def test_current_canonical_version_is_consistent() -> None:
    assert VERSIONING.check_consistent() == "3.0.5"


def test_next_version_increments_each_semver_part() -> None:
    assert VERSIONING.next_version("3.0.5", "patch") == "3.0.6"
    assert VERSIONING.next_version("3.0.5", "minor") == "3.1.0"
    assert VERSIONING.next_version("3.0.5", "major") == "4.0.0"


@pytest.mark.parametrize("value", ["", "v3.0.5", "3.0", "3.0.5.1", "03.0.5", "3.-1.0"])
def test_invalid_versions_are_rejected(value: str) -> None:
    with pytest.raises(ValueError, match="invalid semantic version"):
        VERSIONING.parse_version(value)


def test_inconsistent_declarations_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pyproject = tmp_path / "pyproject.toml"
    package_files = tuple(tmp_path / f"package_{index}.py" for index in range(3))
    pyproject.write_text('version = "3.0.5"\n', encoding="utf-8")
    for path in package_files:
        path.write_text('__version__ = "3.0.4"\n', encoding="utf-8")

    monkeypatch.setattr(VERSIONING, "PYPROJECT", pyproject)
    monkeypatch.setattr(VERSIONING, "PYTHON_VERSION_FILES", package_files)

    with pytest.raises(ValueError, match="version declarations disagree"):
        VERSIONING.check_consistent()


def test_unsupported_increment_part_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported increment part"):
        VERSIONING.next_version("3.0.5", "release")
