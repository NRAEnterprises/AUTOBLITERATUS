#!/usr/bin/env python3
"""Validate or update the AUTOBLITERATUS package version.

Canonical application version sources are pyproject.toml and the three Python
package __init__.py files. The private UI package has an independent version
and is intentionally not changed by this script.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
PYTHON_VERSION_FILES = (
    ROOT / "src/autobliteratus/__init__.py",
    ROOT / "src/autobliteratus/core/__init__.py",
    ROOT / "src/autobliteratus/tuning/__init__.py",
)
SEMVER = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
PYPROJECT_VERSION = re.compile(r'(?m)^(version\s*=\s*["\'])([^"\']+)(["\'])$')
PYTHON_VERSION = re.compile(r'(?m)^(__version__\s*=\s*["\'])([^"\']+)(["\'])$')


def parse_version(value: str) -> tuple[int, int, int]:
    match = SEMVER.fullmatch(value)
    if not match:
        raise ValueError(f"invalid semantic version: {value!r}")
    return tuple(int(part) for part in match.groups())  # type: ignore[return-value]


def read_versions() -> dict[Path, str]:
    versions: dict[Path, str] = {}
    match = PYPROJECT_VERSION.search(PYPROJECT.read_text(encoding="utf-8"))
    if not match:
        raise ValueError(f"no project version found in {PYPROJECT}")
    versions[PYPROJECT] = match.group(2)
    for path in PYTHON_VERSION_FILES:
        match = PYTHON_VERSION.search(path.read_text(encoding="utf-8"))
        if not match:
            raise ValueError(f"no package version found in {path}")
        versions[path] = match.group(2)
    return versions


def check_consistent() -> str:
    versions = read_versions()
    for path, value in versions.items():
        parse_version(value)
    unique = set(versions.values())
    if len(unique) != 1:
        def display_path(path: Path) -> str:
            try:
                return str(path.relative_to(ROOT))
            except ValueError:
                return str(path)

        details = ", ".join(f"{display_path(path)}={value}" for path, value in versions.items())
        raise ValueError(f"version declarations disagree: {details}")
    return unique.pop()


def next_version(current: str, part: str) -> str:
    major, minor, patch = parse_version(current)
    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    if part == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError(f"unsupported increment part: {part}")


def write_version(version: str) -> None:
    parse_version(version)
    project_text = PYPROJECT.read_text(encoding="utf-8")
    project_text, count = PYPROJECT_VERSION.subn(rf"\g<1>{version}\g<3>", project_text, count=1)
    if count != 1:
        raise ValueError(f"could not update {PYPROJECT}")
    PYPROJECT.write_text(project_text, encoding="utf-8")
    for path in PYTHON_VERSION_FILES:
        text = path.read_text(encoding="utf-8")
        updated, count = PYTHON_VERSION.subn(rf"\g<1>{version}\g<3>", text, count=1)
        if count != 1:
            raise ValueError(f"could not update {path}")
        path.write_text(updated, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="verify all canonical declarations match")
    mode.add_argument("--set", dest="set_version", metavar="VERSION", help="set all canonical declarations")
    mode.add_argument("--part", choices=("major", "minor", "patch"), help="increment the current version")
    args = parser.parse_args(argv)
    try:
        current = check_consistent() if args.check or args.part else None
        if args.check:
            print(f"version consistent: {current}")
            return 0
        version = args.set_version if args.set_version else next_version(current, args.part)
        if args.set_version:
            parse_version(version)
        write_version(version)
        print(f"version updated: {current or 'inconsistent'} -> {version}")
        return 0
    except (OSError, ValueError) as exc:
        print(f"version check failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
