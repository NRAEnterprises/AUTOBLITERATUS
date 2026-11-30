# Implementation status

This page is the canonical implementation-status summary. It distinguishes code that exists from capabilities that have been tested or qualified.

## Current structure

The installable package is `src/autobliteratus/`, as declared in `pyproject.toml`. Runtime toggle discovery scans Python modules directly under `src/autobliteratus/tuning/`, reads literal module-level `TOGGLE` dictionaries, and marks a toggle callable only when that module has a top-level `run` function. Root-level Python files are outside that discovery and packaging boundary.

For current counts, run `python scripts/audit_repository_state.py`. The command's static inventory is authoritative for toggle totals only; it does not certify behaviors.

## Evidence boundaries

- **Implemented code:** inspect the package source and its tests.
- **Callable registry stage:** module has the entry point accepted by static discovery.
- **Tested behavior:** must be supported by a test result tied to a specific commit and environment.
- **Backend/hardware qualification:** must have target-specific run evidence; generic placement support is not qualification.
- **Production readiness:** not established merely by tests passing, package building, or a feature appearing in the registry.

Dated status reports elsewhere in the repository contain historical snapshots with different test counts, coverage percentages, lint results, and toggle totals. Preserve those reports as history, but cite their date and commit. Do not merge their numbers into a current claim without rerunning the referenced checks.

## Current conservative posture

The project is experimental. The package provides a model-loading and transformation pipeline, evaluation/diagnostic stages, and validated export paths, but the available documentation itself identifies gaps in coverage, accelerator qualification, optional quantization backend qualification, and failure/reporting consistency. Do not claim general production readiness or universal model/backend support.

## Verified model-export test milestone — 2026-11-29

`tests/test_model_export_complete.py` covers the standard export path, atomic
publication and fallback behavior, source/output safety, artifact validation,
tensor parity, cleanup, optional report files, and simulated Quanto wrapper
serialization. The full suite completed with **466 passed and 18 skipped**;
module-specific coverage for `src/autobliteratus/tuning/_96_model_export.py`
is **83% (179/215 statements)**. The optional Quanto tests use injected fake
modules because `optimum-quanto` is not installed in the verification
environment; this is branch coverage, not backend qualification. Remaining
uncovered branches are primarily Quanto-map validation and defensive runtime
fallback paths. The test file passed Ruff and Python compilation.

## Reproduction

From the repository root:

```bash
python scripts/audit_repository_state.py
make test
make lint
make lint-all
make build
```

Record output, exact commit, platform, dependency versions, and skipped tests in `testing/`. A command not run is not a pass; an environment-skipped test is not backend qualification.
