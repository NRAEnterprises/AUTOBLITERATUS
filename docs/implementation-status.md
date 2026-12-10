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

## UTER v1 deterministic evidence slice — 2026-12-07

The topic branch `build/uter-v1-deterministic-evidence-20261207` is based on synchronized `origin/main` commit `54031a16d5e11d588c2cfd442c9160993ea10bc1`. It adds a two-path scalar fixture with two fixed regimes, baseline and individual interventions, and a separately measured joint intervention. The fixture checks snapshot-scoped target IDs, disposable-copy execution, unchanged source fingerprints, exact MSE/accuracy oracles, and the interaction residual; it is a contract fixture, not a pretrained-model or arbitrary-architecture discovery benchmark.

The packaged UTER v1 Draft 2020-12 schema and runtime validator use canonical JSON plus SHA-256 record IDs (excluding generated `created_at`), reject non-finite values, check snapshot and declared-target binding, verify delta/sample/completeness consistency, and optionally require the declared assessment scope to be complete. `jsonschema>=4.18,<5` is a runtime dependency. The evidence validator does not grant mutation permission, and the mutation firewall implementation was not changed.

Validation on this branch: `PYTHONPATH=src python3 -m pytest -q tests/test_uter_joint_removal_integration.py` passed **12 tests**; scoped Ruff, direct Draft 2020-12 schema validation, Python compilation, `make version-check` (**3.0.5**), and `git diff --check` passed. An isolated PEP 517 wheel build passed; the wheel contains `autobliteratus/core/target_evidence_schema_v1.json` and declares `Requires-Dist: jsonschema <5,>=4.18`.

The full `make test` attempt did not pass: collection stopped with **22 errors and 1 skip** because the available system Python lacked `torch` and `yaml`; the existing venv in the preserved checkout lacked those and other project test dependencies as well. `make lint-all` remains blocked by an unchanged Ruff import-order issue in `tests/test_versioning.py`; the focused Ruff check for this slice passes. Do not report either repository-wide command as passing.

This is not completion of the discovery-first implementation plan or M3.1.0. Existing-evidence adapters, append-only persistence, action-scoped proposal and review handoff, policy integration, arbitrary-model qualification, and the independent authorized-modification-to-validated-export/reload/model-card continuity gate remain future work. Evidence and review do not authorize mutation; unrelated unknown evidence must not block other qualified edits.

## Verified model-export test milestone — 2026-11-29

`tests/test_model_export_complete.py` covers the standard export path, atomic
publication and fallback behavior, source/output safety, artifact validation,
tensor parity, cleanup, optional report files, and simulated Quanto wrapper
serialization. The full suite completed with **483 passed and 18 skipped**;
module-specific coverage for `src/autobliteratus/tuning/_96_model_export.py`
is **100% (215/215 statements)**. The optional Quanto tests use injected fake
modules because `optimum-quanto` is not installed in the verification
environment; this is branch coverage, not backend qualification. Remaining
backend qualification still requires a real Quanto environment. The test file
passed Ruff and Python compilation.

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
