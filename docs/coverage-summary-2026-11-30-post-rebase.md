# AUTOBLITERATUS Repository Coverage Summary — Post-Rebase

**Run date:** 2026-11-30 08:22 local session time  \
**Commit under test:** `0574973d145f852dce761424e81951e1f52ddf06` (`test: cover calibrated quantization stage`)  \
**Command:** `.venv/bin/pytest -q --cov=autobliteratus --cov-report=term-missing --cov-report=xml:coverage-repository-post-rebase.xml --cov-report=html:htmlcov-repository-post-rebase`  \
**Result:** 497 passed, 18 skipped in 60.36 seconds

## Executive result

The complete repository test suite passed after the remote rebase and push. Aggregate line coverage increased from the prior 59% baseline to 60%, primarily because the new calibrated-quantization tests exercised the previously low-coverage `_97_calibrated_quantization.py` stage.

| Metric | Prior baseline | Post-rebase result | Change |
|---|---:|---:|---:|
| Python statements measured | 9,253 | 9,253 | — |
| Statements covered | 5,430 | 5,537 | +107 |
| Statements missed | 3,823 | 3,716 | -107 |
| Aggregate line coverage | 59% | 60% | +1 percentage point |
| Tests passed | 483 | 497 | +14 |
| Tests skipped | 18 | 18 | — |
| Runtime | 54.34 seconds | 60.36 seconds | +6.02 seconds |

This is a repository-wide behavioral coverage measure. It is not a production-readiness certification, universal model-support guarantee, hardware qualification, or backend compatibility certification.

## New calibrated-quantization coverage

`tests/test_calibrated_quantization.py` adds 14 deterministic unit tests using mocked Torch/Optimum Quanto boundaries. The tests do not require GPU hardware or installation of the optional quantization extra.

| Module | Statements | Covered | Missed | Coverage |
|---|---:|---:|---:|---:|
| `_97_calibrated_quantization.py` | 116 | 116 | 0 | **100%** |
| `_96_model_export.py` | 215 | 215 | 0 | **100%** |

The new tests cover:

- JSON, JSONL, and plain-text calibration data parsing.
- Empty, missing, invalid, and non-text calibration records.
- Unsupported quantization modes.
- Calibration sample-count, sequence-length, and momentum validation.
- Missing optional Quanto dependency behavior.
- Int4 and int8 weight-only execution.
- Activation calibration and short-sequence filtering.
- Empty and incomplete quantization-map rejection.
- Requested weight-type mismatch detection.
- Calibration-file SHA-256 provenance and report/context updates.

## Latest workflow verification

The tests were run after the local branch was rebased onto remote commit `bfb25a0` and pushed as `0574973d145f852dce761424e81951e1f52ddf06`. The associated workflows completed successfully:

| Workflow | Run ID | Result |
|---|---:|---|
| Push on main | `46447842126` | Success |
| Code Quality: Push on main | `46447841722` | Success |
| pages build and deployment | `46447840241` | Success |

The workflow logs showed successful CodeQL analysis, code-quality checks, Pages build/deployment, artifact upload, and status reporting.

## Remaining highest-impact testing targets

With calibrated quantization removed from the largest callable coverage gap, the next priorities are:

| Module | Statements | Missed | Coverage | Recommended focus |
|---|---:|---:|---:|---|
| `model_inventory.py` | — | 209 | 74% | Inventory discovery failures, malformed metadata, and deterministic ordering. |
| `telemetry_spool.py` | — | 136 | 76% | Persistence, retry, truncation, corruption recovery, and concurrency boundaries. |
| `telemetry_store.py` | — | 98 | 85% | Flush, deduplication, schema validation, and failure recovery. |
| `_41_kv_cache_auto_tuning.py` | 233 | 87 | 63% | Validation, cancellation, timeout, OOM, drift, cleanup, and tokenizer restoration. |
| `quantization_compat.py` | — | 83 | 44% | Backend capability detection, unsupported dtype/device combinations, and fallbacks. |
| `pytest_plugin.py` | — | 79 | 44% | Fixture setup, plugin registration, and failure reporting. |
| `_27_architecture_detection.py` | 61 | 27 | 56% | Architecture/layout edge cases and unsupported-family handling. |
| `_87_model_card_generation_auto_tuning.py` | 29 | 20 | 31% | Required field contracts, rendering, and failure paths. |
| `_66_weight_fingerprint_auto_tuning.py` | 36 | 17 | 53% | Deterministic hashing, missing files, and malformed state. |
| `_67_reproducibility_auto_tuning.py` | 21 | 12 | 43% | Seed capture, environment differences, and replay mismatches. |
| `mutation_firewall.py` | 26 | 11 | 58% | Explicit deny, authorization, rollback, and exception paths. |

## Zero-coverage prototype modules

Many prototype tuning modules remain at 0% because they have not yet received stable executable contracts. They should be triaged by implementation maturity before tests are added. The largest zero-coverage candidates include:

- `_02_architecture_aware_capability_tuning.py` — 83 statements.
- `_04_yaml_config_auto_figured.py` — 73 statements.
- `_03_quantization_calibrated_capability_tuning.py` — 67 statements.
- `_01_post_ablation_capability_tuning.py` — 53 statements.
- `post_ablation_capability_tuning.py` — 52 statements.
- `_101_tuning_orchestrator.py` — 48 statements.
- `__main__.py` — 48 statements.
- `_12_telemetry_and_threshold_auto_tuning.py` — 41 statements.

The recommended approach is to define a deterministic input/output contract, fixture, and measurable acceptance criteria for each prototype before pursuing broad branch coverage.

## Artifacts and workspace cleanup

Fresh coverage artifacts were generated during the post-rebase run. The generated XML and prior handoff/verification artifacts were archived outside the repository at:

`/home/ubuntu/AUTOBLITERATUS-handoff-archive-2026-11-30/`

The repository working tree is clean and synchronized with `origin/main`. The historical pre-rebase report remains available at [`coverage-summary-2026-11-30.md`](coverage-summary-2026-11-30.md); this document supersedes its test-count and aggregate-coverage figures for the post-rebase state.

## Interpretation

The current repository health signal is strong at the test-suite level: all 497 collected runnable tests pass, both model export and calibrated quantization have complete module coverage, and the latest CI/CD workflows succeeded. The remaining 40% uncovered line surface is concentrated in telemetry infrastructure, KV-cache optimization, compatibility helpers, and prototype stages. Future testing should prioritize failure contracts and measurable runtime behavior rather than shallow execution of unfinished switches.
