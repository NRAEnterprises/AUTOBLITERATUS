# AUTOBLITERATUS Coverage Summary — Wave 1 and Wave 3

**Run date:** 2026-12-03  \
**Base commit:** `3a0efa1` (`fix: harden topology guard and draft recovery manifest v2`) plus the wave test files  \
**Command:** `.venv/bin/pytest -q --cov=autobliteratus --cov-report=term-missing --cov-report=xml:coverage-wave1-wave3.xml --cov-report=html:htmlcov-wave1-wave3`  \
**Result:** 599 passed, 18 skipped in 51.58 seconds  \
**Aggregate line coverage:** 68% (9,289 statements, 2,972 missed)

Measured against the same tree with the three wave test files excluded: 552 passed, 18 skipped, 62%, 3,552 statements missed. The waves therefore add 47 tests and 6 points of aggregate coverage without touching production code.

## Executive result

| Metric | Rebased baseline | After Wave 1 + Wave 3 | Change |
|---|---:|---:|---:|
| Tests passed | 552 | 599 | +47 |
| Tests skipped | 18 | 18 | — |
| Statements measured | 9,289 | 9,289 | — |
| Statements missed | 3,552 | 2,972 | -580 |
| Aggregate line coverage | 62% | 68% | +6 pp |

No production module was modified to make a test pass. Every test targets an existing contract.

## Wave 1 — low-coverage hardening

`tests/test_wave1_contracts.py`, 18 tests, all passing. Target was 70% per module.

| Module | Statements | Missed | Coverage |
|---|---:|---:|---:|
| `tuning/_16_anti_router_collapse_auto_tuning.py` | 158 | 13 | **92%** |
| `tuning/_27_architecture_detection.py` | 61 | 10 | **84%** |
| `tuning/_66_weight_fingerprint_auto_tuning.py` | 36 | 1 | **97%** |
| `tuning/_67_reproducibility_auto_tuning.py` | 21 | 0 | **100%** |
| `tuning/_87_model_card_generation_auto_tuning.py` | 29 | 0 | **100%** |
| `tuning/mutation_firewall.py` | 26 | 2 | **92%** |

## Wave 3 — zero-coverage prototype contracts

`tests/test_wave3_contracts.py` (13 tests) plus `tests/test_wave3_02_architecture_aware.py`, which adds depth on the architecture-aware stage. Every module below is at or above 73%.

| Module | Statements | Missed | Coverage |
|---|---:|---:|---:|
| `tuning/_01_post_ablation_capability_tuning.py` | 53 | 2 | **96%** |
| `tuning/_02_architecture_aware_capability_tuning.py` | 83 | 0 | **100%** |
| `tuning/_03_quantization_calibrated_capability_tuning.py` | 67 | 1 | **99%** |
| `tuning/_04_yaml_config_auto_figured.py` | 73 | 2 | **97%** |
| `tuning/post_ablation_capability_tuning.py` | 52 | 1 | **98%** |
| `tuning/_101_tuning_orchestrator.py` | 48 | 2 | **96%** |
| `tuning/__main__.py` | 48 | 13 | **73%** |
| `tuning/_12_telemetry_and_threshold_auto_tuning.py` | 41 | 4 | **90%** |
| `tuning/_28_quantization_scheme_selection.py` | 35 | 1 | **97%** |

The CLI entry point remains lowest by design: its uncovered lines are argument wiring that is exercised end to end rather than in isolation.

## Remaining modules below the 70% threshold

| Module | Coverage | Statements missed | Note |
|---|---:|---:|---|
| `tuning/_41_kv_cache_auto_tuning.py` | 63% | 87 | Largest remaining callable gap; next Wave 1 extension |
| `quantization_compat.py` | 44% | 83 | Compatibility branches around optional backends |
| `observability/pytest_plugin.py` | 44% | 79 | Plugin hooks only run under specific invocation modes |
| `tuning/_103_pipeline_entry.py` | 0% | 8 | Needs an end-to-end pipeline fixture |
| `tuning/shared_dict.py` | 0% | 24 | Small utility, untested |

Upstream commits since the previous baseline lifted `core/model_inventory.py` to 84% and `observability/telemetry_spool.py` to 90%, so both leave this list.

## Interpretation limits

This is behavioral line coverage of the Python package. It is not a production-readiness certification, a GPU or hardware qualification, a universal model-support guarantee, or a backend-parity certification for the prototype switches still in promotion.
