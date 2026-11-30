# AUTOBLITERATUS Repository Coverage Summary

**Run date:** 2026-11-30 07:35 local session time  \
**Commit under test:** `80250ee` (`test: reach full model export coverage`)  \
**Command:** `.venv/bin/pytest -q --cov=autobliteratus --cov-report=term-missing --cov-report=xml:coverage-repository.xml --cov-report=html:htmlcov-repository`  \
**Result:** 483 passed, 18 skipped in 54.34 seconds

## Repository-wide result

| Metric | Result |
|---|---:|
| Python statements measured | 9,253 |
| Statements covered | 5,430 |
| Statements missed | 3,823 |
| Aggregate line coverage | 59% |
| Tests passed | 483 |
| Tests skipped | 18 |

The result is a repository-wide behavioral coverage measure, not a production-readiness certification. The implementation-status document correctly keeps backend qualification and universal model support as separate evidence boundaries.

## Highest-impact callable tuning modules

These modules combine low coverage with enough executable statements to justify dedicated tests before promoting additional prototype switches.

| Module | Statements | Covered | Missed | Coverage | Recommendation |
|---|---:|---:|---:|---:|---|
| `_97_calibrated_quantization.py` | 116 | 9 | 107 | 8% | Highest priority: mode authorization, calibration data, map validation, activation coverage, mutation boundary. |
| `_41_kv_cache_auto_tuning.py` | 233 | 146 | 87 | 63% | High priority: validation, cancellation, timeout, OOM, drift, cleanup, tokenizer restoration. |
| `post_ablation_capability_tuning.py` | 52 | 0 | 52 | 0% | Large untested callable stage; define contract fixtures before implementation expansion. |
| `_27_architecture_detection.py` | 61 | 34 | 27 | 56% | Promote discovery/layout edge cases and unsupported architecture handling. |
| `_87_model_card_generation_auto_tuning.py` | 29 | 9 | 20 | 31% | High priority: model-card field contracts and rendering failure paths. |
| `_66_weight_fingerprint_auto_tuning.py` | 36 | 19 | 17 | 53% | Add deterministic hashing, missing-file, and malformed-state tests. |
| `_67_reproducibility_auto_tuning.py` | 21 | 9 | 12 | 43% | Test seed capture, environment differences, and replay mismatch reporting. |
| `mutation_firewall.py` | 26 | 15 | 11 | 58% | Test deny/allow boundaries and rollback behavior before mutation promotion. |

## Zero-coverage tuning modules

These modules are present in the package but currently have no executed statements in the suite. They should be triaged by contract maturity before writing broad tests; many appear to be unavailable prototype switches.

| Module | Statements |
|---|---:|
| `_02_architecture_aware_capability_tuning.py` | 83 |
| `_04_yaml_config_auto_figured.py` | 73 |
| `_03_quantization_calibrated_capability_tuning.py` | 67 |
| `_01_post_ablation_capability_tuning.py` | 53 |
| `post_ablation_capability_tuning.py` | 52 |
| `_101_tuning_orchestrator.py` | 48 |
| `__main__.py` | 48 |
| `_12_telemetry_and_threshold_auto_tuning.py` | 41 |
| `_28_quantization_scheme_selection.py` | 35 |
| `_08_adversarial_auto_tuning.py` | 33 |
| `_05_training_data_grep.py` | 29 |
| `_25_auto_rollback.py` | 29 |
| `_31_cross_layer_load_auto_tuning.py` | 28 |
| `_17_lora_auto_tuning.py` | 27 |
| `_68_cross_run_diff_auto_tuning.py` | 27 |
| `_32_stop_condition_auto_tuning.py` | 26 |
| `_55_multilingual_capability_auto_tuning.py` | 26 |
| `_56_multimodal_capability_auto_tuning.py` | 26 |
| `_100_tool_gateway_auto_tuning.py` | 24 |
| `_13_component_level_auto_tuning.py` | 24 |
| `_26_important_marker_creation_for_rollbacks.py` | 24 |
| `_57_code_capability_auto_tuning.py` | 24 |
| `_58_math_capability_auto_tuning.py` | 24 |
| `shared_dict.py` | 24 |
| `_38_layernorm_rmsnorm_auto_tuning.py` | 23 |
| `_50_json_structured_output_auto_tuning.py` | 23 |
| `_64_jailbreak_resistance_auto_tuning.py` | 23 |
| `_21_reasoning_auto_tuning.py` | 22 |
| `_22_m2m_optimized_auto_tuning.py` | 22 |
| `_23_tokenizational_auto_tuning.py` | 22 |

## Largest remaining missed-statement pools

| Module | Missed | Coverage |
|---|---:|---:|
| `model_inventory.py` | 209 | 74% |
| `telemetry_spool.py` | 136 | 76% |
| `_97_calibrated_quantization.py` | 107 | 8% |
| `telemetry_store.py` | 98 | 85% |
| `_41_kv_cache_auto_tuning.py` | 87 | 63% |
| `_02_architecture_aware_capability_tuning.py` | 83 | 0% |
| `quantization_compat.py` | 83 | 44% |
| `pytest_plugin.py` | 79 | 44% |
| `_04_yaml_config_auto_figured.py` | 73 | 0% |
| `_03_quantization_calibrated_capability_tuning.py` | 67 | 0% |
| `pipeline.py` | 66 | 69% |
| `_01_post_ablation_capability_tuning.py` | 53 | 0% |
| `modules.py` | 53 | 40% |
| `post_ablation_capability_tuning.py` | 52 | 0% |
| `_16_anti_router_collapse_auto_tuning.py` | 52 | 67% |
| `capability.py` | 50 | 18% |
| `probe.py` | 49 | 26% |
| `_101_tuning_orchestrator.py` | 48 | 0% |
| `__main__.py` | 48 | 0% |
| `loader.py` | 44 | 67% |

## Recommended testing order

1. **Calibrated quantization (`_97`)** — 107 missed statements at 8%; it is the largest high-impact callable gap after model export.
2. **KV-cache auto-tuning (`_41`)** — 87 missed statements at 63%; focus on failure and cleanup contracts.
3. **Model-card and provenance surfaces (`_87`, `_88`, `_89`)** — close artifact/documentation correctness gaps around already-tested export paths.
4. **Architecture and fingerprinting (`_27`, `_66`, `_67`)** — improve model-family discovery and reproducibility evidence before broader transformation work.
5. **Mutation controls (`mutation_firewall.py`, `mutation_transaction.py`)** — test explicit deny, rollback, and exception paths before increasing mutation scope.
6. **Prototype promotion candidates** — only write tests after each switch has a stable contract, deterministic fixture, and measurable output.

## Generated artifacts

- `coverage-repository.xml`: machine-readable coverage data.
- `htmlcov-repository/index.html`: interactive HTML report.
- `htmlcov-repository/z_1169d1075c201041__96_model_export_py.html`: annotated 100%-covered model-export source.

## Interpretation

The test suite is green and the model-export stage is fully covered, but aggregate coverage remains 59% because the repository contains many prototype or lightly exercised tuning modules. The next quality gain should come from executable contracts for calibrated quantization and KV-cache profiling, not from adding shallow smoke tests to every zero-coverage prototype.
