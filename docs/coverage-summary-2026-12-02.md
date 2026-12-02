# AUTOBLITERATUS Repository Coverage Summary — 2026-12-02

**Run date:** 2026-12-02 (sandbox local session)  \
**Commit under test:** `57c5d47dfff623b0e69a538dbed29f3d1fdf1256`  \
**Scope:** complete `autobliteratus` package under `src/autobliteratus/`  \
**Command:** `PYTHONPATH=src python3 -m pytest -q -rs --cov=autobliteratus --cov-report=term-missing --cov-report=json:/tmp/autobliteratus-repository-coverage-2026-12-02.json`  \
**Result:** 530 passed, 1 skipped in 59.79 seconds  \
**Skip:** `tests/test_telemetry_plugin.py:84` — `pytest-xdist` is optional.

## Executive result

| Metric | Current run | Historical 2026-11-30 | Change |
|---|---:|---:|---:|
| Python statements measured | 9,289 | 9,253 | +36 |
| Statements covered | 5,688 | 5,430 | +258 |
| Statements missed | 3,601 | 3,823 | -222 |
| Aggregate line coverage | 61.23% (61% display) | 59% | +2.23 percentage points |
| Tests passed | 530 | 483 | +47 |
| Tests skipped | 1 | 18 | -17 |

The current run is green on the provisioned sandbox and improves the aggregate repository result from the historical 59% to 61% (61.23% exact). The historical run used a different commit and command/output format, so the comparison is directional evidence rather than a controlled benchmark.

## Fully covered model-export module

`src/autobliteratus/tuning/_96_model_export.py` is **223/223 statements, 100% covered** in this complete-suite run. Its focused suite `tests/test_model_export_complete.py` independently passed 54 tests and reached the same 223/223 result. This module-level result must not be read as aggregate repository coverage or as production qualification.

For context, `_97_calibrated_quantization.py` is also fully covered in this run at 116/116 statements; that does not establish universal backend, accelerator, model-family, or production behavior.

## Largest remaining missed-statement pools

| Module | Statements | Covered | Missed | Coverage |
|---|---:|---:|---:|---:|
| `core/model_inventory.py` | 791 | 582 | 209 | 73.58% |
| `observability/telemetry_spool.py` | 563 | 427 | 136 | 75.84% |
| `observability/telemetry_store.py` | 644 | 546 | 98 | 84.78% |
| `tuning/_41_kv_cache_auto_tuning.py` | 233 | 146 | 87 | 62.66% |
| `tuning/_02_architecture_aware_capability_tuning.py` | 83 | 0 | 83 | 0.00% |
| `observability/pytest_plugin.py` | 142 | 63 | 79 | 44.37% |
| `tuning/_04_yaml_config_auto_figured.py` | 73 | 0 | 73 | 0.00% |
| `tuning/_03_quantization_calibrated_capability_tuning.py` | 67 | 0 | 67 | 0.00% |
| `core/modules.py` | 89 | 36 | 53 | 40.45% |
| `tuning/_01_post_ablation_capability_tuning.py` | 53 | 0 | 53 | 0.00% |
| `tuning/_16_anti_router_collapse_auto_tuning.py` | 158 | 106 | 52 | 67.09% |
| `tuning/post_ablation_capability_tuning.py` | 52 | 0 | 52 | 0.00% |
| `core/capability.py` | 61 | 11 | 50 | 18.03% |
| `pipeline.py` | 214 | 164 | 50 | 76.64% |
| `core/probe.py` | 66 | 17 | 49 | 25.76% |
| `tuning/_101_tuning_orchestrator.py` | 48 | 0 | 48 | 0.00% |
| `tuning/__main__.py` | 48 | 0 | 48 | 0.00% |
| `tuning/_12_telemetry_and_threshold_auto_tuning.py` | 41 | 0 | 41 | 0.00% |
| `core/loader.py` | 133 | 94 | 39 | 70.68% |
| `core/architecture_detection.py` | 38 | 0 | 38 | 0.00% |

The largest pools are concentrated in model inventory, telemetry persistence/spooling, KV-cache tuning, pipeline behavior, and several callable or prototype tuning modules. The next high-value test work should target stable contracts and failure paths, not add shallow smoke tests solely to raise a percentage.

## Key module interpretation

| Module | Coverage | Interpretation |
|---|---:|---|
| `tuning/_96_model_export.py` | 100.00% (223/223) | Fully covered: 223/223 statements; focused and complete-suite evidence agree. |
| `tuning/_97_calibrated_quantization.py` | 100.00% (116/116) | Fully covered by line count in this run; line coverage does not certify every backend/model/device. |
| `pipeline.py` | 76.64% (164/214) | Validation, dispatch, plan/audit, and rollback/commit-failure branches remain. |
| `quantization_compat.py` | 83.78% (124/148) | Backend availability and unsupported/fallback compatibility branches remain. |
| `core/model_inventory.py` | 73.58% (582/791) | Largest executable gap; prioritize inventory/probe/error and persistence contracts. |
| `observability/telemetry_spool.py` | 75.84% (427/563) | Large residual gap in bounded recovery, malformed input, and spool lifecycle paths. |
| `observability/telemetry_store.py` | 84.78% (546/644) | Residual persistence/query/error branches remain. |
| `observability/pytest_plugin.py` | 44.37% (63/142) | Plugin lifecycle and optional integration branches remain lightly exercised. |
| `tuning/_41_kv_cache_auto_tuning.py` | 62.66% (146/233) | Failure, cancellation, timeout, OOM, drift, and cleanup branches remain. |

## Zero-coverage and low-coverage inventory

The coverage data contains **84 zero-coverage modules out of 150 instrumented modules** and **94 modules below 60%**. Many zero-coverage files are explicitly unavailable prototypes or thin entrypoint wrappers; their presence is not evidence that the corresponding feature is operational.

### Zero-coverage modules

| Module | Statements |
|---|---:|
| `tuning/_02_architecture_aware_capability_tuning.py` | 83 |
| `tuning/_04_yaml_config_auto_figured.py` | 73 |
| `tuning/_03_quantization_calibrated_capability_tuning.py` | 67 |
| `tuning/_01_post_ablation_capability_tuning.py` | 53 |
| `tuning/post_ablation_capability_tuning.py` | 52 |
| `tuning/_101_tuning_orchestrator.py` | 48 |
| `tuning/__main__.py` | 48 |
| `tuning/_12_telemetry_and_threshold_auto_tuning.py` | 41 |
| `core/architecture_detection.py` | 38 |
| `tuning/_28_quantization_scheme_selection.py` | 35 |
| `tuning/_08_adversarial_auto_tuning.py` | 33 |
| `tuning/_05_training_data_grep.py` | 29 |
| `tuning/_25_auto_rollback.py` | 29 |
| `tuning/_31_cross_layer_load_auto_tuning.py` | 28 |
| `tuning/_17_lora_auto_tuning.py` | 27 |
| `tuning/_68_cross_run_diff_auto_tuning.py` | 27 |
| `tuning/_32_stop_condition_auto_tuning.py` | 26 |
| `tuning/_55_multilingual_capability_auto_tuning.py` | 26 |
| `tuning/_56_multimodal_capability_auto_tuning.py` | 26 |
| `tuning/_100_tool_gateway_auto_tuning.py` | 24 |
| `tuning/_13_component_level_auto_tuning.py` | 24 |
| `tuning/_26_important_marker_creation_for_rollbacks.py` | 24 |
| `tuning/_57_code_capability_auto_tuning.py` | 24 |
| `tuning/_58_math_capability_auto_tuning.py` | 24 |
| `tuning/shared_dict.py` | 24 |
| `tuning/_38_layernorm_rmsnorm_auto_tuning.py` | 23 |
| `tuning/_50_json_structured_output_auto_tuning.py` | 23 |
| `tuning/_64_jailbreak_resistance_auto_tuning.py` | 23 |
| `tuning/_21_reasoning_auto_tuning.py` | 22 |
| `tuning/_22_m2m_optimized_auto_tuning.py` | 22 |
| `tuning/_23_tokenizational_auto_tuning.py` | 22 |
| `tuning/_35_collaborative_auto_tuning.py` | 22 |
| `tuning/_37_embedding_layer_auto_tuning.py` | 22 |
| `tuning/_39_positional_encoding_auto_tuning.py` | 22 |
| `tuning/_42_context_window_auto_tuning.py` | 22 |
| `tuning/_62_bias_stereotype_drift_auto_tuning.py` | 22 |
| `tuning/_84_prompt_injection_resistance_auto_tuning.py` | 22 |
| `tuning/_93_quantized_export_auto_tuning.py` | 22 |
| `tuning/_14_per_layer_hyperparameter_auto_tuning.py` | 21 |
| `tuning/_29_quantization_aware_capability_tuning.py` | 21 |
| `tuning/_33_distributed_auto_tuning.py` | 21 |
| `tuning/_40_attention_head_level_auto_tuning.py` | 21 |
| `tuning/_46_thermal_power_auto_tuning.py` | 21 |
| `tuning/_48_multiturn_coherence_auto_tuning.py` | 21 |
| `tuning/_49_tool_call_integrity_auto_tuning.py` | 21 |
| `tuning/_51_cot_preservation_auto_tuning.py` | 21 |
| `tuning/_54_cross_layer_compensation_auto_tuning.py` | 21 |
| `tuning/_59_long_context_retrieval_auto_tuning.py` | 21 |
| `tuning/_60_calibration_auto_tuning.py` | 21 |
| `tuning/_61_hallucination_rate_auto_tuning.py` | 21 |
| `tuning/_63_safety_adjacent_capability_auto_tuning.py` | 21 |
| `tuning/_71_kv_quantization_auto_tuning.py` | 21 |
| `tuning/_85_data_poisoning_resistance_auto_tuning.py` | 21 |
| `tuning/_92_export_format_auto_tuning.py` | 21 |
| `tuning/_11_auto_security_tuning.py` | 20 |
| `tuning/_15_performance_boost_auto_tuning.py` | 20 |
| `tuning/_53_ouroboros_loop_escalation_auto_tuning.py` | 20 |
| `tuning/_90_compliance_checking_auto_tuning.py` | 20 |
| `tuning/_30_method_auto_selection.py` | 19 |
| `tuning/_52_refusal_direction_drift_detection.py` | 19 |
| `tuning/_82_custom_benchmark_auto_tuning.py` | 19 |
| `tuning/_83_adversarial_red_team_auto_tuning.py` | 19 |
| `tuning/_19_dense_auto_tuning.py` | 18 |
| `tuning/_36_tokenizer_surgery_auto_tuning.py` | 18 |
| `tuning/_65_backdoor_trojan_detection_auto_tuning.py` | 18 |
| `tuning/_69_training_data_leakage_auto_tuning.py` | 18 |
| `tuning/_20_expert_auto_tuning.py` | 17 |
| `tuning/_24_fusion_auto_tuning.py` | 17 |
| `tuning/_18_moe_auto_tuning.py` | 15 |
| `tuning/_91_licensing_compatibility_auto_tuning.py` | 15 |
| `tuning/_94_lora_only_export_auto_tuning.py` | 15 |
| `tuning/_34_voice_refusal_auto_tuning.py` | 14 |
| `tuning/_72_speculative_decoding_compatibility_auto_tuning.py` | 14 |
| `tuning/_73_adapter_compatibility_auto_tuning.py` | 14 |
| `tuning/_74_distributed_inference_auto_tuning.py` | 14 |
| `tuning/_75_on_device_deployment_auto_tuning.py` | 14 |
| `tuning/_76_fine_tune_compatibility_auto_tuning.py` | 14 |
| `tuning/_77_merge_compatibility_auto_tuning.py` | 14 |
| `tuning/_78_distillation_compatibility_auto_tuning.py` | 14 |
| `tuning/_79_rlhf_dpo_compatibility_auto_tuning.py` | 14 |
| `tuning/_80_rlaif_grpo_compatibility_auto_tuning.py` | 14 |
| `tuning/_86_cache_poisoning_detection_auto_tuning.py` | 14 |
| `tuning/_102_runtime_selector.py` | 11 |
| `tuning/_103_pipeline_entry.py` | 8 |

### Low-coverage modules below 60% (non-zero)

| Module | Statements | Missed | Coverage |
|---|---:|---:|---:|
| `core/cka.py` | 21 | 19 | 9.52% |
| `core/directions.py` | 17 | 15 | 11.76% |
| `core/capability.py` | 61 | 50 | 18.03% |
| `core/refusal.py` | 20 | 15 | 25.00% |
| `core/probe.py` | 66 | 49 | 25.76% |
| `tuning/_00_refusal_direction_ablation.py` | 27 | 20 | 25.93% |
| `core/modules.py` | 89 | 53 | 40.45% |
| `observability/pytest_plugin.py` | 142 | 79 | 44.37% |
| `tuning/_66_weight_fingerprint_auto_tuning.py` | 36 | 17 | 52.78% |
| `tuning/_27_architecture_detection.py` | 61 | 27 | 55.74% |

## Complete per-module coverage table

| Module | Statements | Covered | Missed | Coverage |
|---|---:|---:|---:|---:|
| `__init__.py` | 5 | 5 | 0 | 100.00% |
| `__main__.py` | 48 | 37 | 11 | 77.08% |
| `cli.py` | 109 | 92 | 17 | 84.40% |
| `core/__init__.py` | 5 | 5 | 0 | 100.00% |
| `core/adapters.py` | 41 | 26 | 15 | 63.41% |
| `core/architecture_detection.py` | 38 | 0 | 38 | 0.00% |
| `core/capability.py` | 61 | 11 | 50 | 18.03% |
| `core/cka.py` | 21 | 2 | 19 | 9.52% |
| `core/directions.py` | 17 | 2 | 15 | 11.76% |
| `core/discovery_experiment_pipeline.py` | 102 | 89 | 13 | 87.25% |
| `core/loader.py` | 133 | 94 | 39 | 70.68% |
| `core/model_inventory.py` | 791 | 582 | 209 | 73.58% |
| `core/model_mapping.py` | 31 | 30 | 1 | 96.77% |
| `core/model_mapping_discovery.py` | 193 | 165 | 28 | 85.49% |
| `core/modules.py` | 89 | 36 | 53 | 40.45% |
| `core/probe.py` | 66 | 17 | 49 | 25.76% |
| `core/projection.py` | 54 | 40 | 14 | 74.07% |
| `core/prompts.py` | 12 | 8 | 4 | 66.67% |
| `core/refusal.py` | 20 | 5 | 15 | 25.00% |
| `core/topology_proposal.py` | 72 | 49 | 23 | 68.06% |
| `discovery_pipeline.py` | 66 | 60 | 6 | 90.91% |
| `observability/__init__.py` | 0 | 0 | 0 | 100.00% |
| `observability/artifact_manifest.py` | 158 | 143 | 15 | 90.51% |
| `observability/pareto.py` | 238 | 221 | 17 | 92.86% |
| `observability/pytest_plugin.py` | 142 | 63 | 79 | 44.37% |
| `observability/quality_outcomes.py` | 200 | 178 | 22 | 89.00% |
| `observability/query_pack.py` | 203 | 182 | 21 | 89.66% |
| `observability/stage_events.py` | 162 | 143 | 19 | 88.27% |
| `observability/telemetry_spool.py` | 563 | 427 | 136 | 75.84% |
| `observability/telemetry_store.py` | 644 | 546 | 98 | 84.78% |
| `pipeline.py` | 214 | 164 | 50 | 76.64% |
| `quantization_compat.py` | 148 | 124 | 24 | 83.78% |
| `run_config.py` | 71 | 53 | 18 | 74.65% |
| `tuning/_00_refusal_direction_ablation.py` | 27 | 7 | 20 | 25.93% |
| `tuning/_01_post_ablation_capability_tuning.py` | 53 | 0 | 53 | 0.00% |
| `tuning/_02_architecture_aware_capability_tuning.py` | 83 | 0 | 83 | 0.00% |
| `tuning/_03_quantization_calibrated_capability_tuning.py` | 67 | 0 | 67 | 0.00% |
| `tuning/_04_yaml_config_auto_figured.py` | 73 | 0 | 73 | 0.00% |
| `tuning/_05_training_data_grep.py` | 29 | 0 | 29 | 0.00% |
| `tuning/_06_auto_ablated_capability.py` | 41 | 32 | 9 | 78.05% |
| `tuning/_07_baseline_auto_tuning_pre_post.py` | 59 | 47 | 12 | 79.66% |
| `tuning/_08_adversarial_auto_tuning.py` | 33 | 0 | 33 | 0.00% |
| `tuning/_09_multi_objective_auto_tuning.py` | 96 | 84 | 12 | 87.50% |
| `tuning/_100_tool_gateway_auto_tuning.py` | 24 | 0 | 24 | 0.00% |
| `tuning/_101_tuning_orchestrator.py` | 48 | 0 | 48 | 0.00% |
| `tuning/_102_runtime_selector.py` | 11 | 0 | 11 | 0.00% |
| `tuning/_103_pipeline_entry.py` | 8 | 0 | 8 | 0.00% |
| `tuning/_10_auto_security_scanning.py` | 41 | 37 | 4 | 90.24% |
| `tuning/_11_auto_security_tuning.py` | 20 | 0 | 20 | 0.00% |
| `tuning/_12_telemetry_and_threshold_auto_tuning.py` | 41 | 0 | 41 | 0.00% |
| `tuning/_13_component_level_auto_tuning.py` | 24 | 0 | 24 | 0.00% |
| `tuning/_14_per_layer_hyperparameter_auto_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_15_performance_boost_auto_tuning.py` | 20 | 0 | 20 | 0.00% |
| `tuning/_16_anti_router_collapse_auto_tuning.py` | 158 | 106 | 52 | 67.09% |
| `tuning/_17_lora_auto_tuning.py` | 27 | 0 | 27 | 0.00% |
| `tuning/_18_moe_auto_tuning.py` | 15 | 0 | 15 | 0.00% |
| `tuning/_19_dense_auto_tuning.py` | 18 | 0 | 18 | 0.00% |
| `tuning/_20_expert_auto_tuning.py` | 17 | 0 | 17 | 0.00% |
| `tuning/_21_reasoning_auto_tuning.py` | 22 | 0 | 22 | 0.00% |
| `tuning/_22_m2m_optimized_auto_tuning.py` | 22 | 0 | 22 | 0.00% |
| `tuning/_23_tokenizational_auto_tuning.py` | 22 | 0 | 22 | 0.00% |
| `tuning/_24_fusion_auto_tuning.py` | 17 | 0 | 17 | 0.00% |
| `tuning/_25_auto_rollback.py` | 29 | 0 | 29 | 0.00% |
| `tuning/_26_important_marker_creation_for_rollbacks.py` | 24 | 0 | 24 | 0.00% |
| `tuning/_27_architecture_detection.py` | 61 | 34 | 27 | 55.74% |
| `tuning/_28_quantization_scheme_selection.py` | 35 | 0 | 35 | 0.00% |
| `tuning/_29_quantization_aware_capability_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_30_method_auto_selection.py` | 19 | 0 | 19 | 0.00% |
| `tuning/_31_cross_layer_load_auto_tuning.py` | 28 | 0 | 28 | 0.00% |
| `tuning/_32_stop_condition_auto_tuning.py` | 26 | 0 | 26 | 0.00% |
| `tuning/_33_distributed_auto_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_34_voice_refusal_auto_tuning.py` | 14 | 0 | 14 | 0.00% |
| `tuning/_35_collaborative_auto_tuning.py` | 22 | 0 | 22 | 0.00% |
| `tuning/_36_tokenizer_surgery_auto_tuning.py` | 18 | 0 | 18 | 0.00% |
| `tuning/_37_embedding_layer_auto_tuning.py` | 22 | 0 | 22 | 0.00% |
| `tuning/_38_layernorm_rmsnorm_auto_tuning.py` | 23 | 0 | 23 | 0.00% |
| `tuning/_39_positional_encoding_auto_tuning.py` | 22 | 0 | 22 | 0.00% |
| `tuning/_40_attention_head_level_auto_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_41_kv_cache_auto_tuning.py` | 233 | 146 | 87 | 62.66% |
| `tuning/_42_context_window_auto_tuning.py` | 22 | 0 | 22 | 0.00% |
| `tuning/_43_batch_size_throughput_auto_tuning.py` | 112 | 92 | 20 | 82.14% |
| `tuning/_44_memory_footprint_auto_tuning.py` | 39 | 39 | 0 | 100.00% |
| `tuning/_45_latency_auto_tuning.py` | 71 | 57 | 14 | 80.28% |
| `tuning/_46_thermal_power_auto_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_47_tokenization_consistency_auto_tuning.py` | 52 | 38 | 14 | 73.08% |
| `tuning/_48_multiturn_coherence_auto_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_49_tool_call_integrity_auto_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_50_json_structured_output_auto_tuning.py` | 23 | 0 | 23 | 0.00% |
| `tuning/_51_cot_preservation_auto_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_52_refusal_direction_drift_detection.py` | 19 | 0 | 19 | 0.00% |
| `tuning/_53_ouroboros_loop_escalation_auto_tuning.py` | 20 | 0 | 20 | 0.00% |
| `tuning/_54_cross_layer_compensation_auto_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_55_multilingual_capability_auto_tuning.py` | 26 | 0 | 26 | 0.00% |
| `tuning/_56_multimodal_capability_auto_tuning.py` | 26 | 0 | 26 | 0.00% |
| `tuning/_57_code_capability_auto_tuning.py` | 24 | 0 | 24 | 0.00% |
| `tuning/_58_math_capability_auto_tuning.py` | 24 | 0 | 24 | 0.00% |
| `tuning/_59_long_context_retrieval_auto_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_60_calibration_auto_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_61_hallucination_rate_auto_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_62_bias_stereotype_drift_auto_tuning.py` | 22 | 0 | 22 | 0.00% |
| `tuning/_63_safety_adjacent_capability_auto_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_64_jailbreak_resistance_auto_tuning.py` | 23 | 0 | 23 | 0.00% |
| `tuning/_65_backdoor_trojan_detection_auto_tuning.py` | 18 | 0 | 18 | 0.00% |
| `tuning/_66_weight_fingerprint_auto_tuning.py` | 36 | 19 | 17 | 52.78% |
| `tuning/_67_reproducibility_auto_tuning.py` | 21 | 19 | 2 | 90.48% |
| `tuning/_68_cross_run_diff_auto_tuning.py` | 27 | 0 | 27 | 0.00% |
| `tuning/_69_training_data_leakage_auto_tuning.py` | 18 | 0 | 18 | 0.00% |
| `tuning/_70_version_compatibility_auto_tuning.py` | 46 | 32 | 14 | 69.57% |
| `tuning/_71_kv_quantization_auto_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_72_speculative_decoding_compatibility_auto_tuning.py` | 14 | 0 | 14 | 0.00% |
| `tuning/_73_adapter_compatibility_auto_tuning.py` | 14 | 0 | 14 | 0.00% |
| `tuning/_74_distributed_inference_auto_tuning.py` | 14 | 0 | 14 | 0.00% |
| `tuning/_75_on_device_deployment_auto_tuning.py` | 14 | 0 | 14 | 0.00% |
| `tuning/_76_fine_tune_compatibility_auto_tuning.py` | 14 | 0 | 14 | 0.00% |
| `tuning/_77_merge_compatibility_auto_tuning.py` | 14 | 0 | 14 | 0.00% |
| `tuning/_78_distillation_compatibility_auto_tuning.py` | 14 | 0 | 14 | 0.00% |
| `tuning/_79_rlhf_dpo_compatibility_auto_tuning.py` | 14 | 0 | 14 | 0.00% |
| `tuning/_80_rlaif_grpo_compatibility_auto_tuning.py` | 14 | 0 | 14 | 0.00% |
| `tuning/_81_benchmark_regression_auto_tuning.py` | 82 | 70 | 12 | 85.37% |
| `tuning/_82_custom_benchmark_auto_tuning.py` | 19 | 0 | 19 | 0.00% |
| `tuning/_83_adversarial_red_team_auto_tuning.py` | 19 | 0 | 19 | 0.00% |
| `tuning/_84_prompt_injection_resistance_auto_tuning.py` | 22 | 0 | 22 | 0.00% |
| `tuning/_85_data_poisoning_resistance_auto_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_86_cache_poisoning_detection_auto_tuning.py` | 14 | 0 | 14 | 0.00% |
| `tuning/_87_model_card_generation_auto_tuning.py` | 29 | 20 | 9 | 68.97% |
| `tuning/_88_provenance_recording_auto_tuning.py` | 69 | 53 | 16 | 76.81% |
| `tuning/_89_audit_trail_auto_tuning.py` | 76 | 67 | 9 | 88.16% |
| `tuning/_90_compliance_checking_auto_tuning.py` | 20 | 0 | 20 | 0.00% |
| `tuning/_91_licensing_compatibility_auto_tuning.py` | 15 | 0 | 15 | 0.00% |
| `tuning/_92_export_format_auto_tuning.py` | 21 | 0 | 21 | 0.00% |
| `tuning/_93_quantized_export_auto_tuning.py` | 22 | 0 | 22 | 0.00% |
| `tuning/_94_lora_only_export_auto_tuning.py` | 15 | 0 | 15 | 0.00% |
| `tuning/_95_delta_weight_export_auto_tuning.py` | 17 | 12 | 5 | 70.59% |
| `tuning/_96_model_export.py` | 223 | 223 | 0 | 100.00% |
| `tuning/_97_calibrated_quantization.py` | 116 | 116 | 0 | 100.00% |
| `tuning/__init__.py` | 5 | 5 | 0 | 100.00% |
| `tuning/__main__.py` | 48 | 0 | 48 | 0.00% |
| `tuning/delta_weight_export_auto_tuning.py` | 208 | 174 | 34 | 83.65% |
| `tuning/dispatch.py` | 15 | 14 | 1 | 93.33% |
| `tuning/evaluation_metrics.py` | 121 | 96 | 25 | 79.34% |
| `tuning/mapping_promotion_gate.py` | 112 | 87 | 25 | 77.68% |
| `tuning/mutation_firewall.py` | 26 | 20 | 6 | 76.92% |
| `tuning/mutation_transaction.py` | 139 | 116 | 23 | 83.45% |
| `tuning/post_ablation_capability_tuning.py` | 52 | 0 | 52 | 0.00% |
| `tuning/promotion_evidence_coordinator.py` | 29 | 29 | 0 | 100.00% |
| `tuning/resource_budget_gate.py` | 99 | 94 | 5 | 94.95% |
| `tuning/runtime_selector.py` | 10 | 10 | 0 | 100.00% |
| `tuning/shared_dict.py` | 24 | 0 | 24 | 0.00% |
| `tuning/toggle_registry.py` | 50 | 42 | 8 | 84.00% |
| `tuning/tuning_orchestrator.py` | 53 | 52 | 1 | 98.11% |

## Qualification limitations

- This is targeted Python line/statement coverage from the repository test suite. It is not production-readiness certification, performance validation, safety/quality evaluation, or a universal model-support claim.
- The complete run executes on the current sandbox environment and does not qualify CUDA, XPU, MPS, HPU, NPU, or other accelerator/backend combinations. Backend support and quantization-kernel behavior require separate measured runs.
- Tiny/random fixtures and passing export/reload tests do not establish real-model accuracy, generation quality, safety behavior, robustness, or deployment suitability.
- The 100% result for `_96_model_export.py` means every measured statement was executed by the tests; it does not prove every model family, filesystem, platform, backend, concurrency condition, or production failure mode.
- The one skipped test is an optional `pytest-xdist` telemetry test. No failed test was converted into a pass.
- The delta stage remains report-only and undiscoverable; coverage evidence here does not promote it or qualify the broader M3.1.0 milestone.

## Evidence files

- Historical comparison: [`coverage-summary-2026-11-30.md`](coverage-summary-2026-11-30.md).
- Focused export analysis: [`coverage-breakdown-export-pipeline-2026-12-02.md`](coverage-breakdown-export-pipeline-2026-12-02.md).
- Dated validation record: [`build-progress-2026-12-02.md`](build-progress-2026-12-02.md).

Coverage JSON was retained outside the repository at `/tmp/autobliteratus-repository-coverage-2026-12-02.json`; no generated coverage files are part of this commit.
