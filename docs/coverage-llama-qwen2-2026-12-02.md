# Llama and Qwen2 Quanto Coverage Review — 2026-12-02

## Scope and evidence boundary

This is a targeted line-coverage report, not a repository-wide qualification claim. It measures the calibrated quantization, model export, and pipeline modules while executing the eight requested Llama/Qwen2 int4/int8 integration cases:

| Fixture | Quantization cases |
|---|---|
| Llama 16/1 | `quanto-int8`, `quanto-int4`, `quanto-int8-weight-only`, `quanto-int4-weight-only` |
| Llama 32/2 | `quanto-int8`, `quanto-int4` |
| Qwen2 16/1 | `quanto-int8`, `quanto-int4` |

The cases are the parameterized entries in `tests/test_quantization_integration.py`. The integration test exercises model construction, promoted mapping capability and identity binding, calibration, Quanto quantization, export, manifest/qmap and Safetensors validation, source-weight preservation, compatibility-loader reload, CPU forward inference, generation, finite logits, output shape, momentum/streamline configuration, and the expected unsupported GPT-2 behavior only when that fixture is selected. This report does not include the GPT-2 fail-closed case, Mistral, or GPT-NeoX.

## Reproduction

The sandbox was synchronized with `origin/main` at commit `48b8a4490d6fba9326e03badece19b11216402a8`, and no source changes were made for the test run. `pytest-cov` was installed as a sandbox-only tool because the initial command showed that the plugin was absent; no dependency or generated coverage artifact was committed.

```text
PYTHONPATH=src python3 -m pytest -q \
  --cov=autobliteratus.tuning._97_calibrated_quantization \
  --cov=autobliteratus.tuning._96_model_export \
  --cov=autobliteratus.pipeline \
  --cov-report=term-missing \
  --cov-report=json:/tmp/autobliteratus-llama-qwen2-coverage.json \
  tests/test_quantization_integration.py::test_load_calibrate_edit_export_reload_and_infer[llama-16-1-quanto-int8] \
  tests/test_quantization_integration.py::test_load_calibrate_edit_export_reload_and_infer[llama-16-1-quanto-int4] \
  tests/test_quantization_integration.py::test_load_calibrate_edit_export_reload_and_infer[llama-16-1-quanto-int8-weight-only] \
  tests/test_quantization_integration.py::test_load_calibrate_edit_export_reload_and_infer[llama-16-1-quanto-int4-weight-only] \
  tests/test_quantization_integration.py::test_load_calibrate_edit_export_reload_and_infer[llama-32-2-quanto-int8] \
  tests/test_quantization_integration.py::test_load_calibrate_edit_export_reload_and_infer[llama-32-2-quanto-int4] \
  tests/test_quantization_integration.py::test_load_calibrate_edit_export_reload_and_infer[qwen2-16-1-quanto-int8] \
  tests/test_quantization_integration.py::test_load_calibrate_edit_export_reload_and_infer[qwen2-16-1-quanto-int4]

8 passed in 18.13s
```

The temporary JSON report was written outside the repository and the generated `abliterate_workspace` was removed after the run.

## Line-coverage result

| Module | Statements | Covered | Missed | Line coverage |
|---|---:|---:|---:|---:|
| `src/autobliteratus/tuning/_97_calibrated_quantization.py` | 116 | 84 | 32 | **72%** |
| `src/autobliteratus/tuning/_96_model_export.py` | 223 | 134 | 89 | **60%** |
| `src/autobliteratus/pipeline.py` | 214 | 114 | 100 | **53%** |
| **Targeted total** | **553** | **332** | **221** | **60%** |

The result is identical to the narrower four-case activation-only slice: adding Llama weight-only and 32/2 cases confirms those paths, but does not enter the independent validation and failure branches that account for the remaining misses.

## Covered implementation behavior

### Calibrated quantization (`_97_calibrated_quantization.py`)

The selected cases cover the supported mode authorization, qint8 and qint4 selection, activation-enabled calibration, weight-only activation omission, calibration configuration extraction, Quanto import and quantization, CPU device selection, representative forward calibration, short-sequence filtering, freeze/map creation, quantized weight and activation discovery, requested weight-type checks, wrapper binding, report construction, file hashing, and context mutation.

`_file_sha256` is fully covered. The callable `run` path is 83% covered, and the module is 72% covered overall.

### Export (`_96_model_export.py`)

The Quanto-specific save path is covered, including qmap persistence, qmap-aware export validation, Safetensors key enumeration, manifest/checksum creation, atomic publication, transaction registration, and successful result reporting. The callable `export_model` path is 78% covered.

### Pipeline (`pipeline.py`)

The selected integration cases cover the normal modifying-run setup, quantization input validation on the valid path, stage resolution, adapter construction, transaction arming, registry dispatch, orchestrator execution, and successful transaction commit. The normal `run_one` dispatch path and final report construction are exercised.

## Uncovered paths and limitations

### Calibrated quantization misses

The 32 missing statements are concentrated in explicit negative or alternate input branches:

- Lines 19 and 21: calibration sample-count rejection and missing calibration file.
- Lines 27–39: JSON calibration payload parsing, including list/object rows, `text`/`prompt` selection, invalid rows, and the limit break.
- Lines 44 and 46–50: blank-line handling and JSONL row parsing/invalid-row rejection.
- Line 56: empty or unusable calibration file rejection.
- Line 85: unsupported mode rejection.
- Lines 94 and 96: invalid calibration max length and momentum rejection.
- Lines 110–111: missing Optimum Quanto import conversion to the actionable runtime error.
- Line 146: calibration sequence/device branch for sequences shorter than two tokens.
- Line 152: all calibration samples rejected as too short.
- Line 157: empty Quanto map rejection.
- Line 173: no quantized weight modules rejection.
- Lines 183 and 188: wrong requested weight type and missing activation-module rejection.

The successful activation cases cover the positive calibration path; the successful weight-only cases cover the `activations=None` path and `not-used-weight-only` reporting, but they do not cover malformed input or map-integrity failures.

### Export misses

The 89 missing statements are primarily boundary and defensive cases:

- Relative-path and exact-source overlap rejection (lines 27, 36, 41, and 45–46).
- Existing-output, fallback publication, and rename error handling (lines 52, 79–89).
- Standard non-Quanto save path and missing Quanto dependency handling (lines 96–101 and 109–110), plus tied-embedding adjustment (line 115).
- `_tensor_matches_saved_slice` is entirely unexecuted (lines 127–144); this is the standard full-precision tensor slice comparison path, while the selected cases use the Quanto qmap validation branch.
- Missing/empty config, tokenizer, malformed/empty qmap, wrong qmap type, count mismatches, empty shard, and zero-tensor validation errors (lines 156, 160, 177, 202–205, 222–228, 235, and 238).
- Standard non-Quanto state-dict value/shape/tied-alias verification (lines 254–296).
- Existing output, permission, disk-space, estimation-failure, and publication failure handling (lines 309, 315, 322–327).
- Runtime import fallback (lines 429–430).
- Active transaction registration failure and cleanup/rollback handling (lines 444 and 448–452).

Thus, export/reload success is covered, including sharded/qmap-related Quanto behavior, but export rollback and non-Quanto validation are not covered by this fixture slice.

### Pipeline misses

The 100 missing statements are validation and orchestration failure paths rather than successful quantization execution:

- Invalid revision, unknown/conflicting/unavailable toggles, unsupported frameworks, empty framework lists, invalid stage options, deployment, ablation, device-map, memory, shard-size, and quantization combinations (lines 103–209).
- Missing/invalid calibration arguments and output/offload path conflicts (lines 217–241).
- Evaluation-option validation and regression tolerance/direction failures (lines 277–316).
- Dependency graph, audit directory, and plan-only alternate paths (lines 319–372).
- Topology proposal validation (lines 448–455).
- Disabled-stage and missing-callable dispatch errors (lines 477 and 480).
- Audit finalization failure conversion to a failed report (lines 492–500).
- Transaction rollback after stage failure, rollback failure reporting, commit failure, and commit-failure rollback (lines 507–530).

The focused suite therefore must not be described as broad pipeline coverage or transaction failure qualification. It is positive-path evidence for the selected Quanto integration boundary.

## Comparison with historical coverage

The historical repository-wide report in `docs/coverage-summary-2026-11-30.md` recorded `_97_calibrated_quantization.py` at 8% coverage (9/116 statements) on an older commit. This focused run reaches 72% (84/116) for the current implementation and selected cases, a gain of 75 percentage points for that module. The historical aggregate result was 59% across 9,253 statements; this report’s 60% is not comparable because it measures only 553 statements in three explicitly selected modules.

The remaining `_97` misses are now mostly deliberate malformed-input, unsupported-map, missing-backend, and fail-closed validation cases. The next testing target should be a small unit/contract matrix for those branches plus export and transaction failure injection; adding more successful model fixtures alone is unlikely to increase this report materially.

## Qualification conclusion

All eight requested Llama/Qwen2 int4/int8 integration cases pass on the provisioned CPU/native-build environment. The evidence confirms successful positive-path activation quantization, weight-only quantization, qint4/qint8 selection, export/reload, inference, and generation for these tiny fixtures. It does **not** qualify CUDA or other accelerators, production-scale models, unsupported architectures generally, malformed calibration data, missing backend behavior, standard full-precision export validation, or rollback/failure-path completeness.
