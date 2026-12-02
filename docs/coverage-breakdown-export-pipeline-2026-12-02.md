# Remaining Uncovered Lines: Model Export and Pipeline

**Review date:** 2026-12-02
**Repository commit reviewed:** `05e06a24e66992cca07bd98f80c6ab458fd08f85`
**Coverage source:** the eight-case Llama/Qwen2 Quanto report in [`coverage-llama-qwen2-2026-12-02.md`](coverage-llama-qwen2-2026-12-02.md)

## Scope

This document expands the exact missing-line output for:

- `src/autobliteratus/tuning/_96_model_export.py`: **89 missed statements**, 134/223 covered, 60%.
- `src/autobliteratus/pipeline.py`: **100 missed statements**, 114/214 covered, 53%.

The source was reviewed line-by-line against the coverage ranges. “Uncovered” means that the line did not execute in the selected eight successful Llama/Qwen2 int4/int8 integration cases; it does not mean the behavior is defective. The missing paths are predominantly defensive validation, alternate serialization, injected-failure, and transaction-failure branches.

## Follow-up unit-test result

The focused export unit-test file now covers the path-protection cases described below:

```text
PYTHONPATH=src python3 -m pytest -q tests/test_model_export_complete.py --cov=autobliteratus.tuning._96_model_export --cov-report=term-missing
54 passed in 9.04s
_96_model_export.py: 223/223 statements, 100% coverage
Remaining in this unit target: none
```

The added tests cover source nested under the output directory and existing symlink output targets, alongside the pre-existing tests for nested output inside the source, exact source equality, local repository IDs, exact file equality, and existing-directory sentinel preservation. The final failure-injection test covers the active-transaction registration failure at line 444 and removes the already-published output at line 451.

## 1. `_96_model_export.py`

### 1.1 Path validation: lines 27, 36, 41–46

| Lines | Behavior | Why the current cases miss it | Minimal coverage scenario |
|---|---|---|---|
| 27 | `_is_relative_to()` catches `ValueError` when `path` is not below `parent`. | The successful export uses compatible temporary/output paths and does not ask the helper to compare unrelated path roots. | Call `_is_relative_to(Path('/tmp/a'), Path('/var/b'))` and assert `False`. |
| 36 | `_validate_disjoint_paths()` returns early when `model_path` is not an existing local path, treating it as a Hugging Face repository ID. | The integration fixture uses a local temporary source directory. | Pass a non-existent model identifier such as `org/model-name` and a temporary output path; assert no exception. |
| 41–44 | Raises when the output is inside the source directory or the source is inside the output directory. | The selected cases intentionally satisfy the disjoint-path contract. | Parameterize output as `source / 'nested-output'` and as a parent containing `source`; assert `ValueError` and message. |
| 45–46 | Raises when the source is a file and the output path is exactly that file path. | The integration source is a directory, and output is a separate directory. | Create a source file, pass its exact path as `output_dir`, and assert the exact-source error. |

### 1.2 Atomic publication: lines 52, 79–89

| Lines | Behavior | Why the current cases miss it | Minimal coverage scenario |
|---|---|---|---|
| 52 | Rejects an existing target before attempting publication. | Export targets are unique temporary paths. | Create `target` first, call `_publish_without_replacing(source, target)`, assert `FileExistsError`, and verify `source` remains. |
| 79–81 | Converts `renameat2(..., RENAME_NOREPLACE)` `EEXIST` into `FileExistsError`. | No race or syscall-level target collision is injected. | Monkeypatch the loaded libc `renameat2` to return `-1` and set `errno` to `EEXIST`; assert `FileExistsError`. A subprocess or helper seam may be preferable to patching the process libc directly. |
| 82–83 | Converts unexpected `renameat2` errors into `OSError`. | The normal Linux syscall succeeds. | Inject `ENOSYS`/`EINVAL`/`ENOTSUP` separately to reach fallback, then inject another errno such as `EACCES` and assert `OSError`. |
| 84–85 | Handles platforms where the `renameat2` attribute is absent. | The current Linux libc exposes the symbol. | Replace `ctypes.CDLL` with an object lacking `renameat2`; assert fallback proceeds. |
| 87–89 | Fallback repeats the target check, then uses `os.rename`. | The native `renameat2` success path wins on this host. | Force the no-syscall fallback, test an existing target for line 88, and a non-existing target for line 89; assert the directory is moved atomically enough for the platform contract. |

### 1.3 Save-path alternatives: lines 96–101, 109–110, 115

| Lines | Behavior | Why the current cases miss it | Minimal coverage scenario |
|---|---|---|---|
| 96–101 | Saves a normal Transformers model directly with `save_pretrained`, including safe serialization and shard size, then returns. | All selected models are wrapped by Quanto, so `_save_model_for_export()` takes the Quanto branch. | Use a tiny unwrapped `PreTrainedModel` spy and assert the exact save arguments and early return. |
| 109–110 | Converts absent Quanto imports in the wrapper branch into an actionable `RuntimeError`. | Optimum Quanto is installed and importable for the successful suite. | Monkeypatch imports for `optimum.quanto`/`optimum.quanto.nn` to raise `ImportError`; assert the wrapped-model runtime error and no partial output. |
| 115 | Disables tied embeddings when a Quanto embedding/output module is quantized. | The selected fixture/configuration does not satisfy the tied-embedding and `QModuleMixin` condition. | Build or fake a wrapped model with `tie_word_embeddings=True` and a QModuleMixin input/output embedding; assert it changes to `False` before save. |

### 1.4 Standard tensor comparison: lines 127–144

`_tensor_matches_saved_slice()` is entirely uncovered.

- **127:** imports Torch for direct tensor comparison.
- **129–131:** handles a scalar/zero-dimensional tensor through `saved_slice[()]` and a CPU-detached live value.
- **135–136:** computes bounded chunk size from trailing dimensions and the eight-million-element cap.
- **137–141:** iterates row chunks, builds selectors, reads saved slices, and copies the corresponding live chunk to CPU.
- **142–143:** returns `False` on the first value mismatch.
- **144:** returns `True` after all chunks match.

The selected Quanto path validates `quanto_qmap.json` and counts Safetensors keys instead of comparing every saved tensor to `model.state_dict()`. Coverage requires a non-Quanto export fixture that reaches `_verify_export()` after no qmap exists. The smallest useful matrix is: scalar equal, multidimensional equal in one chunk, multidimensional equal across multiple chunks, and one mismatching chunk. A fake Safetensors slice object can keep this unit test independent of large model files.

### 1.5 Basic export artifact validation: lines 156, 160, 177

| Lines | Behavior | Why the current cases miss it | Minimal coverage scenario |
|---|---|---|---|
| 156 | Rejects missing or zero-length `config.json`. | Successful exports contain a valid config. | Call `_verify_export()` with no config and with an empty config; assert the same fail-closed category. |
| 160 | Rejects missing, non-file, or zero-length Safetensors files. | Quanto exports create non-empty shards. | Parameterize no shards, a directory named `x.safetensors`, and an empty shard; assert `RuntimeError`. |
| 177 | Rejects an export with no non-empty recognized tokenizer file. | The integration tokenizer saves valid tokenizer artifacts. | Provide config and weights but no tokenizer file, or an empty tokenizer file; assert `RuntimeError`. |

### 1.6 Quanto map parsing and integrity validation: lines 202–205, 222, 224, 226, 228, 235, 238

| Lines | Behavior | Why the current cases miss it | Minimal coverage scenario |
|---|---|---|---|
| 202–203 | Converts unreadable or malformed `quanto_qmap.json` into a validation `RuntimeError`. | The successful qmap is readable JSON. | Write invalid JSON and separately make the file unreadable where platform permissions allow; assert the wrapped error. |
| 205 | Rejects a qmap that is not a non-empty dictionary. | Successful maps contain entries. | Write `[]`, `{}`, `null`, and a scalar; assert the empty/invalid-map error. |
| 222 | Rejects an expected-quantization export with no weight entries. | Every selected mode quantizes at least one weight module. | Supply a qmap whose entries have `weights` unset/false while `expected_quantization` requires weights. |
| 224 | Rejects saved weight types that differ from the requested type. | The successful qmap reports the requested qint4 or qint8 type. | Expect qint4 while the qmap reports qint8, and vice versa; assert the mismatch error. |
| 226 | Rejects a changed number of quantized weight modules. | Export preserves the expected count. | Set `weight_quantized_module_count` to a value different from the qmap count. |
| 228 | Rejects a changed number of quantized activation modules. | Export preserves activation counts for activation modes and zero for weight-only. | Set `activation_quantized_module_count` to the wrong value. Test both activation and weight-only reports. |
| 235 | Rejects a Safetensors shard with no keys. | Successful shards contain tensors. | Fake `safe_open()` to return an empty key list for a qmap export. |
| 238 | Rejects a qmap checkpoint whose accumulated tensor count is zero. | The successful checkpoint has tensor keys. | Provide a qmap and fake all shard key lists as empty while bypassing line 235 as needed; assert the zero-tensor error. |

### 1.7 Standard non-Quanto state-dict validation: lines 254–296

This entire branch is missed because the selected runs always have `quanto_qmap.json`. It validates that a conventional Transformers export is a faithful copy of the live model.

- **254–256:** obtains the live `state_dict`, initializes the matched count, and tracks saved keys.
- **257–261:** opens each shard, requires at least one key, and rejects empty standard shards.
- **262–269:** records each key, reads stored shape, rejects saved keys absent from the live model, and reports the offending key.
- **270–273:** rejects shape mismatches.
- **274–278:** compares saved slices to live values through `_tensor_matches_saved_slice()` and counts matches; rejects changed values.
- **279–280:** rejects a standard checkpoint that matched no tensors.
- **282–288:** computes missing live keys and filters tied aliases using `_tied_weights_keys` regex patterns.
- **289–294:** rejects omitted non-tied tensors and reports a bounded preview.
- **296–302:** returns the standard validation report with matched tensor count.

Recommended test matrix: one fully matching model; absent live key; shape mismatch; value mismatch; empty shard; zero matches; tied alias omitted and accepted; non-tied key omitted and rejected. Use a fake `safe_open` slice and a tiny unwrapped model to keep all cases deterministic.

### 1.8 Export preflight and resource failures: lines 309, 315, 322–323, 327

| Lines | Behavior | Why the current cases miss it | Minimal coverage scenario |
|---|---|---|---|
| 309 | Rejects an existing output before staging. | Each integration test uses a fresh output directory. | Pre-create `output_dir`, call `export_model()`, assert no model save occurs. |
| 315 | Rejects a parent without write/execute permission. | The sandbox export parent is writable. | Patch `os.access` to return `False`, or use a controlled read-only directory when running as a non-root user; assert `PermissionError`. |
| 322–323 | Falls back to zero estimated bytes when model parameter inspection raises `AttributeError`, `RuntimeError`, or `TypeError`. | Normal model parameters are present and measurable. | Use an adapter whose `parameters()` raises each exception; assert export continues to disk-space checks with zero estimate. |
| 327 | Rejects insufficient free disk space after estimating model size. | The sandbox has sufficient free space. | Patch `shutil.disk_usage()` to report fewer bytes than `required_bytes`; assert `OSError` before staging. |

### 1.9 Manifest/runtime and transaction failure: lines 411, 429–430, 444, 448–452

| Lines | Behavior | Why the current cases miss it | Minimal coverage scenario |
|---|---|---|---|
| 411 | Skips directories and non-files while building checksums. | The staging tree is mostly regular files; coverage did not observe a non-file entry during the recursive walk. | Inject a directory/symlink-like path returned by `rglob()` and assert it is not hashed. |
| 429–430 | Falls back to a Python-only runtime manifest when `accelerate`, `torch`, or `transformers` import fails. | All three packages are installed. | Patch imports during the runtime-capture block to raise `ImportError`; assert `manifest['runtime']` contains only Python. |
| 444 | Rejects an active transaction that lacks a callable `register_published_artifact`. | The selected transaction exposes the registration method. | Supply a transaction object with no method or a non-callable attribute; assert the unbound-artifact `RuntimeError`. |
| 448–452 | Deletes staging on any exception, deletes a published output when a transaction exists, and re-raises the original failure. | Successful tests reach publication and registration without exceptions. | Inject failure after publication during registration or manifest completion; assert staging/output cleanup and the original exception. Test both transaction-present cleanup and transaction-absent staging cleanup. |

## 2. `pipeline.py`

### 2.1 Top-level input and stage-selection validation: lines 103, 107, 113, 120, 126, 130, 135

| Lines | Behavior | Minimal coverage scenario |
|---|---|---|
| 103–104 | Reject unsupported `quantization` values. | Call `run_pipeline(..., quantization='int8')`; assert the allowed-mode message. |
| 107 | Rejects a non-string or blank `model_revision`. | Use `model_revision=''`, whitespace, and a non-string value. |
| 113 | Rejects unknown enable/disable toggle IDs. | Pass one fabricated toggle ID in `enable` and in `disable`. |
| 120–123 | Rejects explicitly requested unavailable prototype stages on a non-plan run. | Enable an unavailable toggle with `plan_only=False`; assert the prototype-status error. |
| 126 | Rejects a stage appearing in both enable and disable. | Put the same valid toggle in both lists. |
| 130–132 | Rejects non-Transformers target frameworks. | Pass `target_frameworks=['onnx']` or a mixed list. |
| 135 | Rejects an explicitly empty framework list. | Pass `target_frameworks=[]`; distinguish this from the default `None` path. |

### 2.2 Stage option and scalar configuration validation: lines 183, 186, 188, 190, 192, 194, 196, 198, 201, 203, 205, 207, 209

| Lines | Behavior | Minimal coverage scenario |
|---|---|---|
| 183 | Requires `stage_options` to be a mapping. | Pass a list, string, or integer. |
| 186 | Rejects an unknown stage-option key. | Pass `stage_options={'not_an_option': True}`. |
| 188 | Rejects an unsupported deployment target. | Use `deployment_target='cluster'`. |
| 190 | Rejects non-finite or out-of-range ablation strength. | Use `nan`, `inf`, `0`, and a value greater than 1. |
| 192 | Rejects an unsupported ablation component. | Use `ablation_component='attn.in'`. |
| 194 | Prevents disabling model export on a modifying run. | Set `dry_run=False`, disable `tuning.model_export`. |
| 196 | Prevents enabling quantization stage while quantization is `none`. | Set `quantization='none'`, enable `tuning.calibrated_quantization`. |
| 198 | Prevents selecting quantization while explicitly disabling its stage. | Select `quanto-int8`, disable `tuning.calibrated_quantization`. |
| 201 | Rejects duplicate IDs in `enable` or `disable`. | Repeat a toggle ID in either list. |
| 203 | Rejects an unsupported `device_map`. | Use `device_map='cuda:0'` or another unlisted strategy. |
| 205 | Requires `max_memory` to be a dictionary. | Pass a string/list. |
| 207 | Automatically resolves `device_map='auto'` when max-memory or offload is supplied without one. | Pass `max_memory={...}` or `offload_folder=...`, leave `device_map=None`, and inspect the adapter call/context. |
| 209 | Rejects malformed shard-size strings. | Use `max_shard_size='0GB'`, `'512'`, or `'GB512'`. |

### 2.3 Quantization, path, and offload preflight: lines 217, 219, 221, 223, 227–231, 235, 239–241

| Lines | Behavior | Minimal coverage scenario |
|---|---|---|
| 217 | Requires calibration data for activation quantization. | Select `quanto-int8` with no `calibration_data`. |
| 219 | Requires at least one calibration sample. | Select activation quantization with `calibration_samples=0`. |
| 221 | Requires calibration max length at least two. | Set `calibration_max_length=1`. |
| 223 | Requires calibration momentum in `[0, 1]`. | Use `-0.1` and `1.1`. |
| 227 | Rejects a missing calibration file for activation quantization. | Pass a non-existent calibration path. |
| 228–231 | For non-quantized runs, still rejects a supplied but missing calibration path. | Use `quantization='none'` and a missing `calibration_data`. |
| 235 | Rejects an existing output before loading the model. | Pre-create the effective output directory and use a modifying run. |
| 239–241 | Validates offload/source disjointness and rejects `offload_folder == output_dir`. | Supply identical resolved paths, then nested source/offload paths. |

### 2.4 Dependency and dry-run resolution: lines 248–250, 255–257, 265, 270

| Lines | Behavior | Minimal coverage scenario |
|---|---|---|
| 248–250 | Requires the baseline stage when regression is explicitly enabled, then enables the baseline automatically. | Enable `tuning.benchmark_regression_auto` while disabling `tuning.baseline_auto_pre_post`; separately enable regression alone and inspect resolved toggles. |
| 255–257 | Dry-run forcibly disables refusal ablation, model export, and calibrated quantization even if requested. | Run `dry_run=True` with quantization and mutation toggles; assert no model mutation/export and inspect the returned plan/report. |
| 265–267 | Requires explicit `allow_mutation=True` for resolved mutating stages. | Use an authorized mutation configuration with `allow_mutation=None` or `False`. |
| 270–273 | Requires model export to remain enabled for a modifying run. | Enable another mutating stage while disabling `tuning.model_export`. |

### 2.5 Evaluation and regression option validation: lines 277–316

These lines are all missed because the selected integration context does not enable baseline or regression evaluation.

- **277–280:** choose exactly one of `evaluation_texts` and `evaluation_data`; reject both absent or both present.
- **281–286:** require `evaluation_texts` to be a non-empty list/tuple of strings with at least one non-blank value; reject scalars, mixed types, empty lists, and blank-only lists.
- **287–288:** require `evaluation_data` to refer to an existing file.
- **289–292:** validate `evaluation_max_samples` and `evaluation_max_length` as non-boolean integers meeting minimums 1 and 2.
- **293–301:** validate `regression_metric_directions` as a non-empty mapping with string metric names and only `min`/`max` directions.
- **302–304:** validate the global tolerance as a finite non-boolean numeric value in `[0, 1]`.
- **305–307:** require per-metric tolerances to be a dictionary.
- **308–316:** reject any per-metric tolerance with a non-string name, boolean value, non-numeric value, non-finite number, or value outside `[0, 1]`.

Recommended coverage is a parameterized validation matrix that enables `tuning.baseline_auto_pre_post` and supplies either inline texts or a temporary data file. Keep one positive setup test separate from one invalid-value test per rule so the raised error identifies the contract.

### 2.6 Dynamic dependencies and audit directory: lines 319–321, 323, 332–340, 353

| Lines | Behavior | Minimal coverage scenario |
|---|---|---|
| 319–321 | Adds baseline as a dependency of enabled refusal-ablation or quantization modifiers. | Enable baseline plus quantization and inspect the dependency graph/order. |
| 323–327 | Builds regression dependencies as baseline first, followed by enabled modifiers. | Enable regression with quantization and inspect the resulting order. |
| 332–340 | Validates audit directory against the source and exported model directory, rejecting equal/nested audit/export paths. | Enable `tuning.audit_trail_auto`, then use equal, audit-inside-export, and export-inside-audit paths. |
| 353 | Fails if the assembled dependency graph names a toggle absent from `TOGGLES`. | Monkeypatch `DEPENDENCIES` or `TOGGLES` with a missing dependency before calling `run_pipeline()`. |

### 2.7 Plan-only return: lines 361–372

The selected tests perform real model loading and mutation, so the `plan_only` early return is entirely missed.

- **361–365:** collects enabled stages that are unavailable prototypes.
- **366–370:** collects enabled and available stages in topological operation order.
- **371–372:** collects disabled stages and begins the returned plan report.
- The remainder of the return object through line 399 is part of the same branch and should be asserted even though only the listed statements were counted as missed in the coverage report.

Minimal test: call `run_pipeline(..., plan_only=True)` with a lightweight/non-existent model path, one available stage, and optionally one unavailable stage. Assert that no adapter/model load occurs, `success` reflects unavailable stages, `executed` is empty, `planned` follows dependency order, and the plan contains the requested device, shard, evaluation, and audit metadata.

### 2.8 Topology proposal validation: lines 448–455

When a modifying run provides `topology_proposal_path`, the pipeline requires a non-empty `topology_expected_identity` mapping and validates the proposal against the optional sandbox root before opening the mutation transaction.

- **448:** imports the topology validator only when a proposal is requested.
- **450–453:** rejects missing, non-dictionary, or empty expected identity.
- **455:** stores the validated proposal report.

Minimal matrix: missing identity; malformed identity; valid proposal and matching identity; invalid identity/path/sandbox proposal. The selected integration tests use promoted mapping capability but do not request a topology proposal.

### 2.9 Dispatch failures: lines 477, 480

| Lines | Behavior | Minimal coverage scenario |
|---|---|---|
| 477 | Returns `None` for a stage that the orchestrator asks about but the runtime selector has disabled. | Use a fake/spy orchestrator that invokes `run_one()` for a disabled stage. |
| 480 | Raises when a stage is enabled but the registry has no callable implementation. | Inject a resolved enabled toggle with `registry.get()` returning `None`; assert the missing-callable error. |

The normal selected run reaches enabled callable stages and therefore does not enter either dispatch guard.

### 2.10 Audit finalization failure: lines 492–500

When `_audit_requested` is set, the pipeline imports `finalize_pipeline_audit()`. If finalization raises, it removes the audit stage from `report.executed` and appends a structured failure record rather than crashing outside the pipeline report.

- **492–497:** conditional import and finalization call.
- **498–500:** catches any exception, removes the audit stage, and records exception type/message.

Minimal test: use a fake report containing the audit stage, set `_audit_requested`, monkeypatch finalization to raise, and assert the audit stage is removed and the failure object is appended.

### 2.11 Transaction rollback and commit failures: lines 507–511, 521–522, 529–530

| Lines | Behavior | Why the current cases miss it | Minimal coverage scenario |
|---|---|---|---|
| 507–509 | If a stage failed, rolls back the active mutation transaction and marks the model unmodified. | The selected cases complete successfully and commit. | Make the orchestrator return a failed report; use a transaction spy and assert `rollback('pipeline_failure')` plus `model_modified=False`. |
| 510–511 | Records rollback failure as a structured transaction failure instead of hiding the original failure. | Rollback succeeds in the selected suite. | Make rollback raise; assert the additional `tuning.mutation_transaction` failure record. |
| 521–522 | If commit raises, records a commit failure and enters fail-closed recovery. | Commit succeeds for every selected positive case. | Make `commit()` raise and assert the structured failure entry. |
| 529–530 | Rolls back after commit failure and marks the model unmodified. | No commit failure is injected. | Pair the commit-raising transaction spy with a successful rollback and assert reason `commit_failure` and reset model state. |

These are high-value safety branches. They should be tested with a deterministic fake transaction and fake orchestrator, not by relying on a flaky filesystem or real model failure.

## Prioritized test plan

1. **P0 — transaction/export failure closure:** export registration failure and cleanup (444, 448–452); pipeline stage failure rollback and commit failure (507–511, 521–530); output/path protections (41–46, 52, 87–89, 309, 235).
2. **P1 — standard export correctness:** `_tensor_matches_saved_slice()` and lines 254–296, including shape, value, missing-key, tied-alias, and empty-shard cases.
3. **P1 — Quanto qmap integrity:** malformed/empty qmap and wrong type/count cases (202–205, 222–228).
4. **P1 — pipeline validation matrix:** quantization/calibration/path/device/shard checks (103–241) and mutation authorization (265–273).
5. **P2 — evaluation/dependency/audit branches:** lines 277–353 and 332–340.
6. **P2 — plan-only/topology/dispatch:** lines 361–372, 448–455, and 477–480.
7. **P3 — environment-specific fallbacks:** libc fallback (79–89), missing Quanto imports (109–110), runtime import fallback (429–430), and permission/disk simulation (315, 327).

## Interpretation

The current positive integration suite has already demonstrated that the selected Quanto exports can be produced, validated through the qmap path, reloaded, and used for CPU inference. The remaining missed lines are not evidence of a failure in those successful paths. They identify contracts that require isolated unit tests, controlled dependency injection, or fault simulation. More successful tiny Llama/Qwen2 fixtures are unlikely to materially raise `_96_model_export.py` or `pipeline.py` coverage until these alternate branches are exercised deliberately.
