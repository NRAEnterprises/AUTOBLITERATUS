# Coverage Phase 4 — `observability/pytest_plugin.py`

**Date:** 2026-12-17
**Release line:** `v3.0.5` / `3.0.5`
**Target:** `src/autobliteratus/observability/pytest_plugin.py`
**Branch:** `phase4-pytest-plugin-coverage`

## Scope

This bounded Phase 4 slice adds deterministic contract-backed tests to `tests/test_telemetry_plugin.py`. The new tests cover option registration, valid and invalid source revisions, disabled mode, controller and worker configuration, missing worker configuration, active-lease rejection, recovery cleanup, xdist configuration propagation, retry and duration normalization, failure fingerprint boundaries, report filtering and outcome normalization, collection events, controller and worker session finalization, lease release, cleanup, and unconfigure behavior.

The existing subprocess tests remain in place and continue to assert redaction, persistence, concurrent sessions, orphan recovery, and the optional xdist boundary. No production implementation changes were made.

## Baseline and focused result

The first focused command after reconstructing the official Phase 3 branch was initially environment-blocked because the sandbox reset removed `pytest`. The required test tooling (`pytest`, `pytest-cov`, Ruff, and DuckDB) was provisioned from PyPI without changing repository files. The first successful broader telemetry baseline measured `pytest_plugin.py` at **63/142 statements (44.37%)**, with 79 missed statements:

```text
PYTHONPATH=src python3 -m pytest -q -rs \
  tests/test_telemetry_plugin.py tests/test_telemetry_spool.py \
  tests/test_telemetry_store.py tests/test_resource_budget_telemetry.py \
  tests/test_benchmark_telemetry.py \
  --cov=autobliteratus \
  --cov-report=json:/tmp/autobliteratus-phase4/telemetry-before.json \
  --cov-report=term-missing

120 passed, 1 skipped in 12.59s
pytest_plugin.py: 63/142 statements, 44.37%
SKIPPED [1] tests/test_telemetry_plugin.py:84: pytest-xdist is optional
```

The initial focused-only baseline command also completed the existing three tests and one optional skip but emitted a non-failing no-data warning because the plugin is loaded only in subprocesses; its JSON report was not produced. The broader baseline above is the authoritative line-level baseline because it includes the imported plugin module and the existing telemetry collection.

Final focused result:

```text
PYTHONPATH=src python3 -m pytest -q -rs \
  tests/test_telemetry_plugin.py \
  --cov=autobliteratus.observability.pytest_plugin \
  --cov-report=json:/tmp/autobliteratus-phase4/pytest-plugin-final.json \
  --cov-report=term-missing

9 passed, 1 skipped in 3.78s
pytest_plugin.py: 142/142 statements, 100.0000%
SKIPPED [1] tests/test_telemetry_plugin.py:85: pytest-xdist is optional
```

Attributable Phase 4 contribution: **+79 covered statements**, **-79 missed statements**, and **+55.6338 percentage points** relative to the authoritative imported-module baseline.

## Bounded-reader follow-up templates — 2026-12-27

The remaining bounded-reader OSError/stat-failure paths are documented in [`docs/telemetry-spool-bounded-reader-test-templates-2026-12-17.md`](telemetry-spool-bounded-reader-test-templates-2026-12-17.md). The templates use source-line-aware deterministic injection for admission line 342, record-limit line 350, aggregate-limit line 360, and oversized-drain line 378. This is required because `Path.is_file()` invokes `stat()` before the guarded reader branches; a blanket `Path.stat` monkeypatch would fail outside the intended `try` block.

After the sandbox reset removed `pytest`, the restored scratch validation was rerun after reinstalling the declared test runner and DuckDB extra:

```text
PYTHONPATH=src python3 -m pytest -q /tmp/template_check/test_reader_templates.py
5 passed in 0.11s
```

The first rerun exposed and corrected an oversized-drain fixture admission issue. This scratch result does not change the authoritative coverage JSON or claim Phase B completion; the templates are not committed repository tests.

## Broader telemetry result

```text
PYTHONPATH=src python3 -m pytest -q -rs \
  tests/test_telemetry_store.py tests/test_resource_budget_telemetry.py \
  tests/test_benchmark_telemetry.py tests/test_telemetry_spool.py \
  tests/test_telemetry_plugin.py \
  --cov=autobliteratus.observability.telemetry_spool \
  --cov=autobliteratus.observability.telemetry_store \
  --cov=autobliteratus.observability.pytest_plugin \
  --cov-report=json:/tmp/autobliteratus-phase4/broader-final.json \
  --cov-report=term-missing

126 passed, 1 skipped in 9.20s
```

The exact broader JSON result is **1,252/1,349 statements (92.8095%)**:

| Module | Statements | Covered | Exact coverage |
|---|---:|---:|---:|
| `telemetry_spool.py` | 563 | 504 | 89.5204% |
| `telemetry_store.py` | 644 | 606 | 94.0994% |
| `pytest_plugin.py` | 142 | 142 | 100.0000% |
| **Total** | **1,349** | **1,252** | **92.8095%** |

The telemetry-store broader count differs from the Phase 3 synchronized-state measurement because this fresh run used the reconstructed branch and current dependency environment; this report does not reattribute prior store coverage to Phase 4.

## Complete repository result

The first complete-suite attempt was blocked during collection because the reset removed `torch`, `safetensors`, `PyYAML`, and related declared runtime dependencies. After provisioning the project’s declared `dev`, `observability`, and `benchmark` dependencies, the clean rerun passed:

```text
PYTHONPATH=src python3 -m pytest -q -rs \
  --cov=autobliteratus \
  --cov-report=json:/tmp/autobliteratus-phase4/repository-final.json \
  --cov-report=term-missing

660 passed, 18 skipped in 56.60s
```

Skips were explicitly recorded:

- 17 `tests/test_quantization_integration.py:94` cases: `optimum.quanto` is optional and unavailable in this environment.
- 1 `tests/test_telemetry_plugin.py:85`: `pytest-xdist` is optional and unavailable.

The exact complete-suite JSON result is **6,458/9,289 statements (69.5231% exact; 70% terminal display)**. `_96_model_export.py` remained **223/223 (100%)**. Strictly exceeding 70% still requires **6,503 covered statements**, so the repository-wide aggregate gate remains short by 45 covered statements. The aggregate result is reported as a current synchronized-state measurement and is not attributed solely to this test file.

## Phase B contribution gate

The governing three-module Phase B gate requires **265 newly covered statements** across the spool, store, and plugin modules. The attributable contributions are:

| Module | Attributable contribution |
|---|---:|
| `telemetry_spool.py` — Phase 2 | +77 |
| `telemetry_store.py` — Phase 3 | +62 |
| `pytest_plugin.py` — Phase 4 | +79 |
| **Total** | **218/265** |

The Phase B gate is **not met**. The remaining contribution requirement is **47 covered statements**. This Phase 4 target is complete at 100% module coverage, but it does not justify claiming completion of the broader three-module contribution gate.

## Validation

- Focused pytest-plugin suite: passed, 9 tests and 1 documented optional skip.
- Broader telemetry suite: passed, 126 tests and 1 documented optional skip.
- Complete repository suite: passed, 660 tests and 18 documented optional skips after dependency provisioning.
- Focused Ruff: passed for `tests/test_telemetry_plugin.py` and `src/autobliteratus/observability/pytest_plugin.py`.
- `git diff --check`: passed.
- `python3 scripts/bump_version.py --check`: `version consistent: 3.0.5`.
- No source implementation changes, generated coverage files, databases, model artifacts, or scratch workspaces are included in the commit.

## Delivery and limitations

This workflow began by fetching the official repository and reconstructing the clean Phase 3 feature branch at `ac8602f4370852a38778d11058fcd014683a6b04` after a sandbox reset removed the local Git checkout. The restored README and Phase 3 documentation matched the remote branch byte-for-byte before work began.

The Phase 4 work is delivered through a new protected-branch pull request. Direct pushes to `main` remain unavailable. Coverage is statement-execution evidence only; it does not establish production readiness, backend or accelerator qualification, universal model support, real-model quality or safety, or promotion of the report-only delta stage.


## Phase B follow-up — spool recovery and model-inventory aggregate coverage

After synchronizing the feature branch at `fe360c24a2b4fef16a8acf5cdae40c13fa58e0b7`, deterministic follow-up tests were added to `tests/test_telemetry_spool.py` and `tests/test_model_inventory.py`.

The spool cases cover malformed JSONL, truncated tails, oversized records, record-count limits, aggregate byte limits, validation exceptions, and preservation of valid records where the bounded-reader contract permits recovery. The model-inventory cases cover non-finite and missing stability measurements, centrality warnings, probe-evidence binding, held-out evaluation refusal/metrics, unsupported graph-capture status, and same-model graph-capture rejection.

Focused validation:

```text
PYTHONPATH=src python3 -m pytest -q -rs tests/test_telemetry_spool.py tests/test_model_inventory.py \
  --cov=autobliteratus.observability.telemetry_spool \
  --cov=autobliteratus.core.model_inventory \
  --cov-report=json:/tmp/autobliteratus-phase4/followup-focused.json
63 passed in 7.96s
Ruff: passed
```

The broader telemetry follow-up passed **75 tests with 1 optional xdist skip**. Spool coverage moved from 504/563 to **507/563**, adding **+3 attributable statements**. Phase B is therefore **221/265**, with **44 attributable statements remaining**. The plugin remains 142/142 and the store measurement is reported separately; no Phase B completion claim is made.

The complete rerun initially encountered the missing declared `jsonschema` package during collection. After provisioning `jsonschema>=4.18,<5` in the sandbox without repository changes, the authoritative rerun passed:

```text
PYTHONPATH=src python3 -m pytest -q -rs --cov=autobliteratus \
  --cov-report=json:/tmp/autobliteratus-phase4/repository-followup.json
633 passed, 18 skipped in 60.01s
```

The skips remain 17 optional `optimum.quanto` cases and 1 optional `pytest-xdist` case. The fresh repository JSON measured **6,537/9,419 statements (69.4023%)**. Because the denominator increased with the synchronized current measurement, strict >70% now requires **6,594 covered statements**; the aggregate shortfall is **57 statements**. `core/model_inventory.py` is now **687/791 (86.8521%)** in the focused combined run and still has 104 missed statements in the complete report. `_96_model_export.py` remains 223/223.

### Cloudflare limitation

PR #10's Cloudflare Workers build for commit `fe360c2` was recorded as failed and not deployed. The Cloudflare dashboard was attempted for read-only log inspection, but the authenticated session entered a CAPTCHA loop and then redirected to sign-in. The user directed this workflow to skip the Cloudflare process. The underlying build-log cause therefore remains externally uninspected; this is recorded as blocked, not passed or resolved.


## Phase B / aggregate closure follow-up — final authoritative run

The final bounded follow-up extended `tests/test_model_inventory.py` with deterministic contracts for adapter availability and exceptions, invalid probe measurements, configuration/enumeration fallbacks, tensor serialization/metadata errors, profile-validation rejection, guarded fingerprint failure, FX tracing failure, schema absence, and persisted module-record readback. No production source implementation changed.

The remaining **44 attributable Phase B statements** are still in the telemetry modules. `pytest_plugin.py` is complete at 142/142, so the specific next source targets are:

- `src/autobliteratus/observability/telemetry_spool.py`: bounded-reader OSError and limit branches (351–392), validation/OSError handling (403–413), lock and lease rejection/read-lock paths (419–543), event-severity and transaction rollback paths (822–824), pending-spool recovery (837–866), and cleanup-failure handling (869–884).
- `src/autobliteratus/observability/telemetry_store.py`: resource-number/double/failure-metadata validation (192–397), persistence/query failure paths (442–633), and remaining resource-budget/report branches (699–828, 982–984, 1028, 1081–1083).

The final complete run was:

```text
PYTHONPATH=src python3 -m pytest -q -rs --cov=autobliteratus \
  --cov-report=json:/tmp/autobliteratus-phase4/repository-final-authoritative.json
653 passed, 18 skipped
Ruff: passed for tests/test_model_inventory.py
```

The exact JSON result is **6,596/9,419 statements = 70.028665%**, strictly above 70%. At this denominator, the gate requires 6,594 covered statements; the margin is **+2 statements**. The 18 skips remain 17 optional `optimum.quanto` cases and 1 optional `pytest-xdist` case, recorded as skips rather than passes. Module measurements are: `model_inventory.py` **746/791**, `telemetry_spool.py` **507/563**, `telemetry_store.py` **546/644**, and `pytest_plugin.py` **142/142**.

The attributable Phase B contribution remains **221/265**, with **44 statements outstanding**; the strict aggregate gate is met independently. Coverage execution evidence does not qualify production readiness, backend/accelerator support, universal model support, real-model quality/safety, or delta-stage promotion.


## Post-push PR #10 check snapshot

GitHub CLI after push reports PR #10 open at head `c47f218c3335dd5af6730a8ef851da04a91be5e0`, based on `main` `5aeabad96abdd16ea0c45a8a0fda73f667859070`. The PR remains `BLOCKED` with `REVIEW_REQUIRED`; no merge is claimed. Remote checks currently show **1 failing** (`Kilo Code Review`), **6 pending** (five CodeQL jobs and Topic Push Ref Verification), and **0 successful, 0 skipped, 0 cancelled** in the CLI summary. The remote commit was verified through GitHub API and includes the required Manus co-author trailer.


## PR #10 check diagnosis — Kilo Code Review

The failing `Kilo Code Review` check was inspected through the GitHub check-run API and the pull-request timeline rather than inferred from the CLI label. For head `d485b3ed4a50d21565a416b64782c68bc9ec308d` the check run reports conclusion `action_required`, output title *Insufficient credits to run review*, and summary *Review could not start because the account has insufficient credits.* The bot's issue comment on PR #10 says the same thing and offers adding credits or switching to a free model.

There are **no review records, no review comments, and no check annotations** on the pull request. The check therefore contains no code finding to fix: it aborts before analysis, so no change to the diff, tests, or documentation can turn it green.

Required fixes, in order of directness:

1. **Restore reviewer capacity.** Add credits at `app.kilo.ai` or switch the reviewer to a free model, then re-run the check on the current head.
2. **Adjust the gate.** If Kilo is not intended to block merges, remove it from the required status checks for `main`.
3. **Administrative override.** Dismiss or override the check through branch-protection administration, accepting an unaudited review.

A fresh GitHub CLI snapshot for head `d485b3e` shows the previously pending checks have resolved: **2 failing, 7 successful, 1 skipped, 0 pending**. All five CodeQL jobs and Topic Push Ref Verification passed. The second failure is the Cloudflare `Workers Builds` job for `d485b3e` (failed, not deployed), which remains uninspected per the user's Cloudflare skip. CodeRabbit is skipped because the repository is below its automatic-review threshold.

## Exact remaining Phase B statement map

The 44 attributable statements were resolved to concrete clusters from the authoritative coverage JSON. `telemetry_spool.py` holds 56 missed statements in total and `telemetry_store.py` holds 98; the gate counts only the attributable subset, so the two totals are not the Phase B requirement.

`telemetry_spool.py` clusters: bounded reader record/byte limits and OSError breaks (18, lines 351–392); file lock acquire/release including Windows paths (7, 419–444); pending-spool candidate skips (5, 841–859); directory fsync unsupported-errno handling (4, 100–123); collector transaction rollback (3, 822–824); read-lock and lease state (3, 476–489); private spool directory creation failures (3, 128–145); validation, severity, and cleanup returns (13, 189–305, 412–413, 542–605, 879).

`telemetry_store.py` clusters: resource-budget report rejections (17, 253–355); missing-metric validation (16, 370–397); writer-lock timeout and Windows unlock (10, 699–724); benchmark CSV normalization failures (9, 580–633); benchmark JSON rejections (8, 531–573); benchmark field coercion (15, 442–511); resource number and failure-metadata coercion (9, 192–230); schema, symlink, CSV-ledger, rollback, and extension guards (14, 736–1083).

The Windows-only locking branches cannot execute on the Linux runner and require platform-conditional tests; they must not be silenced with coverage exclusions or pragmas.


## Production-test tranche — 2026-12-27

The five bounded-reader templates were promoted into `tests/test_telemetry_spool.py`. The new tests cover guarded admission, record-limit, aggregate-limit, and oversized-drain `stat()` failures plus candidate-file `open()` failure. The Windows plan was given an initial test module, `tests/test_telemetry_store_windows.py`, with acquisition/release, retry, timeout, body-exception cleanup, and same-thread reentrancy cases. Linux correctly skips these five tests because the actual `os.name == "nt"` branch cannot execute there.

The validation/coercion tranche was added in `tests/test_telemetry_store_validation.py` for resource numeric boundaries, failure metadata allowlisting, benchmark identifiers, numeric values, timestamps, record defaults, and invalid contract fields.

Fresh telemetry-focused evidence:

```text
PYTHONPATH=src python3 -m pytest -q -rs \
  tests/test_telemetry_spool.py tests/test_telemetry_store.py \
  tests/test_telemetry_store_validation.py tests/test_telemetry_store_windows.py \
  tests/test_resource_budget_telemetry.py tests/test_benchmark_telemetry.py \
  --cov=autobliteratus.observability.telemetry_spool \
  --cov=autobliteratus.observability.telemetry_store \
  --cov-report=json:/tmp/autobliteratus-phaseb-telemetry.json
121 passed, 5 skipped in 5.34s
```

The fresh focused JSON measured `telemetry_spool.py` at **524/563 (93%)** and `telemetry_store.py` at **564/644 (88%)**. The five skips are Windows-only tests on Linux, not covered statements. This focused result does not replace the authoritative repository-wide aggregate JSON and does not by itself change the Phase B attribution count.


## Remaining `telemetry_spool.py` edge-case test design

The fresh focused JSON leaves 39 spool statements uncovered. The remaining lines are grouped below by contract rather than by raw line number:

| Lines | Contract | Deterministic test design |
|---|---|---|
| 103 | Non-POSIX directory fsync no-op | Patch the module's platform marker only within the helper seam, call `_fsync_directory()`, and assert no open/fsync operation. Prefer a Windows runner for the native result. |
| 121–123 | Directory fsync failure classification | Fake `os.fsync()` with an unsupported errno and assert suppression; repeat with `EIO` and assert propagation; verify descriptor closure in both cases. |
| 137, 141, 145 | Spool-directory parent/target/permission failures | Use a root-like missing-parent sentinel for the loop break; patch `mkdir`/`is_dir` to produce a non-directory target; patch `chmod`/`stat` to prove restrictive-mode failure is propagated. |
| 189 | Producer validation failure | Patch or construct an event that fails `_validate_event()` after canonical construction and assert the producer raises `ValueError` with the validation reason. |
| 224, 230 | ISO timestamp length and timezone rejection | Call `_iso_datetime()` with a 65-character value and a naive ISO string; assert `None` for both, plus a valid `Z` value as the control. |
| 244, 259 | Event shape and event-ID validation | Directly call `_validate_event()` with an exact-field mismatch and a malformed digest; assert `fields` and `event_id` reasons. |
| 304–305 | Validation exception recovery | Supply a candidate outcome with an invalid status/type through `_validate_event()` or the reader and assert the expected rejection reason without affecting later valid records. |
| 388–390 | Oversized drain crossing aggregate cap | Use a bounded oversized line whose drain reaches the aggregate limit after a partial chunk; assert the record is counted malformed and later files are not read past the cap. |
| 424–444 | Native spool lock acquire/release | On Windows, use the new msvcrt fake and assert seek, `LK_NBLCK`, `LK_UNLCK`, retry, timeout, and close behavior. On POSIX, retain the existing `fcntl` contract tests. |
| 476–477 | Lock-file open failure means held | Patch `os.open()` for an existing lock file to raise `OSError`; assert `_file_lock_is_held()` returns `True` fail-closed. |
| 489 | Active controller lease short-circuits worker scan | Make the controller lock appear held and assert `_active_lease_held()` does not inspect worker locks. |
| 542 | Read lock rejects active lease | Acquire a controller or worker lease, enter `_spool_read_lock()`, and assert `ActiveSpoolError`; release the lease in `finally`. |
| 565 | Warning severity | Directly exercise skipped, xfail, and xpassed outcomes and assert warning severity; retain failed/run-status failure as error controls. |
| 605 | Collection/database failure cleanup | Force the collection transaction or persistence operation to fail and assert the connection closes and the spool read lock is released. |
| 822–824 | Collector rollback | Fake a post-write SQL operation to raise `BaseException`; assert `ROLLBACK` is issued and the original exception propagates. |
| 841, 850–851, 855, 859 | Pending-spool candidate races | Cover absent root, invalid UUID candidate, `ActiveSpoolError`, and `FileNotFoundError` between scan and collection; assert other candidates continue and invalid spools remain retained where specified. |
| 879 | Cleanup race | Exercise `ActiveSpoolError` and `FileNotFoundError` from the read lock and assert cleanup returns `False` without deleting unrelated paths. |

The highest-value next Linux-executable targets are the fsync errno pair, lock-file open failure, active-lease/read-lock rejection, warning severity, transaction rollback, and pending-spool race cases. The Windows lock lines should be closed only by the `windows-latest` job, not by Linux simulation or coverage pragmas.


## Phase 4 final sign-off assessment

The Phase 4 target itself is complete: `pytest_plugin.py` reached **142/142 statements (100%)**, its focused tests passed, the broader telemetry suite passed, Ruff passed, version consistency passed, and no production implementation change was required for the plugin target. The subsequent bounded-reader and store tests are follow-up coverage work, not a reason to reopen the Phase 4 plugin target.

Final sign-off remains subject to these explicit limits:

1. Phase B attribution remains **221/265** in the authoritative repository-wide accounting; the focused follow-up result does not claim the remaining 44 statements are closed.
2. The strict aggregate gate was met independently at **6,596/9,419 = 70.028665%**, with a margin of two statements in that authoritative run. The later focused telemetry JSON is not a replacement for that repository-wide measurement.
3. The new Windows module has now executed successfully on `windows-latest` in run `52086899849`; the uploaded narrow-scope XML reports `telemetry_store.py` at 22.2% line coverage and 4.255% branch coverage. This verifies the real msvcrt branch execution, but does not represent full telemetry-store coverage.
4. Coverage evidence does not establish production readiness, universal backend support, accelerator qualification, real-model quality/safety, or promotion of the report-only delta stage.

The first manual Windows dispatch, run `52086571009` at commit `b57275d`, was blocked before test collection because the workflow did not install `pytest-cov`; pytest rejected the coverage arguments. This is an environment/workflow failure, not a failed locking assertion. The workflow now installs `pytest-cov` explicitly and requires a fresh run before Windows branch coverage can be signed off.

The corrected manual dispatch `52086899849` passed all five Windows locking tests, focused Ruff, version validation, and coverage artifact upload. Windows platform execution is therefore verified for the initial locking scaffold; the remaining Phase B and broader store/spool edge cases remain separate targets.
