# Targeted Testing Plan: Raise Aggregate Coverage Above 70%

**Plan date:** 2026-12-02  \
**Baseline commit:** `176344eb76d3c3cb2e19a100ac0946465d32dffd`  \
**Baseline command:** `PYTHONPATH=src python3 -m pytest -q -rs --cov=autobliteratus --cov-report=term-missing --cov-report=json:/tmp/autobliteratus-repository-coverage-2026-12-02.json`  \
**Baseline result:** 5,688/9,289 statements covered, **61.23%**; 530 passed, 1 skipped  \
**Target:** strictly greater than **70% aggregate statement coverage**

## 1. Objective and exact threshold

The current measured denominator is 9,289 statements and the covered count is 5,688. The first integer count strictly above 70% is:

```text
floor(9,289 × 0.70) + 1 = 6,503 covered statements
6,503 − 5,688 = 815 additional covered statements required
```

The execution target is **at least 900 newly covered statements**, not merely 815. That buffer protects the milestone from small denominator changes, newly measured statements, partial closure of difficult branches, and coverage-report rounding. At the unchanged baseline denominator, 6,588 covered statements would produce approximately **70.95%** aggregate coverage.

The threshold must always be evaluated using the fresh JSON total after each phase:

```bash
PYTHONPATH=src python3 -m pytest -q -rs \
  --cov=autobliteratus \
  --cov-report=term-missing \
  --cov-report=json:/tmp/autobliteratus-coverage-current.json
```

Do not claim success from a rounded terminal percentage alone. The acceptance condition is `covered_lines / num_statements > 0.70` in the JSON result, with all tests passing except explicitly documented optional skips.

## 2. Prioritization rules

1. Close stable, executable contracts before adding tests to unavailable prototypes.
2. Prefer negative-path, persistence, rollback, malformed-input, cleanup, and lifecycle tests because the existing successful-path suites already exercise many positive paths.
3. Keep tests deterministic and local: temporary directories, tiny in-memory fixtures, seeded data, monkeypatched failure injection, and no network or model downloads.
4. Preserve the project’s status boundaries. A test can execute a prototype’s code, but it must not silently turn an unavailable or undiscoverable stage into a claimed operational capability.
5. Measure after each bounded phase. If a module’s contract is not mature enough to test without inventing behavior, record it as deferred and redirect effort to the next mature pool.
6. Maintain the distinction between statement coverage, branch coverage, backend qualification, accelerator qualification, production readiness, and universal model support.

## 3. Coverage budget and priority pools

The following pools are ordered by missed statements in the baseline report. The target column is the minimum new covered-statement contribution for planning; it is not a claim that every line is safely testable without first clarifying a contract.

| Priority | Module | Missed baseline | Planned new covered statements | Primary test focus |
|---:|---|---:|---:|---|
| 1 | `core/model_inventory.py` | 209 | 175 | schema validation, snapshot identity, graph/evidence persistence, malformed records, recovery and idempotency |
| 2 | `observability/telemetry_spool.py` | 136 | 115 | bounded spool recovery, truncation/malformed JSONL, limits, locking, orphan cleanup, fsync/error paths |
| 3 | `observability/telemetry_store.py` | 98 | 85 | schema/query error handling, duplicate/replay behavior, filtering, migration and transaction failures |
| 4 | `tuning/_41_kv_cache_auto_tuning.py` | 87 | 75 | validation, cancellation, timeout, OOM, drift, tokenizer restoration, cleanup |
| 5 | `observability/pytest_plugin.py` | 79 | 65 | controller/worker lifecycle, retries, collection errors, disabled mode, optional xdist boundaries |
| 6 | `core/modules.py` | 53 | 45 | module discovery, absent/invalid structures, deterministic ordering, unsupported shapes |
| 7 | `pipeline.py` | 50 | 45 | invalid inputs, plan-only paths, dispatch guards, audit-finalization failure, rollback/commit failure |
| 8 | `core/capability.py` | 50 | 45 | capability validation, missing metadata, incompatible evidence, deny/fallback paths |
| 9 | `core/probe.py` | 49 | 40 | probe isolation, malformed outputs, timeout/error capture, cleanup and evidence boundaries |
| 10 | `core/loader.py` | 39 | 35 | invalid model paths, device/dtype errors, optional dependency failures, offload and cleanup |
| 11 | `core/architecture_detection.py` | 38 | 30 | known/unknown architectures, malformed configs, ambiguous mappings, fail-closed results |
| 12 | `tuning/_16_anti_router_collapse_auto_tuning.py` | 52 | 40 | configuration validation, metric edge cases, rollback and unavailable-resource behavior |
| 13 | `tuning/mutation_transaction.py` | 23 | 18 | nested/invalid transaction state, commit failure, rollback idempotency, artifact cleanup |
| 14 | `tuning/mutation_firewall.py` | 6 | 5 | deny/allow boundaries and explicit unavailable-stage rejection |
| 15 | `tuning/delta_weight_export_auto_tuning.py` | 34 | 25 | only its report-only artifact contracts; do not add discoverability or promotion |
|  | **Planned contribution** | **1,004 available misses in selected pools** | **843 minimum** |  |

The first eleven pools alone contain 888 baseline misses and have a planned contribution of 755. The mutation/control and report-only export pools provide the remaining planned contribution and preserve a buffer. The overall plan therefore targets 843 statements from the primary pools plus at least 60 additional statements from secondary mature modules selected after phase measurements, for a working goal of **900+ newly covered statements**.

If a phase closes fewer lines than its target, the next phase must use the fresh JSON ranking rather than assuming the original ordering remains unchanged.

## 4. Execution phases

### Phase A — Inventory and architecture contracts

**Scope:** `core/model_inventory.py`, `core/modules.py`, `core/capability.py`, `core/probe.py`, `core/loader.py`, and `core/architecture_detection.py`.

**Test groups:**

- Create valid and invalid inventory snapshots, including missing IDs, duplicate stable IDs, malformed tensor/module metadata, unsupported evidence roles, and inconsistent parent/child relationships.
- Exercise SQLite schema initialization, repeated initialization, transaction rollback, interrupted writes, duplicate insertion, bounded record limits, and read-after-failure behavior.
- Cover model/module discovery with empty modules, absent attributes, malformed structures, deterministic ordering, and unsupported architecture/configuration names.
- Exercise capability evidence acceptance and rejection, missing evidence, incompatible capability metadata, and fail-closed fallback results.
- Run isolated probes with successful output, malformed output, raised exceptions, timeout-like failures, cleanup failure, and evidence redaction/retention boundaries.
- Test loader path/device/dtype validation, missing optional dependencies, invalid offload settings, and cleanup after partial load failure.

**Contribution gate:** at least **360 newly covered statements** across this phase, no production behavior changes solely to make a branch testable, and all existing inventory/probe contracts remain green.

### Phase B — Telemetry persistence and plugin lifecycle

**Scope:** `observability/telemetry_spool.py`, `observability/telemetry_store.py`, and `observability/pytest_plugin.py`.

**Test groups:**

- Feed valid, truncated, malformed, oversized, duplicate, and out-of-order JSONL spool records; assert bounded accounting without retaining forbidden raw contents.
- Exercise spool directory creation, owner-only permissions where supported, lock contention, orphan recovery, collector interruption, fsync fallback, and cleanup failures.
- Cover telemetry-store schema setup, replay-safe inserts, duplicate keys, malformed normalized values, filtering, empty results, transaction rollback, migration/version mismatch, and database errors.
- Exercise the pytest plugin with no database option, valid controller collection, retries, failures, collection errors, interrupted collection, worker/controller boundaries, and optional `pytest-xdist` availability handling.

**Contribution gate:** at least **265 newly covered statements** across this phase. The optional xdist case may remain skipped when the dependency is absent; the plan must not convert that skip into a pass claim.

### Phase C — Runtime controls and pipeline failure paths

**Scope:** `_41_kv_cache_auto_tuning.py`, `pipeline.py`, `_16_anti_router_collapse_auto_tuning.py`, `mutation_transaction.py`, and `mutation_firewall.py`.

**Test groups:**

- Use seeded tiny fixtures and injected failures for KV-cache validation, cancellation, timeout, OOM, drift detection, tokenizer restoration, and cleanup.
- Exercise pipeline invalid-input contracts, plan-only behavior, unsupported dispatch, audit/dependency options, audit-finalization failure, transaction rollback, commit failure, and output cleanup.
- Cover anti-router configuration and metric edge cases, missing resources, rollback, and explicit unavailable-stage behavior.
- Test nested transaction state, invalid registration, commit failure, rollback idempotency, and removal of transaction-bound published artifacts.
- Assert firewall denial for unavailable or unauthorized stages and allow only the existing explicit mutation contract.

**Contribution gate:** at least **175 newly covered statements** across this phase. These tests must not register the delta stage or imply mutation-stage promotion.

### Phase D — Report-only export contracts and adaptive reserve

**Scope:** `tuning/delta_weight_export_auto_tuning.py` report-only contracts plus the largest remaining mature pools identified by the post-Phase C JSON report.

**Test groups:**

- Add deterministic delta artifact tests for malformed metadata, checksum mismatch, baseline mismatch, output collision, tampering, cleanup, and exact reload where those contracts already exist.
- Select reserve modules by current missed-statement count, preferring callable stable modules over zero-coverage prototypes.
- If an unavailable prototype has a formally documented contract and tests can assert rejection/status behavior without executing unsupported behavior, cover only that status boundary; do not fabricate operational success paths.

**Contribution gate:** at least **100 newly covered statements**, including the adaptive reserve. This phase is the buffer needed to move from the mathematical +815 requirement toward the 900-statement execution target.

## 5. Test organization and implementation constraints

- Add tests beside the existing subsystem suites: inventory/core tests, observability tests, pipeline/transaction tests, and focused tuning tests. Keep each phase independently runnable.
- Use `tmp_path`, seeded fixtures, monkeypatching, and local fake adapters. Do not download models, call external services, or require a specific accelerator for aggregate line coverage.
- Each new test must assert an observable contract, not only execute a line. Failure-path tests must assert the error type/message boundary, state restoration, artifact deletion, or evidence redaction that the implementation promises.
- Keep optional dependencies explicit with `pytest.importorskip` or the project’s existing skip conventions. Record every skip reason in the final report.
- Do not lower coverage thresholds, exclude lines, alter `--cov` scope, or delete code solely to improve the percentage.
- Preserve `_96_model_export.py` at 100% and avoid regressions in `_97_calibrated_quantization.py` and the existing export/integration suites.

## 6. Measurement and acceptance gates

Run the focused phase suite first, then the complete suite with JSON coverage. At every phase:

```bash
PYTHONPATH=src python3 -m pytest -q -rs <phase-test-paths>
PYTHONPATH=src python3 -m pytest -q -rs \
  --cov=autobliteratus \
  --cov-report=term-missing \
  --cov-report=json:/tmp/autobliteratus-coverage-<phase>.json
```

A phase is accepted only when:

- its focused tests pass and any skip is explicitly explained;
- the complete suite passes with no newly introduced failure;
- the JSON report records the expected covered-statement gain;
- `_96_model_export.py` remains 223/223;
- `git diff --check` and the configured lint target pass;
- no generated coverage databases, caches, model artifacts, or scratch workspaces enter the commit;
- the result is recorded with commit, command, counts, skip reasons, and limitations.

The final >70% acceptance gate is:

```text
complete-suite failures = 0
aggregate covered_lines / num_statements > 0.70
model-export coverage = 223/223
all skips explicitly recorded
qualification limitations retained
```

## 7. Contingency and stopping rules

If the first three phases do not reach 70%, do not broaden indiscriminately across all 84 zero-coverage modules. Re-rank by fresh missed statements and contract maturity, then choose the next mature pools. If the denominator increases because new source is legitimately added, recalculate the threshold from the new JSON totals. If a module is an unavailable prototype, stop at status/rejection coverage unless its operational contract is explicitly promoted through the project’s milestone process.

Passing this target would establish a higher aggregate line-coverage measurement only. It would not establish production readiness, real-model quality, safety, universal model support, backend/accelerator qualification, or delta-stage promotion.
