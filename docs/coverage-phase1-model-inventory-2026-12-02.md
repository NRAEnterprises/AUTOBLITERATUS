# Phase 1 Coverage Evidence: Model Inventory — 2026-12-02

**Workflow commit before tests:** `993bb4c081eedc273764ab2a7244c6a2815ebab7`  \
**Scope executed:** inventory-focused slice of Phase A, plus the Phase A focused collection  \
**Target module:** `src/autobliteratus/core/model_inventory.py`

## Executive result

The inventory-focused Phase 1 test additions pass and improve `core/model_inventory.py` from **582/791 statements (73.5777%; 74% displayed)** to **664/791 statements (83.9444%; 84% displayed)**.

| Metric | Before | After | Delta |
|---|---:|---:|---:|
| Model-inventory statements covered | 582/791 | 664/791 | **+82** |
| Model-inventory statements missed | 209 | 127 | **-82** |
| Model-inventory coverage | 73.5777% | 83.9444% | **+10.3666 percentage points** |
| Repository statements covered | 5,688/9,289 | 5,770/9,289 | **+82** |
| Repository aggregate coverage | 61.2337% | 62.1165% | **+0.8828 percentage points** |

The repository-wide denominator remained 9,289 statements. The final post-repair complete suite passed **550 tests with 1 optional skip in 59.20 seconds** after the Phase 1 changes. The skip is `tests/test_telemetry_plugin.py:84` because `pytest-xdist` is optional.

## Commands and results

### Focused inventory baseline

```text
PYTHONPATH=src python3 -m pytest -q -rs tests/test_model_inventory.py \
  --cov=autobliteratus.core.model_inventory \
  --cov-report=term-missing \
  --cov-report=json:/tmp/autobliteratus-phase1-model-inventory-before.json
10 passed in 0.91s
core/model_inventory.py: 582/791, 73.5777% (74% display)
```

### Focused inventory result

```text
PYTHONPATH=src python3 -m pytest -q -rs tests/test_model_inventory.py \
  --cov=autobliteratus.core.model_inventory \
  --cov-report=term-missing \
  --cov-report=json:/tmp/autobliteratus-phase1-model-inventory-after.json
30 passed in 5.74s
core/model_inventory.py: 664/791, 83.9444% (84% display)
```

The focused suite grew by 20 tests and passed without skips. The tests cover safe JSON and tensor fallback behavior, partial inventories, unavailable tensor hashes and aliases, schema-version/hash refusal, snapshot collision and transaction rollback, structural-role and graph fail-closed branches, unsupported and state-restoring graph capture, FX success/failure, profile measurement validation, state-fingerprint refusal, probe bounds, unknown snapshots, and evaluation persistence.

### Phase A focused collection

The selected Phase A collection was also run:

```text
PYTHONPATH=src python3 -m pytest -q -rs \
  tests/test_model_inventory.py tests/test_architecture_layouts.py \
  tests/test_cli_validation.py tests/test_run_config.py \
  tests/test_model_mapping_registry.py tests/test_discovery_experiment_pipeline.py \
  tests/test_discovery_pipeline_isolation.py tests/test_phase_a_capability_battery.py \
  --cov=autobliteratus.core.model_inventory \
  --cov=autobliteratus.core.modules \
  --cov=autobliteratus.core.capability \
  --cov=autobliteratus.core.probe \
  --cov=autobliteratus.core.loader \
  --cov=autobliteratus.core.architecture_detection \
  --cov-report=term-missing \
  --cov-report=json:/tmp/autobliteratus-phase1-phaseA.json
82 passed in 17.53s
Selected-module total: 809/1,140, 71% display
```

Coverage emitted one non-failing warning because `autobliteratus.core.architecture_detection` was not imported by the selected tests. Its source was not counted in that focused JSON result.

### Complete repository result

```text
PYTHONPATH=src python3 -m pytest -q -rs \
  --cov=autobliteratus \
  --cov-report=term-missing \
  --cov-report=json:/tmp/autobliteratus-phase1-repository-after.json
550 passed, 1 skipped in 59.20s
SKIPPED [1] tests/test_telemetry_plugin.py:84: pytest-xdist is optional
Repository total: 5,770/9,289, 62.1165% (62% display)
```

## Remaining model-inventory work

The module has **127 missed statements** remaining. The largest remaining groups are:

- tensor conversion and metadata fallbacks: lines 67–70, 92, 94, 96, 98–106, 113–114, 118–119, 131–132, 136–137, and 147;
- named enumeration/configuration and state-dict fallbacks: 163–168, 174, 176, 182, 239, 247, 274;
- schema/file and persistence edge paths: 373, 454–459, 606–608, 643–645;
- structural graph ancestry and parent resolution: 552, 556, 564, 573;
- execution-hook compatibility, mutation restoration, and failure cleanup: 654, 725–726, 733, 736–737, 749–751, 756–757, 782–783;
- additional measurement-validation branches: 857, 875, 877, 879, 885–886;
- centrality and probe bounds/truncation/error branches: 928–930, 958, 976–977, 981–982, 1003, 1013, 1015, 1019, 1027, 1030–1037, 1044, 1047–1050;
- probe persistence/evidence binding and held-out evaluation refusal paths: 1112–1114, 1123–1147, 1176, 1182, 1189;
- build-orchestrator graph/probe mismatch and unsupported paths: 1252, 1266–1268, 1270, 1293–1300.

These are test prioritization evidence, not a claim that every remaining branch is required for production qualification.

## Phase gate status

The full Phase A plan covers six modules and requires at least 360 newly covered statements across the phase. This workflow’s measured repository-wide gain is **82 statements**, all attributable to the inventory-focused additions. Therefore:

- **Inventory-focused slice:** passed; +82 covered statements and 30 focused tests.
- **Complete-suite regression:** passed; 550 passed, 1 optional skip.
- **Full Phase A 360-statement contribution gate:** **not yet met**.
- **Next action:** continue Phase A with contract-backed tests for `core/modules.py`, `core/capability.py`, `core/probe.py`, `core/loader.py`, and architecture detection, then re-measure from a fresh full-suite JSON report.

## Limitations

This is targeted statement/line coverage evidence. It does not establish production readiness, real-model accuracy, safety or quality behavior, universal model support, backend/accelerator qualification, or mutation authorization. The inventory module remains evidence-only; candidate role assertions do not authorize edits. The optional xdist test remains explicitly skipped, and no failed test is counted as passed.
