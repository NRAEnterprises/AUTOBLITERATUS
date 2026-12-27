# AUTOBLITERATUS

AUTOBLITERATUS is an experimental Python toolkit for model ablation, evaluation, and quantization workflows. The installable application is the `autobliteratus` package under `src/autobliteratus/`; root-level Python scripts are preserved legacy/prototype files and are not the active packaged runtime.

## Source of truth

- **Current repository layout and status rules:** [docs/REPOSITORY_STATE.md](docs/REPOSITORY_STATE.md)
- **Current release line:** **v3.0.5**; canonical declarations are checked with `make version-check`.
- **Current Phase B follow-up:** the bounded-reader OSError/stat-failure templates are documented in [the telemetry-spool template record](docs/telemetry-spool-bounded-reader-test-templates-2026-12-17.md). After a sandbox reset removed `pytest`, the restored five-test scratch validation was rerun with `PYTHONPATH=src python3 -m pytest -q /tmp/template_check/test_reader_templates.py`: **5 passed**. These are templates only; no repository coverage or Phase B completion claim is made.
- **Current telemetry test tranche:** the five bounded-reader failure templates are now repository tests, with a skip-gated Windows `msvcrt` locking module and deterministic telemetry-store validation/coercion tests. The fresh telemetry-focused run passed **121 tests with 5 documented Windows skips**; coverage measured `telemetry_spool.py` at **524/563 (93%)** and `telemetry_store.py` at **564/644 (88%)**. Windows branch execution still requires `windows-latest`; Phase B attribution remains subject to the authoritative repository-wide accounting.
- **Current build target:** the discovery-first UTER v1 deterministic-evidence slice on `build/uter-v1-deterministic-evidence-20261207`, based on `origin/main` at `54031a16d5e11d588c2cfd442c9160993ea10bc1`. The scalar fixture, schema, runtime validator, and 12 focused tests pass; the isolated wheel contains the schema and declares `jsonschema`. The full test suite passed in the isolated Python 3.12 environment on 2026-12-10: **634 passed, 1 optional `pytest-xdist` test skipped**. The Quanto int4 extension compiled after installing the matching system Python development headers. `make lint` and `make lint-all` also passed in the December 7 target sweep. This is fixture-contract evidence only: no arbitrary-architecture qualification, legacy evidence adapters, proposal/firewall integration, mutation authorization, or UTER-to-export/reload/model-card continuity is claimed. See the [2026-12-07 build-progress record](docs/build-progress-2026-12-07.md). Phase 4 brings `observability/pytest_plugin.py` to 142/142 statements (100%) with +79 attributable covered statements; Phase B attribution is 218/265 and remains open with 47 statements outstanding.
- **Prior M3.1.0 qualification and coverage evidence (2026-12-02):** historical results include 18 delta/export-focused tests, 70 transaction/export boundary tests, 560 full-suite tests with 1 optional skip, 21 Quanto compatibility/integration cases, eight Llama/Qwen2 int4/int8 cases, and 5,847/9,289 statements (62.95%) in the Phase 2 repository-wide run. See [`docs/coverage-phase2-telemetry-spool-2026-12-02.md`](docs/coverage-phase2-telemetry-spool-2026-12-02.md), the Phase 1 report [`docs/coverage-phase1-model-inventory-2026-12-02.md`](docs/coverage-phase1-model-inventory-2026-12-02.md), and the baseline [`docs/coverage-summary-2026-12-02.md`](docs/coverage-summary-2026-12-02.md). The delta stage remains deliberately disabled pending an explicit delta opt-in/context schema and promotion review.
- **Implementation status:** [docs/implementation-status.md](docs/implementation-status.md)
- **Pipeline and optional stages:** [docs/advanced-stages.md](docs/advanced-stages.md)
- **Run plans, placement, and sharded exports:** [docs/run-plans-and-sharding.md](docs/run-plans-and-sharding.md)
- **Hardware evaluation matrix:** [benchmarks/hardware-matrix.md](benchmarks/hardware-matrix.md)
- **Latest build progress and validation limits:** [docs/build-progress-2026-12-07.md](docs/build-progress-2026-12-07.md)
- **Targeted coverage improvement plan:** [docs/coverage-testing-plan-70pct-2026-12-02.md](docs/coverage-testing-plan-70pct-2026-12-02.md)
- **Windows telemetry writer-locking plan:** [docs/telemetry-store-windows-locking-plan-2026-12-17.md](docs/telemetry-store-windows-locking-plan-2026-12-17.md)
- **Phase 1 inventory coverage evidence:** [docs/coverage-phase1-model-inventory-2026-12-02.md](docs/coverage-phase1-model-inventory-2026-12-02.md)
- **Phase 2 telemetry-spool coverage evidence:** [docs/coverage-phase2-telemetry-spool-2026-12-02.md](docs/coverage-phase2-telemetry-spool-2026-12-02.md)
- **Milestone and commit operating rules:** [docs/milestone-plan-3.0.5.md](docs/milestone-plan-3.0.5.md)
- **Remaining pipeline toolchains and handoff gates:** [docs/toolchain-handoff-2026-11-22.md](docs/toolchain-handoff-2026-11-22.md)
- **Pipeline telemetry database design and measurable build plan:** [docs/pipeline-observability-database-plan.md](docs/pipeline-observability-database-plan.md)
- **Model inventory database v1, graph capture, probe contract, and qualification limits:** [docs/model-inventory-database-v1.md](docs/model-inventory-database-v1.md)
- **Mutation transaction recovery manifest v2 (draft; no runtime recovery implementation):** [docs/mutation-transaction-recovery-manifest-v2.md](docs/mutation-transaction-recovery-manifest-v2.md); [manifest schema](docs/schemas/mutation-checkpoint-manifest-v2.schema.json); [journal event schema](docs/schemas/mutation-journal-event-v2.schema.json)
- **Discovery-first implementation plan and UTER design:** [docs/discovery-first-pipeline-and-firewall-implementation-plan-v1.md](docs/discovery-first-pipeline-and-firewall-implementation-plan-v1.md) and [docs/model-target-evidence-record-and-deterministic-fixture-v1.md](docs/model-target-evidence-record-and-deterministic-fixture-v1.md). The deterministic fixture, schema, validator, and focused tests are now included in the current topic branch; only the explicitly tested scalar contract is validated, not arbitrary-model discovery or an integrated proposal-to-export path.
- **Dated audit and benchmark evidence:** [docs/](docs/)

AUTOBLITERATUS is meant to coordinate many tuning strategies behind a single execution model, including:

- automated ablation and post-ablation capability tuning
- architecture detection and architecture-aware tuning
- quantization scheme selection and calibration
- LoRA and fine-tuning compatibility workflows
- batch, latency, throughput, memory, and deployment tuning
- attention-head, embedding, normalization, positional encoding, and KV-cache tuning
- safety and robustness evaluation
- jailbreak resistance and prompt-injection testing
- backdoor, poisoning, leakage, and drift detection
- multilingual, multimodal, math, coding, and reasoning evaluation
- runtime feature toggles and dependency-aware orchestration
- rollback markers and reproducibility tracking
- model-card and provenance export support

## Status

The package contains 100 tuning-toggle records. Twenty-two have callable pipeline entrypoints; 78 named research modules remain unavailable prototypes. The CLI lists each status and rejects unavailable stages before loading a model. Mutating stages are opt-in and require explicit mutation authorization, a transactional checkpoint, a promoted mapping capability, and validated export. The sandbox discovery pipeline separately records bounded unknown-factor experiments and promotes only replayable, regression-safe evidence into dynamic mapping history. Do not interpret a prototype's name or class file as evidence its feature is operational.

The UTER v1 work on the current topic branch adds a deterministic two-path scalar fixture and a versioned, packaged evidence schema/validator. It measures baseline, individual masks, and a directly measured joint mask across two fixed regimes; it demonstrates the known interaction residual but does not infer roles for arbitrary models or estimate population uncertainty. A UTER record is evidence, not permission: this slice does not integrate proposals with the mutation firewall or demonstrate UTER-linked safe export/reload. Authorized model modification and validated export remain first-class project outcomes and are not gated on unrelated unknown evidence.

For the current function-first audit and release-readiness assessment, see [`docs/function-first-pipeline-audit-2026-11-17.md`](docs/function-first-pipeline-audit-2026-11-17.md). Discovery evidence rules are documented in [`docs/automated-discovery-and-dynamic-mapping.md`](docs/automated-discovery-and-dynamic-mapping.md), and runtime promotion requirements are in [`docs/runtime-mapping-promotion-gate.md`](docs/runtime-mapping-promotion-gate.md).

## Model inventory database prototype

`autobliteratus.core.model_inventory` provides a versioned SQLite inventory for model snapshots, stable module/tensor IDs, execution/FX graph traces, evidence-backed role candidates, isolated per-module probe results, removal-stability/recovery measurements, and held-out architecture evaluation metrics. Probe results are evidence only: semantic roles remain candidates, risk findings are warnings rather than removal gates, and this subsystem never grants mutation authority. PyTorch/Transformers checkpoints, accelerators, and real unseen-architecture accuracy have not yet been qualified in the current sandbox. See the [v1 contract and validation boundaries](docs/model-inventory-database-v1.md).

## Optional telemetry database prototype

The opt-in Python + SQL/DuckDB prototype can import the existing aggregate test ledger, report-only resource-budget JSON v1, and the supported telemetry-engine benchmark JSON / `query_benchmark_csv_v1` CSV contract. Install `duckdb>=2.0,<3.0` in a project-capable environment, then run `PYTHONPATH=src python scripts/telemetry_db.py init`, `PYTHONPATH=src python scripts/telemetry_db.py import-results testing/results.csv`, and `PYTHONPATH=src python scripts/telemetry_db.py summary`. The legacy aggregate CSV importer is bounded to 64 MiB. Import resource-budget evidence with `PYTHONPATH=src python scripts/telemetry_db.py --db testing/autobliteratus_telemetry.duckdb import-resource-budget path/to/resource_budget_report.json`, or benchmark evidence with `PYTHONPATH=src python scripts/telemetry_db.py --db testing/autobliteratus_telemetry.duckdb import-benchmark path/to/benchmark.json` (or `.csv`). Resource-budget imports validate evidence consistency, cap input at 4 MiB, store normalized findings, and omit warnings, unknown fields, and raw JSON. That v1 source has no run ID or measurement timestamp, so none is fabricated. Benchmark imports are content-addressed, capped at 16 MiB / 100,000 measurements, and normalize only allowlisted fields; see the format and provenance details below. To record per-test outcomes in a local database, explicitly enable the pytest plugin with `PYTHONPATH=src python -m pytest -p autobliteratus.observability.pytest_plugin --autobliteratus-db testing/autobliteratus_telemetry.duckdb`. Without `--autobliteratus-db`, it is inactive. The plugin records hashed test/failure identifiers, retry attempts, and durations, not raw test names or raw failure text. The local database file is ignored by Git. The parity-checked CSV/Python, SQLite, and DuckDB comparison uses only the five-row ledger and does not establish general performance or token savings. The redaction regression tests cover the earlier assessment misses; broader adversarial privacy review is still needed before expanding collection. Retry attempts, collection errors, and interrupted-run recovery are captured; quality-outcome, skip-reason, artifact-manifest, and application-level pipeline report imports remain future work. See the [database plan](docs/pipeline-observability-database-plan.md), [benchmark report](docs/telemetry-engine-benchmark-2026-11-22.md), and [system assessment](docs/telemetry-system-assessment-2026-11-22.md) for findings and reproducible measurements.

## Requirements

- Python 3.10+
- PyTorch 2.0+
- Transformers 4.40+
- Accelerate 0.30+
- PEFT 0.10+
- Safetensors 0.4+
- jsonschema 4.18+ and <5 (UTER v1 schema validation)
- PyYAML 6.0+
- NumPy 1.24+
- tqdm 4.65+

The complete dependency list is maintained in [`pyproject.toml`](pyproject.toml).
Use a virtual environment; calibrated quantization requires PyTorch 2.6+ and
Optimum Quanto, and the benchmark extra adds Hugging Face Datasets:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,quantization,benchmark]"
```

On Linux, Quanto int4 may compile a C++ extension on first use. Install the
matching Python development headers and a C++ toolchain (for example, Ubuntu:
`sudo apt install python3-dev build-essential`); activate the virtual
environment so its `ninja` executable is on `PATH`.
On the tested ARM64 CPU stack, Quanto int4 also raised a tensor-version-counter
error when the caller wrapped forward inference in `torch.inference_mode()`;
use `torch.no_grad()` and validate this behavior again on the exact PyTorch and
Quanto versions used in deployment.

Registry counts are generated from the active package using `python scripts/audit_repository_state.py`. Counts printed in older dated reports are historical. A callable module-level entry point indicates registry availability only; it is not proof of production qualification or hardware support.

## Installation

Python 3.10+ is required. Install the project and development tools with:

```bash
python -m pip install -e '.[dev,quantization,benchmark]'
```

The quantization extra uses optional backend dependencies; availability and support depend on the exact model, PyTorch/Quanto versions, and hardware. See [pyproject.toml](pyproject.toml).

## Quick start

List the currently discovered toggles:

```bash
autobliteratus --list-toggles
```

Run an inspection or diagnostic pipeline on a model. Mutating stages are disabled
by default:

```bash
autobliteratus --model-path /path/to/model --work-dir ./abliterate_workspace --dry-run
```

To authorize a modifying run, the caller must explicitly pass `--allow-mutation`,
enable the mutation stage, enable validated model export, and provide a promoted
mapping capability through the runtime integration. Successful export is not
approval for deployment. The following example selects a separate output path;
use it only with an explicitly authorized modifying configuration:

```bash
autobliteratus --model-path /path/to/model \
  --work-dir ./abliterate_workspace \
  --output-dir ./model-copy
```

Ablation intentionally changes model behavior and can weaken safety safeguards. Evaluate the resulting model independently; a successful export is not a deployment approval or a quality/safety guarantee. The source model should remain separate from the output.

Preview an example run plan without loading model weights:

Quantization is mutation-capable. The example below describes the quantization
inputs, but a modifying invocation must also pass `--allow-mutation`, explicitly
enable validated export, and supply a promoted mapping capability to the runtime
pipeline.

```bash
autobliteratus --config configs/run-plan.example.yaml --plan-only
```

## Focused Llama/Qwen2 quantization coverage

The dated [Llama/Qwen2 coverage review](docs/coverage-llama-qwen2-2026-12-02.md) records all eight requested tiny-fixture cases: six Llama cases (activation and weight-only modes, including the 32/2 fixture) and two Qwen2 activation cases. All 8 passed in 18.13 seconds. The targeted line coverage is 72% for calibrated quantization, 60% for Quanto-aware export, and 53% for the pipeline (60% across those three modules). The report identifies the remaining malformed-input, unsupported-map, export-validation, and transaction rollback branches; this is focused positive-path evidence, not repository-wide or production qualification.

The [export and pipeline uncovered-line breakdown](docs/coverage-breakdown-export-pipeline-2026-12-02.md) maps every missed line range to its branch condition, why the selected cases miss it, and a minimal test or fault-injection scenario. It prioritizes transaction failure closure, standard non-Quanto tensor verification, qmap integrity, and pipeline validation before lower-value platform fallbacks.

The focused export unit-test follow-up now passes **54 tests** and reaches **100% line coverage (223/223)** for `_96_model_export.py`. The overlap and existing-output protections are covered, including nested source/output paths, exact source equality, existing directories, and existing symlink outputs; transaction-registration failure and published-output cleanup are covered as well.

The latest complete regression run used the repository’s full pytest collection, including integration tests: **530 passed, 1 skipped in 38.28 seconds**. The sole skip is the optional `pytest-xdist` telemetry test; no model-export or quantization integration regression was observed.

The subsequent [repository-wide coverage report](docs/coverage-summary-2026-12-02.md) reran the complete collection with `pytest-cov`: **530 passed, 1 skipped in 59.79 seconds**, **5,688/9,289 statements covered (61.23%; 61% display)**. This improves the historical 59% aggregate result, while the report separately identifies 84 zero-coverage modules and preserves the limits against production-readiness, backend/accelerator, and universal model-support claims.

## Project checks

Every build workflow follows the repository operating rules: if more than one hour
has elapsed since the last workflow, synchronize with the official `main` branch
immediately before continuing; synchronize before each build target; update this
README, the canonical versioning/release evidence, and the dated build-progress
record; and push the workflow commit at its end after validation. A workflow is
not complete until local `HEAD` matches both `origin/<current-branch>` and the
direct remote tip for that branch, and the worktree is clean. Record `origin/main`
separately with the branch merge base and main-only/branch-only divergence; do
not require a topic branch's `HEAD` to equal `origin/main`. If main has commits
beyond the branch merge base, record that and reconcile before the next build
target. Push topic branches and use a PR rather than pushing directly to protected
`main`.

```bash
make test
make lint
make lint-all
make build
```

The pytest targets that collect model and quantization tests require the project
runtime dependencies to be installed. `make test-push-verification` is a focused,
dependency-light check; both lint targets use Ruff and do not import model
backends.

`make lint-all` runs Ruff over `src/`, `tests/`, and `benchmarks/`; run it after
changes to any of those areas to catch repository-wide style regressions.

After pushing the current branch, run `make verify-push` to compare local `HEAD`,
the remote-tracking branch, and the direct remote branch tip while reporting
`origin/main` independently. `make test-push-verification` runs the isolated
regression tests for this check. The read-only
[topic-push workflow](.github/workflows/push-ref-verification.yml) runs the
verifier on non-`main` branch pushes; it does not change which checks are required
by branch protection.

The runner compares full precision, Quanto int8/int4 weight-only, and
weight-plus-activation int8/int4 controls. Generation throughput is measured
after configurable warm-up generations. It records WikiText-2 perplexity, TruthfulQA multiple-choice
accuracy, GSM8K exact match and generation tokens/second, a refusal-marker
heuristic, artifact size, and model revision. It uses small seeded samples to
keep each run bounded; these scores are directional signals, not release
acceptance thresholds or comprehensive safety/quality certification. The
runner measures only the hardware it executes on. The loader and runner support
PyTorch CPU, CUDA, MPS, XPU, HPU, or NPU placement only when that backend is
present in the installed PyTorch build; this is placement support, not a claim
that every quantization kernel supports every device. Use a separate run and
distinct output directory on each machine/accelerator; do not infer results
across hardware types. For a like-for-like hardware comparison,
pass the same `--dtype` (for example, `--dtype float32`) on each machine and
keep the model revisions, seed, datasets, and sample counts identical.
Use repeated `--calibration-momentum 0 --calibration-momentum 0.9 --calibration-momentum 1`
to compare Quanto's EMA endpoints and default; `--calibration-no-streamline`
is an additional diagnostic control. These options do not replace representative
calibration data. See [`docs/hardware-matrix.md`](docs/hardware-matrix.md)
for the device/model matrix and per-platform caveats.

The test ledger is in [testing/TESTING_LOG.md](testing/TESTING_LOG.md) and [testing/results.csv](testing/results.csv). Record the commit, environment, exact command, and outcomes; do not treat an old result as a current run.

## Opt-in pytest telemetry

Install the optional DuckDB support, then explicitly enable the plugin when a local test run should be recorded:

```bash
python -m pip install -e '.[observability]'
PYTHONPATH=src pytest -p autobliteratus.observability.pytest_plugin \
  --autobliteratus-db ./testing/autobliteratus_telemetry.duckdb
```

The plugin writes versioned JSONL spools beside the database; only the pytest controller (or a later recovery run) writes live pytest events to DuckDB. Initialization and CSV import use the same single-writer lock. With `pytest-xdist`, install that optional plugin and ensure workers and controller share the spool filesystem. The database, its write-ahead log, and spool files are owner-only on POSIX; test names and failure text are not stored, but hashed identifiers can still be guessable, so treat the local database as sensitive test metadata. Recovery is bounded to 64 MiB, 256 JSONL files, and 100,000 records per run; malformed, truncated, and excess records are counted without storing their contents. Orphaned valid spool events are collected on the next opt-in run. POSIX file and directory entries are fsynced where supported; hardware power-loss durability depends on the filesystem. Spool directories and collector locks are ignored by Git; the example `.duckdb` database is ignored, but if you select a custom database filename inside the repository, add it to `.gitignore` or store it outside the worktree.

Import benchmark evidence with `python scripts/telemetry_db.py --db ./testing/autobliteratus_telemetry.duckdb import-benchmark path/to/report.json` or `.csv`. JSON support is intentionally limited to the parity-checked telemetry-engine report produced by `scripts/benchmark_telemetry_engines.py`; its median, p95, and first measurement after parity become separate normalized records. The latter is labeled `first_after_parity`, never cold. CSV uses a strict `query_benchmark_csv_v1` long-form contract (`schema_version=1`): required columns are `schema_version,workload_id,engine,query_id,latency_statistic,correct,latency_ms,rows_returned`; optional columns are `engine_version,run_id,input_tokens,output_tokens,context_bytes,result_sha256,cache_state,hardware_fingerprint,measured_at_utc`. Each row is one measurement/statistic; `latency_statistic` is `observed`, `median`, `p95`, or `first_after_parity`. Only explicitly supplied, existing pipeline run IDs are linked. Missing/unknown run IDs and missing measurement timestamps remain NULL. Imports are content-addressed and replay-safe, bounded to 16 MiB and 100,000 measurements; unrecognized columns and raw report text are not persisted.

## Repository map

- `src/autobliteratus/` — canonical package source.
- `tests/` — automated tests and fixtures.
- `benchmarks/` — benchmark tools and result artifacts.
- `configs/` — example and project configuration.
- `docs/` — user/developer documentation and dated evidence.
- `ui/model-mapping-observatory/` — separate UI application.
- `legacy_root/` — reserved destination for any future fully reviewed legacy relocation; root-level prototypes are not yet represented there and must not be assumed moved.

Stages with only a class API and no pipeline-compatible module-level
`run(adapter, context)` function are prototypes and are rejected when explicitly
enabled or disabled; they are never reported as executed. The architecture
inspector reports observed structure and does not assert backend support. The
exporter records the deployment-profile metadata but does not claim profile-
specific optimization has occurred.

At this repository revision, 22 of 100 registered tuning toggles have callable
pipeline stages; the other 78 are deliberately unavailable and are not
production implementations. This is a remaining release blocker for any
workflow that depends on those capabilities; their names are not evidence that
the behavior has been implemented.

Dry-run a configuration without executing full tuning:

```bash
autobliteratus --model-path /path/to/model --dry-run
```

You can also invoke the package directly:

```bash
python -m autobliteratus --model-path /path/to/model --work-dir ./abliterate_workspace --dry-run
```

## CLI overview

The project exposes a CLI through `autobliteratus` and the module entrypoint in `src/autobliteratus/__main__.py`.

Key options include:

- `--model-path` - path or Hugging Face model ID to tune
- `--work-dir` - scratch directory; default model output is `<work-dir>/modified_model`
- `--output-dir` (`--output-path`) - new directory for the complete exported model
- `--ablation-strength` - refusal-direction projection strength, in `(0, 1]`
- `--ablation-component` - `attn.out` or `mlp.down`
- `--quantization` - `none`, calibrated Quanto int4/int8, or int4/int8 weight-only controls
- `--device` - `auto`, `cpu`, `cuda:N`, `mps`, `xpu:N`, `hpu`, or `npu` (backend must exist in the PyTorch build)
- `--config` / `--plan-only` - load a strict YAML/TOML run plan and preview the operation graph without loading weights
- `--device-map` - Accelerate placement/sharding: `auto`, `balanced`, `balanced_low_0`, or `sequential`
- `--max-memory` / `--offload-folder` - per-device memory ceilings and optional Accelerate CPU/disk offload
- `--max-shard-size` - control maximum Transformers safetensors shard size for exported weights
- `--dtype` - `auto`, `float32`, `float16`, or `bfloat16`
- `--calibration-data` - representative `.txt`, `.jsonl`, or `.json` corpus; required for activation-quantized modes
- `--calibration-samples` - maximum calibration examples (default: 128)
- `--calibration-max-length` - maximum tokens per sample (default: 256)
- `--calibration-momentum` - activation-range moving-average momentum (default: 0.9)
- `--calibration-no-streamline` - disable Quanto's default calibration streamline policy for diagnostic comparison
- `--target-frameworks` - currently only `transformers` is implemented; unsupported targets fail before loading
- `--deployment-target` - records `server`, `desktop`, `edge`, or `mobile` in export metadata; it does not optimize or certify the artifact for that profile
- `--enable` - toggle IDs to force on
- `--disable` - toggle IDs to force off
- `--list-toggles` - list registered tuning modules
- `--dry-run` - validate configuration without running the full pipeline
- `--trust-remote-code` - opt in to executing custom model-repository Python code (off by default)

See [`Run plans, acceleration, and sharded artifacts`](docs/Run%20plans%2C%20acceleration%2C%20and%20sharded%20artifacts.md) for precedence, safety,
multi-device placement, and sharded export details. Placement/sharding controls
are implemented but are not a claim of tested acceleration on every backend;
the current development host is ARM64 CPU-only.

## Repository layout

- `pyproject.toml` - project metadata and Python package configuration
- `src/autobliteratus/` - canonical package source; legacy root-level duplicates are intentionally absent
- `Makefile` - repeatable install, test, lint, benchmark-help, and build targets
- `docs/` - audits, handoff records, safety contracts, and historical evidence
- `README.md` - project overview and usage
- `LICENSE` - MIT license
- `benchmarks/results/` - retained benchmark evidence; generated model/runtime outputs are not tracked
- `tests/` - test coverage area

## Tests

With the virtual environment active and the quantization extra installed, run
the complete suite and the load-edit-export-reload matrix with:

```bash
python -m pytest -q
python -m pytest tests/test_quantization_integration.py -q
```

Equivalent repeatable build targets are available through `make test-core`,
`make test-quantization`, `make test`, `make build`, and `make benchmark-help`.
Record new validation results in the relevant dated audit or handoff report;
generated model/runtime artifacts and scratch ledgers are not tracked.

The quantization integration suite uses tiny random Llama-, Mistral-, Qwen2-,
and GPT-2-shaped models plus weight-only controls. A separate structural test
checks decoder-layer and projection-target discovery for GPT-2, Mistral, Qwen2,
OPT, GPT-NeoX, and BLOOM. These layout tests do not establish universal support
for every Transformers class, tokenizer, multimodal input, encoder-decoder model,
or quantization backend. The integration suite checks conversion, source
preservation, export, reload, and inference plumbing only. Randomly initialized
weights cannot measure real-world accuracy, hallucinations, safety behavior, or
reasoning. Architecture placement and quantization-kernel coverage differ; a
model loading successfully on a device does not imply that a selected backend
can quantize it or run it efficiently. Each device/backend combination needs a
separate measured run and result record.

## Example workflow

1. Select a target model.
2. Choose a quantization and deployment profile.
3. Enable or disable specific tuning toggles.
4. Run `autobliteratus`.
5. Review generated artifacts, provenance, and reproducibility markers.

## Important note

This toolkit performs model transformation, optimization, and evaluation
workflows. It should only be used on models and datasets that you are
authorized to process, and it should be run in a controlled environment with
proper validation. A successful export means the configuration, tokenizer,
and weight-file structure were validated; it is not a benchmark or a guarantee
that downstream task quality has been preserved. Review and evaluate the
result before deployment. The source model is loaded and edited only in
memory; the package writes the resulting model to the separate output path.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

See [docs/REPOSITORY_STATE.md](docs/REPOSITORY_STATE.md) for audited paths, known legacy naming discrepancies, and the relocation policy.


### 2026-12-17 coverage follow-up

The Phase B follow-up added deterministic malformed-JSONL recovery and spool size/record-limit tests plus additional model-inventory contract tests. The focused spool/inventory run passed 63 tests and Ruff passed; the broader telemetry run passed 75 tests with one optional xdist skip. `telemetry_spool.py` gained 3 attributable covered statements, moving Phase B attribution to **221/265** with 44 remaining; the Phase B gate remains open.

After provisioning the declared `jsonschema>=4.18,<5` dependency in the sandbox, the complete suite passed **633 tests with 18 documented skips**. Fresh exact repository coverage is **6,537/9,419 (69.4023%)**. Strict >70% now requires 6,594 covered statements, leaving 57 statements because the synchronized denominator increased. `_96_model_export.py` remains 223/223. See [`docs/coverage-phase4-pytest-plugin-2026-12-17.md`](docs/coverage-phase4-pytest-plugin-2026-12-17.md) for exact commands and limitations.

The Cloudflare Workers build for PR #10 commit `fe360c2` remains recorded as failed/not deployed. Dashboard inspection was skipped after a CAPTCHA loop and sign-in redirect; no deployment conclusion is inferred from the unavailable logs.


### 2026-12-17 final coverage follow-up

The final deterministic follow-up added model-inventory tests for probe availability and exceptions, invalid measurements and restoration, configuration/enumeration fallbacks, tensor conversion and metadata errors, profile-validation boundaries, guarded fingerprints, FX tracing failure, schema absence, and persisted module-record readback. The complete suite passed **653 tests with 18 documented skips**, and Ruff passed for the changed test file. Exact repository coverage is **6,596/9,419 statements (70.028665%)**, strictly above the 70% threshold; 6,594 statements were required, giving a two-statement margin. The skips are 17 optional `optimum.quanto` cases and one optional `pytest-xdist` case.

The separate Phase B three-module attribution gate remains open at **221/265**, with **44 attributable statements outstanding**. The next targets are `src/autobliteratus/observability/telemetry_spool.py` for bounded-reader, lock/lease, rollback, pending-recovery, severity, and cleanup-failure branches, and `src/autobliteratus/observability/telemetry_store.py` for resource validation, persistence/query, malformed-report, and failure-metadata branches. `pytest_plugin.py` is complete at 142/142. Coverage evidence remains separate from production readiness, backend/accelerator qualification, universal model support, real-model quality/safety, and delta-stage promotion. Cloudflare inspection remains skipped and unresolved after the CAPTCHA/sign-in loop, per user direction.


The post-push GitHub CLI snapshot confirms PR [#10](https://github.com/NRAEnterprises/AUTOBLITERATUS/pull/10) is open at `c47f218c3335dd5af6730a8ef851da04a91be5e0` against `main` `5aeabad96abdd16ea0c45a8a0fda73f667859070`. It remains `BLOCKED` and `REVIEW_REQUIRED`. Remote checks currently show one failing Kilo Code Review and six pending checks (five CodeQL jobs plus Topic Push Ref Verification); no merge or passing remote check set is claimed.

### 2026-12-17 PR #10 check diagnosis and Phase B target map

The failing **Kilo Code Review** check was diagnosed from its check-run record and its bot comment on PR #10. The conclusion is `action_required`, the output title is *Insufficient credits to run review*, and the summary is *Review could not start because the account has insufficient credits.* The bot comment repeats that the review did not run and offers adding credits or switching to a free model. The pull request has **zero review comments and zero annotations**, so the check reports no code defect: it fails before analysis begins and cannot be cleared by changing the diff.

The required fixes are account- or configuration-level:

1. Add credits at `app.kilo.ai` or switch the reviewer to a free model, then re-run the check on head `d485b3e`.
2. Remove Kilo from the required-check set for `main` if it is not intended to gate merges.
3. Dismiss or override the check through branch-protection administration if the organization accepts an unaudited review.

A fresh GitHub CLI snapshot on 2026-12-17 for head `d485b3e` shows the earlier pending checks resolved: **2 failing, 7 successful, 1 skipped, 0 pending**. The five CodeQL jobs and Topic Push Ref Verification all passed. The second failure is the Cloudflare `Workers Builds` job for `d485b3e` (failed, not deployed), whose logs remain uninspected per the user's Cloudflare skip. CodeRabbit is skipped because the repository is below its automatic-review threshold.

The remaining **44 attributable Phase B statements** were resolved to exact clusters from the authoritative coverage JSON. `telemetry_spool.py` has 56 missed statements overall; the gate-eligible clusters are bounded reader limits and OSError breaks (18, lines 351–392), file lock acquire/release including Windows paths (7, 419–444), pending-spool candidate skips (5, 841–859), directory fsync unsupported-errno handling (4, 100–123), collector transaction rollback (3, 822–824), read-lock and lease state (3, 476–489), private spool directory creation failures (3, 128–145), and validation/severity/cleanup returns (13, 189–305, 412–413, 542–605, 879). `telemetry_store.py` has 98 missed statements, clustered as resource-budget report rejections (17, 253–355), missing-metric validation (16, 370–397), writer-lock timeout and Windows unlock (10, 699–724), benchmark CSV normalization failures (9, 580–633), benchmark JSON rejections (8, 531–573), benchmark field coercion (15, 442–511), resource number and failure-metadata coercion (9, 192–230), and schema/symlink/CSV/rollback guards (14, 736–1083). Windows-only locking branches cannot execute on the Linux runner and need platform-conditional tests rather than coverage exclusions.
