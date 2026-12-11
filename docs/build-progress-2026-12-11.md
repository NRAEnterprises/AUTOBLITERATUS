# Build progress — 2026-12-11

## Repository baseline and release line

- The release line remains **v3.0.5**. No version declaration changed.
- `origin/main` was fetched before work and resolved to `5aeabad96abdd16ea0c45a8a0fda73f667859070`.
- The implementation is isolated on topic branch `build/specialty-quantization-export-20261211` in `/home/ubuntu/AUTOBLITERATUS-quantization-export-20261211`.
- The original dirty checkout and the restored-patch worktree were not modified. The specialty worktree started clean from the synchronized main tip.
- No credentials, keys, tokens, model weights, local databases, or build outputs were added to version control.

## Specialty pipeline structure

The specialty entry point lives beside, rather than inside, the shared orchestration code:

```text
src/autobliteratus/
├── pipeline.py                         # shared runner, transaction, firewall, and export path
└── pipelines/
    ├── __init__.py
    └── quantization_export.py           # specialty graph and callable entry point

tests/
└── test_quantization_export_pipeline.py
```

The CLI selects it with `--pipeline-profile quantization-export`. The default remains `general`. The specialty wrapper delegates to `run_pipeline`; it does not duplicate model loading, mutation authorization, transaction handling, stage implementations, export validation, or result construction.

The base dependency graph is:

```mermaid
flowchart LR
    A[Architecture detection] --> Q[Calibrated quantization]
    Q --> E[Validated model export]
```

Optional report stages are added only when requested. They describe the post-quantized model and do not depend on refusal-ablation evidence:

```mermaid
flowchart LR
    A[Architecture detection] --> Q[Calibrated quantization]
    Q --> F[Weight fingerprint]
    Q --> P[Provenance]
    F --> P
    Q --> R[Reproducibility]
    Q --> M[Memory footprint]
    A --> C[Model card]
    Q --> C
    P --> C
    R --> C
    M --> C
    A --> E[Validated export]
    Q --> E
    F --> E
    P --> E
    R --> E
    M --> E
    C --> E
```

The graph builder removes dependencies on reports that were not selected. When selected, provenance waits for the fingerprint, the model card waits for selected report inputs, and export waits for every enabled report stage. The model-card renderer labels ablation as “not run.” The general profile retains the existing dependency map and the orchestrator continues to block enabled stages whose enabled prerequisites do not complete.

The specialty graph is defined in `src/autobliteratus/pipelines/quantization_export.py`. `src/autobliteratus/pipeline.py` accepts the internal graph, validates stage IDs and graph coverage, and exposes it in plan-only output. The integration tests now run the disabled-ablation quantization/export matrix through the specialty entry point. The Llama int8 case also verifies its optional post-quantization report outputs.

## Validation results

| Check | Result |
|---|---|
| Focused specialty, run-config, orchestrator, CLI, and quantization integration suite | **47 passed in 3.89s**. The test command included all 17 quantization/export fixture combinations. |
| `PYTHONPATH=src make test` | **641 passed, 1 skipped in 21.12s**. The sole skip is the optional `pytest-xdist` worker-spool test. |
| `make lint` | **Passed** (`All checks passed!`). |
| `make lint-all` | **Passed** (`All checks passed!`). |
| `python -m py_compile` for changed modules and tests | **Passed**. |
| `make build` | **Passed**; built `autobliteratus-3.0.5.tar.gz` and `autobliteratus-3.0.5-py3-none-any.whl`. The wheel contains both `autobliteratus/pipelines/__init__.py` and `autobliteratus/pipelines/quantization_export.py`. |
| `make version-check` | **Passed** (`version consistent: 3.0.5`). |
| `git diff --check` | **Passed**. |

The first full-suite attempt found one compatibility failure: an existing test double lacked the new `pipeline_profile` attribute. CLI dispatch now defaults a missing attribute to `general`; the rerun passed all 641 tests with one optional skip. Package build emitted the existing setuptools deprecation warning for the table-form `project.license` value. It did not fail the build, and license metadata was not changed in this target.

## Scope and remaining qualification

The focused model integration cases use small random CPU models to exercise quantization, export, reload, and inference plumbing. They do not measure task quality, refusal behavior, safety, production suitability, or accelerator support. No GPU, large-checkpoint, or deployment-backend qualification is claimed. Mutation authorization and transactional export gates remain shared with the general runner; the specialty profile does not grant permission to modify a model by itself.

This is an implementation and local-validation record. The package remains at **3.0.5**; release qualification, pull-request review, and deployment approval are separate gates.
