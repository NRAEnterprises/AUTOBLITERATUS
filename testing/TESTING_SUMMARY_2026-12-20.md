# AUTOBLITERATUS testing summary — 2026-12-20

## Executive summary

The latest complete CPU test suite passed on both Linux ARM64 and Linux x86-64. The ARM Neoverse-N1 run recorded **657 passed, 0 failed, 3 skipped in 36.32 seconds**. GitHub Actions on `ubuntu-24.04` x86-64 recorded **657 passed, 0 failed, 3 skipped in 40.54 seconds**. The two skips for optimized CUDA int4 tests are expected on CPU-only runners; the third is an optional `pytest-xdist` telemetry check.

The first x86-64 attempt did not reach test execution: collection stopped with five import errors because the workflow omitted the `benchmark` and `observability` optional extras (`datasets` and `duckdb`). That failure is retained in the ledger. The workflow was corrected, pushed as `896e67c`, and the full x86-64 run then passed. The passing cross-architecture results include the Quanto CPU extension and the existing tiny int4 integration fixtures, but do not establish performance parity or real-model quality.

A manual-only CUDA job and focused tests for optimized Quanto AWQ int4 GEMV/GEMM have been added. **They have not run on a GPU.** A compatible runner could not be verified or used with the access available for this task, and the two GPU cases skipped in the CPU runs. Accordingly, this report makes no claim of CUDA kernel validation.

## Results at a glance

| Date / source | Platform | Full-suite outcome | Interpretation |
| --- | --- | --- | --- |
| 2026-12-20, `8ce1b89` | Linux aarch64, ARM Neoverse-N1; CPU execution | 657 passed, 0 failed, 3 skipped; 36.32 s | Full suite passed. Two CUDA kernel cases skipped; one optional `pytest-xdist` check skipped. |
| 2026-12-20, `8ce1b89`, [Actions run 50724131235](https://github.com/NRAEnterprises/AUTOBLITERATUS/actions/runs/50724131235) | GitHub-hosted `ubuntu-24.04`, x86-64; CPython 3.12.3; PyTorch 2.15.0+cpu | Collection failed: 5 import errors, 6 skips; no tests executed | Workflow dependency omission: missing `duckdb` and `datasets`; not an assertion failure. |
| 2026-12-20, `896e67c`, [Actions run 50724378421](https://github.com/NRAEnterprises/AUTOBLITERATUS/actions/runs/50724378421) | GitHub-hosted `ubuntu-24.04`, x86-64; CPython 3.12.3; PyTorch 2.15.0+cpu | 657 passed, 0 failed, 3 skipped; 40.54 s | Full suite passed after adding the benchmark and observability extras. |

The 36.32 s ARM and 40.54 s x86-64 figures are test-suite wall times, **not a controlled performance comparison**. The runs used different machines and runner environments, and the pytest suite is a correctness/regression suite rather than a calibrated throughput benchmark. No conclusion about relative architecture speed should be drawn from the timing difference.

## Testing history and key findings

The earlier log records an initial Ninja-path issue, followed by clean runs once the virtual environment was exposed on `PATH`. In December, the five Quanto int4 integration cases were first blocked because Quanto's C++ extension could not compile without `Python.h` at the active interpreter's include path. Installing matching CPython 3.12 development headers and building the extension with the active interpreter's include paths resolved the problem on ARM64. The native `quanto.unpack` smoke check succeeded, all five previously excluded int4 integration cases passed individually, and the full suite reached 657 passes with one optional skip. A post-push rerun on `5cace30` reproduced 657 passes, one skip in 37.21 seconds.

The x86-64 attempt added a distinct workflow issue: the job installed `dev` and `quantization` extras but the complete suite also imports benchmark and observability modules during collection. Adding `benchmark` and `observability` to both workflow dependency sets supplied `datasets` and `duckdb`. The corrected x86 run passed all 657 tests and verified the matching Python header path. This demonstrates CPU-side suite compatibility on two architectures; it does not imply that every Quanto operation is accelerated or supported on every backend.

Historical milestones—including the five earlier Quanto extension failures, the runs with those cases explicitly deselected, the CPython-header fix, and subsequent transaction/export hardening runs—remain in [`TESTING_LOG.md`](TESTING_LOG.md). The append-only [`results.csv`](results.csv) now includes the latest ARM result, the initial x86 collection failure, and the successful x86 rerun. All data rows were checked for the ledger's eight-column schema.

## CUDA int4 runner: prepared, not yet qualified

The workflow at [`.github/workflows/quanto-hardware.yml`](../.github/workflows/quanto-hardware.yml) contains a manual-dispatch CUDA job, gated by `run_cuda=true`. It targets a self-hosted runner with labels `self-hosted`, `linux`, `x64`, `cuda`, and `quanto-int4`. The test module [`tests/test_quanto_cuda_int4.py`](../tests/test_quanto_cuda_int4.py) is designed to exercise both optimized AWQ int4 paths: GEMV for a single input row and GEMM for an eight-row batch, using a compatible fp16/qint4 linear layer. The job checks the NVIDIA device, CUDA toolkit, matching Python headers, PyTorch CUDA runtime, and compute capability before testing.

The current Actions workflow does not provision a GPU host: a matching self-hosted runner must already be registered and online. A compatible runner could not be verified or used with the access available for this task, and organization-level runner inventory/configuration could not be inspected through the available GitHub integration. The CUDA job therefore remains gated and unexecuted. To finish GPU validation, an organization administrator can register a compatible Linux x86-64 NVIDIA host with the required labels and then manually dispatch the job with `run_cuda=true`. Alternatively, GitHub-managed GPU larger runners require organization-level setup and billing configuration. Standard hosted x86-64 CPU jobs are separate from those paid GPU runners; see GitHub's [larger-runner setup](https://docs.github.com/en/actions/using-github-hosted-runners/managing-larger-runners), [larger-runner workflow targeting](https://docs.github.com/en/actions/using-github-hosted-runners/running-jobs-on-larger-runners), and [Actions billing guidance](https://docs.github.com/en/billing/managing-billing-for-your-products/about-github-actions). No managed GPU runner or spending cap was configured or authorized here.

## Hardware and quality scope

The actual tested CPU architectures are Linux aarch64 and Linux x86-64. The user's inventory is not inferred—**do not assume this is my only architecture**. The project matrix also identifies NVIDIA CUDA, AMD ROCm, Apple MPS, Intel XPU, Habana HPU, and Huawei NPU as separate evaluation strata; those require their own real devices and matching software stacks. See [`hardware-matrix.md`](../docs/hardware-matrix.md) before interpreting support or planning additional runs. No result here qualifies any GPU, multi-GPU, AMD, Apple, Intel, Habana, or Huawei backend.

Quanto int4 integration cases in the existing full suite use small test fixtures and validate functional conversion/export/reload paths on CPU. The new CUDA tests specifically target kernel dispatch but remain unexecuted. Neither suite measures broad pretrained-model accuracy, hallucination rates, reasoning quality, deployment latency, or representative throughput. Those require paired model/revision and dataset runs on each actual hardware/backend, with controlled dtype, calibration, batch/sequence lengths, and repeated measurements; the hardware matrix describes these controls.

## Runner references

- [GitHub-hosted runner specifications](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) and [choosing a runner](https://docs.github.com/actions/using-jobs/choosing-the-runner-for-a-job)
- [Self-hosted runner concepts](https://docs.github.com/en/actions/concepts/runners/self-hosted-runners)
- [NVIDIA GPU GitHub Actions setup guide](https://docs.nvidia.com/datascience/deployment/latest/developer/ci/github-actions/)
