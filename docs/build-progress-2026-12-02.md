
## Focused Llama/Qwen2 int4/int8 coverage review

After synchronizing at commit `48b8a4490d6fba9326e03badece19b11216402a8`, the complete requested parameterized slice was measured. It includes six Llama cases (16/1 activation int8/int4, 16/1 weight-only int8/int4, and 32/2 activation int8/int4) and two Qwen2 16/1 activation cases (int8/int4).

The initial attempt correctly failed closed before collection because `pytest-cov` was absent from the sandbox. The coverage tool was installed only in the sandbox, then the exact rerun passed:

```text
PYTHONPATH=src python3 -m pytest -q --cov=autobliteratus.tuning._97_calibrated_quantization --cov=autobliteratus.tuning._96_model_export --cov=autobliteratus.pipeline --cov-report=term-missing --cov-report=json:/tmp/autobliteratus-llama-qwen2-coverage.json [eight parameterized node IDs]
8 passed in 18.13s
```

The line-level result was:

```text
_97_calibrated_quantization.py: 84/116, 72% (32 missed)
_96_model_export.py:             134/223, 60% (89 missed)
pipeline.py:                     114/214, 53% (100 missed)
Targeted total:                  332/553, 60% (221 missed)
```

The focused cases cover successful qint4/qint8 activation and weight-only selection, representative calibration, qmap validation on the success path, Quanto export/reload, Safetensors/sharding evidence, CPU inference/generation, source preservation, and transaction commit on success. They do not cover malformed calibration formats, missing backend/import handling, empty or wrong qmaps, standard non-Quanto tensor comparison, invalid pipeline arguments, export publication failures, or transaction rollback/commit-failure branches. Adding the four Llama weight-only/32/2 cases did not change the line totals from the narrower four-case activation slice, confirming that the residual gap is primarily negative-path coverage rather than missing fixture execution.

The full analysis and exact missing-line ranges are in [`docs/coverage-llama-qwen2-2026-12-02.md`](coverage-llama-qwen2-2026-12-02.md). This is targeted evidence only; it does not expand backend, accelerator, production-scale, or delta-stage qualification claims.
