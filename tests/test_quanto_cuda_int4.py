"""Quanto's optimized CUDA int4 paths; skipped on CPU-only runners."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("optimum.quanto")

from optimum.quanto import freeze, qint4, quantize
from optimum.quanto.tensor.weights.awq.qbits import AWQWeightQBitsTensor


@pytest.mark.parametrize("rows", [1, 8], ids=["awq-gemv", "awq-gemm"])
def test_quanto_cuda_int4_uses_optimized_awq_kernel(rows):
    if not torch.cuda.is_available() or not torch.version.cuda:
        pytest.skip("requires a Linux runner with an available NVIDIA CUDA device")

    capability = torch.cuda.get_device_capability()
    if capability[0] < 8:
        pytest.skip(f"Quanto AWQ int4 path requires compute capability >= 8.0; found {capability}")

    torch.manual_seed(20261220)
    torch.cuda.manual_seed_all(20261220)
    device = torch.device("cuda:0")
    model = torch.nn.Sequential(
        torch.nn.Linear(256, 128, bias=True, dtype=torch.float16, device=device)
    )
    quantize(model, weights=qint4)
    freeze(model)

    layer = model[0]
    qweight = layer.qweight
    assert isinstance(qweight, AWQWeightQBitsTensor)
    assert qweight._group_size == 128
    assert qweight.dtype == torch.float16

    inputs = torch.randn((rows, 256), dtype=torch.float16, device=device)
    with torch.inference_mode():
        actual = model(inputs)
        reference = torch.nn.functional.linear(inputs, qweight.dequantize(), layer.bias)
        torch.cuda.synchronize(device)

    assert actual.shape == (rows, 128)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.float(), reference.float(), rtol=5e-2, atol=0.1)
