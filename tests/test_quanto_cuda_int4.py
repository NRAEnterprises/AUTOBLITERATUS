"""Quanto's optimized CUDA int4 paths; skipped on CPU-only runners."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("optimum.quanto")

from optimum.quanto import freeze, qint4, quantize
from optimum.quanto.library import is_extension_available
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


def _require_awq_cuda(device):
    if not torch.cuda.is_available() or not torch.version.cuda:
        pytest.skip("requires a Linux runner with an available NVIDIA CUDA device")
    capability = torch.cuda.get_device_capability(device)
    if capability[0] < 8:
        pytest.skip(f"Quanto AWQ int4 path requires compute capability >= 8.0; found {capability}")
    if not is_extension_available("quanto_cuda"):
        pytest.skip("Quanto CUDA extension is unavailable; AWQ int4 dispatch cannot be validated")


def test_quanto_cuda_int4_rejects_cpu_input_for_cuda_awq_weight():
    """A CUDA AWQ weight must error on CPU input, never silently fall back."""
    device = torch.device("cuda:0")
    _require_awq_cuda(device)

    model = torch.nn.Sequential(
        torch.nn.Linear(256, 128, bias=True, dtype=torch.float16, device=device)
    )
    quantize(model, weights=qint4)
    freeze(model)
    qweight = model[0].qweight
    assert isinstance(qweight, AWQWeightQBitsTensor)
    assert qweight.device == device

    cpu_input = torch.randn((1, 256), dtype=torch.float16, device="cpu")
    with pytest.raises(RuntimeError, match=r"(?i)(device|cuda|cpu)"):
        model(cpu_input)


def test_cpu_int4_quantization_never_selects_cuda_awq_tensor():
    """CPU-target qint4 weights must remain ordinary weights, not CUDA AWQ."""
    model = torch.nn.Sequential(
        torch.nn.Linear(256, 128, bias=True, dtype=torch.float16, device="cpu")
    )
    quantize(model, weights=qint4)
    freeze(model)

    qweight = model[0].qweight
    assert not isinstance(qweight, AWQWeightQBitsTensor)
    assert qweight.device.type == "cpu"
    output = model(torch.randn((1, 256), dtype=torch.float16, device="cpu"))
    assert output.device.type == "cpu"
    assert torch.isfinite(output).all()
