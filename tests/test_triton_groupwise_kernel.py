"""Tests for the triton_groupwise_int8 fused dequant + matmul kernel.

The Triton kernel can only run on Linux + CUDA with triton-lang >= 2.0.
On Windows, all tests skip cleanly.
The fallback PyTorch path is tested on all platforms for correctness.
"""
import pytest
import torch

from cmelt.triton_kernels import triton_groupwise_int8_linear, _HAS_TRITON
from cmelt.quant import pack_weight, unpack_weight


def _make_asymmetric_quant(weight, group_size=32):
    """Helper: pack weight with asymmetric 8-bit quantization, return packed + ref."""
    packed, scale, zero_point = pack_weight(weight, bits=8, group_size=group_size, symmetric=False)
    ref = unpack_weight(packed, scale, bits=8, group_size=group_size,
                        original_in_features=weight.shape[1], zero_point=zero_point)
    return packed, scale, zero_point, ref


def _make_symmetric_quant(weight, group_size=32):
    """Helper: pack weight with symmetric 8-bit quantization, return packed + ref."""
    packed, scale, zp = pack_weight(weight, bits=8, group_size=group_size, symmetric=True)
    ref = unpack_weight(packed, scale, bits=8, group_size=group_size,
                        original_in_features=weight.shape[1], zero_point=zp)
    return packed, scale, zp, ref


# ── Error tests (always run, no Triton needed) ──

def test_fallback_matches_dequant_asymmetric():
    """Fallback PyTorch path must exactly match unpack_weight + F.linear for asymmetric."""
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    x = torch.randn(8, 128, dtype=torch.float16)
    packed, scale, zp, ref_w = _make_asymmetric_quant(weight)
    out = triton_groupwise_int8_linear(
        x, packed, scale, zp, None, None, 128, 64, 32, 8, False)
    expected = torch.nn.functional.linear(x, ref_w)
    assert torch.allclose(out, expected, atol=1e-3, rtol=1e-3), \
        f"max diff: {(out - expected).abs().max().item()}"


def test_fallback_matches_dequant_symmetric():
    """Fallback PyTorch path must exactly match unpack_weight + F.linear for symmetric."""
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    x = torch.randn(8, 128, dtype=torch.float16)
    packed, scale, zp, ref_w = _make_symmetric_quant(weight)
    out = triton_groupwise_int8_linear(
        x, packed, scale, zp, None, None, 128, 64, 32, 8, True)
    expected = torch.nn.functional.linear(x, ref_w)
    assert torch.allclose(out, expected, atol=1e-3, rtol=1e-3), \
        f"max diff: {(out - expected).abs().max().item()}"


def test_fallback_with_bias():
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    bias = torch.randn(64, dtype=torch.float16)
    x = torch.randn(8, 128, dtype=torch.float16)
    packed, scale, zp, ref_w = _make_asymmetric_quant(weight)
    out = triton_groupwise_int8_linear(
        x, packed, scale, zp, None, bias, 128, 64, 32, 8, False)
    expected = torch.nn.functional.linear(x, ref_w, bias)
    assert torch.allclose(out, expected, atol=1e-3, rtol=1e-3)


def test_fallback_with_awq():
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    awq_scale = torch.randn(128, dtype=torch.float32)
    x = torch.randn(8, 128, dtype=torch.float16)
    packed, scale, zp, ref_w = _make_asymmetric_quant(weight)
    out = triton_groupwise_int8_linear(
        x, packed, scale, zp, awq_scale, None, 128, 64, 32, 8, False)
    expected = torch.nn.functional.linear(x / awq_scale.to(torch.float16).unsqueeze(0), ref_w)
    assert torch.allclose(out, expected, atol=1e-3, rtol=1e-3)


def test_fallback_bits_4():
    """bits=4 must use fallback and produce correct output."""
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    packed, scale, zp = pack_weight(weight, bits=4, group_size=32, symmetric=False)
    ref = unpack_weight(packed, scale, bits=4, group_size=32,
                        original_in_features=128, zero_point=zp)
    x = torch.randn(8, 128, dtype=torch.float16)
    out = triton_groupwise_int8_linear(
        x, packed, scale, zp, None, None, 128, 64, 32, 4, False)
    expected = torch.nn.functional.linear(x, ref)
    assert torch.allclose(out, expected, atol=1e-3, rtol=1e-3)


def test_fallback_3d_input():
    """3D input (batch, seq, features) must be handled correctly."""
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    x = torch.randn(2, 8, 128, dtype=torch.float16)
    packed, scale, zp, ref_w = _make_asymmetric_quant(weight)
    out = triton_groupwise_int8_linear(
        x, packed, scale, zp, None, None, 128, 64, 32, 8, False)
    expected = torch.nn.functional.linear(x, ref_w)
    assert out.shape == (2, 8, 64)
    assert torch.allclose(out, expected, atol=1e-3, rtol=1e-3)


def test_fallback_no_dequant_cache():
    """Triton fallback must not leave a persistent dequant weight."""
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    packed, scale, zp, ref_w = _make_asymmetric_quant(weight)

    import gc
    gc.collect()
    mem_before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    x = torch.randn(8, 128, dtype=torch.float16)
    for _ in range(5):
        out = triton_groupwise_int8_linear(
            x, packed, scale, zp, None, None, 128, 64, 32, 8, False)

    gc.collect()
    if torch.cuda.is_available():
        mem_after = torch.cuda.memory_allocated()
        # Should not hold an FP16 dequant cache (64*128*2=16KB, allow some overhead)
        assert mem_after <= mem_before + 100000, \
            f"Memory leak: {mem_before} -> {mem_after}"


# ── Qwen3-like shape tests (via fallback on Windows, Triton on Linux) ──

def test_qwen_qproj_shapes():
    """Qwen3-4B q_proj: (4096, 2560)."""
    torch.manual_seed(42)
    weight = torch.randn(4096, 2560, dtype=torch.float16)
    x = torch.randn(1, 2560, dtype=torch.float16)
    packed, scale, zp, ref_w = _make_asymmetric_quant(weight, group_size=32)
    out = triton_groupwise_int8_linear(
        x, packed, scale, zp, None, None, 2560, 4096, 32, 8, False)
    expected = torch.nn.functional.linear(x, ref_w)
    assert out.shape == (1, 4096)
    assert torch.allclose(out, expected, atol=1e-2, rtol=1e-3)


def test_qwen_mlp_gate_shapes():
    """Qwen3-4B gate_proj: (9728, 2560)."""
    torch.manual_seed(42)
    weight = torch.randn(9728, 2560, dtype=torch.float16)
    x = torch.randn(1, 2560, dtype=torch.float16)
    packed, scale, zp, ref_w = _make_asymmetric_quant(weight, group_size=32)
    out = triton_groupwise_int8_linear(
        x, packed, scale, zp, None, None, 2560, 9728, 32, 8, False)
    expected = torch.nn.functional.linear(x, ref_w)
    assert out.shape == (1, 9728)
    assert torch.allclose(out, expected, atol=1e-2, rtol=1e-3)


def test_qwen_mlp_down_shapes():
    """Qwen3-4B down_proj: (2560, 9728)."""
    torch.manual_seed(42)
    weight = torch.randn(2560, 9728, dtype=torch.float16)
    x = torch.randn(1, 9728, dtype=torch.float16)
    packed, scale, zp, ref_w = _make_asymmetric_quant(weight, group_size=32)
    out = triton_groupwise_int8_linear(
        x, packed, scale, zp, None, None, 9728, 2560, 32, 8, False)
    expected = torch.nn.functional.linear(x, ref_w)
    assert out.shape == (1, 2560)
    assert torch.allclose(out, expected, atol=1e-2, rtol=1e-3)


@pytest.mark.parametrize("batch", [1, 8, 32, 128])
def test_qwen_various_tokens(batch):
    """Test with different batch/token counts."""
    torch.manual_seed(42)
    weight = torch.randn(4096, 2560, dtype=torch.float16)
    x = torch.randn(batch, 2560, dtype=torch.float16)
    packed, scale, zp, ref_w = _make_asymmetric_quant(weight, group_size=32)
    out = triton_groupwise_int8_linear(
        x, packed, scale, zp, None, None, 2560, 4096, 32, 8, False)
    expected = torch.nn.functional.linear(x, ref_w)
    max_err = (out - expected).abs().max().item()
    mean_err = (out - expected).abs().mean().item()
    assert max_err <= 1e-2, f"batch={batch}: max_err={max_err}"
    assert mean_err <= 1e-3, f"batch={batch}: mean_err={mean_err}"


# ── Triton-only tests (on Linux CUDA) ──

@pytest.mark.skipif(not _HAS_TRITON, reason="Triton unavailable (Linux + CUDA required)")
def test_triton_kernel_compiles():
    """Triton kernel must compile and run without error on a tiny case."""
    torch.manual_seed(42)
    weight = torch.randn(64, 64, dtype=torch.float16)
    x = torch.randn(1, 64, dtype=torch.float16)
    packed, scale, zp, _ = _make_asymmetric_quant(weight, group_size=32)
    out = triton_groupwise_int8_linear(
        x, packed, scale, zp, None, None, 64, 64, 32, 8, False)
    assert out.shape == (1, 64)


@pytest.mark.skipif(not _HAS_TRITON, reason="Triton unavailable (Linux + CUDA required)")
def test_triton_vs_torch_dequant():
    """Triton kernel output must match torch dequant within numerical tolerance."""
    torch.manual_seed(42)
    weight = torch.randn(128, 256, dtype=torch.float16)
    x = torch.randn(16, 256, dtype=torch.float16)
    packed, scale, zp, ref_w = _make_asymmetric_quant(weight, group_size=32)

    out_triton = triton_groupwise_int8_linear(
        x, packed, scale, zp, None, None, 256, 128, 32, 8, False)
    out_torch = torch.nn.functional.linear(x, ref_w)
    max_err = (out_triton - out_torch).abs().max().item()
    mean_err = (out_triton - out_torch).abs().mean().item()
    assert max_err <= 1e-2, f"Triton vs torch_dequant max_err={max_err}"
    assert mean_err <= 1e-3, f"Triton vs torch_dequant mean_err={mean_err}"


@pytest.mark.skipif(not _HAS_TRITON, reason="Triton unavailable (Linux + CUDA required)")
def test_triton_with_awq():
    """Triton with AWQ scaling must match torch dequant with AWQ."""
    torch.manual_seed(42)
    weight = torch.randn(128, 256, dtype=torch.float16)
    awq_scale = torch.randn(256, dtype=torch.float32)
    x = torch.randn(16, 256, dtype=torch.float16)
    packed, scale, zp, ref_w = _make_asymmetric_quant(weight, group_size=32)

    out_triton = triton_groupwise_int8_linear(
        x, packed, scale, zp, awq_scale, None, 256, 128, 32, 8, False)
    out_torch = torch.nn.functional.linear(x / awq_scale.to(torch.float16).unsqueeze(0), ref_w)
    max_err = (out_triton - out_torch).abs().max().item()
    assert max_err <= 1e-2, f"Triton AWQ vs torch AWQ max_err={max_err}"


@pytest.mark.skipif(not _HAS_TRITON, reason="Triton unavailable (Linux + CUDA required)")
def test_triton_no_dequant_cache():
    """Triton kernel must not create a persistent dequant cache."""
    torch.manual_seed(42)
    weight = torch.randn(128, 256, dtype=torch.float16)
    x = torch.randn(8, 256, dtype=torch.float16)
    packed, scale, zp, _ = _make_asymmetric_quant(weight, group_size=32)

    import gc
    gc.collect()
    mem_before = torch.cuda.memory_allocated()

    for _ in range(10):
        out = triton_groupwise_int8_linear(
            x, packed, scale, zp, None, None, 256, 128, 32, 8, False)
        del out

    gc.collect()
    mem_after = torch.cuda.memory_allocated()
    # Allow some overhead (kernel compilation cache, temp buffers)
    assert mem_after <= mem_before + 5000000, \
        f"Memory leak in Triton kernel: {mem_before} -> {mem_after}"
