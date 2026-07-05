"""Tests for 4-bit and 6-bit CUDA dequant + matmul kernels.

These tests do NOT require the CUDA extension to be built.
If the extension is unavailable, CUDA-specific tests are skipped.
The PyTorch fallback path is always tested.
"""

import pytest
import torch

from cmelt.cuda_ext import (
    groupwise_int8_linear,
    dequantize_groupwise,
    _HAS_CUDA_EXT,
)
from cmelt.quant import pack_weight, unpack_weight


def _make_asymmetric(weight, bits, group_size=32):
    """Pack weight with asymmetric quantization, return packed + ref dequant."""
    packed, scale, zp = pack_weight(weight, bits=bits, group_size=group_size, symmetric=False)
    ref = unpack_weight(packed, scale, bits=bits, group_size=group_size,
                        original_in_features=weight.shape[1], zero_point=zp)
    return packed, scale, zp, ref


# ── 6-bit fallback tests (always run) ──

def test_6bit_fallback_matches_torch_dequant():
    """6-bit fallback must match unpack_weight + F.linear."""
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    x = torch.randn(8, 128, dtype=torch.float16)
    packed, scale, zp, _ = _make_asymmetric(weight, bits=6)

    y = groupwise_int8_linear(x, packed, scale, zp, bits=6)
    w_ref = unpack_weight(packed, scale, bits=6, group_size=32,
                          original_in_features=128, zero_point=zp)
    y_ref = torch.nn.functional.linear(x, w_ref)

    assert torch.allclose(y, y_ref, atol=1e-3, rtol=1e-3), \
        f"max diff: {(y - y_ref).abs().max().item()}"


def test_6bit_fallback_with_bias():
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    bias = torch.randn(64, dtype=torch.float16)
    x = torch.randn(8, 128, dtype=torch.float16)
    packed, scale, zp, _ = _make_asymmetric(weight, bits=6)

    y = groupwise_int8_linear(x, packed, scale, zp, bias=bias, bits=6)
    w_ref = unpack_weight(packed, scale, bits=6, group_size=32,
                          original_in_features=128, zero_point=zp)
    y_ref = torch.nn.functional.linear(x, w_ref, bias)

    assert torch.allclose(y, y_ref, atol=1e-3, rtol=1e-3)


def test_6bit_fallback_with_awq():
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    awq_scale = torch.rand(128, dtype=torch.float32) * 0.5 + 0.5
    x = torch.randn(8, 128, dtype=torch.float16)
    packed, scale, zp, _ = _make_asymmetric(weight, bits=6)

    y = groupwise_int8_linear(x, packed, scale, zp, awq_scale=awq_scale, bits=6)
    w_ref = unpack_weight(packed, scale, bits=6, group_size=32,
                          original_in_features=128, zero_point=zp)
    y_ref = torch.nn.functional.linear(x / awq_scale.to(torch.float16).unsqueeze(0), w_ref)

    assert torch.allclose(y, y_ref, atol=1e-3, rtol=1e-3)


# ── 4-bit fallback tests (always run) ──

_GS = 32  # group_size used by _make_asymmetric default


def test_4bit_fallback_matches_torch_dequant():
    """4-bit fallback must match unpack_weight + F.linear."""
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    x = torch.randn(8, 128, dtype=torch.float16)
    packed, scale, zp, _ = _make_asymmetric(weight, bits=4)

    y = groupwise_int8_linear(x, packed, scale, zp, bits=4)
    w_ref = unpack_weight(packed, scale, bits=4, group_size=_GS,
                          original_in_features=128, zero_point=zp)
    y_ref = torch.nn.functional.linear(x, w_ref)

    assert torch.allclose(y, y_ref, atol=1e-3, rtol=1e-3), \
        f"max diff: {(y - y_ref).abs().max().item()}"


def test_4bit_fallback_with_bias():
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    bias = torch.randn(64, dtype=torch.float16)
    x = torch.randn(8, 128, dtype=torch.float16)
    packed, scale, zp, _ = _make_asymmetric(weight, bits=4)

    y = groupwise_int8_linear(x, packed, scale, zp, bias=bias, bits=4)
    w_ref = unpack_weight(packed, scale, bits=4, group_size=_GS,
                          original_in_features=128, zero_point=zp)
    y_ref = torch.nn.functional.linear(x, w_ref, bias)

    assert torch.allclose(y, y_ref, atol=1e-3, rtol=1e-3)


def test_4bit_fallback_with_awq():
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    awq_scale = torch.rand(128, dtype=torch.float32) * 0.5 + 0.5
    x = torch.randn(8, 128, dtype=torch.float16)
    packed, scale, zp, _ = _make_asymmetric(weight, bits=4)

    y = groupwise_int8_linear(x, packed, scale, zp, awq_scale=awq_scale, bits=4)
    w_ref = unpack_weight(packed, scale, bits=4, group_size=_GS,
                          original_in_features=128, zero_point=zp)
    y_ref = torch.nn.functional.linear(x / awq_scale.to(torch.float16).unsqueeze(0), w_ref)

    assert torch.allclose(y, y_ref, atol=1e-3, rtol=1e-3)


def test_4bit_dequantize_fallback():
    """dequantize_groupwise with bits=4 must match unpack_weight."""
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    packed, scale, zp, _ = _make_asymmetric(weight, bits=4)

    w_cmelt = dequantize_groupwise(packed, scale, zp, original_in_features=128, bits=4)
    w_ref = unpack_weight(packed, scale, bits=4, group_size=_GS,
                          original_in_features=128, zero_point=zp)

    assert torch.allclose(w_cmelt, w_ref, atol=1e-3, rtol=1e-3)


# ── CUDA extension tests (skip if not built) ──

@pytest.mark.skipif(not _HAS_CUDA_EXT, reason="CUDA extension not built")
class TestCudaExtLowerBits:
    """Tests requiring the compiled CUDA extension on a CUDA device."""

    @pytest.fixture(autouse=True)
    def _cuda_device(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA device not available")

    # ── 6-bit CUDA tests ──

    def test_6bit_cuda_vs_torch_dequant_basic(self):
        """6-bit CUDA kernel must match unpack_weight + F.linear."""
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        x = torch.randn(8, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight, bits=6)

        y = groupwise_int8_linear(x, packed, scale, zp, bits=6)
        w_ref = unpack_weight(packed, scale, bits=6, group_size=32,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x, w_ref)

        max_diff = (y - y_ref).abs().max().item()
        # 6-bit uses same kernel as 8-bit (same uint8 layout), so error
        # comes from accumulation differences, not packing.
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_6bit_cuda_output_shape(self):
        torch.manual_seed(42)
        weight = torch.randn(256, 512, dtype=torch.float16, device="cuda")
        x = torch.randn(32, 512, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight, bits=6)

        y = groupwise_int8_linear(x, packed, scale, zp, bits=6)
        assert y.shape == (32, 256), f"Expected (32, 256), got {y.shape}"

    def test_6bit_cuda_with_bias(self):
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        bias = torch.randn(64, dtype=torch.float16, device="cuda")
        x = torch.randn(8, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight, bits=6)

        y = groupwise_int8_linear(x, packed, scale, zp, bias=bias, bits=6)
        w_ref = unpack_weight(packed, scale, bits=6, group_size=32,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x, w_ref, bias)

        max_diff = (y - y_ref).abs().max().item()
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_6bit_cuda_with_awq(self):
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        awq_scale = torch.rand(128, dtype=torch.float32, device="cuda") * 0.5 + 0.5
        x = torch.randn(8, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight, bits=6)

        y = groupwise_int8_linear(x, packed, scale, zp, awq_scale=awq_scale, bits=6)
        w_ref = unpack_weight(packed, scale, bits=6, group_size=32,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x / awq_scale.to(torch.float16).unsqueeze(0), w_ref)

        max_diff = (y - y_ref).abs().max().item()
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_6bit_cuda_3d_input(self):
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        x = torch.randn(2, 16, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight, bits=6)

        y = groupwise_int8_linear(x, packed, scale, zp, bits=6)
        assert y.shape == (2, 16, 64), f"Expected (2, 16, 64), got {y.shape}"

        w_ref = unpack_weight(packed, scale, bits=6, group_size=32,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x, w_ref)
        max_diff = (y - y_ref).abs().max().item()
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_6bit_cuda_dequantize_vs_unpack(self):
        """CUDA dequantize with bits=6 must match unpack_weight."""
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight, bits=6)

        w_cuda = dequantize_groupwise(packed, scale, zp, original_in_features=128, bits=6)
        w_ref = unpack_weight(packed, scale, bits=6, group_size=32,
                              original_in_features=128, zero_point=zp)

        assert torch.allclose(w_cuda, w_ref, atol=1e-3, rtol=1e-3)

    # ── 4-bit CUDA tests ──

    def test_4bit_cuda_vs_torch_dequant_basic(self):
        """4-bit CUDA kernel must match unpack_weight + F.linear."""
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        x = torch.randn(8, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight, bits=4)

        y = groupwise_int8_linear(x, packed, scale, zp, bits=4)
        w_ref = unpack_weight(packed, scale, bits=4, group_size=_GS,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x, w_ref)

        max_diff = (y - y_ref).abs().max().item()
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_4bit_cuda_output_shape(self):
        torch.manual_seed(42)
        weight = torch.randn(256, 512, dtype=torch.float16, device="cuda")
        x = torch.randn(32, 512, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight, bits=4)

        y = groupwise_int8_linear(x, packed, scale, zp, bits=4)
        assert y.shape == (32, 256), f"Expected (32, 256), got {y.shape}"

    def test_4bit_cuda_with_bias(self):
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        bias = torch.randn(64, dtype=torch.float16, device="cuda")
        x = torch.randn(8, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight, bits=4)

        y = groupwise_int8_linear(x, packed, scale, zp, bias=bias, bits=4)
        w_ref = unpack_weight(packed, scale, bits=4, group_size=_GS,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x, w_ref, bias)

        max_diff = (y - y_ref).abs().max().item()
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_4bit_cuda_with_awq(self):
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        awq_scale = torch.rand(128, dtype=torch.float32, device="cuda") * 0.5 + 0.5
        x = torch.randn(8, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight, bits=4)

        y = groupwise_int8_linear(x, packed, scale, zp, awq_scale=awq_scale, bits=4)
        w_ref = unpack_weight(packed, scale, bits=4, group_size=_GS,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x / awq_scale.to(torch.float16).unsqueeze(0), w_ref)

        max_diff = (y - y_ref).abs().max().item()
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_4bit_cuda_3d_input(self):
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        x = torch.randn(2, 16, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight, bits=4)

        y = groupwise_int8_linear(x, packed, scale, zp, bits=4)
        assert y.shape == (2, 16, 64), f"Expected (2, 16, 64), got {y.shape}"

        w_ref = unpack_weight(packed, scale, bits=4, group_size=_GS,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x, w_ref)
        max_diff = (y - y_ref).abs().max().item()
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_4bit_cuda_dequantize_vs_unpack(self):
        """CUDA dequantize with bits=4 must match unpack_weight."""
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight, bits=4)

        w_cuda = dequantize_groupwise(packed, scale, zp, original_in_features=128, bits=4)
        w_ref = unpack_weight(packed, scale, bits=4, group_size=_GS,
                              original_in_features=128, zero_point=zp)

        assert torch.allclose(w_cuda, w_ref, atol=1e-3, rtol=1e-3)

    def test_4bit_cuda_qwen_shapes(self):
        """4-bit CUDA with Qwen3-4B representative shapes (gs=32)."""
        shapes = [
            (2560, 2560),
            (9728, 2560),
            (2560, 9728),
        ]
        for N, K in shapes:
            torch.manual_seed(42)
            weight = torch.randn(N, K, dtype=torch.float16, device="cuda")
            x = torch.randn(1, K, dtype=torch.float16, device="cuda")
            packed, scale, zp, _ = _make_asymmetric(weight, bits=4)

            y = groupwise_int8_linear(x, packed, scale, zp, bits=4)
            w_ref = unpack_weight(packed, scale, bits=4, group_size=_GS,
                                  original_in_features=K, zero_point=zp)
            y_ref = torch.nn.functional.linear(x, w_ref)

            max_diff = (y - y_ref).abs().max().item()
            # 4-bit has coarser quantization and larger accumulation differences
            tol = 3.0e-1 if max(N, K) > 1000 else 1.0e-1
            assert max_diff < tol, \
                f"Shape ({N}, {K}) max_diff: {max_diff}"
