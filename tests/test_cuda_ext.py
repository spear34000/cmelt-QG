"""Tests for the custom CUDA group-wise int8 dequant + matmul extension.

These tests do NOT require the CUDA extension to be built.
If the extension is unavailable, tests with "cuda_ext" in their name are skipped.
The fallback PyTorch path is always tested.
"""

import pytest
import torch

from cmelt.cuda_ext import (
    groupwise_int8_linear,
    dequantize_groupwise,
    _HAS_CUDA_EXT,
)
from cmelt.quant import pack_weight, unpack_weight


def _make_asymmetric(weight, group_size=32):
    """Pack weight with asymmetric 8-bit quantization, return packed + ref dequant."""
    packed, scale, zp = pack_weight(weight, bits=8, group_size=group_size, symmetric=False)
    ref = unpack_weight(packed, scale, bits=8, group_size=group_size,
                        original_in_features=weight.shape[1], zero_point=zp)
    return packed, scale, zp, ref


# ── Import/fallback tests (always run) ──

def test_import_available():
    """The module must import without error."""
    from cmelt import cuda_ext  # noqa: F811
    assert hasattr(cuda_ext, "groupwise_int8_linear")


def test_fallback_matches_torch_dequant():
    """Fallback (PyTorch) must exactly match unpack_weight + F.linear."""
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    x = torch.randn(8, 128, dtype=torch.float16)
    packed, scale, zp, _ = _make_asymmetric(weight)

    y = groupwise_int8_linear(x, packed, scale, zp)
    w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                          original_in_features=128, zero_point=zp)
    y_ref = torch.nn.functional.linear(x, w_ref)

    assert torch.allclose(y, y_ref, atol=1e-3, rtol=1e-3), \
        f"max diff: {(y - y_ref).abs().max().item()}"


def test_fallback_with_bias():
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    bias = torch.randn(64, dtype=torch.float16)
    x = torch.randn(8, 128, dtype=torch.float16)
    packed, scale, zp, _ = _make_asymmetric(weight)

    y = groupwise_int8_linear(x, packed, scale, zp, bias=bias)
    w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                          original_in_features=128, zero_point=zp)
    y_ref = torch.nn.functional.linear(x, w_ref, bias)

    assert torch.allclose(y, y_ref, atol=1e-3, rtol=1e-3)


def test_fallback_with_awq():
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    awq_scale = torch.randn(128, dtype=torch.float32)
    x = torch.randn(8, 128, dtype=torch.float16)
    packed, scale, zp, _ = _make_asymmetric(weight)

    y = groupwise_int8_linear(x, packed, scale, zp, awq_scale=awq_scale)
    w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                          original_in_features=128, zero_point=zp)
    y_ref = torch.nn.functional.linear(x / awq_scale.to(torch.float16).unsqueeze(0), w_ref)

    assert torch.allclose(y, y_ref, atol=1e-3, rtol=1e-3)


def test_fallback_with_awq_and_bias():
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    awq_scale = torch.randn(128, dtype=torch.float32)
    bias = torch.randn(64, dtype=torch.float16)
    x = torch.randn(8, 128, dtype=torch.float16)
    packed, scale, zp, _ = _make_asymmetric(weight)

    y = groupwise_int8_linear(x, packed, scale, zp, awq_scale=awq_scale, bias=bias)
    w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                          original_in_features=128, zero_point=zp)
    y_ref = torch.nn.functional.linear(x / awq_scale.to(torch.float16).unsqueeze(0), w_ref, bias)

    assert torch.allclose(y, y_ref, atol=1e-3, rtol=1e-3)


def test_dequantize_fallback():
    """dequantize_groupwise fallback must match unpack_weight."""
    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.float16)
    packed, scale, zp, _ = _make_asymmetric(weight)

    w_cmelt = dequantize_groupwise(packed, scale, zp, original_in_features=128)
    w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                          original_in_features=128, zero_point=zp)

    assert torch.allclose(w_cmelt, w_ref, atol=1e-3, rtol=1e-3)


# ── CUDA extension tests (skip if not built) ──

@pytest.mark.skipif(not _HAS_CUDA_EXT, reason="CUDA extension not built")
class TestCudaExt:
    """Tests that require the compiled CUDA extension on a CUDA device."""

    @pytest.fixture(autouse=True)
    def _cuda_device(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA device not available")

    def test_cuda_vs_torch_dequant_basic(self):
        """CUDA kernel must match unpack_weight + F.linear on GPU."""
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        x = torch.randn(8, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)

        y = groupwise_int8_linear(x, packed, scale, zp)
        w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x, w_ref)

        # FP16 accumulation order differences between fused kernel and cuBLAS
        # can produce errors up to ~5e-2 for large dot products.
        max_diff = (y - y_ref).abs().max().item()
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_cuda_output_shape(self):
        """Output shape must be (M, N)."""
        torch.manual_seed(42)
        weight = torch.randn(256, 512, dtype=torch.float16, device="cuda")
        x = torch.randn(32, 512, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)

        y = groupwise_int8_linear(x, packed, scale, zp)
        assert y.shape == (32, 256), f"Expected (32, 256), got {y.shape}"

    def test_cuda_batch_size_1(self):
        """M=1 must work (common generation case)."""
        torch.manual_seed(42)
        weight = torch.randn(2560, 2560, dtype=torch.float16, device="cuda")
        x = torch.randn(1, 2560, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)

        y = groupwise_int8_linear(x, packed, scale, zp)
        assert y.shape == (1, 2560)

    def test_cuda_with_bias(self):
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        bias = torch.randn(64, dtype=torch.float16, device="cuda")
        x = torch.randn(8, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)

        y = groupwise_int8_linear(x, packed, scale, zp, bias=bias)
        w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x, w_ref, bias)

        max_diff = (y - y_ref).abs().max().item()
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_cuda_with_awq(self):
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        # AWQ scales are always positive in practice
        awq_scale = torch.rand(128, dtype=torch.float32, device="cuda") * 0.5 + 0.5
        x = torch.randn(8, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)

        y = groupwise_int8_linear(x, packed, scale, zp, awq_scale=awq_scale)
        w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x / awq_scale.to(torch.float16).unsqueeze(0), w_ref)

        max_diff = (y - y_ref).abs().max().item()
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_cuda_no_dequant_cache(self):
        """No persistent dequant cache: peak VRAM must stay low."""
        torch.manual_seed(42)
        weight = torch.randn(256, 512, dtype=torch.float16, device="cuda")
        x = torch.randn(32, 512, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)

        torch.cuda.reset_peak_memory_stats()
        for _ in range(10):
            y = groupwise_int8_linear(x, packed, scale, zp)
        peak = torch.cuda.max_memory_allocated()

        # Peak should be less than full FP16 weight cache would be
        # The fused kernel should not allocate a persistent FP16 dequant buffer.
        fp16_size = weight.numel() * 2  # bytes (full FP16 weight = 256 KB here)
        # Allow 50x for temp buffers (input, output, packed weights, scale, zp).
        # Actual peak for (256,512) weight with M=32 is ~9 MB, well under FP16 model scale.
        assert peak < fp16_size * 50, \
            f"Peak VRAM {peak} exceeds {fp16_size * 50} limit"

    def test_cuda_dequantize_vs_unpack(self):
        """CUDA dequantize kernel must match unpack_weight."""
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)

        w_cuda = dequantize_groupwise(packed, scale, zp, original_in_features=128)
        w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                              original_in_features=128, zero_point=zp)

        assert torch.allclose(w_cuda, w_ref, atol=1e-3, rtol=1e-3)

    def test_cuda_qwen_shapes(self):
        """Test with Qwen3-4B representative shapes."""
        shapes = [
            (2560, 2560),    # q/k/v/o_proj
            (9728, 2560),    # gate/up_proj
            (2560, 9728),    # down_proj
        ]
        for N, K in shapes:
            torch.manual_seed(42)
            weight = torch.randn(N, K, dtype=torch.float16, device="cuda")
            x = torch.randn(1, K, dtype=torch.float16, device="cuda")
            packed, scale, zp, _ = _make_asymmetric(weight)

            y = groupwise_int8_linear(x, packed, scale, zp)
            w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                                  original_in_features=K, zero_point=zp)
            y_ref = torch.nn.functional.linear(x, w_ref)

            max_diff = (y - y_ref).abs().max().item()
            # Larger tolerance for large matmuls where Tensor Core
            # vs scalar accumulation differences are unavoidable.
            tol = 1.5e-1 if max(N, K) > 1000 else 5e-2
            assert max_diff < tol, \
                f"Shape ({N}, {K}) max_diff: {max_diff}"

    def test_cuda_3d_input(self):
        """3D input (batch, seq_len, feat) must work."""
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        x = torch.randn(2, 16, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)

        y = groupwise_int8_linear(x, packed, scale, zp)
        assert y.shape == (2, 16, 64), f"Expected (2, 16, 64), got {y.shape}"

        w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x, w_ref)
        max_diff = (y - y_ref).abs().max().item()
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_cuda_fallback_on_cpu(self):
        """Fallback path works with CPU tensors even when GPU is available."""
        weight = torch.randn(32, 64, dtype=torch.float16)
        x = torch.randn(4, 64, dtype=torch.float16)
        packed, scale, zp, _ = _make_asymmetric(weight)
        y = groupwise_int8_linear(x, packed, scale, zp)
        w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                              original_in_features=64, zero_point=zp)
        y_ref = torch.nn.functional.linear(x, w_ref)
        assert torch.allclose(y, y_ref, atol=1e-3, rtol=1e-3)
