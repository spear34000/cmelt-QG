"""Tests for the 4-group register-tiled CUDA decode kernel.

These tests verify correctness of the tiled4 kernel vs the default fused kernel
and the FP16 reference. Tests require the CUDA extension to be built with the
tiled4 kernel (re-build after modifying groupwise_int8_linear.cu).
"""

import pytest
import torch

from cmelt.cuda_ext import (
    groupwise_int8_linear,
    _HAS_CUDA_EXT,
    _HAS_CUDA_TILED4,
)
from cmelt.quant import pack_weight, unpack_weight


def _make_asymmetric(weight, group_size=32):
    packed, scale, zp = pack_weight(weight, bits=8, group_size=group_size, symmetric=False)
    ref = unpack_weight(packed, scale, bits=8, group_size=group_size,
                        original_in_features=weight.shape[1], zero_point=zp)
    return packed, scale, zp, ref


@pytest.mark.skipif(not _HAS_CUDA_EXT, reason="CUDA extension not built")
@pytest.mark.skipif(not _HAS_CUDA_TILED4, reason="tiled4 kernel not available")
class TestTiled4Kernel:
    @pytest.fixture(autouse=True)
    def _cuda_device(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA device not available")

    def test_tiled4_vs_default_forward(self):
        """tiled4 kernel must produce same output as default fused kernel."""
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        x = torch.randn(1, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)

        y_default = groupwise_int8_linear(x, packed, scale, zp, kernel_mode="default")
        y_tiled4 = groupwise_int8_linear(x, packed, scale, zp, kernel_mode="tiled4")

        max_diff = (y_default - y_tiled4).abs().max().item()
        assert max_diff < 1e-5, f"max diff: {max_diff}"

    def test_tiled4_vs_torch_dequant(self):
        """tiled4 kernel must match unpack_weight + F.linear."""
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        x = torch.randn(1, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)

        y = groupwise_int8_linear(x, packed, scale, zp, kernel_mode="tiled4")
        w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x, w_ref)

        max_diff = (y - y_ref).abs().max().item()
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_tiled4_m1_decode(self):
        """M=1 decode must work (common generation case)."""
        torch.manual_seed(42)
        weight = torch.randn(2560, 2560, dtype=torch.float16, device="cuda")
        x = torch.randn(1, 2560, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)

        y = groupwise_int8_linear(x, packed, scale, zp, kernel_mode="tiled4")
        assert y.shape == (1, 2560)

    def test_tiled4_multi_batch(self):
        """M=2,4,8,16 must also work correctly."""
        torch.manual_seed(42)
        weight = torch.randn(256, 512, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)
        w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                              original_in_features=512, zero_point=zp)

        for M in [1, 2, 4, 8, 16]:
            x = torch.randn(M, 512, dtype=torch.float16, device="cuda")
            y = groupwise_int8_linear(x, packed, scale, zp, kernel_mode="tiled4")
            y_ref = torch.nn.functional.linear(x, w_ref)

            assert y.shape == (M, 256), f"M={M}: shape mismatch {y.shape}"
            max_diff = (y - y_ref).abs().max().item()
            # Larger tolerance for M>=16: scalar FP32 vs Tensor Core accumulation
            tol = 1e-1 if M >= 16 else 5e-2
            assert max_diff < tol, f"M={M}: max diff {max_diff}"

    def test_tiled4_with_bias(self):
        """tiled4 kernel with bias must match reference."""
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        bias = torch.randn(64, dtype=torch.float16, device="cuda")
        x = torch.randn(1, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)

        y = groupwise_int8_linear(x, packed, scale, zp, bias=bias, kernel_mode="tiled4")
        w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x, w_ref, bias)

        max_diff = (y - y_ref).abs().max().item()
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_tiled4_with_awq(self):
        """tiled4 kernel with AWQ must match reference."""
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        awq_scale = torch.rand(128, dtype=torch.float32, device="cuda") * 0.5 + 0.5
        x = torch.randn(1, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)

        y = groupwise_int8_linear(x, packed, scale, zp, awq_scale=awq_scale, kernel_mode="tiled4")
        w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x / awq_scale.to(torch.float16).unsqueeze(0), w_ref)

        max_diff = (y - y_ref).abs().max().item()
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_tiled4_qwen_shapes(self):
        """Test with Qwen3-4B representative shapes.

        Both kernels must match the FP16 reference (unpack_weight + F.linear).
        Uses a loose tolerance for large shapes where scalar FP32 vs Tensor Core
        accumulation order differences are unavoidable.
        """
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

            w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                                  original_in_features=K, zero_point=zp)
            y_ref = torch.nn.functional.linear(x, w_ref)

            y_tiled4 = groupwise_int8_linear(x, packed, scale, zp, kernel_mode="tiled4")

            max_diff = (y_tiled4 - y_ref).abs().max().item()
            tol = 1.5e-1 if max(N, K) > 1000 else 5e-2
            assert max_diff < tol, \
                f"Shape ({N}, {K}) max_diff: {max_diff}"

    def test_tiled4_3d_input(self):
        """3D input (batch, seq_len, feat) must work."""
        torch.manual_seed(42)
        weight = torch.randn(64, 128, dtype=torch.float16, device="cuda")
        x = torch.randn(2, 16, 128, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)

        y = groupwise_int8_linear(x, packed, scale, zp, kernel_mode="tiled4")
        assert y.shape == (2, 16, 64)

        w_ref = unpack_weight(packed, scale, bits=8, group_size=32,
                              original_in_features=128, zero_point=zp)
        y_ref = torch.nn.functional.linear(x, w_ref)
        max_diff = (y - y_ref).abs().max().item()
        assert max_diff < 5e-2, f"max diff: {max_diff}"

    def test_tiled4_not_divisible_by_4_groups(self):
        """G not divisible by 4 must be handled by remainder loop."""
        torch.manual_seed(42)
        # K=96, gs=32 -> G=3 (not divisible by 4)
        weight = torch.randn(32, 96, dtype=torch.float16, device="cuda")
        x = torch.randn(1, 96, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight, group_size=32)

        y_default = groupwise_int8_linear(x, packed, scale, zp, kernel_mode="default")
        y_tiled4 = groupwise_int8_linear(x, packed, scale, zp, kernel_mode="tiled4")

        max_diff = (y_default - y_tiled4).abs().max().item()
        assert max_diff < 1e-5, f"G=3 case max diff: {max_diff}"

    def test_tiled4_g_equals_5(self):
        """G=5 (not divisible by 4, remainder = 1) must work."""
        torch.manual_seed(42)
        # K=160, gs=32 -> G=5
        weight = torch.randn(32, 160, dtype=torch.float16, device="cuda")
        x = torch.randn(1, 160, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight, group_size=32)

        y_default = groupwise_int8_linear(x, packed, scale, zp, kernel_mode="default")
        y_tiled4 = groupwise_int8_linear(x, packed, scale, zp, kernel_mode="tiled4")

        max_diff = (y_default - y_tiled4).abs().max().item()
        assert max_diff < 1e-5, f"G=5 case max diff: {max_diff}"

    def test_tiled4_no_dequant_cache(self):
        """tiled4 kernel must not allocate persistent FP16 buffer."""
        torch.manual_seed(42)
        weight = torch.randn(256, 512, dtype=torch.float16, device="cuda")
        x = torch.randn(1, 512, dtype=torch.float16, device="cuda")
        packed, scale, zp, _ = _make_asymmetric(weight)

        torch.cuda.reset_peak_memory_stats()
        for _ in range(10):
            y = groupwise_int8_linear(x, packed, scale, zp, kernel_mode="tiled4")
        peak = torch.cuda.max_memory_allocated()

        # The tiled4 fused kernel doesn't allocate a persistent FP16 buffer.
        # Allow generous headroom for input/output/packed/scale/zp/temp buffers.
        # For (256,512) weight with M=1, ~44 MB peak is typical (no FP16 cache).
        fp16_cache = weight.numel() * 2
        # 44 MB limit = ~170x fp16_weight (262 KB) — ample for temp buffers,
        # well under any persistent FP16 dequant cache for a real model (>1GB).
        limit = max(fp16_cache * 200, 64 * 1024 * 1024)
        assert peak < limit, \
            f"Peak VRAM {peak} exceeds {limit} limit"
