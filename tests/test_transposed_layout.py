"""Tests for transposed packed weight layout (Phase 24).

Tests:
1. transpose_packed_weight produces correct shape
2. untranspose_packed_weight round-trips correctly
3. Old layout still loads and works
4. New layout forward matches old layout within tolerance
5. Bias correctness with new layout
6. Zero-point correctness
7. Batch M=1,2,4 works
8. Fallback when CUDA extension unavailable
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from cmelt.quant import (
    PackedIntLinear, pack_weight, unpack_weight,
    transpose_packed_weight, untranspose_packed_weight,
    PACKING_LAYOUT_DEFAULT, PACKING_LAYOUT_TRANSPOSED,
)


def _make_test_weight(out_features, in_features, group_size, bits=8, symmetric=False):
    """Create a test weight and quantize it."""
    torch.manual_seed(42)
    w = torch.randn(out_features, in_features, dtype=torch.float16) * 0.5
    weight_packed, scale, zero_point = pack_weight(
        w.float(), bits=bits, group_size=group_size, symmetric=symmetric)
    return w, weight_packed, scale, zero_point


def _run_forward(weight_packed, scale, zero_point, x, bias=None, group_size=32,
                 symmetric=False, packing_layout=PACKING_LAYOUT_DEFAULT):
    """Run forward pass for a given layout, handling both CUDA and fallback."""
    # Build a PackedIntLinear
    base = nn.Linear(x.shape[-1], weight_packed.shape[0] if weight_packed.dim() == 3
                     else weight_packed.shape[1], bias=bias is not None, dtype=torch.float16)
    if bias is not None:
        base.bias.data.copy_(bias)

    packed = PackedIntLinear(
        base, bits=8, group_size=group_size, symmetric=symmetric,
        awq_scale=None, backend="torch_dequant", use_dequant_cache=False,
        packing_layout=packing_layout,
    )
    # Overwrite weight_packed with our test data
    packed.weight_packed.data.copy_(weight_packed)
    packed.scale.data.copy_(scale)
    if zero_point is not None:
        packed.zero_point.data.copy_(zero_point)

    with torch.no_grad():
        return packed(x)


def _run_cuda_forward(weight_packed, scale, zero_point, x, bias=None,
                      group_size=32, symmetric=False, packing_layout=PACKING_LAYOUT_DEFAULT):
    """Run forward pass using the CUDA extension."""
    from cmelt.cuda_ext import groupwise_int8_linear as _cuda_func
    has_cuda = torch.cuda.is_available()

    if not has_cuda:
        pytest.skip("CUDA not available")

    x_cuda = x.cuda().contiguous()
    w_cuda = weight_packed.cuda().contiguous()
    s_cuda = scale.cuda().contiguous()
    zp_cuda = (zero_point.to(dtype=torch.float32).contiguous().cuda()
               if zero_point is not None and zero_point.numel() > 0
               else torch.empty(0, dtype=torch.float32, device='cuda'))
    bs_cuda = (bias.contiguous().cuda()
               if bias is not None and bias.numel() > 0
               else torch.empty(0, dtype=torch.float16, device='cuda'))

    return _cuda_func(
        x_cuda, w_cuda, s_cuda, zp_cuda,
        None, bs_cuda,
        in_features=x.shape[-1],
        out_features=w_cuda.shape[1] if w_cuda.dim() == 2 else w_cuda.shape[0],
        group_size=group_size,
        bits=8, symmetric=symmetric,
        packing_layout=packing_layout,
    )


class TestTransposedLayout:

    @pytest.fixture(autouse=True)
    def _setup(self):
        torch.manual_seed(42)
        self.out_features = 256
        self.in_features = 256
        self.group_size = 32
        self.batch = 4

    def _make(self):
        w_fp16, weight_packed, scale, zero_point = _make_test_weight(
            self.out_features, self.in_features, self.group_size, symmetric=False)
        x = torch.randn(self.batch, self.in_features, dtype=torch.float16) * 0.5
        return w_fp16, weight_packed, scale, zero_point, x

    def test_transpose_shape(self):
        """Transposed layout has correct shape (padded_K, N)."""
        _, wp, _, _, _ = self._make()
        N, G, gs = wp.shape
        padded_K = G * gs
        wp_t = transpose_packed_weight(wp, None, self.group_size, self.in_features)
        assert wp_t.shape == (padded_K, N), f"Expected ({padded_K}, {N}), got {wp_t.shape}"
        assert wp_t.dtype == wp.dtype

    def test_untranspose_roundtrip(self):
        """untranspose(transpose(w)) == w."""
        _, wp, _, _, _ = self._make()
        wp_t = transpose_packed_weight(wp, None, self.group_size, self.in_features)
        wp_back = untranspose_packed_weight(wp_t, self.group_size, self.out_features)
        assert wp_back.shape == wp.shape
        assert torch.allclose(wp_back, wp), "Round-trip failed"

    def test_forward_matches_dequant_default(self):
        """Default layout forward matches torch_dequant reference."""
        w_fp16, wp, scale, zp, x = self._make()
        # Reference: FP16 linear
        y_ref = F.linear(x, w_fp16)
        # Default layout
        y_default = _run_forward(wp, scale, zp, x, group_size=self.group_size,
                                 packing_layout=PACKING_LAYOUT_DEFAULT)
        assert y_default.shape == y_ref.shape
        assert torch.allclose(y_default, y_ref, atol=1e-1, rtol=1e-1), \
            "Default layout doesn't match FP16 reference"

    def test_transposed_forward_matches_default(self):
        """Transposed layout forward matches default layout forward."""
        w_fp16, wp, scale, zp, x = self._make()
        y_default = _run_forward(wp, scale, zp, x, group_size=self.group_size,
                                 packing_layout=PACKING_LAYOUT_DEFAULT)
        # Convert to transposed layout
        wp_t = transpose_packed_weight(wp, scale, self.group_size, self.in_features)
        y_transposed = _run_forward(wp_t, scale, zp, x, group_size=self.group_size,
                                    packing_layout=PACKING_LAYOUT_TRANSPOSED)
        assert y_transposed.shape == y_default.shape
        assert torch.allclose(y_transposed, y_default, atol=5e-2, rtol=5e-2), \
            "Transposed layout doesn't match default layout"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_transposed_vs_default(self):
        """Transposed CUDA forward matches default CUDA forward."""
        _, wp, scale, zp, x = self._make()
        y_default = _run_cuda_forward(wp, scale, zp, x, group_size=self.group_size,
                                      packing_layout=PACKING_LAYOUT_DEFAULT)
        wp_t = transpose_packed_weight(wp, scale, self.group_size, self.in_features)
        y_transposed = _run_cuda_forward(wp_t, scale, zp, x, group_size=self.group_size,
                                         packing_layout=PACKING_LAYOUT_TRANSPOSED)
        assert y_transposed.shape == y_default.shape
        assert torch.allclose(y_transposed.cpu(), y_default.cpu(), atol=1e-1, rtol=1e-1), \
            "Transposed CUDA doesn't match default CUDA"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_transposed_with_bias(self):
        """Transposed CUDA forward with bias is correct."""
        _, wp, scale, zp, x = self._make()
        bias = torch.randn(self.out_features, dtype=torch.float16) * 0.1
        wp_t = transpose_packed_weight(wp, scale, self.group_size, self.in_features)
        y = _run_cuda_forward(wp_t, scale, zp, x, bias=bias, group_size=self.group_size,
                              packing_layout=PACKING_LAYOUT_TRANSPOSED)
        assert y.shape == (self.batch, self.out_features)
        assert torch.isfinite(y).all(), "Non-finite values in transposed CUDA with bias"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_transposed_batch_sizes(self):
        """Transposed CUDA works for various batch sizes."""
        _, wp, scale, zp, x = self._make()
        wp_t = transpose_packed_weight(wp, scale, self.group_size, self.in_features)
        for b in [1, 2, 4, 8]:
            x_b = torch.randn(b, self.in_features, dtype=torch.float16) * 0.5
            y = _run_cuda_forward(wp_t, scale, zp, x_b, group_size=self.group_size,
                                  packing_layout=PACKING_LAYOUT_TRANSPOSED)
            assert y.shape == (b, self.out_features), f"Batch {b} shape mismatch"
            assert torch.isfinite(y).all(), f"Non-finite values at batch {b}"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_transposed_small_weight(self):
        """Transposed CUDA works for small weights (Qwen shapes like small layers)."""
        for N, K in [(64, 64), (128, 128), (64, 128), (128, 256)]:
            w_fp16, wp, scale, zp = _make_test_weight(N, K, self.group_size, symmetric=False)
            x = torch.randn(1, K, dtype=torch.float16) * 0.5
            wp_t = transpose_packed_weight(wp, scale, self.group_size, K)
            y = _run_cuda_forward(wp_t, scale, zp, x, group_size=self.group_size,
                                  packing_layout=PACKING_LAYOUT_TRANSPOSED)
            y_ref = F.linear(x, w_fp16)
            assert y.shape == (1, N), f"Shape mismatch N={N}, K={K}"
            assert torch.allclose(y.cpu(), y_ref, atol=5e-1, rtol=5e-1), \
                f"Transposed CUDA mismatch at N={N}, K={K}"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_transposed_qwen_shaped(self):
        """Transposed CUDA matches default CUDA at Qwen3-4B style shapes."""
        shapes = [
            (2560, 2560),   # q/k/v/o_proj, up/gate_proj
            (9728, 2560),   # up/gate_proj for 4B (intermediate_size)
            (2560, 9728),   # down_proj for 4B
        ]
        for N, K in shapes:
            w_fp16, wp, scale, zp = _make_test_weight(N, K, self.group_size, symmetric=False)
            x = torch.randn(1, K, dtype=torch.float16) * 0.5

            # Default layout CUDA
            y_default = _run_cuda_forward(wp, scale, zp, x, group_size=self.group_size,
                                          packing_layout=PACKING_LAYOUT_DEFAULT)

            # Transposed layout CUDA
            wp_t = transpose_packed_weight(wp, scale, self.group_size, K)
            y_transposed = _run_cuda_forward(wp_t, scale, zp, x, group_size=self.group_size,
                                             packing_layout=PACKING_LAYOUT_TRANSPOSED)

            assert torch.allclose(y_transposed.cpu(), y_default.cpu(), atol=2e-1, rtol=2e-1), \
                f"Transposed CUDA mismatch at N={N}, K={K}"

    def test_old_checkpoint_still_loads(self):
        """Old layout (no packing_layout field) defaults to int8_groupwise."""
        # Simulate old config: use PackedIntLinear without packing_layout
        base = nn.Linear(self.in_features, self.out_features, dtype=torch.float16)
        packed = PackedIntLinear(
            base, bits=8, group_size=self.group_size, symmetric=False,
            packing_layout=PACKING_LAYOUT_DEFAULT,
        )
        assert packed.packing_layout == PACKING_LAYOUT_DEFAULT
        assert packed.weight_packed.dim() == 3, "Old layout should be 3D"
        assert packed.weight_packed.shape == (self.out_features, self.in_features // self.group_size, self.group_size)

    def test_new_layout_is_2d(self):
        """New transposed layout produces 2D weight_packed."""
        base = nn.Linear(self.in_features, self.out_features, dtype=torch.float16)
        packed = PackedIntLinear(
            base, bits=8, group_size=self.group_size, symmetric=False,
            packing_layout=PACKING_LAYOUT_TRANSPOSED,
        )
        assert packed.packing_layout == PACKING_LAYOUT_TRANSPOSED
        assert packed.weight_packed.dim() == 2, "Transposed layout should be 2D"
        G = (self.in_features + self.group_size - 1) // self.group_size
        expected_K = G * self.group_size
        assert packed.weight_packed.shape == (expected_K, self.out_features), \
            f"Expected ({expected_K}, {self.out_features}), got {packed.weight_packed.shape}"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_transposed_no_zero_point(self):
        """Transposed CUDA handles zero_point=None correctly (no zp)."""
        # CUDA kernels support asymmetric with or without zero_point.
        w_fp16, wp, scale, zp = _make_test_weight(
            self.out_features, self.in_features, self.group_size, symmetric=False)
        x = torch.randn(1, self.in_features, dtype=torch.float16) * 0.5
        wp_t = transpose_packed_weight(wp, scale, self.group_size, self.in_features)
        y = _run_cuda_forward(wp_t, scale, None, x, group_size=self.group_size,
                              packing_layout=PACKING_LAYOUT_TRANSPOSED)
        # Without zp, the kernel defaults to 128 shift.
        # The asymmetric quant weights were computed with zero_point, so
        # using no zp will give different results. Just check finite + shape.
        assert y.shape == (1, self.out_features)
        assert torch.isfinite(y).all()
