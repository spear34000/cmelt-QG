"""
Tests for quant.py: fake quantization correctness.

Covers:
    - Shape preservation
    - dtype handling
    - Lower bits produce larger or equal reconstruction error
"""

import torch
import torch.nn as nn
from cmelt.quant import (
    fake_quantize_weight,
    apply_fake_quant_to_module,
    find_linear_modules,
    SUPPORTED_BITS,
)


def test_shape_preservation():
    """Fake quantization must preserve weight shape."""
    w = torch.randn(64, 128)
    for bits in [2, 3, 4, 6, 8, 16]:
        w_q = fake_quantize_weight(w, bits, group_size=32)
        assert w_q.shape == w.shape, f"Shape mismatch at {bits}bit: {w_q.shape} vs {w.shape}"


def test_dtype_preservation():
    """Fake quantization must preserve original dtype."""
    w = torch.randn(64, 128).half()
    for bits in [2, 3, 4, 6, 8, 16]:
        w_q = fake_quantize_weight(w, bits, group_size=32)
        assert w_q.dtype == w.dtype, f"dtype mismatch at {bits}bit: {w_q.dtype} vs {w.dtype}"


def test_lower_bits_higher_error():
    """Lower bit widths should produce larger or equal reconstruction error.

    This is a controlled test: for a simple tensor, 2-bit error >= 8-bit error.
    """
    torch.manual_seed(42)
    w = torch.randn(32, 128)
    errors = {}
    for bits in [2, 4, 6, 8, 16]:
        w_q = fake_quantize_weight(w, bits, group_size=32)
        mse = (w - w_q.float()).pow(2).mean().item()
        errors[bits] = mse

    assert errors[2] >= errors[4], f"Expected 2-bit error >= 4-bit error: {errors}"
    assert errors[4] >= errors[6], f"Expected 4-bit error >= 6-bit error: {errors}"
    assert errors[6] >= errors[8], f"Expected 6-bit error >= 8-bit error: {errors}"
    assert errors[8] >= errors[16], f"Expected 8-bit error >= 16-bit error: {errors}"
    assert errors[16] == 0.0, "16-bit should be lossless (clone only)"


def test_unsupported_bits_raise():
    """Unsupported bit widths should raise ValueError."""
    w = torch.randn(16, 32)
    for bits in [1, 5, 7, 10, 32]:
        try:
            fake_quantize_weight(w, bits, group_size=32)
            assert False, f"Should have raised for bits={bits}"
        except ValueError:
            pass


def test_apply_to_linear_module():
    """Applying fake quant to a Linear module should modify its weight."""
    module = nn.Linear(64, 128)
    original = module.weight.data.clone()
    orig = apply_fake_quant_to_module(module, bits=4, group_size=32)
    assert torch.equal(orig, original), "Backup should equal original"
    assert not torch.equal(module.weight.data, original), "Weight should be modified"


def test_group_size_larger_than_in_features():
    """When group_size > in_features, should fall back to in_features."""
    w = torch.randn(16, 32)
    w_q = fake_quantize_weight(w, 4, group_size=256)
    assert w_q.shape == w.shape


def test_all_supported_bits():
    """All supported bits should produce valid output."""
    w = torch.randn(32, 64)
    for bits in SUPPORTED_BITS:
        w_q = fake_quantize_weight(w, bits, group_size=32)
        assert w_q.shape == w.shape
        assert not torch.isnan(w_q).any(), f"NaN in {bits}bit output"
        assert not torch.isinf(w_q).any(), f"Inf in {bits}bit output"
