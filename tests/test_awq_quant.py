"""Tests for awq_quant module."""

import torch
import torch.nn as nn
from cmelt.awq_quant import (
    compute_awq_scale,
    ChannelProtectedLinear,
)


def test_compute_awq_scale_shape():
    w = torch.randn(32, 64)
    act = torch.randn(32)
    scale = compute_awq_scale(w, act, alpha=0.5)
    assert scale.shape == (32,)
    assert scale.dtype == torch.float32
    assert (scale > 0).all()


def test_compute_awq_scale_alpha_zero():
    w = torch.randn(32, 64)
    act = torch.randn(32)
    scale = compute_awq_scale(w, act, alpha=0.0)
    expected = torch.ones(32)
    assert torch.allclose(scale, expected, atol=1e-4)


def test_compute_awq_scale_alpha_one():
    w = torch.randn(32, 64)
    act = torch.randn(32).abs()
    scale = compute_awq_scale(w, act, alpha=1.0)
    expected = act / act.mean()
    assert torch.allclose(scale, expected, atol=1e-4)


def test_channel_protected_linear_shape():
    base = nn.Linear(64, 128)
    protected_indices = torch.tensor([0, 1, 2, 3, 4])
    pl = ChannelProtectedLinear(base, protected_indices, bits=8, group_size=32, symmetric=False)
    assert pl.in_features == 64
    assert pl.out_features == 128
    assert pl.protected_indices.shape[0] == 5
    assert pl.weight_protected.shape[0] == 5


def test_channel_protected_linear_forward():
    base = nn.Linear(16, 32)
    base.weight.data = torch.randn(32, 16)
    base.bias.data = torch.randn(32)

    protected_indices = torch.tensor([0, 1, 2])
    pl = ChannelProtectedLinear(base, protected_indices, bits=8, group_size=8, symmetric=False)

    x = torch.randn(2, 16)
    out = pl(x)
    assert out.shape == (2, 32)


def test_channel_protected_linear_storage_bytes():
    base = nn.Linear(64, 128)
    protected_indices = torch.tensor([0])
    pl = ChannelProtectedLinear(base, protected_indices, bits=8, group_size=32, symmetric=False)
    bytes_used = pl.get_storage_bytes()
    assert bytes_used > 0
    fp16_bytes = 128 * 64 * 2
    assert bytes_used < fp16_bytes  # should be compressed


def test_channel_protected_linear_cache_invalidation():
    base = nn.Linear(16, 32)
    protected_indices = torch.tensor([0])
    pl = ChannelProtectedLinear(base, protected_indices, bits=8, group_size=8, symmetric=False)

    x = torch.randn(1, 16)
    out1 = pl(x)
    pl.invalidate_cache()
    out2 = pl(x)
    assert torch.equal(out1, out2)


def test_channel_protected_linear_all_protected():
    base = nn.Linear(64, 8)
    protected_indices = torch.arange(8)
    pl = ChannelProtectedLinear(base, protected_indices, bits=8, group_size=32, symmetric=False)
    assert pl.weight_packed is None
    x = torch.randn(2, 64)
    out = pl(x)
    assert out.shape == (2, 8)
