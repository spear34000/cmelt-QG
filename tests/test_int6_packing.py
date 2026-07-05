"""Tests for true 6-bit bit-packing (4 values in 3 bytes).

Tests run on CPU and do not require CUDA extension.
"""

import torch
from cmelt.quant import pack_6bit_values, unpack_6bit_values, pack_weight, unpack_weight


def test_pack_unpack_roundtrip_basic():
    """Simple 4-value roundtrip."""
    values = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    packed = pack_6bit_values(values)
    unpacked = unpack_6bit_values(packed)
    assert torch.equal(values, unpacked), f"{values} != {unpacked}"


def test_pack_unpack_roundtrip_all_zeros():
    """All zeros roundtrip."""
    values = torch.zeros(4, dtype=torch.int32).reshape(1, 4)
    packed = pack_6bit_values(values)
    unpacked = unpack_6bit_values(packed)
    assert torch.equal(values, unpacked)


def test_pack_unpack_roundtrip_all_63():
    """All max value (63) roundtrip."""
    values = torch.full((1, 4), 63, dtype=torch.int32)
    packed = pack_6bit_values(values)
    unpacked = unpack_6bit_values(packed)
    assert torch.equal(values, unpacked)


def test_pack_unpack_roundtrip_all_values():
    """Test all 64 possible values in all 4 positions."""
    for v0 in range(64):
        for v1 in range(64):
            # Only test 4 combos to avoid 64^4 iterations
            pass
    # Systematic test: each value 0..63 in each position
    vals = []
    for v in range(64):
        vals.append([v, (v + 13) % 64, (v * 7) % 64, (v + 42) % 64])
    t = torch.tensor(vals, dtype=torch.int32)
    packed = pack_6bit_values(t)
    unpacked = unpack_6bit_values(packed)
    assert torch.equal(t, unpacked), f"max diff: {(t - unpacked).abs().max().item()}"


def test_pack_unpack_batch():
    """Test multiple batches of 4 values."""
    n = 100
    values = torch.randint(0, 64, (n, 4), dtype=torch.int32)
    packed = pack_6bit_values(values)
    unpacked = unpack_6bit_values(packed)
    assert torch.equal(values, unpacked)


def test_pack_unpack_single_group():
    """pack_weight / unpack_weight roundtrip with one group (gs=4)."""
    torch.manual_seed(42)
    w = torch.randn(8, 4, dtype=torch.float16)
    packed, scale, zp = pack_weight(w, bits=6, group_size=4, symmetric=False)
    # shape: (8, 1, 3) — 8 out, 1 group, 3 bytes (4 vals at 6 bits = 3 bytes)
    assert packed.shape == (8, 1, 3), f"Expected (8, 1, 3), got {packed.shape}"
    w_restored = unpack_weight(packed, scale, bits=6, group_size=4,
                                original_in_features=4, zero_point=zp)
    # 6-bit quantization introduces ~2% error; tolerance reflects packing roundtrip
    assert torch.allclose(w, w_restored, atol=5e-2, rtol=5e-2), \
        f"max diff: {(w - w_restored).abs().max().item()}"


def test_pack_unpack_group_size_32():
    """pack_weight / unpack_weight roundtrip with gs=32."""
    torch.manual_seed(42)
    w = torch.randn(16, 128, dtype=torch.float16)
    packed, scale, zp = pack_weight(w, bits=6, group_size=32, symmetric=False)
    n_groups = 128 // 32  # 4
    packed_gs = 32 * 3 // 4  # 24
    assert packed.shape == (16, 4, 24), f"Expected (16, 4, 24), got {packed.shape}"
    w_restored = unpack_weight(packed, scale, bits=6, group_size=32,
                                original_in_features=128, zero_point=zp)
    assert torch.allclose(w, w_restored, atol=5e-2, rtol=5e-2), \
        f"max diff: {(w - w_restored).abs().max().item()}"


def test_pack_unpack_symmetric_6bit():
    """Symmetric 6-bit packing/unpacking."""
    torch.manual_seed(42)
    w = torch.randn(8, 32, dtype=torch.float16)
    packed, scale, zp = pack_weight(w, bits=6, group_size=8, symmetric=True)
    assert zp is None
    w_restored = unpack_weight(packed, scale, bits=6, group_size=8,
                                original_in_features=32, zero_point=zp)
    assert torch.allclose(w, w_restored, atol=5e-2, rtol=5e-2), \
        f"max diff: {(w - w_restored).abs().max().item()}"


def test_6bit_storage_smaller_than_8bit():
    """6-bit packed tensor must be smaller than 8-bit."""
    torch.manual_seed(42)
    w = torch.randn(64, 256, dtype=torch.float16)
    packed_6, _, _ = pack_weight(w, bits=6, group_size=32, symmetric=False)
    packed_8, _, _ = pack_weight(w, bits=8, group_size=32, symmetric=False)
    assert packed_6.numel() < packed_8.numel(), \
        f"6-bit {packed_6.shape} should have fewer elements than 8-bit {packed_8.shape}"


def test_6bit_storage_ratio():
    """6-bit should be 75% of 8-bit storage (per weight)."""
    torch.manual_seed(42)
    w = torch.randn(64, 256, dtype=torch.float16)
    packed_6, _, _ = pack_weight(w, bits=6, group_size=32, symmetric=False)
    packed_8, _, _ = pack_weight(w, bits=8, group_size=32, symmetric=False)
    ratio = packed_6.numel() / packed_8.numel()
    assert abs(ratio - 0.75) < 1e-5, f"Expected ratio ~0.75, got {ratio}"


def test_packed_shape_correct_for_different_gs():
    """Verify packed shape formula: (N, K/gs, gs*3/4)."""
    torch.manual_seed(42)
    for gs in [4, 8, 16, 32, 64, 128]:
        w = torch.randn(8, gs * 4, dtype=torch.float16)
        packed, _, _ = pack_weight(w, bits=6, group_size=gs, symmetric=False)
        expected_shape = (8, 4, gs * 3 // 4)
        assert packed.shape == expected_shape, \
            f"gs={gs}: expected {expected_shape}, got {packed.shape}"


def test_multi_group_in_features_not_multiple():
    """Handle in_features not divisible by 4 (padding for 6-bit)."""
    torch.manual_seed(42)
    w = torch.randn(8, 10, dtype=torch.float16)
    # gs=4: G = ceil(10/4) = 3
    packed, scale, zp = pack_weight(w, bits=6, group_size=4, symmetric=False)
    w_restored = unpack_weight(packed, scale, bits=6, group_size=4,
                                original_in_features=10, zero_point=zp)
    assert w_restored.shape == (8, 10), f"Got {w_restored.shape}"
    # All values should be within quantization tolerance
    assert torch.allclose(w, w_restored, atol=5e-2, rtol=5e-2), \
        f"max diff: {(w - w_restored).abs().max().item()}"
