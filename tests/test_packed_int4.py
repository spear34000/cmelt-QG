"""Tests for PackedInt4Linear and pack/unpack roundtrip."""
import torch
import torch.nn as nn

from cmelt.quant import pack_int4, unpack_int4, PackedInt4Linear, INT4_GROUP_SIZE


def test_roundtrip():
    """Pack then unpack should produce similar values (within int4 error)."""
    w = torch.randn(64, 256, dtype=torch.float16)
    packed, scale = pack_int4(w, group_size=128)
    w_deq = unpack_int4(packed, scale, group_size=128)
    w_deq = w_deq[:, :256]
    err = (w - w_deq).abs().max().item()
    assert err < 1.0, f"Roundtrip error too large: {err}"


def test_packed_linear_forward_shape():
    """PackedInt4Linear forward should produce same shape as original Linear."""
    base = nn.Linear(256, 128, dtype=torch.float16)
    with torch.no_grad():
        base.weight.copy_(torch.randn(128, 256, dtype=torch.float16))
        base.bias.copy_(torch.randn(128, dtype=torch.float16))
    packed_linear = PackedInt4Linear(base, group_size=128)
    x = torch.randn(4, 256, dtype=torch.float16)
    out_base = base(x)
    out_packed = packed_linear(x)
    assert out_packed.shape == out_base.shape
    # 4-bit quantization error amplified by matmul
    err = (out_base - out_packed).abs().max().item()
    assert err < 10.0, f"Forward error too large: {err}"


def test_storage_bytes():
    """PackedInt4Linear should use ~1/4 of FP16 storage."""
    base = nn.Linear(2048, 2048, dtype=torch.float16)
    packed_linear = PackedInt4Linear(base, group_size=128)
    fp16_bytes = 2048 * 2048 * 2
    packed_bytes = packed_linear.get_storage_bytes()
    ratio = fp16_bytes / packed_bytes
    assert ratio > 3.0, f"Expected >3x reduction, got {ratio:.2f}x"


def test_cache_invalidation():
    """invalidate_cache should cause re-dequantization."""
    base = nn.Linear(64, 128, dtype=torch.float16)
    packed_linear = PackedInt4Linear(base, group_size=64)
    x = torch.randn(2, 64, dtype=torch.float16)
    out1 = packed_linear(x)
    out2 = packed_linear(x)
    assert torch.allclose(out1, out2, atol=1e-6)
    packed_linear.invalidate_cache()
    out3 = packed_linear(x)
    assert torch.allclose(out1, out3, atol=1e-6)


def test_packed_linear_without_bias():
    """PackedInt4Linear should work with bias=None."""
    base = nn.Linear(64, 128, bias=False, dtype=torch.float16)
    packed_linear = PackedInt4Linear(base, group_size=64)
    x = torch.randn(2, 64, dtype=torch.float16)
    out = packed_linear(x)
    assert out.shape == (2, 128)
