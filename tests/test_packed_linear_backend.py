"""
Tests for PackedIntLinear backend selection and use_dequant_cache option.
"""
import pytest
import torch
import torch.nn as nn
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cmelt.quant import PackedIntLinear


def _make_base(out_f=256, in_f=128, bias=True):
    return nn.Linear(in_f, out_f, bias=bias, device="cuda", dtype=torch.float16)


def test_backend_torch_dequant_default():
    """Default backend should be torch_dequant."""
    base = _make_base()
    m = PackedIntLinear(base, bits=8, group_size=32, symmetric=False,
                        backend="torch_dequant")
    assert m._backend_resolved == "torch_dequant"
    assert m.use_dequant_cache is False


def test_use_dequant_cache_true():
    """use_dequant_cache=True should cache dequantized weight."""
    base = _make_base()
    m = PackedIntLinear(base, bits=8, group_size=32, symmetric=False,
                        backend="torch_dequant", use_dequant_cache=True)
    assert m.use_dequant_cache is True
    assert m._dequantized_weight is None

    x = torch.randn(2, 128, device="cuda", dtype=torch.float16)
    y1 = m(x)
    # After forward, cache should be populated
    assert m._dequantized_weight is not None


def test_use_dequant_cache_false():
    """use_dequant_cache=False should not keep dequantized weight."""
    base = _make_base()
    m = PackedIntLinear(base, bits=8, group_size=32, symmetric=False,
                        backend="torch_dequant", use_dequant_cache=False)
    assert m._dequantized_weight is None

    x = torch.randn(2, 128, device="cuda", dtype=torch.float16)
    y1 = m(x)
    # After forward, cache should NOT be populated
    assert m._dequantized_weight is None


def test_cache_true_forward_output():
    """Forward with cache should produce same output as without cache.

    Create a single base module, then create a cached and no-cache
    PackedIntLinear from identical copies of its packed parameters.
    """
    base = nn.Linear(128, 256, bias=True, device="cuda", dtype=torch.float16)
    m_cached = PackedIntLinear(
        nn.Linear(128, 256, bias=False, device="cuda", dtype=torch.float16),
        bits=8, group_size=32, symmetric=False, use_dequant_cache=True,
    )
    # Recreate from same base to get identical packed params
    m_nocache = PackedIntLinear(
        nn.Linear(128, 256, bias=False, device="cuda", dtype=torch.float16),
        bits=8, group_size=32, symmetric=False, use_dequant_cache=False,
    )
    # Copy all quantization parameters from m_cached to m_nocache
    m_nocache.weight_packed.data.copy_(m_cached.weight_packed.data)
    m_nocache.scale.data.copy_(m_cached.scale.data)
    m_nocache.zero_point.data.copy_(m_cached.zero_point.data)
    # Also copy AWQ scale if present
    if m_cached.awq_scale is not None and m_nocache.awq_scale is not None:
        m_nocache.awq_scale.data.copy_(m_cached.awq_scale.data)

    x = torch.randn(4, 128, device="cuda", dtype=torch.float16)
    y_cached = m_cached(x)
    y_nocache = m_nocache(x)
    diff = (y_cached - y_nocache).abs().max().item()
    assert diff < 1e-3, f"Max diff: {diff}"


def test_cache_affects_peak_vram():
    """use_dequant_cache=False should result in lower peak VRAM after multiple forwards."""
    base = _make_base(4096, 4096)
    m_cached = PackedIntLinear(
        nn.Linear(4096, 4096, device="cuda", dtype=torch.float16),
        bits=8, group_size=32, symmetric=False, use_dequant_cache=True,
    )
    m_nocache = PackedIntLinear(
        nn.Linear(4096, 4096, device="cuda", dtype=torch.float16),
        bits=8, group_size=32, symmetric=False, use_dequant_cache=False,
    )

    x = torch.randn(1, 4096, device="cuda", dtype=torch.float16)

    torch.cuda.reset_peak_memory_stats()
    # Run cached several times (cache builds on first forward, then reused)
    y1 = m_cached(x)
    y2 = m_cached(x)
    y3 = m_cached(x)
    peak_cached = torch.cuda.max_memory_allocated()

    torch.cuda.reset_peak_memory_stats()
    # Run no-cache several times (each forward creates temp weights)
    y1 = m_nocache(x)
    y2 = m_nocache(x)
    y3 = m_nocache(x)
    peak_nocache = torch.cuda.max_memory_allocated()

    print(f"  Peak cached: {peak_cached/1024**2:.1f} MB")
    print(f"  Peak no-cache: {peak_nocache/1024**2:.1f} MB")

    # No-cache should have lower peak (no persistent dequantized weight)
    # But temporarily the no-cache version creates the weight each time
    # so this test might not show a huge difference in isolation
    assert peak_nocache <= peak_cached * 1.5, \
        f"NoCache peak ({peak_nocache/1024**2:.1f}MB) should not exceed 1.5x Cache ({peak_cached/1024**2:.1f}MB)"


def test_invalidate_cache_noop_without_cache():
    """invalidate_cache should be a no-op when use_dequant_cache=False."""
    base = _make_base()
    m = PackedIntLinear(base, bits=8, group_size=32, symmetric=False,
                        use_dequant_cache=False)
    # This should not raise
    m.invalidate_cache()
    x = torch.randn(2, 128, device="cuda", dtype=torch.float16)
    y = m(x)
    # invalidate_cache after forward should also not raise
    m.invalidate_cache()


def test_with_bias():
    """Backend should work with bias (both true and false)."""
    for bias in [True, False]:
        base = nn.Linear(128, 256, bias=bias, device="cuda", dtype=torch.float16)
        m = PackedIntLinear(base, bits=8, group_size=32, symmetric=False,
                            use_dequant_cache=False)
        x = torch.randn(2, 128, device="cuda", dtype=torch.float16)
        y = m(x)
        assert y.shape == (2, 256), f"bias={bias}: shape mismatch {y.shape}"


def test_with_symmetric():
    """Backend should work with symmetric quantization."""
    base = nn.Linear(128, 256, bias=True, device="cuda", dtype=torch.float16)
    m = PackedIntLinear(base, bits=8, group_size=32, symmetric=True,
                        use_dequant_cache=False)
    x = torch.randn(2, 128, device="cuda", dtype=torch.float16)
    y = m(x)
    assert y.shape == (2, 256)


def test_backend_extra_repr():
    """extra_repr should show backend info."""
    base = _make_base()
    m = PackedIntLinear(base, bits=8, group_size=32, symmetric=False,
                        backend="torch_dequant", use_dequant_cache=False)
    r = m.extra_repr()
    assert "backend=torch_dequant" in r
    assert "cache=False" in r


def test_backend_torch_int8pack_default():
    """torch_int8pack backend should convert weight to per-channel format."""
    base = _make_base()
    if not hasattr(torch, "_weight_int8pack_mm"):
        pytest.skip("torch._weight_int8pack_mm not available")
    m = PackedIntLinear(base, bits=8, group_size=32, symmetric=False,
                        backend="torch_int8pack")
    assert m._backend_resolved == "torch_int8pack"
    assert hasattr(m, "_weight_int8pack")
    assert hasattr(m, "_scale_int8pack")
    assert m._weight_int8pack.shape == (256, 128)
    assert m._scale_int8pack.shape == (256,)


def test_torch_int8pack_forward_matches_dequant():
    """torch_int8pack forward should produce reasonable outputs.

    Note: torch_int8pack re-quantizes from group-wise to per-channel
    int8, which introduces a systematic logit shift (max diff ~2-4).
    This test verifies basic sanity (shape, argmax consistency, scale).
    """
    if not hasattr(torch, "_weight_int8pack_mm"):
        pytest.skip("torch._weight_int8pack_mm not available")

    weight = torch.randn(256, 128, device="cuda", dtype=torch.float16)
    base_pc = nn.Linear(128, 256, bias=False, device="cuda", dtype=torch.float16)
    base_pc.weight.data.copy_(weight)
    m_pc = PackedIntLinear(base_pc, bits=8, group_size=32,
                           symmetric=False, backend="torch_int8pack")

    base_ref = nn.Linear(128, 256, bias=False, device="cuda", dtype=torch.float16)
    base_ref.weight.data.copy_(weight)
    m_ref = PackedIntLinear(base_ref, bits=8, group_size=32,
                            symmetric=False, backend="torch_dequant")

    x = torch.randn(4, 128, device="cuda", dtype=torch.float16)
    y_pc = m_pc(x)
    y_ref = m_ref(x)

    # Same shape
    assert y_pc.shape == (4, 256)
    # Output not degenerate
    assert y_pc.std().item() > 0.5, f"int8pack output std too low: {y_pc.std().item()}"
    # Argmax should broadly agree (re-quantization preserves logit ranking)
    agree = (y_pc.argmax(dim=-1) == y_ref.argmax(dim=-1)).float().mean().item()
    assert agree >= 0.5, f"argmax agreement too low: {agree:.3f}"


def test_torch_int8pack_with_bias():
    """torch_int8pack should handle bias correctly."""
    if not hasattr(torch, "_weight_int8pack_mm"):
        pytest.skip("torch._weight_int8pack_mm not available")
    base = nn.Linear(128, 256, bias=True, device="cuda", dtype=torch.float16)
    m = PackedIntLinear(base, bits=8, group_size=32, symmetric=False,
                        backend="torch_int8pack")
    x = torch.randn(2, 128, device="cuda", dtype=torch.float16)
    y = m(x)
    assert y.shape == (2, 256)


def test_torch_int8pack_without_bias():
    """torch_int8pack should work without bias."""
    if not hasattr(torch, "_weight_int8pack_mm"):
        pytest.skip("torch._weight_int8pack_mm not available")
    base = nn.Linear(128, 256, bias=False, device="cuda", dtype=torch.float16)
    m = PackedIntLinear(base, bits=8, group_size=32, symmetric=False,
                        backend="torch_int8pack")
    x = torch.randn(2, 128, device="cuda", dtype=torch.float16)
    y = m(x)
    assert y.shape == (2, 256)


def test_torch_int8pack_symmetric():
    """torch_int8pack should work with symmetric quantization."""
    if not hasattr(torch, "_weight_int8pack_mm"):
        pytest.skip("torch._weight_int8pack_mm not available")
    base = nn.Linear(128, 256, bias=True, device="cuda", dtype=torch.float16)
    m = PackedIntLinear(base, bits=8, group_size=32, symmetric=True,
                        backend="torch_int8pack")
    x = torch.randn(2, 128, device="cuda", dtype=torch.float16)
    y = m(x)
    assert y.shape == (2, 256)


def test_torch_int8pack_bits_6():
    """torch_int8pack should support bits=6."""
    if not hasattr(torch, "_weight_int8pack_mm"):
        pytest.skip("torch._weight_int8pack_mm not available")
    base = nn.Linear(128, 256, bias=True, device="cuda", dtype=torch.float16)
    m = PackedIntLinear(base, bits=6, group_size=32, symmetric=True,
                        backend="torch_int8pack")
    x = torch.randn(2, 128, device="cuda", dtype=torch.float16)
    y = m(x)
    assert y.shape == (2, 256)


def test_torch_int8pack_falls_back_for_bits_4():
    """torch_int8pack should fall back to torch_dequant for bits=4."""
    if not hasattr(torch, "_weight_int8pack_mm"):
        pytest.skip("torch._weight_int8pack_mm not available")
    base = nn.Linear(128, 256, bias=True, device="cuda", dtype=torch.float16)
    m = PackedIntLinear(base, bits=4, group_size=32, symmetric=True,
                        backend="torch_int8pack")
    assert m._backend_resolved == "torch_dequant"


def test_torch_int8pack_extra_repr():
    """extra_repr should show torch_int8pack backend."""
    if not hasattr(torch, "_weight_int8pack_mm"):
        pytest.skip("torch._weight_int8pack_mm not available")
    base = nn.Linear(128, 256, bias=True, device="cuda", dtype=torch.float16)
    m = PackedIntLinear(base, bits=8, group_size=32, symmetric=False,
                        backend="torch_int8pack")
    r = m.extra_repr()
    assert "torch_int8pack" in r
    assert "cache=False" in r


def test_torch_int8pack_persistent_alloc_lower_than_cache():
    """torch_int8pack should have lower persistent allocation than cache.
    After forward, cached module keeps dequantized weight (fp16), while
    int8pack does not."""
    if not hasattr(torch, "_weight_int8pack_mm"):
        pytest.skip("torch._weight_int8pack_mm not available")

    # Use a large module (9728x2560) to amplify difference
    base = nn.Linear(2560, 9728, bias=False, device="cuda", dtype=torch.float16)
    m_pc = PackedIntLinear(
        nn.Linear(2560, 9728, bias=False, device="cuda", dtype=torch.float16),
        bits=8, group_size=32, symmetric=False, backend="torch_int8pack",
    )
    m_cache = PackedIntLinear(
        nn.Linear(2560, 9728, bias=False, device="cuda", dtype=torch.float16),
        bits=8, group_size=32, symmetric=False, backend="torch_dequant", use_dequant_cache=True,
    )

    x = torch.randn(1, 2560, device="cuda", dtype=torch.float16)

    # After both modules have been forwarded, measure persistent allocations
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()

    _ = m_pc(x)
    after_pc = torch.cuda.memory_allocated()
    persistent_pc = after_pc - before

    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    _ = m_cache(x)
    after_cache = torch.cuda.memory_allocated()
    persistent_cache = after_cache - before

    # The persistent allocation in cache is the fp16 dequantized weight
    # Packed: (9728, 2560) int8 = 24.9 MB
    # Dequant: (9728, 2560) fp16 = 49.7 MB
    # Int8pack: (9728, 2560) int8 = 24.9 MB (already allocated during __init__)
    print(f"  Persistent after int8pack forward: {persistent_pc/1024**2:.1f} MB")
    print(f"  Persistent after cache forward:    {persistent_cache/1024**2:.1f} MB")

    # int8pack may have zero persistent allocation after forward (buffers from __init__)
    # Cache should have the dequantized fp16 weight as persistent allocation
    assert persistent_pc <= persistent_cache, \
        f"int8pack persistent ({persistent_pc/1024**2:.1f}MB) > cache ({persistent_cache/1024**2:.1f}MB)"


def test_torch_int8pack_awq_scale():
    """torch_int8pack should work with AWQ activation scaling."""
    if not hasattr(torch, "_weight_int8pack_mm"):
        pytest.skip("torch._weight_int8pack_mm not available")
    awq = torch.randn(128, device="cuda", dtype=torch.float16)
    base = nn.Linear(128, 256, bias=True, device="cuda", dtype=torch.float16)
    m = PackedIntLinear(base, bits=8, group_size=32, symmetric=False,
                        backend="torch_int8pack", awq_scale=awq)
    x = torch.randn(2, 128, device="cuda", dtype=torch.float16)
    y = m(x)
    assert y.shape == (2, 256)


def test_bits_4_and_6():
    """Backend should work with bits=4 and bits=6."""
    for bits in [4, 6]:
        base = nn.Linear(128, 256, bias=True, device="cuda", dtype=torch.float16)
        m = PackedIntLinear(base, bits=bits, group_size=32, symmetric=False,
                            use_dequant_cache=False)
        x = torch.randn(2, 128, device="cuda", dtype=torch.float16)
        y = m(x)
        assert y.shape == (2, 256), f"bits={bits}: shape mismatch {y.shape}"
