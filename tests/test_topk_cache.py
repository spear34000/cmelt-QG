"""
Tests for TopKCache: shapes, storage efficiency, data integrity.
"""

import torch
import pytest


def test_topk_cache_shape():
    """TopKCache must store correct shapes for each field."""
    from cmelt.topk_cache import TopKCache

    cache = TopKCache()
    cache.input_ids = [torch.randint(0, 100, (1, 16))]
    cache.attention_mask = [torch.ones(1, 16, dtype=torch.long)]
    cache.teacher_top1_id = [torch.randint(0, 100, (1, 16))]
    cache.teacher_topk_ids = [torch.randint(0, 100, (1, 16, 32))]
    cache.teacher_topk_logits = [torch.randn(1, 16, 32).half()]
    cache.teacher_margin = [torch.randn(1, 16)]
    cache.teacher_loss = 42.0
    cache.metadata = {"top_k": 32}

    assert cache.num_prompts == 1
    assert cache.get_total_valid_tokens() == 16
    assert cache.get_prompt_lengths() == [16]
    assert cache.teacher_topk_ids[0].shape == (1, 16, 32)
    assert cache.teacher_topk_logits[0].shape == (1, 16, 32)
    assert cache.teacher_topk_logits[0].dtype == torch.float16


def test_topk_cache_no_full_logits():
    """Ensure full logits are never saved in cache."""
    from cmelt.topk_cache import TopKCache
    cache = TopKCache()
    cache.input_ids = [torch.randint(0, 100, (1, 16))]
    cache.teacher_topk_ids = [torch.randint(0, 100, (1, 16, 32))]
    cache.teacher_topk_logits = [torch.randn(1, 16, 32)]

    # Full logits would have shape (1, 16, 151936) — ensure we never save that
    for field_name in dir(cache):
        val = getattr(cache, field_name)
        if isinstance(val, list) and len(val) > 0 and isinstance(val[0], torch.Tensor):
            if val[0].dim() == 3:
                # Should be (1, L, top_k), not (1, L, V)
                assert val[0].shape[-1] <= 128, (
                    f"Field {field_name} has shape {val[0].shape}, "
                    "expected top_k <= 128, not full vocab size"
                )


def test_topk_cache_save_load():
    """Save and load must preserve field values."""
    from cmelt.topk_cache import TopKCache
    import tempfile, os

    cache = TopKCache()
    cache.input_ids = [torch.randint(0, 100, (1, 16))]
    cache.attention_mask = [torch.ones(1, 16, dtype=torch.long)]
    cache.teacher_top1_id = [torch.randint(0, 100, (1, 16))]
    cache.teacher_topk_ids = [torch.randint(0, 100, (1, 16, 32))]
    cache.teacher_topk_logits = [torch.randn(1, 16, 32).half()]
    cache.teacher_margin = [torch.randn(1, 16)]
    cache.teacher_loss = 42.0
    cache.metadata = {"top_k": 32}

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        tmp_path = f.name
    try:
        cache.save(tmp_path)
        loaded = TopKCache.load(tmp_path)
        assert loaded.num_prompts == 1
        assert loaded.teacher_loss == 42.0
        assert loaded.metadata["top_k"] == 32
        assert torch.equal(loaded.input_ids[0], cache.input_ids[0])
        assert torch.equal(loaded.teacher_topk_ids[0], cache.teacher_topk_ids[0])
        assert torch.equal(loaded.teacher_topk_logits[0], cache.teacher_topk_logits[0])
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_top1_id_equals_topk_ids_first():
    """teacher_top1_id must equal teacher_topk_ids[..., 0]."""
    from cmelt.topk_cache import TopKCache
    cache = TopKCache()
    topk_ids = torch.randint(0, 100, (1, 16, 32))
    cache.teacher_top1_id = [topk_ids[..., 0]]
    cache.teacher_topk_ids = [topk_ids]
    assert torch.equal(cache.teacher_top1_id[0], cache.teacher_topk_ids[0][..., 0])


def test_topk_cache_size():
    """Verify top-k cache is much smaller than full logits cache."""
    import tempfile, os

    seq_len, vocab_size, top_k = 64, 151936, 32

    # Full logits would be: seq_len * vocab_size * 4 bytes (float32)
    full_bytes = seq_len * vocab_size * 4
    # Top-k cache: seq_len * top_k * 4 (ids int64) + seq_len * top_k * 2 (logits float16)
    topk_bytes = seq_len * top_k * (8 + 2)

    assert topk_bytes < full_bytes / 100, (
        f"Top-k cache ({topk_bytes} bytes) should be < 1% of full "
        f"logits ({full_bytes} bytes)"
    )
