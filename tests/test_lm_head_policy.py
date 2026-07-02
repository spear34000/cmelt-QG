"""
Tests for lm_head policy (preserved by default, searchable with flag).
"""

import torch


def test_lm_head_not_in_default_search_order():
    """Default search order should not include lm_head."""
    from cmelt.search import DEFAULT_SEARCH_ORDER
    assert "lm_head" not in DEFAULT_SEARCH_ORDER, (
        "lm_head should not be in default search order"
    )


def test_lm_head_min_bits_16():
    """Default min_bits should preserve lm_head at 16-bit."""
    from cmelt.search import DEFAULT_MIN_BITS
    assert DEFAULT_MIN_BITS.get("lm_head", 16) >= 16


def test_lm_head_no_bits_to_try_by_default():
    """When lm_head is excluded, _get_module_bits_to_try should return empty."""
    import torch.nn as nn
    from cmelt.search import CumulativeSearch
    from cmelt.logits import BaselineCache

    class MockTokenizer:
        pad_token_id = 0

    model = nn.Module()
    model.lm_head = nn.Linear(64, 1000)

    cache = BaselineCache()
    cache.input_ids = torch.zeros((1, 10), dtype=torch.long)
    cache.attention_mask = torch.ones((1, 10), dtype=torch.long)
    cache.baseline_top1_id = torch.zeros((1, 10), dtype=torch.long)

    config = {
        "quant": {"min_bits": {"lm_head": 16}},
        "certificate": {},
    }

    engine = CumulativeSearch(
        model=model,
        tokenizer=MockTokenizer(),
        config=config,
        baseline_cache=cache,
        device="cpu",
    )

    bits = engine._get_module_bits_to_try("lm_head")
    assert len(bits) == 0, (
        "lm_head should have no bits to try when min_bits=16"
    )


def test_include_lm_head_flag_in_search():
    """With include_lm_head=True, lm_head should be in search order."""
    import torch.nn as nn
    from cmelt.search import CumulativeSearch
    from cmelt.logits import BaselineCache

    class MockTokenizer:
        pad_token_id = 0

    model = nn.Module()
    model.lm_head = nn.Linear(64, 1000)

    cache = BaselineCache()
    cache.input_ids = torch.zeros((1, 10), dtype=torch.long)
    cache.attention_mask = torch.ones((1, 10), dtype=torch.long)
    cache.baseline_top1_id = torch.zeros((1, 10), dtype=torch.long)

    config = {
        "quant": {
            "min_bits": {"lm_head": 16},
            "include_lm_head": True,
        },
        "certificate": {},
    }

    engine = CumulativeSearch(
        model=model,
        tokenizer=MockTokenizer(),
        config=config,
        baseline_cache=cache,
        device="cpu",
        include_lm_head=True,
    )

    found = engine._find_all_module_names("lm_head")
    assert len(found) == 1


def test_lm_head_default_min_bits():
    """Default min_bits should be accessible from CumulativeSearch."""
    from cmelt.search import CumulativeSearch
    from cmelt.logits import BaselineCache

    class MockTokenizer:
        pad_token_id = 0

    import torch.nn as nn
    model = nn.Linear(64, 64)

    cache = BaselineCache()
    cache.input_ids = torch.zeros((1, 10), dtype=torch.long)
    cache.attention_mask = torch.ones((1, 10), dtype=torch.long)
    cache.baseline_top1_id = torch.zeros((1, 10), dtype=torch.long)

    engine = CumulativeSearch(
        model=model,
        tokenizer=MockTokenizer(),
        config={"quant": {}, "certificate": {}},
        baseline_cache=cache,
        device="cpu",
    )

    bits = engine._get_module_bits_to_try("lm_head")
    assert len(bits) == 0, (
        f"lm_head should have no bits to try by default, got {bits}"
    )
