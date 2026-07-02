"""
Tests for padding masking in certificate metrics.
"""

import math
import torch
from cmelt.certificate import direct_decision_cert_rate, compute_post_margin


def _masked_dd_rate(compressed_logits, baseline_top1_ids, attention_mask):
    """Helper: compute dd_rate only on active tokens."""
    active = attention_mask.bool()
    _, post_margin = direct_decision_cert_rate(compressed_logits, baseline_top1_ids)
    active_mask = post_margin[active] > 0
    if active_mask.numel() == 0:
        return 0.0
    return active_mask.float().mean().item()


def test_padding_excluded_from_dd_rate():
    """Padding positions should not affect the metric rate."""
    batch, seq_len, vocab = 1, 5, 10
    compressed = torch.randn(batch, seq_len, vocab)

    compressed[0, 0, :] = 10.0
    compressed[0, 0, 0] = 100.0
    compressed[0, 1, :] = 10.0
    compressed[0, 1, 0] = 100.0

    top1_ids = torch.zeros(batch, seq_len, dtype=torch.long)

    mask_active = torch.tensor([[1, 1, 0, 0, 0]], dtype=torch.long)
    mask_pad = torch.tensor([[0, 0, 0, 0, 0]], dtype=torch.long)

    rate_active = _masked_dd_rate(compressed, top1_ids, mask_active)
    rate_pad = _masked_dd_rate(compressed, top1_ids, mask_pad)

    assert rate_active == 1.0, f"All active tokens preserved, got {rate_active}"

    assert rate_pad == 0.0, (
        "No active tokens, rate should be 0"
    )


def test_padding_excluded_from_post_margin():
    """Padding positions should be excluded from post_margin stats."""
    batch, seq_len, vocab = 1, 4, 10
    compressed = torch.randn(batch, seq_len, vocab)
    compressed[0, 0, :] = 10.0
    compressed[0, 0, 0] = 100.0

    baseline_top1_ids = torch.zeros(batch, seq_len, dtype=torch.long)
    attention_mask = torch.tensor([[1, 0, 0, 0]], dtype=torch.long)
    active = attention_mask.bool()

    post_margin = compute_post_margin(compressed, baseline_top1_ids)
    active_pm = post_margin[active]

    assert active_pm.numel() == 1, f"Expected 1 active token, got {active_pm.numel()}"
    assert active_pm.item() > 0, "Original top-1 should be preserved"


def test_fully_padded_gives_zero_rate():
    """When all tokens are padding, dd_rate should handle gracefully."""
    batch, seq_len, vocab = 1, 4, 10
    compressed = torch.randn(batch, seq_len, vocab)
    top1_ids = torch.zeros(batch, seq_len, dtype=torch.long)
    mask = torch.zeros(batch, seq_len, dtype=torch.long)
    active = mask.bool()

    _, post_margin = direct_decision_cert_rate(compressed, top1_ids)
    active_mask = post_margin[active] > 0
    if active_mask.numel() == 0:
        rate = 0.0
    else:
        rate = active_mask.float().mean().item()
    assert rate == 0.0


def test_partial_padding_gives_correct_rate():
    """Only non-padding tokens should count in the rate."""
    batch, seq_len, vocab = 1, 6, 10
    compressed = torch.zeros(batch, seq_len, vocab)

    compressed[0, 0, 0] = 10.0
    compressed[0, 1, 0] = 10.0
    compressed[0, 2, 0] = 5.0
    compressed[0, 2, 1] = 10.0
    compressed[0, 3, 0] = 10.0

    top1_ids = torch.tensor([[0, 0, 0, 0, 0, 0]], dtype=torch.long)
    mask = torch.tensor([[0, 1, 1, 1, 0, 0]], dtype=torch.long)
    active = mask.bool()

    _, post_margin = direct_decision_cert_rate(compressed, top1_ids)
    preserved = (post_margin[active] > 0).float().mean().item()

    assert abs(preserved - 2.0 / 3.0) < 1e-6, (
        f"Expected 2/3, got {preserved}"
    )
