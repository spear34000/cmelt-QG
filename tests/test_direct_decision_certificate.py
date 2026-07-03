"""
Tests for direct decision certificate (v2).

Covers:
    - Original top1 preserved → direct cert true
    - Original top1 displaced → direct cert false
    - direct_decision_cert_rate == token_agreement for same comparison
    - post_margin > 0 ↔ preserved
    - post_margin <= 0 ↔ not preserved
"""

import torch
from cmelt.certificate import (
    direct_decision_cert_rate,
    compute_post_margin,
    token_agreement,
)


def test_preserved_when_top1_unchanged():
    """When original top-1 stays top-1, direct certificate must be true."""
    batch, seq_len, vocab = 2, 10, 50
    baseline = torch.randn(batch, seq_len, vocab)
    top1_ids = baseline.argmax(dim=-1)

    compressed = baseline + torch.randn_like(baseline) * 0.01

    rate, post_margin = direct_decision_cert_rate(compressed, top1_ids)
    assert rate >= 0.9 - 1e-6, f"Expected high direct cert rate, got {rate}"
    assert (post_margin > 0).float().mean().item() == rate


def test_displaced_when_top1_flipped():
    """When original top-1 is displaced, direct certificate must be false.

    Construct a case where a large perturbation shifts the argmax.
    """
    batch, seq_len, vocab = 1, 1, 5
    compressed = torch.randn(batch, seq_len, vocab)
    compressed[0, 0, 0] = 10.0
    compressed[0, 0, 1] = 0.0
    compressed[0, 0, 2] = 0.0
    compressed[0, 0, 3] = 0.0
    compressed[0, 0, 4] = 0.0

    top1_ids = torch.zeros(batch, seq_len, dtype=torch.long)

    rate, post_margin = direct_decision_cert_rate(compressed, top1_ids)
    assert rate == 1.0, "Token 0 is top-1 in compressed, should be preserved"
    assert post_margin[0, 0].item() > 0

    top1_ids_wrong = torch.ones(batch, seq_len, dtype=torch.long)
    rate2, post_margin2 = direct_decision_cert_rate(compressed, top1_ids_wrong)
    assert rate2 == 0.0, "Token 1 is NOT top-1 in compressed, should NOT be preserved"
    assert post_margin2[0, 0].item() < 0


def test_direct_rate_equals_token_agreement():
    """direct_decision_cert_rate should equal token_agreement for same comparison.

    Both measure whether the original top-1 stays top-1 in compressed.
    """
    torch.manual_seed(42)
    baseline = torch.randn(2, 20, 100)
    compressed = baseline + torch.randn_like(baseline) * 0.05

    top1_ids = baseline.argmax(dim=-1)

    dd_rate, _ = direct_decision_cert_rate(compressed, top1_ids)

    agree_mask = token_agreement(baseline, compressed)
    ta_rate = agree_mask.float().mean().item()

    assert abs(dd_rate - ta_rate) < 1e-6, (
        f"direct_decision_cert_rate ({dd_rate}) should equal "
        f"token_agreement ({ta_rate})"
    )


def test_post_margin_zero_boundary():
    """When post_margin == 0 exactly, token is on the boundary.

    z'[a] == max_{j != a} z'[j] means a tie.
    direct certificate says False (post_margin > 0 is strict).
    """
    batch, seq_len, vocab = 1, 1, 3
    compressed = torch.zeros(batch, seq_len, vocab)
    compressed[0, 0, 0] = 1.0
    compressed[0, 0, 1] = 1.0
    compressed[0, 0, 2] = 0.0

    top1_ids = torch.zeros(batch, seq_len, dtype=torch.long)

    post_margin = compute_post_margin(compressed, top1_ids)
    assert post_margin[0, 0].item() == 0.0, "Post margin should be 0 (tie)"
    assert not (post_margin > 0)[0, 0].item(), "Should NOT be > 0 on boundary"


def test_direct_rate_identical_logits():
    """When compressed == baseline, direct_decision_cert_rate must be 1.0."""
    baseline = torch.randn(2, 10, 50)
    top1_ids = baseline.argmax(dim=-1)
    rate, _ = direct_decision_cert_rate(baseline, top1_ids)
    assert rate == 1.0, f"Expected 1.0, got {rate}"


def test_post_margin_equals_margin_for_identical():
    """When compressed == baseline, post_margin should equal original margin."""
    baseline = torch.randn(2, 10, 50)
    top1_ids = baseline.argmax(dim=-1)
    from cmelt.certificate import compute_margin
    post_margin = compute_post_margin(baseline, top1_ids)
    margin = compute_margin(baseline)
    assert torch.allclose(post_margin, margin, atol=1e-5)
