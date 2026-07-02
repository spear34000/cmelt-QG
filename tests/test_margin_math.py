"""
Test the core margin mathematics theorem.

Theorem:
    If linf error < margin / 2, argmax is preserved.

    Let z be original logits, z' = z + delta compressed logits.
    Let a = argmax(z), gamma = z_a - z_b for any b != a.
    If ||delta||_inf < gamma / 2, then z'_a > z'_b for all b != a.
"""

import torch
from cmelt.certificate import linf_is_safe, token_agreement


def test_guarantee_preserved_when_error_small():
    """If linf error < margin / 2, argmax must be preserved."""
    batch, seq_len, vocab_size = 2, 5, 100
    baseline = torch.randn(batch, seq_len, vocab_size)

    margin = baseline.topk(k=2, dim=-1).values[..., 0] - baseline.topk(k=2, dim=-1).values[..., 1]
    epsilon = (margin / 3.0).clamp(min=1e-6)

    noise = torch.randn_like(baseline)
    noise_norm = noise.abs().max(dim=-1, keepdim=True).values
    noise = noise / noise_norm.clamp(min=1e-8) * epsilon.unsqueeze(-1)

    compressed = baseline + noise

    safe_mask = linf_is_safe(baseline, compressed)
    agree_mask = token_agreement(baseline, compressed)

    assert safe_mask.all(), "All tokens should be safe when error < margin/2"
    assert agree_mask.all(), "All argmax should be preserved when error < margin/2"


def test_non_guarantee_when_error_large():
    """If linf error >= margin / 2, argmax preservation is not guaranteed.

    We construct a case where the margin is small and a large perturbation
    flips the argmax.
    """
    batch, seq_len, vocab_size = 1, 1, 5
    baseline = torch.zeros(batch, seq_len, vocab_size)
    baseline[0, 0, 0] = 2.0
    baseline[0, 0, 1] = 1.5
    baseline[0, 0, 2] = 0.0

    margin = 0.5
    epsilon = margin

    compressed = baseline.clone()
    compressed[0, 0, 0] -= epsilon + 0.1
    compressed[0, 0, 1] += 0.0

    safe_mask = linf_is_safe(baseline, compressed)
    agree_mask = token_agreement(baseline, compressed)

    assert not safe_mask[0, 0].item(), "Token should NOT be safe when error >= margin/2"

    assert not agree_mask[0, 0].item(), (
        "When linf error >= margin/2, argmax may flip. "
        "This test constructs a perturbation large enough to flip the argmax."
    )


def test_margin_calculation_basic():
    """Verify margin = top1 - top2."""
    logits = torch.tensor([[[5.0, 3.0, 0.0, 1.0]]])
    from cmelt.certificate import compute_margin
    margin = compute_margin(logits)
    expected = 2.0
    assert margin[0, 0].item() == expected, f"Expected {expected}, got {margin[0, 0].item()}"


def test_linf_bound_safe_rate_range():
    """linf_bound_safe_rate should always be in [0, 1]."""
    from cmelt.certificate import linf_bound_safe_rate
    baseline = torch.randn(2, 10, 50)
    compressed = baseline + torch.randn_like(baseline) * 0.01
    sr = linf_bound_safe_rate(baseline, compressed)
    assert 0.0 <= sr <= 1.0, f"linf_bound_safe_rate {sr} outside [0, 1]"


def test_token_agreement_rate_range():
    """token_agreement_rate should always be in [0, 1]."""
    from cmelt.certificate import token_agreement_rate
    baseline = torch.randn(2, 10, 50)
    compressed = baseline + torch.randn_like(baseline) * 0.01
    ta = token_agreement_rate(baseline, compressed)
    assert 0.0 <= ta <= 1.0, f"token_agreement_rate {ta} outside [0, 1]"


def test_perfect_match():
    """When compressed == baseline, linf_bound_safe_rate and token_agreement must be 1.0."""
    from cmelt.certificate import linf_bound_safe_rate, token_agreement_rate
    baseline = torch.randn(2, 10, 50)
    sr = linf_bound_safe_rate(baseline, baseline)
    ta = token_agreement_rate(baseline, baseline)
    assert sr == 1.0, f"Expected linf_bound_safe_rate=1.0, got {sr}"
    assert ta == 1.0, f"Expected token_agreement=1.0, got {ta}"
