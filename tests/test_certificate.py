"""
Tests for certificate.py v2 metrics.

Covers:
    - linf_bound_safe_rate in [0, 1]
    - token_agreement_rate in [0, 1]
    - low_margin_ratio in [0, 1]
    - direct_decision_cert_rate correctness
    - compute_certificate_metrics returns expected keys
"""

import torch
from cmelt.certificate import (
    linf_bound_safe_rate,
    token_agreement_rate,
    low_margin_ratio,
    compute_certificate_metrics,
    linf_is_safe,
    token_agreement,
    direct_decision_cert_rate,
    compute_post_margin,
)


def test_linf_bound_safe_rate_range():
    """linf_bound_safe_rate must be in [0, 1]."""
    baseline = torch.randn(2, 10, 50)
    compressed = baseline + torch.randn_like(baseline) * 0.1
    sr = linf_bound_safe_rate(baseline, compressed)
    assert 0.0 <= sr <= 1.0, f"linf_bound_safe_rate {sr} outside [0, 1]"


def test_token_agreement_rate_range():
    """token_agreement_rate must be in [0, 1]."""
    baseline = torch.randn(2, 10, 50)
    compressed = baseline + torch.randn_like(baseline) * 0.1
    ta = token_agreement_rate(baseline, compressed)
    assert 0.0 <= ta <= 1.0, f"token_agreement_rate {ta} outside [0, 1]"


def test_low_margin_ratio_range():
    """low_margin_ratio must be in [0, 1]."""
    baseline = torch.randn(2, 10, 50)
    lmr = low_margin_ratio(baseline, threshold=0.5)
    assert 0.0 <= lmr <= 1.0, f"low_margin_ratio {lmr} outside [0, 1]"


def test_identical_logits():
    """When compressed == baseline, linf_bound_safe_rate and token_agreement must be 1.0."""
    baseline = torch.randn(2, 10, 50)
    sr = linf_bound_safe_rate(baseline, baseline)
    ta = token_agreement_rate(baseline, baseline)
    assert sr == 1.0, f"Expected linf_bound_safe_rate=1.0, got {sr}"
    assert ta == 1.0, f"Expected token_agreement=1.0, got {ta}"


def test_compute_certificate_metrics_keys():
    """compute_certificate_metrics must return all expected keys."""
    baseline = torch.randn(2, 10, 50)
    compressed = baseline + torch.randn_like(baseline) * 0.01
    metrics = compute_certificate_metrics(baseline, compressed,
        baseline_top1_ids=baseline.argmax(dim=-1))
    expected_keys = {
        "logit_linf_error_mean", "logit_linf_error_max",
        "margin_mean", "margin_min",
        "linf_bound_safe_rate", "token_agreement", "low_margin_ratio",
        "direct_decision_cert_rate", "post_margin_mean",
        "post_margin_median", "post_margin_q05",
    }
    assert set(metrics.keys()) == expected_keys, f"Keys mismatch: {set(metrics.keys())} != {expected_keys}"


def test_linf_is_safe_boolean():
    """linf_is_safe must return a boolean tensor."""
    baseline = torch.randn(1, 5, 50)
    compressed = baseline + torch.randn_like(baseline) * 0.01
    safe = linf_is_safe(baseline, compressed)
    assert safe.dtype == torch.bool, f"Expected bool, got {safe.dtype}"


def test_direct_decision_cert_rate_perfect():
    """When compressed == baseline, direct_decision_cert_rate must be 1.0."""
    baseline = torch.randn(2, 10, 50)
    top1_ids = baseline.argmax(dim=-1)
    rate, _ = direct_decision_cert_rate(baseline, top1_ids)
    assert rate == 1.0, f"Expected direct_decision_cert_rate=1.0, got {rate}"


def test_direct_decision_cert_rate_range():
    """direct_decision_cert_rate must be in [0, 1]."""
    baseline = torch.randn(2, 10, 50)
    top1_ids = baseline.argmax(dim=-1)
    compressed = baseline + torch.randn_like(baseline) * 0.1
    rate, _ = direct_decision_cert_rate(compressed, top1_ids)
    assert 0.0 <= rate <= 1.0, f"direct_decision_cert_rate {rate} outside [0, 1]"


def test_compute_post_margin_same_logits():
    """When compressed == baseline, post_margin == margin."""
    baseline = torch.randn(2, 10, 50)
    top1_ids = baseline.argmax(dim=-1)
    post_margin = compute_post_margin(baseline, top1_ids)
    from cmelt.certificate import compute_margin
    margin = compute_margin(baseline)
    assert torch.allclose(post_margin, margin, atol=1e-5), "post_margin should equal margin when logits are same"
