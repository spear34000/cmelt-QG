"""
Tests for Wilson score confidence interval.
"""

import math
from cmelt.certificate import wilson_lower_bound


def test_wilson_perfect_rate_large_sample():
    """When successes == total, lower bound < 1 but very close for large N."""
    lb = wilson_lower_bound(10000, 10000, z=1.96)
    assert lb < 1.0, "Perfect rate should still have lower bound < 1"
    assert lb > 0.995, f"Expected lower bound near 1, got {lb}"


def test_wilson_total_zero():
    """When total == 0, safely return 0."""
    lb = wilson_lower_bound(0, 0, z=1.96)
    assert lb == 0.0


def test_wilson_larger_sample_tighter():
    """Same success rate, larger N gives higher lower bound."""
    rate_100 = wilson_lower_bound(90, 100, z=1.96)
    rate_1000 = wilson_lower_bound(900, 1000, z=1.96)
    assert rate_100 < rate_1000, (
        f"Expected 90/100 ({rate_100}) < 900/1000 ({rate_1000})"
    )


def test_wilson_upper_bound_is_1():
    """Wilson score interval is symmetric; lower bound should be in [0, 1]."""
    for successes, total in [(0, 1), (0, 100), (1, 100), (50, 100), (99, 100), (100, 100)]:
        lb = wilson_lower_bound(successes, total, z=1.96)
        assert 0.0 <= lb <= 1.0, (
            f"lower bound {lb} for {successes}/{total} out of [0, 1]"
        )


def test_wilson_zero_successes():
    """When successes == 0, lower bound should be 0."""
    lb = wilson_lower_bound(0, 100, z=1.96)
    assert lb == 0.0


def test_wilson_z_equals_zero():
    """When z == 0, lower bound equals success rate."""
    lb = wilson_lower_bound(50, 100, z=0.0)
    assert abs(lb - 0.5) < 1e-10


def test_wilson_monotonic():
    """Higher success count with same total gives higher lower bound."""
    lb1 = wilson_lower_bound(95, 100, z=1.96)
    lb2 = wilson_lower_bound(96, 100, z=1.96)
    assert lb2 > lb1, "More successes should give higher lower bound"
