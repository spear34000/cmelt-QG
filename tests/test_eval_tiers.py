"""
Tests for the eval-tiers gating module (Phase 19).

Verifies:
    - Tier classification by valid-token count
    - recommendation_allowed is True only for robust + real-task
    - gate_profile verdicts (default / recommended / experimental / failed)
    - canonical CURRENT_PROFILES contains exactly one default
    - alpha_attn_stable (v0.3) is the default after Phase 20
    - No mixed-bit profile is recommended
"""

import pytest
from cmelt.eval_tiers import (
    EvalTier,
    classify_eval,
    gate_profile,
    ProfileStatus,
    CURRENT_PROFILES,
    get_default_profile,
    get_recommended_profiles,
    get_experimental_profiles,
    BASELINE_DEFAULT,
    ROBUST_MIN_TOKENS,
)


# ── classify_eval ──────────────────────────────────────────────────

def test_classify_smoke_below_small_threshold():
    """Tokens below SMALL_MIN_TOKENS are smoke tier."""
    c = classify_eval(10)
    assert c.tier == EvalTier.SMOKE
    assert not c.recommendation_allowed
    assert c.label == "smoke only"
    assert c.warning is not None


def test_classify_small_eval():
    """~500 tokens reach small tier but not robust."""
    c = classify_eval(500)
    assert c.tier == EvalTier.SMALL
    assert not c.recommendation_allowed
    assert c.label == "small eval only"
    assert c.warning is not None


def test_classify_robust_eval_no_real_task():
    """Robust tokens without real-task → robust but cannot recommend."""
    c = classify_eval(ROBUST_MIN_TOKENS, real_task_passed=False)
    assert c.tier == EvalTier.ROBUST
    assert not c.recommendation_allowed
    assert "real-task pending" in c.label


def test_classify_robust_eval_with_real_task():
    """Robust tokens + real-task → recommendation allowed."""
    c = classify_eval(ROBUST_MIN_TOKENS, real_task_passed=True)
    assert c.tier == EvalTier.ROBUST
    assert c.recommendation_allowed
    assert c.label == "robust eval passed"
    assert c.warning is None


def test_classify_zero_tokens_is_smoke():
    """Zero tokens must fall back to smoke with a warning."""
    c = classify_eval(0)
    assert c.tier == EvalTier.SMOKE
    assert not c.recommendation_allowed
    assert c.warning is not None


def test_classify_metadata_round_trip():
    """as_metadata() returns a JSON-serializable dict."""
    c = classify_eval(9199, real_task_passed=True)
    md = c.as_metadata()
    assert md["eval_tier"] == 2
    assert md["eval_tier_name"] == "ROBUST"
    assert md["valid_tokens"] == 9199
    assert md["recommendation_allowed"] is True


# ── gate_profile ───────────────────────────────────────────────────

def test_gate_default_matches_or_beats_baseline():
    """Profile matching 8-bit v0.2 on cert + exact → default."""
    s = ProfileStatus(
        name="test",
        tier=EvalTier.ROBUST,
        valid_tokens=9199,
        robust_cert=0.991,
        real_task_exact=0.758,
        real_task_passed=True,
    )
    assert gate_profile(s) == "default"


def test_gate_default_beats_baseline():
    """Profile beating 8-bit v0.2 → default."""
    s = ProfileStatus(
        name="test",
        tier=EvalTier.ROBUST,
        valid_tokens=9199,
        robust_cert=0.995,
        real_task_exact=0.80,
        real_task_passed=True,
    )
    assert gate_profile(s) == "default"


def test_gate_recommended_within_tolerance():
    """Cert within 0.002 and exact within 0.10 → recommended."""
    s = ProfileStatus(
        name="test",
        tier=EvalTier.ROBUST,
        valid_tokens=9199,
        robust_cert=0.990,  # -0.001 from baseline 0.991
        real_task_exact=0.70,  # -0.058 from baseline 0.758
        real_task_passed=True,
    )
    assert gate_profile(s) == "recommended"


def test_gate_experimental_cert_beyond_tolerance():
    """Cert worse than 0.002 below baseline → experimental."""
    s = ProfileStatus(
        name="Config I",
        tier=EvalTier.ROBUST,
        valid_tokens=9199,
        robust_cert=0.983,  # -0.008
        real_task_exact=0.636,  # -0.122
        real_task_passed=True,
    )
    assert gate_profile(s) == "experimental"


def test_gate_experimental_small_eval_only():
    """Small eval only (no robust) → experimental."""
    s = ProfileStatus(
        name="Config E",
        tier=EvalTier.SMALL,
        valid_tokens=520,
        robust_cert=None,
        real_task_passed=False,
    )
    assert gate_profile(s) == "experimental"


def test_gate_experimental_robust_without_real_task():
    """Robust eval but no real-task → experimental."""
    s = ProfileStatus(
        name="test",
        tier=EvalTier.ROBUST,
        valid_tokens=9199,
        robust_cert=0.990,
        real_task_passed=False,
    )
    assert gate_profile(s) == "experimental"


def test_gate_failed_cert_below_90():
    """Cert < 0.90 → failed."""
    s = ProfileStatus(
        name="4-bit",
        tier=EvalTier.SMALL,
        valid_tokens=520,
        robust_cert=0.85,
        real_task_passed=False,
    )
    assert gate_profile(s) == "failed"


def test_gate_smoke_only():
    """Smoke-tier profile → smoke-only."""
    s = ProfileStatus(
        name="test",
        tier=EvalTier.SMOKE,
        valid_tokens=5,
        robust_cert=None,
        real_task_passed=False,
    )
    assert gate_profile(s) == "smoke-only"


# ── Phase 18 regression: Config I must NOT be recommended ──────────

def test_config_i_is_experimental_in_canonical_table():
    """The canonical CURRENT_PROFILES table must classify Config I
    as experimental, not recommended/default."""
    config_i = next(
        (p for p in CURRENT_PROFILES if "Config I" in p.name), None
    )
    assert config_i is not None, "Config I must be in CURRENT_PROFILES"
    assert config_i.recommendation == "experimental"
    assert not config_i.is_recommended
    assert not config_i.is_default


def test_exactly_one_default_in_canonical_table():
    """There must be exactly one default profile."""
    defaults = [p for p in CURRENT_PROFILES if p.is_default]
    assert len(defaults) == 1


def test_default_profile_is_alpha_attn_stable():
    """The default profile must be alpha_attn_stable (v0.3)."""
    d = get_default_profile()
    assert d.name == "alpha_attn_stable (v0.3)"
    assert d.recommendation == "default"


def test_no_mixed_bit_profile_is_recommended():
    """No profile with 'mixed' in its notes/name may be recommended."""
    recs = get_recommended_profiles()
    for p in recs:
        name_l = p.name.lower()
        notes_l = p.notes.lower()
        assert "mixed" not in name_l and "mixed" not in notes_l, (
            f"Mixed-bit profile {p.name} must not be recommended."
        )


def test_experimental_profiles_include_mixed_bit():
    """Config I and Config E must both be experimental."""
    exp_names = [p.name for p in get_experimental_profiles()]
    assert any("Config I" in n for n in exp_names)
    assert any("Config E" in n for n in exp_names)


# ── Baseline reference ─────────────────────────────────────────────

def test_baseline_default_uses_9199_tokens():
    """The 8-bit v0.2 baseline reference must use the large eval."""
    assert BASELINE_DEFAULT["robust_tokens"] == 9199
    assert BASELINE_DEFAULT["robust_cert"] == 0.991
