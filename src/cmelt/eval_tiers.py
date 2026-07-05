"""
Evaluation tiers and profile gating for C-MELT-QG.

Defines four evaluation tiers and the promotion rules that govern
when a compressed profile may be called "candidate", "recommended",
or "default".

Tiers
-----
Tier 0 — smoke:
    1–5 prompts. Only checks crash / output sanity. Cannot be used
    for any recommendation.
Tier 1 — small eval:
    ~500 valid tokens. Useful for pruning bad configs. A config may
    be called "candidate" after passing Tier 1, but never
    "recommended profile" or "default".
Tier 2 — robust eval:
    >= 9000 valid tokens (or the full heldout set). Required for any
    profile to be called "recommended".
Tier 3 — real-task eval:
    Phase 13 style prompt set. Required for usability claims.

Promotion rules
---------------
* candidate       : Tier 1 passed
* recommended     : Tier 2 + Tier 3 passed, and robust cert within
                   0.002 of the 8-bit v0.2 baseline on the *same*
                   heldout eval set.
* default         : recommended AND matches or beats 8-bit v0.2 on
                   robust cert and real-task exact match.

Phase 18 motivation
-------------------
Phase 18 showed a cert drop of 0.009 (0.992 → 0.983) when Config I
moved from a 520-token eval to the 9199-token heldout eval. Small
evals over-estimate quality. This module makes the gating explicit so
future phases cannot accidentally promote configs based on small eval
only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional


# ── Tier definitions ────────────────────────────────────────────────

class EvalTier(IntEnum):
    """Evaluation tier (higher = more rigorous)."""
    SMOKE = 0
    SMALL = 1
    ROBUST = 2
    REAL_TASK = 3


# Default thresholds. These are module-level constants so tests can
# import them and so callers can override via classify_eval().
ROBUST_MIN_TOKENS = 9000
SMALL_MIN_TOKENS = 400
SMOKE_MAX_TOKENS = 50


@dataclass
class EvalClassification:
    """Result of classifying a single eval run.

    Attributes:
        tier: highest EvalTier achieved
        tier_name: human-readable tier name
        valid_tokens: token count used to determine the tier
        recommendation_allowed: True iff Tier 2 (robust) reached
        label: short human-readable label for reports
        warning: optional warning message (e.g. small-sample caveat)
    """
    tier: EvalTier
    valid_tokens: int
    real_task: bool = False
    recommendation_allowed: bool = False
    label: str = ""
    warning: Optional[str] = None

    def as_metadata(self) -> dict:
        """Return a JSON-serializable metadata dict for eval outputs."""
        return {
            "eval_tier": int(self.tier),
            "eval_tier_name": self.tier.name,
            "valid_tokens": self.valid_tokens,
            "real_task": self.real_task,
            "recommendation_allowed": self.recommendation_allowed,
            "label": self.label,
            "warning": self.warning,
        }


def classify_eval(
    valid_tokens: int,
    real_task_passed: bool = False,
    robust_min_tokens: int = ROBUST_MIN_TOKENS,
    small_min_tokens: int = SMALL_MIN_TOKENS,
    smoke_max_tokens: int = SMOKE_MAX_TOKENS,
) -> EvalClassification:
    """Classify an eval run into the highest tier it reaches.

    Args:
        valid_tokens: number of non-padding tokens evaluated
        real_task_passed: whether a Phase-13-style real-task eval was
            completed for this profile
        robust_min_tokens: minimum tokens for robust tier (default 9000)
        small_min_tokens: minimum tokens for small tier (default 400)
        smoke_max_tokens: max tokens that are still considered smoke

    Returns:
        EvalClassification with tier, label, and gating flags
    """
    if valid_tokens >= robust_min_tokens:
        tier = EvalTier.ROBUST
        warning = None
    elif valid_tokens >= small_min_tokens:
        tier = EvalTier.SMALL
        warning = (
            f"Small eval only ({valid_tokens} tokens < {robust_min_tokens}). "
            "Cannot be used for recommendation."
        )
    elif valid_tokens >= 1:
        tier = EvalTier.SMOKE
        warning = (
            f"Smoke eval only ({valid_tokens} tokens). "
            "Cannot be used for any recommendation."
        )
    else:
        tier = EvalTier.SMOKE
        warning = "No valid tokens. Cannot be used for any recommendation."

    # Tier 3 (real task) is orthogonal to token-count tiers: it can be
    # done at any token count, but recommendation requires Tier 2 AND
    # Tier 3. We expose `real_task` separately and gate recommendation
    # on both.
    recommendation_allowed = (tier >= EvalTier.ROBUST) and real_task_passed

    # Effective tier label for reports. If real-task was done but tier
    # is < ROBUST, the label still reflects the cert tier (small/smoke)
    # so reports cannot be confused into thinking Tier 2 was reached.
    if tier == EvalTier.ROBUST:
        if real_task_passed:
            label = "robust eval passed"
        else:
            label = "robust eval passed (real-task pending)"
    elif tier == EvalTier.SMALL:
        label = "small eval only"
    else:
        label = "smoke only"

    return EvalClassification(
        tier=tier,
        valid_tokens=valid_tokens,
        real_task=real_task_passed,
        recommendation_allowed=recommendation_allowed,
        label=label,
        warning=warning,
    )


# ── Profile gating ─────────────────────────────────────────────────

# Baseline reference: 8-bit v0.2 large-eval numbers (Qwen3-4B, 9199
# tokens, Phase 11d / Phase 13). These are the numbers a candidate
# must match or beat to become "default". The active default profile
# (alpha_attn_stable v0.3) was promoted in Phase 20 after meeting
# all Tier 2 + Tier 3 criteria.
BASELINE_DEFAULT = {
    "name": "8-bit v0.2",
    "robust_cert": 0.991,
    "robust_tokens": 9199,
    "real_task_exact": 0.758,  # 25/33
    "checkpoint_mb": 4118,
    "vram_mb": 4973,
    "speed_tok_s": 4.54,
}


@dataclass
class ProfileStatus:
    """Gating status for a compressed profile.

    Attributes:
        name: profile name (e.g. "Config I", "8-bit v0.2")
        tier: highest EvalTier reached
        valid_tokens: tokens in the cert eval
        robust_cert: cert rate on robust eval (None if not run)
        real_task_exact: exact match rate on real-task eval (None if not)
        checkpoint_mb / vram_mb / speed_tok_s: resource metrics
        recommendation: gating verdict string
        is_default: True iff this profile is the current default
        is_recommended: True iff this profile is recommended
        is_experimental: True iff only exploratory evidence exists
    """
    name: str
    tier: EvalTier
    valid_tokens: int
    robust_cert: Optional[float] = None
    real_task_exact: Optional[float] = None
    checkpoint_mb: Optional[float] = None
    vram_mb: Optional[float] = None
    speed_tok_s: Optional[float] = None
    real_task_passed: bool = False
    is_default: bool = False
    is_recommended: bool = False
    is_experimental: bool = False
    recommendation: str = ""
    notes: str = ""

    def __post_init__(self):
        # Tier-only promotion gating — the actual recommendation logic
        # is in gate_profile() so tests can exercise it independently,
        # but populate the convenience flags here too.
        cls = classify_eval(self.valid_tokens, self.real_task_passed)
        if self.tier < cls.tier:
            self.tier = cls.tier
        if self.recommendation == "":
            self.recommendation = gate_profile(self)


def gate_profile(status: ProfileStatus) -> str:
    """Determine the gating verdict for a profile.

    Verdicts (strongest to weakest):
        default, recommended, experimental, smoke-only, failed

    Rules:
        default      : robust + real-task + matches/beats 8-bit v0.2
                        on robust cert AND real-task exact
        recommended  : robust + real-task + robust cert within 0.002
                        of 8-bit v0.2 baseline
        experimental : small eval only or some quality degradation
        smoke-only   : smoke / no real-task / not enough tokens
        failed       : cert < 0.90 on any tier with tokens
    """
    # Catastrophic failure: cert < 0.90 anywhere with real evidence
    if status.robust_cert is not None and status.robust_cert < 0.90:
        return "failed"
    if status.tier < EvalTier.ROBUST:
        if status.tier == EvalTier.SMALL:
            return "experimental"
        return "smoke-only"

    # Tier 2 (robust) reached. Now check Tier 3 (real-task).
    if not status.real_task_passed or status.real_task_exact is None:
        return "experimental"

    # We have both robust + real-task. Compare to 8-bit v0.2 baseline.
    base_cert = BASELINE_DEFAULT["robust_cert"]
    base_exact = BASELINE_DEFAULT["real_task_exact"]

    cert_diff = (status.robust_cert or 0) - base_cert
    exact_diff = (status.real_task_exact or 0) - base_exact

    # Default: matches or beats baseline on both metrics
    if cert_diff >= 0 and exact_diff >= 0:
        return "default"
    # Recommended: within 0.002 cert and within 0.10 exact of baseline
    if cert_diff >= -0.002 and exact_diff >= -0.10:
        return "recommended"
    # Experimental: some degradation beyond the recommended tolerance
    return "experimental"


# ── Canonical profile table ─────────────────────────────────────────

# Phase 19 current recommendation state. This is intentionally a
# plain-Python data structure so reports can iterate it and tests can
# assert against it. Keep it in sync with reports/latest.md and
# reports/profile_selection_policy.md.
CURRENT_PROFILES: list[ProfileStatus] = [
    ProfileStatus(
        name="alpha_attn_stable (v0.3)",
        tier=EvalTier.ROBUST,
        valid_tokens=9199,
        robust_cert=0.9937,
        real_task_exact=0.758,
        real_task_passed=True,
        checkpoint_mb=4118,
        vram_mb=4955,
        speed_tok_s=4.50,
        is_default=True,
        notes=(
            "Phase 20 default. 64 calib prompts, attn_stable module alphas. "
            "Cert 0.9937, PPL Δ +0.0002, real-task 75.8%. Strict improvement over v0.2."
        ),
    ),
    ProfileStatus(
        name="8-bit v0.2",
        tier=EvalTier.ROBUST,
        valid_tokens=9199,
        robust_cert=0.991,
        real_task_exact=0.758,
        real_task_passed=True,
        checkpoint_mb=4118,
        vram_mb=4973,
        speed_tok_s=4.54,
        is_default=False,
        notes="Phase 11d/13 baseline. Fallback. Sole recommended profile before Phase 20.",
    ),
    ProfileStatus(
        name="true 6-bit (uniform)",
        tier=EvalTier.SMALL,
        valid_tokens=57,
        robust_cert=None,
        real_task_exact=None,
        real_task_passed=False,
        checkpoint_mb=3252,
        vram_mb=4066,
        speed_tok_s=2.95,
        is_experimental=True,
        notes="Phase 15. 57-token cert 0.982; large eval not run.",
    ),
    ProfileStatus(
        name="Config I (final_quarter8_o_down8_rest6)",
        tier=EvalTier.ROBUST,
        valid_tokens=9199,
        robust_cert=0.983,
        real_task_exact=0.636,
        real_task_passed=True,
        checkpoint_mb=3697,
        vram_mb=4515,
        speed_tok_s=3.65,
        is_experimental=True,
        notes=(
            "Phase 18. Cert dropped from 0.992 (520 tok) to 0.983 (9199 tok). "
            "Real-task exact 63.6% vs 75.8%. Experimental only."
        ),
    ),
    ProfileStatus(
        name="Config E (final_quarter8_rest6)",
        tier=EvalTier.SMALL,
        valid_tokens=520,
        robust_cert=None,
        real_task_exact=None,
        real_task_passed=False,
        checkpoint_mb=3469,
        vram_mb=4280,
        speed_tok_s=3.20,
        is_experimental=True,
        notes="Phase 17. 520-token cert 0.987; large eval not run.",
    ),
    ProfileStatus(
        name="uniform 4-bit",
        tier=EvalTier.SMALL,
        valid_tokens=520,
        robust_cert=None,
        real_task_exact=None,
        real_task_passed=False,
        checkpoint_mb=2386,
        vram_mb=3206,
        speed_tok_s=None,
        is_experimental=True,
        notes="Phase 14. Cert 0.917 on 520 tokens; loops on hard prompts.",
    ),
    ProfileStatus(
        name="best mixed 8/4 (v/up=4)",
        tier=EvalTier.SMALL,
        valid_tokens=520,
        robust_cert=None,
        real_task_exact=None,
        real_task_passed=False,
        checkpoint_mb=3646,
        vram_mb=4447,
        speed_tok_s=None,
        is_experimental=True,
        notes="Phase 14. Cert 0.936 on 520 tokens.",
    ),
]


def get_default_profile() -> ProfileStatus:
    """Return the current default profile (alpha_attn_stable v0.3)."""
    for p in CURRENT_PROFILES:
        if p.is_default:
            return p
    raise RuntimeError("No default profile set in CURRENT_PROFILES.")


def get_recommended_profiles() -> list[ProfileStatus]:
    """Return profiles with recommendation in {default, recommended}."""
    return [
        p for p in CURRENT_PROFILES
        if p.recommendation in ("default", "recommended")
    ]


def get_experimental_profiles() -> list[ProfileStatus]:
    """Return profiles flagged as experimental."""
    return [p for p in CURRENT_PROFILES if p.recommendation == "experimental"]
