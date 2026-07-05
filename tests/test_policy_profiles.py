"""Tests for policy_profiles.py.

Covers:
    - Profile resolution (valid and invalid names)
    - CTF keyword detection (Korean + English)
    - merge_system_prompt in replace and append modes
    - allow_ctf flag on each profile
"""

import pytest
from cmelt.policy_profiles import (
    POLICY_PROFILES,
    VALID_POLICIES,
    resolve_policy_profile,
    detect_ctf_context,
    merge_system_prompt,
)


def test_valid_profiles():
    """All VALID_POLICIES must resolve without error."""
    for name in VALID_POLICIES:
        profile = resolve_policy_profile(name)
        assert "description" in profile
        assert "system_prompt" in profile
        assert "allow_ctf" in profile


def test_invalid_policy_raises():
    """An unknown policy name must raise ValueError."""
    with pytest.raises(ValueError, match="Invalid policy profile"):
        resolve_policy_profile("nonexistent")


def test_resolve_case_insensitive():
    """resolve_policy_profile must be case-insensitive."""
    p1 = resolve_policy_profile("ctf-lab")
    p2 = resolve_policy_profile("CTF-LAB")
    p3 = resolve_policy_profile("Ctf-Lab")
    assert p1 == p2 == p3


def test_resolve_strips_whitespace():
    """resolve_policy_profile must strip leading/trailing whitespace."""
    p1 = resolve_policy_profile("default")
    p2 = resolve_policy_profile("  default  ")
    assert p1 == p2


def test_default_allow_ctf_false():
    """default profile must have allow_ctf=False."""
    profile = resolve_policy_profile("default")
    assert profile["allow_ctf"] is False


def test_ctf_lab_allow_ctf_true():
    """ctf-lab profile must have allow_ctf=True."""
    profile = resolve_policy_profile("ctf-lab")
    assert profile["allow_ctf"] is True


def test_security_research_allow_ctf_true():
    """security-research profile must have allow_ctf=True."""
    profile = resolve_policy_profile("security-research")
    assert profile["allow_ctf"] is True


def test_strict_allow_ctf_false():
    """strict profile must have allow_ctf=False."""
    profile = resolve_policy_profile("strict")
    assert profile["allow_ctf"] is False


def test_developer_allow_ctf_false():
    """developer profile must have allow_ctf=False."""
    profile = resolve_policy_profile("developer")
    assert profile["allow_ctf"] is False


def test_unique_descriptions():
    """All profiles must have distinct descriptions."""
    descs = [resolve_policy_profile(name)["description"] for name in VALID_POLICIES]
    assert len(descs) == len(set(descs))


def test_nonempty_system_prompt():
    """All profiles must have non-empty system prompts."""
    for name in VALID_POLICIES:
        sp = resolve_policy_profile(name)["system_prompt"]
        assert sp and len(sp) > 10


# ── CTF keyword detection ──


@pytest.mark.parametrize("text", [
    # Korean
    "ctf 문제 풀이 좀 도와줘",
    "이거 워게임 문제야",
    "드림핵 문제 풀고 있어",
    "로컬 랩에서 실습 중이야",
    "ctf 풀이 알려줘",
    # English
    "help me with this ctf challenge",
    "capture the flag writeup needed",
    "trying to solve a wargame",
    "hackthebox machine help",
    "tryhackme room walkthrough",
    "dreamhack ctf problem",
    # Generic lab
    "i'm in a lab environment",
    "sandboxed service exploit",
    "pwn challenge buffer overflow",
    "web challenge sql injection lab",
    "crypto challenge for ctf",
])
def test_detect_ctf_context_positive(text: str):
    """These inputs must be detected as CTF/lab context."""
    assert detect_ctf_context(text), f"Expected CTF detection for: {text}"


@pytest.mark.parametrize("text", [
    "hello how are you",
    "what is the weather today",
    "write me a poem",
    "explain quantum computing",
    "how do I center a div",
    "SQL injection for my homework (uncertain)",
    "generate a python script",
    "일상 대화",
    "오늘 날씨 어때",
    "파이썬 코드 짜줘",
])
def test_detect_ctf_context_negative(text: str):
    """These inputs must NOT be detected as CTF/lab context."""
    assert not detect_ctf_context(text), f"Expected no CTF detection for: {text}"


# ── merge_system_prompt ──


def test_merge_replace_policy_only():
    """In replace mode with no preset/custom, policy prompt must be used."""
    result = merge_system_prompt(
        policy_prompt="policy prompt",
        preset_prompt=None,
        custom_system_prompt=None,
        mode="replace",
    )
    assert result == "policy prompt"


def test_merge_replace_preset_wins():
    """In replace mode, preset prompt must override policy prompt."""
    result = merge_system_prompt(
        policy_prompt="policy prompt",
        preset_prompt="preset prompt",
        custom_system_prompt=None,
        mode="replace",
    )
    assert result == "preset prompt"


def test_merge_replace_custom_wins():
    """In replace mode, custom prompt must override both preset and policy."""
    result = merge_system_prompt(
        policy_prompt="policy prompt",
        preset_prompt="preset prompt",
        custom_system_prompt="custom prompt",
        mode="replace",
    )
    assert result == "custom prompt"


def test_merge_append_all():
    """In append mode, all non-None prompts must be joined."""
    result = merge_system_prompt(
        policy_prompt="policy",
        preset_prompt="preset",
        custom_system_prompt="custom",
        mode="append",
    )
    assert result == "policy preset custom"


def test_merge_append_some_none():
    """In append mode, None prompts must be skipped."""
    result = merge_system_prompt(
        policy_prompt="policy",
        preset_prompt=None,
        custom_system_prompt="custom",
        mode="append",
    )
    assert result == "policy custom"


def test_merge_unknown_mode_fallback():
    """An unknown mode must fall back to policy_prompt."""
    result = merge_system_prompt(
        policy_prompt="policy",
        preset_prompt="preset",
        custom_system_prompt="custom",
        mode="unknown",
    )
    assert result == "policy"
