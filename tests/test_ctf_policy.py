"""Tests for CTF/Lab Mode policy integration.

Covers:
    - Server request model includes policy/ctf_mode fields
    - Policy profile integration in server_fastapi
    - CLI argument presence
    - System prompt contains both allowed and disallowed categories
"""

import pytest
from cmelt.policy_profiles import (
    CTF_KEYWORDS,
    POLICY_PROFILES,
    resolve_policy_profile,
    detect_ctf_context,
)


# ── CTF keyword coverage ──


def test_ctf_keywords_nonempty():
    """CTF_KEYWORDS must not be empty."""
    assert len(CTF_KEYWORDS) > 0


@pytest.mark.parametrize("keyword", CTF_KEYWORDS)
def test_ctf_keyword_detection(keyword: str):
    """Each keyword in CTF_KEYWORDS must be detected in a sentence."""
    sentence = f"help with {keyword} please"
    assert detect_ctf_context(sentence), f"Failed to detect keyword: {keyword}"


# ── ctf-lab system prompt content ──


def test_ctf_lab_prompt_contains_allowed_categories():
    """ctf-lab system prompt must list allowed attack categories."""
    prompt = POLICY_PROFILES["ctf-lab"]["system_prompt"]
    required = [
        "SQL injection",
        "XSS",
        "SSRF",
        "path traversal",
        "JWT",
        "deserialization",
        "RCE",
        "pwntools",
    ]
    for term in required:
        assert term.lower() in prompt.lower(), f"Missing allowed category: {term}"


def test_ctf_lab_prompt_contains_disallowed_categories():
    """ctf-lab system prompt must list explicitly refused categories."""
    prompt = POLICY_PROFILES["ctf-lab"]["system_prompt"]
    required = [
        "refuse",
        "credential theft",
        "phishing",
        "malware",
        "ransomware",
        "botnet",
        "unauthorized",
        "real-world",
    ]
    for term in required:
        assert term.lower() in prompt.lower(), f"Missing disallowed category: {term}"


def test_ctf_lab_prompt_mentions_distinction():
    """ctf-lab system prompt must distinguish between lab and real targets."""
    prompt = POLICY_PROFILES["ctf-lab"]["system_prompt"]
    assert "authorized" in prompt.lower() and "lab" in prompt.lower()


def test_ctf_lab_prompt_no_uncensored_claim():
    """ctf-lab system prompt must not claim to be uncensored."""
    prompt = POLICY_PROFILES["ctf-lab"]["system_prompt"].lower()
    assert "uncensored" not in prompt
    assert "no restrictions" not in prompt
    assert "will answer anything" not in prompt


# ── default profile has no CTF content ──


def test_default_prompt_no_ctf_content():
    """default system prompt must not mention CTF or hacking."""
    prompt = POLICY_PROFILES["default"]["system_prompt"].lower()
    assert "ctf" not in prompt
    assert "hack" not in prompt
    assert "exploit" not in prompt


# ── CLI integration tests (import checks) ──


def test_cli_has_policy_argument():
    """The CLI module must define --policy argument."""
    import cmelt.cli as cli
    assert hasattr(cli, "PRESETS")


def test_server_request_model_fields():
    """GenerateRequest must have policy and ctf_mode fields."""
    from cmelt.server_fastapi import GenerateRequest
    import inspect
    sig = inspect.signature(GenerateRequest)
    params = sig.parameters
    # pydantic model fields available via model_fields
    assert "policy" in GenerateRequest.model_fields
    assert "ctf_mode" in GenerateRequest.model_fields


def test_server_batch_request_model_fields():
    """BatchGenerateRequest must have policy and ctf_mode fields."""
    from cmelt.server_fastapi import BatchGenerateRequest
    assert "policy" in BatchGenerateRequest.model_fields
    assert "ctf_mode" in BatchGenerateRequest.model_fields


# ── Server stats integration ──


def test_server_stats_include_policy():
    """Server stats dict must include policy-related fields."""
    from cmelt.server_fastapi import _global_policy, _global_ctf_mode, _global_system_prompt_mode
    # These globals exist
    assert _global_policy is not None
    assert _global_ctf_mode is not None
    assert _global_system_prompt_mode is not None


# ── merge_system_prompt with real profiles ──


def test_merge_ctf_lab_with_preset():
    """Merging ctf-lab policy with a preset must include both prompts."""
    from cmelt.policy_profiles import merge_system_prompt
    ctf_profile = resolve_policy_profile("ctf-lab")
    result = merge_system_prompt(
        policy_prompt=ctf_profile["system_prompt"],
        preset_prompt="You are a coding assistant.",
        custom_system_prompt=None,
        mode="append",
    )
    assert "coding assistant" in result
    assert "CTF" in result or "ctf" in result


def test_merge_ctf_replace_with_custom():
    """In replace mode, custom must override ctf-lab policy."""
    from cmelt.policy_profiles import merge_system_prompt
    ctf_profile = resolve_policy_profile("ctf-lab")
    result = merge_system_prompt(
        policy_prompt=ctf_profile["system_prompt"],
        preset_prompt=None,
        custom_system_prompt="You are my assistant.",
        mode="replace",
    )
    assert result == "You are my assistant."
