"""Tests for the cmelt CLI entrypoint.

Covers:
    - python -m cmelt.cli runs without error for --help
    - Console script entrypoint cmelt.cli:main imports correctly
    - Smoke command stubs (without GPU/model) for help-only
"""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def test_cli_help_exit_code():
    """python -m cmelt.cli --help must exit with code 0."""
    result = subprocess.run(
        [sys.executable, "-m", "cmelt.cli", "--help"],
        capture_output=True, text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 0, f"CLI help failed:\nstdout:{result.stdout}\nstderr:{result.stderr}"


def test_cli_help_contains_commands():
    """CLI --help output must list expected commands."""
    result = subprocess.run(
        [sys.executable, "-m", "cmelt.cli", "--help"],
        capture_output=True, text=True,
        cwd=str(ROOT),
    )
    for cmd in ("smoke", "chat", "interactive", "serve", "search", "verify", "report"):
        assert cmd in result.stdout, f"Expected command '{cmd}' in help output"


def test_cli_help_contains_policy_flag():
    """CLI --help must contain --policy flag."""
    result = subprocess.run(
        [sys.executable, "-m", "cmelt.cli", "--help"],
        capture_output=True, text=True,
        cwd=str(ROOT),
    )
    assert "--policy" in result.stdout, "Expected --policy flag in help output"


def test_cli_help_contains_ctf_flag():
    """CLI --help must contain --ctf-mode flag."""
    result = subprocess.run(
        [sys.executable, "-m", "cmelt.cli", "--help"],
        capture_output=True, text=True,
        cwd=str(ROOT),
    )
    assert "--ctf-mode" in result.stdout, "Expected --ctf-mode flag in help output"


def test_cli_help_contains_projection_fusion_flag():
    """CLI --help must contain --projection-fusion flag."""
    result = subprocess.run(
        [sys.executable, "-m", "cmelt.cli", "--help"],
        capture_output=True, text=True,
        cwd=str(ROOT),
    )
    assert "--projection-fusion" in result.stdout, (
        "Expected --projection-fusion flag in help output"
    )


def test_cli_help_contains_preset_flag():
    """CLI --help must contain --preset flag."""
    result = subprocess.run(
        [sys.executable, "-m", "cmelt.cli", "--help"],
        capture_output=True, text=True,
        cwd=str(ROOT),
    )
    assert "--preset" in result.stdout, "Expected --preset flag in help output"


def test_cli_entrypoint_importable():
    """cmelt.cli:main must be importable."""
    from cmelt.cli import main
    assert callable(main), "cmelt.cli:main is not callable"


def test_cli_help_contains_system_prompt_mode():
    """CLI --help must contain --system-prompt-mode flag."""
    result = subprocess.run(
        [sys.executable, "-m", "cmelt.cli", "--help"],
        capture_output=True, text=True,
        cwd=str(ROOT),
    )
    assert "--system-prompt-mode" in result.stdout, (
        "Expected --system-prompt-mode flag in help output"
    )
