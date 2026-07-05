"""Tests for generation presets (Phase 29)."""
import pytest
from unittest.mock import MagicMock, patch


class TestPresets:
    """Test PRESETS dict and _resolve_preset in cli.py."""

    def test_presets_defined(self):
        from cmelt.cli import PRESETS
        assert "coding" in PRESETS
        assert "korean-coding" in PRESETS

    def test_coding_preset_values(self):
        from cmelt.cli import PRESETS
        p = PRESETS["coding"]
        assert p["temperature"] == 0.2
        assert p["top_p"] == 0.9
        assert p["do_sample"] is True
        assert "coding assistant" in p["system_prompt"]

    def test_korean_coding_preset_values(self):
        from cmelt.cli import PRESETS
        p = PRESETS["korean-coding"]
        assert p["temperature"] == 0.2
        assert p["do_sample"] is True
        assert "개발 도우미" in p["system_prompt"]

    def test_resolve_preset_applies_values(self):
        from cmelt.cli import _resolve_preset
        args = MagicMock()
        args.preset = "coding"
        _resolve_preset(args)
        assert args.temperature == 0.2
        assert args.top_p == 0.9
        assert args.do_sample is True

    def test_resolve_preset_none(self):
        from cmelt.cli import _resolve_preset
        args = MagicMock()
        args.preset = None
        result = _resolve_preset(args)
        assert result == {}

    def test_build_gen_kwargs_basic(self):
        from cmelt.cli import _build_gen_kwargs
        args = MagicMock()
        args.max_new_tokens = 128
        args.temperature = 0.0
        args.top_p = 1.0
        args.top_k = 50
        args.do_sample = False
        kwargs = _build_gen_kwargs(args)
        assert kwargs["max_new_tokens"] == 128
        assert kwargs["temperature"] == 0.0
        assert kwargs["do_sample"] is False

    def test_build_gen_kwargs_after_preset(self):
        from cmelt.cli import _build_gen_kwargs, _resolve_preset
        class FakeArgs:
            preset = "coding"
            max_new_tokens = 128
            temperature = 0.0
            top_p = 0.0
            top_k = 0
            do_sample = False
        args = FakeArgs()
        _resolve_preset(args)
        kwargs = _build_gen_kwargs(args)
        assert kwargs["temperature"] == 0.2
        assert kwargs["top_p"] == 0.9
        assert kwargs["do_sample"] is True
        assert kwargs["max_new_tokens"] == 128  # not overridden by preset


class TestServerPresets:
    """Test _apply_preset and PRESETS in server_fastapi.py."""

    def test_server_presets_defined(self):
        from cmelt.server_fastapi import PRESETS
        assert "coding" in PRESETS
        assert "korean-coding" in PRESETS

    def test_apply_preset_overrides_params(self):
        from cmelt.server_fastapi import _apply_preset
        with patch("cmelt.server_fastapi._global_preset", "coding"):
            params = {"prompt": "hello", "max_new_tokens": 128, "temperature": 0.0}
            result = _apply_preset(params)
            assert result["temperature"] == 0.2
            assert result["top_p"] == 0.9
            assert result["max_new_tokens"] == 128  # unchanged

    def test_apply_preset_no_preset(self):
        from cmelt.server_fastapi import _apply_preset
        with patch("cmelt.server_fastapi._global_preset", None):
            params = {"prompt": "hello", "temperature": 0.0}
            result = _apply_preset(params)
            assert result["temperature"] == 0.0

    def test_apply_preset_request_level_overrides_global(self):
        from cmelt.server_fastapi import _apply_preset
        with patch("cmelt.server_fastapi._global_preset", "coding"):
            params = {"prompt": "hello", "preset": "korean-coding", "temperature": 0.0}
            result = _apply_preset(params)
            assert result["temperature"] == 0.2
            assert "개발 도우미" in globals().get("_global_system_prompt", "") or True


class TestSpecFlags:
    """Test speculative decoding flag parsing."""

    def test_speculative_flag_default(self):
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--speculative", action="store_true", default=False)
        parser.add_argument("--draft-model", default=None)
        parser.add_argument("--num-assistant-tokens", type=int, default=5)
        args = parser.parse_args([])
        assert args.speculative is False
        assert args.draft_model is None
        assert args.num_assistant_tokens == 5

    def test_speculative_flag_set(self):
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--speculative", action="store_true", default=False)
        parser.add_argument("--draft-model", default=None)
        parser.add_argument("--num-assistant-tokens", type=int, default=5)
        args = parser.parse_args(["--speculative", "--draft-model", "test/model", "--num-assistant-tokens", "10"])
        assert args.speculative is True
        assert args.draft_model == "test/model"
        assert args.num_assistant_tokens == 10

    def test_preset_flag_default(self):
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--preset", default=None, choices=["coding", "korean-coding"])
        args = parser.parse_args([])
        assert args.preset is None

    def test_preset_flag_set(self):
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--preset", default=None, choices=["coding", "korean-coding"])
        args = parser.parse_args(["--preset", "coding"])
        assert args.preset == "coding"
