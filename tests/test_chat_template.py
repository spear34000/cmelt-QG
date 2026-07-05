"""Tests for chat template formatting in CLI and server."""
from unittest.mock import MagicMock
import pytest


class TestFormatChatPrompt:
    """Tests for cli.py _format_chat_prompt helper."""

    @pytest.fixture
    def tokenizer(self):
        t = MagicMock()
        t.apply_chat_template.return_value = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        return t

    def test_applies_template(self, tokenizer):
        from cmelt.cli import _format_chat_prompt
        result = _format_chat_prompt(
            tokenizer, "Hello", "You are a helpful assistant.",
            use_chat_template=True
        )
        assert "<|im_start|>" in result
        assert "user" in result or "Hello" in result
        tokenizer.apply_chat_template.assert_called_once()

    def test_skips_template(self, tokenizer):
        from cmelt.cli import _format_chat_prompt
        result = _format_chat_prompt(
            tokenizer, "Hello", "You are a helpful assistant.",
            use_chat_template=False
        )
        assert result == "Hello"
        tokenizer.apply_chat_template.assert_not_called()

    def test_passes_enable_thinking(self, tokenizer):
        from cmelt.cli import _format_chat_prompt
        _format_chat_prompt(
            tokenizer, "Hello", "You are a helpful assistant.",
            use_chat_template=True, enable_thinking=True
        )
        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs.get("enable_thinking") is True

    def test_falls_back_when_unsupported(self):
        from cmelt.cli import _format_chat_prompt
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.side_effect = TypeError("enable_thinking unsupported")
        result = _format_chat_prompt(
            tokenizer, "Hello", "You are a helpful assistant.",
            use_chat_template=True, enable_thinking=True
        )
        assert result == "Hello"

    def test_falls_back_when_template_unsupported(self):
        from cmelt.cli import _format_chat_prompt
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.side_effect = ValueError("no template")
        result = _format_chat_prompt(
            tokenizer, "Hello", "You are a helpful assistant.",
            use_chat_template=True
        )
        assert result == "Hello"

    def test_custom_system_prompt(self, tokenizer):
        from cmelt.cli import _format_chat_prompt
        _format_chat_prompt(
            tokenizer, "Hello", "Be brief.",
            use_chat_template=True
        )
        call_args = tokenizer.apply_chat_template.call_args[0][0]
        assert call_args[0]["role"] == "system"
        assert call_args[0]["content"] == "Be brief."


class TestFormatMessages:
    """Tests for cli.py _format_messages helper."""

    @pytest.fixture
    def tokenizer(self):
        t = MagicMock()
        t.apply_chat_template.return_value = "<formatted>"
        return t

    def test_empty_messages_adds_system(self, tokenizer):
        from cmelt.cli import _format_messages
        result = _format_messages(tokenizer, [], "Sys", use_chat_template=True)
        call_args = tokenizer.apply_chat_template.call_args[0][0]
        assert call_args[0]["role"] == "system"
        assert call_args[0]["content"] == "Sys"

    def test_preserves_existing_system(self, tokenizer):
        from cmelt.cli import _format_messages
        msgs = [{"role": "system", "content": "Custom sys"}]
        _format_messages(tokenizer, msgs, "Default sys", use_chat_template=True)
        call_args = tokenizer.apply_chat_template.call_args[0][0]
        assert call_args[0]["content"] == "Custom sys"

    def test_builds_conversation(self, tokenizer):
        from cmelt.cli import _format_messages
        msgs = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "How are you?"},
        ]
        _format_messages(tokenizer, msgs, "You are helpful.", use_chat_template=True)
        call_args = tokenizer.apply_chat_template.call_args[0][0]
        assert len(call_args) == 4
        assert call_args[0]["role"] == "system"
        assert call_args[2]["role"] == "assistant"
        assert call_args[3]["role"] == "user"

    def test_skips_template(self, tokenizer):
        from cmelt.cli import _format_messages
        msgs = [{"role": "user", "content": "Hi"}]
        result = _format_messages(tokenizer, msgs, "Sys", use_chat_template=False)
        assert result == "Hi"
        tokenizer.apply_chat_template.assert_not_called()


class TestServerFormatPrompt:
    """Tests for server_fastapi.py _format_prompt helper."""

    def test_format_prompt_applies_template(self):
        from cmelt.server_fastapi import _format_prompt, _global_chat_template, _global_system_prompt, _global_tokenizer
        import cmelt.server_fastapi as sf
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "<formatted>"

        # Temporarily override globals
        orig_tokenizer = sf._global_tokenizer
        orig_template = sf._global_chat_template
        try:
            sf._global_tokenizer = tokenizer
            sf._global_chat_template = True
            sf._global_system_prompt = "You are helpful."
            sf._global_enable_thinking = False

            result = sf._format_prompt("Hello")
            assert result == "<formatted>"
            call_args = tokenizer.apply_chat_template.call_args[0][0]
            assert call_args[0]["role"] == "system"
            assert call_args[1]["role"] == "user"
        finally:
            sf._global_tokenizer = orig_tokenizer
            sf._global_chat_template = orig_template

    def test_format_prompt_skips_when_disabled(self):
        import cmelt.server_fastapi as sf
        orig = sf._global_chat_template
        try:
            sf._global_chat_template = False
            result = sf._format_prompt("Hello")
            assert result == "Hello"
        finally:
            sf._global_chat_template = orig

    def test_format_prompt_fallback(self):
        import cmelt.server_fastapi as sf
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.side_effect = ValueError("no template")

        orig_tokenizer = sf._global_tokenizer
        orig_template = sf._global_chat_template
        try:
            sf._global_tokenizer = tokenizer
            sf._global_chat_template = True
            result = sf._format_prompt("Hello")
            assert result == "Hello"
        finally:
            sf._global_tokenizer = orig_tokenizer
            sf._global_chat_template = orig_template
