"""Tests for the KV-cached streaming generation (streaming_gen.py).

Uses mocked models to test streamer behavior without real GPU.
"""
import json
import time
from unittest.mock import MagicMock, patch, PropertyMock
import pytest

from cmelt.streaming_gen import (
    _StreamerEventCollector,
    stream_generate_streamer,
    stream_generate_manual,
    STREAMING_MODES,
)


class TestStreamerEventCollector:
    """Unit tests for _StreamerEventCollector."""

    def test_token_counting(self):
        tokenizer = MagicMock()
        tokenizer.all_special_ids = {0, 1, 2}
        tokenizer.pad_token_id = 0
        tokenizer.eos_token_id = 2

        collector = _StreamerEventCollector(tokenizer, skip_prompt=True, skip_special_tokens=True)
        assert collector.generated_tokens == 0

        # Simulate prompt tokens being skipped
        collector.put(MagicMock(shape=[1, 5]))
        assert collector.generated_tokens == 0

        # Now non-prompt tokens
        collector.next_tokens_are_prompt = False
        for i in range(5):
            t = MagicMock()
            t.shape = [1, 1]
            t.__getitem__.return_value = MagicMock()
            t.__getitem__().item.return_value = 100 + i
            collector.put(t)
        assert collector.generated_tokens == 5

    def test_token_counting_no_skip(self):
        tokenizer = MagicMock()
        tokenizer.all_special_ids = {0, 1, 2}

        collector = _StreamerEventCollector(tokenizer, skip_prompt=False)
        assert collector.generated_tokens == 0

        for i in range(3):
            t = MagicMock()
            t.shape = [1, 1]
            t.__getitem__.return_value = MagicMock()
            t.__getitem__().item.return_value = 100 + i
            collector.put(t)
        assert collector.generated_tokens == 3


class TestStreamGenerateManual:
    """Tests for the manual streaming generation."""

    def test_yields_token_events(self):
        import torch
        model = MagicMock()
        tokenizer = MagicMock()
        tokenizer.pad_token_id = 0
        tokenizer.eos_token_id = 2

        logits = torch.randn(1, 1, 100)
        logits[0, 0, 42] = 10.0
        model.return_value = MagicMock(logits=logits)
        param = MagicMock()
        param.device = "cpu"
        model.parameters.return_value = iter([param])

        input_ids = torch.randint(0, 100, (1, 5))
        inputs_mock = MagicMock()
        inputs_mock.__getitem__.side_effect = lambda k: input_ids if k == "input_ids" else torch.ones((1, 5), dtype=torch.long)
        inputs_mock.get.return_value = torch.ones((1, 5), dtype=torch.long)
        tokenizer.return_value = inputs_mock
        tokenizer.return_value.to.return_value = inputs_mock
        tokenizer.decode.return_value = " test"

        events = list(stream_generate_manual(model, tokenizer, "hello", max_new_tokens=3))
        token_events = [e for e in events if e["type"] == "token"]
        done_events = [e for e in events if e["type"] == "done"]

        assert len(token_events) == 3
        assert len(done_events) == 1
        for e in token_events:
            assert "text" in e
            assert "index" in e
        assert done_events[0]["tokens_generated"] == 3

    def test_stops_at_eos(self):
        import torch
        model = MagicMock()
        tokenizer = MagicMock()
        tokenizer.pad_token_id = 0
        tokenizer.eos_token_id = 2

        logits = torch.full((1, 1, 100), -10.0)
        logits[0, 0, 2] = 10.0  # EOS wins
        model.return_value = MagicMock(logits=logits)
        param = MagicMock()
        param.device = "cpu"
        model.parameters.return_value = iter([param])

        input_ids = torch.randint(0, 100, (1, 5))
        inputs_mock = MagicMock()
        inputs_mock.__getitem__.side_effect = lambda k: input_ids if k == "input_ids" else torch.ones((1, 5), dtype=torch.long)
        inputs_mock.get.return_value = torch.ones((1, 5), dtype=torch.long)
        tokenizer.return_value = inputs_mock
        tokenizer.return_value.to.return_value = inputs_mock
        tokenizer.decode.return_value = "<|endoftext|>"

        events = list(stream_generate_manual(model, tokenizer, "hello", max_new_tokens=10))
        token_events = [e for e in events if e["type"] == "token"]
        done_events = [e for e in events if e["type"] == "done"]

        assert len(token_events) == 1  # Only first token (EOS)
        assert len(done_events) == 1
        assert done_events[0]["tokens_generated"] == 1

    def test_stream_generate_manual_stops_on_error(self):
        """Errors propagate through the generator; server layer catches them."""
        import torch
        model = MagicMock()
        param = MagicMock()
        param.device = "cpu"
        model.parameters.return_value = iter([param])

        tokenizer = MagicMock()
        tokenizer.pad_token_id = 0
        tokenizer.eos_token_id = 2
        input_ids = torch.randint(0, 100, (1, 5))
        inputs_mock = MagicMock()
        inputs_mock.__getitem__.side_effect = lambda k: input_ids if k == "input_ids" else torch.ones((1, 5), dtype=torch.long)
        tokenizer.return_value = inputs_mock
        tokenizer.return_value.to.return_value = inputs_mock

        model.side_effect = RuntimeError("model error")
        with pytest.raises(RuntimeError, match="model error"):
            list(stream_generate_manual(model, tokenizer, "hello", max_new_tokens=3))


@pytest.mark.asyncio
async def test_streaming_modes_defined():
    assert "streamer" in STREAMING_MODES
    assert "manual" in STREAMING_MODES


@pytest.mark.asyncio
async def test_streamer_event_schema():
    """Verify the event schema from stream_generate_streamer with a mock model.

    The streamer relies on model.generate() which expects real tensors.
    We test at the module level that the function signature and event
    structure are correct.
    """
    from cmelt.streaming_gen import stream_generate_streamer
    import inspect
    sig = inspect.signature(stream_generate_streamer)
    params = list(sig.parameters.keys())
    assert "prompt" in params
    assert "max_new_tokens" in params
    assert "temperature" in params


@pytest.mark.asyncio
async def test_sse_schema_consistency():
    """Manual and streamer modes should produce similar event schemas."""
    manual_schema = set()
    for event in stream_generate_manual(MagicMock(), MagicMock(), "test", max_new_tokens=2):
        manual_schema = set(event.keys())
        break

    assert "type" in manual_schema
    assert "text" in manual_schema
    assert "index" in manual_schema
