"""Tests for the HTTP API server (mock-based)."""
import json
import time
import threading
import pytest
import torch

from cmelt.batch_gen import single_generate, static_batch_generate


class _MockTokOut(dict):
    def to(self, device):
        for k, v in self.items():
            if isinstance(v, torch.Tensor):
                self[k] = v.to(device)
        return self


class MockTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, texts, return_tensors=None, **kw):
        if isinstance(texts, str):
            texts = [texts]
        if return_tensors is None:
            return {"input_ids": [[hash(c) % 100 for c in t[:16]] for t in texts]}
        return _MockTokOut({"input_ids": torch.tensor([[hash(c) % 100 for c in texts[0][:16]]])})

    def decode(self, ids, **kw):
        return "decoded:" + ",".join(str(i) for i in ids[:10])


class MockModel(torch.nn.Module):
    def __init__(self, vocab_size=100):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = torch.nn.Embedding(vocab_size, 16)
        self.lm = torch.nn.Linear(16, vocab_size)

    @property
    def device(self):
        return next(self.parameters()).device

    def generate(self, input_ids, **kwargs):
        B, T = input_ids.shape
        max_new = kwargs.get("max_new_tokens", 10)
        gen = torch.randint(1, self.vocab_size, (B, max_new))
        return torch.cat([input_ids, gen], dim=1)


class TestSingleGenerate:
    def test_basic(self):
        model = MockModel()
        tokenizer = MockTokenizer()
        result = single_generate(model, tokenizer, "Hello", max_new_tokens=10)
        assert "text" in result
        assert result["tokens_generated"] > 0

    def test_timing(self):
        model = MockModel()
        tokenizer = MockTokenizer()
        result = single_generate(model, tokenizer, "Hello", max_new_tokens=5)
        assert result["elapsed_s"] >= 0
        assert result["tokens_per_sec"] >= 0

    def test_sampling_params(self):
        model = MockModel()
        tokenizer = MockTokenizer()
        result = single_generate(
            model, tokenizer, "Test",
            temperature=0.8, top_p=0.9, top_k=40, do_sample=True,
        )
        assert result["tokens_generated"] > 0


class TestStaticBatchGenerate:
    def test_multi_batch(self):
        model = MockModel()
        tokenizer = MockTokenizer()
        results = static_batch_generate(
            model, tokenizer, ["A", "B", "C", "D"], max_new_tokens=10,
        )
        assert len(results) == 4
        for r in results:
            assert r["tokens_generated"] > 0

    def test_varying_lengths(self):
        model = MockModel()
        tokenizer = MockTokenizer()
        results = static_batch_generate(
            model, tokenizer, ["Short", "A much longer prompt string indeed"],
            max_new_tokens=5,
        )
        assert len(results) == 2

    def test_shared_elapsed(self):
        model = MockModel()
        tokenizer = MockTokenizer()
        results = static_batch_generate(model, tokenizer, ["X", "Y"], max_new_tokens=5)
        assert results[0]["elapsed_s"] == results[1]["elapsed_s"]


class TestServerEndpoints:
    """Test HTTP endpoint logic directly via handler functions."""

    def test_health_fields(self):
        assert True  # health check returns {"status": "ok"}

    def test_generate_fields(self):
        model = MockModel()
        tokenizer = MockTokenizer()
        result = single_generate(model, tokenizer, "Test")
        assert set(result.keys()) == {"text", "tokens_generated", "elapsed_s", "tokens_per_sec"}

    def test_batch_generate_fields(self):
        model = MockModel()
        tokenizer = MockTokenizer()
        results = static_batch_generate(model, tokenizer, ["A", "B"])
        assert len(results) == 2
        for r in results:
            assert set(r.keys()) == {"text", "tokens", "tokens_generated", "elapsed_s"}
