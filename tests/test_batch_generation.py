"""Tests for batch generation runtime (mock-based)."""
import torch
import pytest
from cmelt.batch_gen import pad_to_max_len, static_batch_generate, single_generate


class _MockTokOut(dict):
    """Dict subclass that supports .to(device) chaining."""
    def to(self, device):
        for k, v in self.items():
            if isinstance(v, torch.Tensor):
                self[k] = v.to(device)
        return self


class MockTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self, vocab_size=100):
        self.vocab_size = vocab_size

    def __call__(self, texts, return_tensors=None, padding=False, truncation=True, **kw):
        if isinstance(texts, str):
            texts = [texts]
        encoded = []
        for t in texts:
            ids = [hash(c) % self.vocab_size for c in t[:32]]
            encoded.append(ids)
        if return_tensors is None:
            return {"input_ids": encoded}
        return _MockTokOut({"input_ids": torch.tensor(encoded)})

    def decode(self, ids, skip_special_tokens=True):
        return "decoded:" + ",".join(str(i) for i in ids[:20])


class MockModel(torch.nn.Module):
    def __init__(self, vocab_size=100, max_len=64):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        embed = torch.nn.Embedding(vocab_size, 16)
        lm = torch.nn.Linear(16, vocab_size)
        self.embed = embed
        self.lm = lm

    @property
    def device(self):
        return next(self.parameters()).device

    def generate(self, input_ids, **kwargs):
        B, T = input_ids.shape
        max_new = kwargs.get("max_new_tokens", 10)
        total_len = min(T + max_new, self.max_len)
        gen = torch.randint(1, self.vocab_size, (B, total_len - T))
        result = torch.cat([input_ids, gen], dim=1)
        return result

    def forward(self, input_ids, attention_mask=None):
        B, T = input_ids.shape
        h = self.embed(input_ids)
        logits = self.lm(h)
        return type("Obj", (), {"logits": logits})()


class TestPadToMaxLen:
    def test_single_prompt(self):
        ids = [torch.tensor([1, 2, 3])]
        padded, mask = pad_to_max_len(ids, 10)
        assert padded.shape == (1, 10)
        assert mask.shape == (1, 10)
        assert padded[0, :3].tolist() == [1, 2, 3]
        assert padded[0, 3:].tolist() == [0] * 7

    def test_multiple_prompts(self):
        ids = [torch.tensor([1, 2]), torch.tensor([3, 4, 5])]
        padded, mask = pad_to_max_len(ids, 5)
        assert padded.shape == (2, 5)
        assert mask[0, :2].tolist() == [1, 1]
        assert mask[0, 2:].tolist() == [0, 0, 0]
        assert mask[1].tolist() == [1, 1, 1, 0, 0]

    def test_no_padding_needed(self):
        ids = [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])]
        padded, mask = pad_to_max_len(ids, 3)
        assert padded.shape == (2, 3)
        assert mask.sum().item() == 6


class TestStaticBatchGenerate:
    def test_single_prompt(self):
        model = MockModel(vocab_size=100)
        tokenizer = MockTokenizer(vocab_size=100)
        results = static_batch_generate(
            model, tokenizer, ["Hello"], max_new_tokens=5,
        )
        assert len(results) == 1
        assert "text" in results[0]
        assert results[0]["tokens_generated"] > 0
        assert results[0]["elapsed_s"] >= 0

    def test_two_prompts(self):
        model = MockModel(vocab_size=100)
        tokenizer = MockTokenizer(vocab_size=100)
        results = static_batch_generate(
            model, tokenizer, ["Hello", "World"], max_new_tokens=5,
        )
        assert len(results) == 2
        for r in results:
            assert r["tokens_generated"] > 0

    def test_three_prompts(self):
        model = MockModel(vocab_size=100)
        tokenizer = MockTokenizer(vocab_size=100)
        results = static_batch_generate(
            model, tokenizer, ["A", "B", "C"], max_new_tokens=3,
        )
        assert len(results) == 3

    def test_four_prompts(self):
        model = MockModel(vocab_size=100)
        tokenizer = MockTokenizer(vocab_size=100)
        results = static_batch_generate(
            model, tokenizer, ["P1", "P2", "P3", "P4"], max_new_tokens=5,
        )
        assert len(results) == 4

    def test_greedy_default(self):
        model = MockModel(vocab_size=100)
        tokenizer = MockTokenizer(vocab_size=100)
        results = static_batch_generate(model, tokenizer, ["Test"], max_new_tokens=5, do_sample=False)
        assert len(results) == 1
        assert results[0]["tokens_generated"] > 0

    def test_sampling(self):
        model = MockModel(vocab_size=100)
        tokenizer = MockTokenizer(vocab_size=100)
        results = static_batch_generate(
            model, tokenizer, ["Test"], max_new_tokens=5,
            temperature=0.8, top_p=0.9, top_k=40, do_sample=True,
        )
        assert len(results) == 1

    def test_tokenizer_without_pad_token(self):
        class NoPadTokenizer:
            eos_token_id = 2
            pad_token_id = None

            def __call__(self, texts, **kw):
                if isinstance(texts, str):
                    texts = [texts]
                bs = len(texts)
                return {"input_ids": [[hash(c) % 100 for c in texts[0][:16]] for _ in range(bs)]}

            def decode(self, ids, **kw):
                return "decoded"

        model = MockModel(vocab_size=100)
        tokenizer = NoPadTokenizer()
        results = static_batch_generate(
            model, tokenizer, ["Hello"], max_new_tokens=5,
        )
        assert len(results) == 1

    def test_varying_length_prompts(self):
        model = MockModel(vocab_size=100)
        tokenizer = MockTokenizer(vocab_size=100)
        results = static_batch_generate(
            model, tokenizer, ["Short", "A much longer prompt string"],
            max_new_tokens=5,
        )
        assert len(results) == 2
        assert results[0]["tokens_generated"] > 0

    def test_elapsed_timing(self):
        model = MockModel(vocab_size=100)
        tokenizer = MockTokenizer(vocab_size=100)
        results = static_batch_generate(
            model, tokenizer, ["Timing test"], max_new_tokens=10,
        )
        assert results[0]["elapsed_s"] >= 0

    def test_different_max_new_tokens(self):
        model = MockModel(vocab_size=100)
        tokenizer = MockTokenizer(vocab_size=100)
        r_short = static_batch_generate(model, tokenizer, ["X"], max_new_tokens=2)
        r_long = static_batch_generate(model, tokenizer, ["X"], max_new_tokens=10)
        assert r_short[0]["tokens_generated"] <= r_long[0]["tokens_generated"]


class TestSingleGenerate:
    def test_basic_generation(self):
        model = MockModel(vocab_size=100)
        tokenizer = MockTokenizer(vocab_size=100)
        result = single_generate(model, tokenizer, "Hello", max_new_tokens=10)
        assert "text" in result
        assert result["tokens_generated"] > 0
        assert result["elapsed_s"] >= 0
        assert result["tokens_per_sec"] >= 0

    def test_vram_tracking(self):
        model = MockModel(vocab_size=100)
        tokenizer = MockTokenizer(vocab_size=100)
        result = single_generate(model, tokenizer, "Test", max_new_tokens=5, track_vram=False)
        assert "peak_vram_mb" not in result

    def test_return_format(self):
        model = MockModel(vocab_size=100)
        tokenizer = MockTokenizer(vocab_size=100)
        result = single_generate(model, tokenizer, "Hi", max_new_tokens=5)
        assert set(result.keys()) == {"text", "tokens_generated", "elapsed_s", "tokens_per_sec"}

    def test_empty_prompt(self):
        model = MockModel(vocab_size=100)
        tokenizer = MockTokenizer(vocab_size=100)
        result = single_generate(model, tokenizer, "", max_new_tokens=5)
        assert result["tokens_generated"] > 0
