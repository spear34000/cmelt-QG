"""
Top-K Teacher Cache for Phase 3 LoRA training.

Stores per-token top-k teacher logits instead of full vocabulary logits.
Full logits are never saved (vocab size 151,936 is too large).

Storage (per prompt, list of tensors):
    - input_ids: (1, L) int64
    - attention_mask: (1, L) int64
    - teacher_top1_id: (1, L) int64  (argmax)
    - teacher_topk_ids: (1, L, top_k) int64
    - teacher_topk_logits: (1, L, top_k) float16
    - teacher_margin: (1, L) float32
    - teacher_loss: float
"""

import os
import math
import torch
from typing import Optional


class TopKCache:
    """Compact cache storing per-token top-k teacher logits."""

    def __init__(self):
        self.input_ids: Optional[list] = None
        self.attention_mask: Optional[list] = None
        self.teacher_top1_id: Optional[list] = None
        self.teacher_topk_ids: Optional[list] = None
        self.teacher_topk_logits: Optional[list] = None
        self.teacher_margin: Optional[list] = None
        self.teacher_loss: Optional[float] = None
        self.metadata: dict = {}

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "teacher_top1_id": self.teacher_top1_id,
            "teacher_topk_ids": self.teacher_topk_ids,
            "teacher_topk_logits": self.teacher_topk_logits,
            "teacher_margin": self.teacher_margin,
            "teacher_loss": self.teacher_loss,
            "metadata": self.metadata,
        }, path)

    @classmethod
    def load(cls, path: str) -> "TopKCache":
        data = torch.load(path, weights_only=False)
        cache = cls()
        for key in [
            "input_ids", "attention_mask", "teacher_top1_id",
            "teacher_topk_ids", "teacher_topk_logits", "teacher_margin",
        ]:
            val = data.get(key)
            if val is not None and isinstance(val, torch.Tensor) and val.dim() == 2:
                val = [val[i:i+1] for i in range(val.shape[0])]
            setattr(cache, key, val)
        cache.teacher_loss = data.get("teacher_loss")
        cache.metadata = data.get("metadata", {})
        return cache

    @property
    def num_prompts(self) -> int:
        if self.input_ids is None:
            return 0
        return len(self.input_ids)

    def get_total_valid_tokens(self) -> int:
        if self.attention_mask is None:
            return 0
        return sum(int(mask.sum().item()) for mask in self.attention_mask)

    def get_prompt_lengths(self) -> list[int]:
        if self.input_ids is None:
            return []
        return [ids.shape[1] for ids in self.input_ids]

    def to_device(self, device: str):
        """Move all prompt data to device, returning lists."""
        return (
            [ids.to(device) for ids in self.input_ids],
            [m.to(device) for m in self.attention_mask],
            [t.to(device) for t in self.teacher_top1_id],
            [k.to(device) for k in self.teacher_topk_ids],
            [l.to(device) for l in self.teacher_topk_logits],
            [m.to(device) for m in self.teacher_margin],
        )

    def compute_teacher_ppl(self, tokenizer) -> float:
        """Compute teacher PPL from stored loss."""
        if self.teacher_loss is None:
            return float("inf")
        total_tokens = self.get_total_valid_tokens()
        if total_tokens == 0:
            return float("inf")
        return math.exp(self.teacher_loss / total_tokens)


def collect_topk_cache(
    model, tokenizer, prompts: list[str],
    max_length: int, top_k: int = 32,
    device: str = "cuda",
    clear_cache: bool = True,
) -> TopKCache:
    """Collect top-k teacher cache given prompts.

    Args:
        model: Teacher model (fp16).
        tokenizer: Tokenizer with pad_token_id.
        prompts: List of text prompts.
        max_length: Max sequence length.
        top_k: Number of top logits to save per token.
        device: Torch device.
        clear_cache: Clear CUDA cache after each prompt.

    Returns:
        TopKCache with per-prompt top-k data.
    """
    from cmelt.model_loader import get_teacher_logits, clear_cuda_cache

    cache = TopKCache()
    cache.input_ids = []
    cache.attention_mask = []
    cache.teacher_top1_id = []
    cache.teacher_topk_ids = []
    cache.teacher_topk_logits = []
    cache.teacher_margin = []
    total_loss = 0.0
    total_tokens = 0

    for prompt in prompts:
        inputs = tokenizer(
            prompt, return_tensors="pt",
            max_length=max_length, truncation=True, padding=False,
        )
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        logits = get_teacher_logits(model, input_ids, attention_mask)

        # Top-k extraction
        topk_values, topk_indices = logits.topk(k=top_k, dim=-1)

        # Top-1 and margin
        top1_values = topk_values[..., 0]
        top2_values = topk_values[..., 1]
        margin = top1_values - top2_values

        cache.input_ids.append(input_ids.cpu())
        cache.attention_mask.append(attention_mask.cpu())
        cache.teacher_top1_id.append(topk_indices[..., 0].cpu())
        cache.teacher_topk_ids.append(topk_indices.cpu())
        cache.teacher_topk_logits.append(topk_values.cpu().half())
        cache.teacher_margin.append(margin.cpu())

        # Teacher PPL loss
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(
            reduction="sum", ignore_index=tokenizer.pad_token_id,
        )
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        total_loss += loss.item()
        total_tokens += int((shift_labels != tokenizer.pad_token_id).sum().item())

        if clear_cache:
            clear_cuda_cache()

    cache.teacher_loss = total_loss
    cache.metadata = {
        "top_k": top_k,
        "max_length": max_length,
        "prompt_count": len(prompts),
        "valid_token_count": cache.get_total_valid_tokens(),
        "teacher_ppl": math.exp(total_loss / total_tokens) if total_tokens > 0 else float("inf"),
        "dtype": "float16",
    }
    return cache
