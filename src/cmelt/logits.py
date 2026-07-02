"""
Logits storage and comparison.

Provides:
    - BaselineCache: compact cache supporting variable-length prompts
    - LogitsStore: legacy full-logits storage (deprecated for new use)
"""

import os
import torch
from typing import Optional


class BaselineCache:
    """Compact baseline cache for variable-length prompts.

    Each prompt's data is stored as a separate (1, L_i) tensor.
    When iterating, prompts are processed individually (batch_size=1).

    Fields (each is a list of tensors or None):
        - input_ids: list[(1, L_i) int64]
        - attention_mask: list[(1, L_i) int64]
        - baseline_top1_id: list[(1, L_i) int64]
        - baseline_top2_id: list[(1, L_i) int64]
        - baseline_top1_logit: list[(1, L_i) float32]
        - baseline_top2_logit: list[(1, L_i) float32]
        - baseline_margin: list[(1, L_i) float32]
    """

    def __init__(self):
        self.input_ids: Optional[list] = None
        self.attention_mask: Optional[list] = None
        self.baseline_top1_id: Optional[list] = None
        self.baseline_top2_id: Optional[list] = None
        self.baseline_top1_logit: Optional[list] = None
        self.baseline_top2_logit: Optional[list] = None
        self.baseline_margin: Optional[list] = None
        self.metadata: dict = {}

    def save(self, path: str):
        """Save compact cache to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "baseline_top1_id": self.baseline_top1_id,
            "baseline_top2_id": self.baseline_top2_id,
            "baseline_top1_logit": self.baseline_top1_logit,
            "baseline_top2_logit": self.baseline_top2_logit,
            "baseline_margin": self.baseline_margin,
            "metadata": self.metadata,
        }, path)

    @classmethod
    def load(cls, path: str) -> "BaselineCache":
        """Load compact cache from disk.

        Handles backward compat: old caches with 2D tensors are
        split into per-prompt (1, L_i) tensor lists.
        """
        data = torch.load(path, weights_only=False)
        cache = cls()
        for key in ["input_ids", "attention_mask", "baseline_top1_id",
                     "baseline_top2_id", "baseline_top1_logit",
                     "baseline_top2_logit", "baseline_margin"]:
            val = data.get(key)
            if val is not None and isinstance(val, torch.Tensor) and val.dim() == 2:
                val = [val[i:i+1] for i in range(val.shape[0])]
            setattr(cache, key, val)
        cache.metadata = data.get("metadata", {})
        return cache

    @property
    def num_prompts(self) -> int:
        if self.input_ids is None:
            return 0
        return len(self.input_ids)

    def get_total_valid_tokens(self) -> int:
        """Sum of valid (non-padding) tokens across all prompts."""
        if self.attention_mask is None:
            return 0
        return sum(int(mask.sum().item()) for mask in self.attention_mask)

    def get_prompt_lengths(self) -> list[int]:
        if self.input_ids is None:
            return []
        return [ids.shape[1] for ids in self.input_ids]

    def to_device(self, device: str) -> tuple:
        """Move all prompt data to device, returning lists of tensors."""
        inps = [ids.to(device) for ids in self.input_ids]
        masks = [m.to(device) for m in self.attention_mask]
        top1s = [t.to(device) for t in self.baseline_top1_id]
        margins = [m.to(device) for m in self.baseline_margin]
        return inps, masks, top1s, margins


class LogitsStore:
    """Store and manage logits tensors (legacy, for backward compat)."""

    def __init__(self, save_to_cpu: bool = True, disk_path: Optional[str] = None):
        self.save_to_cpu = save_to_cpu
        self.disk_path = disk_path
        self._baseline: Optional[torch.Tensor] = None
        self._compressed: Optional[torch.Tensor] = None

    @property
    def has_baseline(self) -> bool:
        return self._baseline is not None

    @property
    def has_compressed(self) -> bool:
        return self._compressed is not None

    def store_baseline(self, logits: torch.Tensor):
        logits = logits.float()
        if self.save_to_cpu:
            logits = logits.cpu()
        self._baseline = logits
        if self.disk_path is not None:
            os.makedirs(os.path.dirname(self.disk_path), exist_ok=True)
            torch.save(self._baseline, self.disk_path)

    def store_compressed(self, logits: torch.Tensor):
        logits = logits.float()
        if self.save_to_cpu:
            logits = logits.cpu()
        self._compressed = logits

    def get_baseline(self, device: Optional[str] = None) -> Optional[torch.Tensor]:
        if self._baseline is None:
            return None
        if device is not None:
            return self._baseline.to(device)
        return self._baseline

    def get_compressed(self, device: Optional[str] = None) -> Optional[torch.Tensor]:
        if self._compressed is None:
            return None
        if device is not None:
            return self._compressed.to(device)
        return self._compressed

    def clear(self):
        self._baseline = None
        self._compressed = None

    @staticmethod
    def load_from_disk(path: str) -> torch.Tensor:
        return torch.load(path, weights_only=False)

    @staticmethod
    def save_to_disk(logits: torch.Tensor, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(logits.cpu().float(), path)
