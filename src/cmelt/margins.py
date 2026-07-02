"""
Margin computation utilities.

Computes:
    - top-1/top-2 and top-1/top-3 margins
    - margin quantiles
    - low-margin token ratio
"""

import torch
from typing import Optional


def compute_topk_margin(logits: torch.Tensor, k: int = 2) -> torch.Tensor:
    """Compute margin between top-1 and top-k.

    Args:
        logits: (batch, seq_len, vocab_size) float32
        k: rank to compare against (default 2)

    Returns:
        (batch, seq_len) tensor of margins
    """
    top_values, _ = logits.topk(k=k, dim=-1)
    margin = top_values[..., 0] - top_values[..., k - 1]
    return margin


def compute_margin_quantiles(
    logits: torch.Tensor,
    quantiles: list[float] = None,
) -> dict:
    """Compute quantiles of margin distribution.

    Args:
        logits: (batch, seq_len, vocab_size) float32
        quantiles: list of quantile values (default [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])

    Returns:
        dict mapping quantile -> value
    """
    if quantiles is None:
        quantiles = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    margin = compute_topk_margin(logits)
    margin_flat = margin.flatten()
    result = {}
    for q in quantiles:
        result[f"q{q:.2f}"] = margin_flat.quantile(q).item()
    return result


def low_margin_token_mask(
    logits: torch.Tensor, threshold: float = 0.1
) -> torch.Tensor:
    """Return boolean mask for tokens with margin below threshold.

    Args:
        logits: (batch, seq_len, vocab_size) float32
        threshold: margin threshold

    Returns:
        (batch, seq_len) boolean tensor
    """
    margin = compute_topk_margin(logits)
    return margin < threshold


def low_margin_ratio(logits: torch.Tensor, threshold: float = 0.1) -> float:
    """Fraction of tokens with margin below threshold.

    Args:
        logits: (batch, seq_len, vocab_size) float32
        threshold: margin threshold

    Returns:
        float in [0, 1]
    """
    return low_margin_token_mask(logits, threshold).float().mean().item()
