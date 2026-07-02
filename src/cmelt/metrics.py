"""
Metrics computation for C-MELT-QG v2.

Provides:
    - PPL (perplexity) with ignore_index
    - PPL delta
    - Per-module error summary
    - Combined metrics computation (no full logits storage)
"""

import torch
from typing import Optional


def compute_ppl(logits: torch.Tensor, input_ids: torch.Tensor, ignore_index: int = -100) -> float:
    """Compute perplexity from logits and target token ids.

    Args:
        logits: (batch, seq_len, vocab_size) float32
        input_ids: (batch, seq_len) long tensor of target token ids
        ignore_index: index to ignore in loss (e.g. pad_token_id)

    Returns:
        perplexity value
    """
    batch, seq_len, vocab_size = logits.shape
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()

    loss_fct = torch.nn.CrossEntropyLoss(reduction="mean", ignore_index=ignore_index)
    loss = loss_fct(
        shift_logits.view(-1, vocab_size),
        shift_labels.view(-1),
    )
    return float(torch.exp(loss))


def compute_ppl_delta(
    baseline_ppl: float, compressed_ppl: float
) -> float:
    """Compute PPL delta (compressed - baseline)."""
    return compressed_ppl - baseline_ppl


def compute_module_error(
    baseline_logits: torch.Tensor,
    compressed_logits: torch.Tensor,
) -> dict:
    """Compute per-module error metrics.

    Args:
        baseline_logits: (batch, seq_len, vocab_size)
        compressed_logits: (batch, seq_len, vocab_size)

    Returns:
        dict with mean_l1, mean_l2, mean_linf, max_linf
    """
    diff = (baseline_logits - compressed_logits).float()
    return {
        "mean_l1": diff.abs().mean().item(),
        "mean_l2": diff.pow(2).mean().sqrt().item(),
        "mean_linf": diff.abs().max(dim=-1).values.mean().item(),
        "max_linf": diff.abs().max().item(),
    }


def compute_all_metrics(
    baseline_logits: torch.Tensor,
    compressed_logits: torch.Tensor,
    input_ids: torch.Tensor,
    baseline_ppl: Optional[float] = None,
    ignore_index: int = -100,
    baseline_top1_ids: Optional[torch.Tensor] = None,
) -> dict:
    """Compute all evaluation metrics at once.

    Uses compact cache when baseline_top1_ids is provided,
    avoiding full-logits comparison for direct_decision_cert_rate.

    Args:
        baseline_logits: (batch, seq_len, vocab_size)
        compressed_logits: (batch, seq_len, vocab_size)
        input_ids: (batch, seq_len) token ids
        baseline_ppl: optional pre-computed baseline PPL
        ignore_index: index to ignore in PPL computation
        baseline_top1_ids: optional (batch, seq_len) for direct cert

    Returns:
        dict with all metrics
    """
    from cmelt.certificate import compute_certificate_metrics

    cert_metrics = compute_certificate_metrics(
        baseline_logits, compressed_logits,
        baseline_top1_ids=baseline_top1_ids,
    )
    module_error = compute_module_error(baseline_logits, compressed_logits)
    compressed_ppl = compute_ppl(compressed_logits, input_ids, ignore_index=ignore_index)

    result = {
        **cert_metrics,
        **module_error,
        "compressed_ppl": compressed_ppl,
    }

    if baseline_ppl is not None:
        result["baseline_ppl"] = baseline_ppl
        result["ppl_delta"] = compressed_ppl - baseline_ppl

    return result
