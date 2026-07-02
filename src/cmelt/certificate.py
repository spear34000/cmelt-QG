"""
Certificate module for C-MELT-QG v2.

Two certificates:

A. L-infinity sufficient certificate (conservative):

    Let z be original logits, z' = z + delta compressed logits.
    Let a = argmax(z) be original top-1, b any other token.
    gamma = z_a - z_b (top-1/top-2 margin)
    e = ||delta||_inf

    If e < gamma / 2, then z'_a - z'_b > 0, so top-1 is preserved.
    This is a sufficient condition but NOT necessary.
    Violation does NOT mean the token changed.

B. Direct decision certificate (observed):

    post_margin = z'[a] - max_{j != a} z'[j]
    direct_safe = post_margin > 0

    This checks whether the original top-1 token remains top-1
    under the compressed model for observed tokens.
    This is an empirical necessary-and-sufficient condition
    on the calibration set.
"""

import math
import torch


def logit_linf_error(baseline: torch.Tensor, compressed: torch.Tensor) -> torch.Tensor:
    """Compute per-token linf error between baseline and compressed logits.

    Args:
        baseline: (batch, seq_len, vocab_size) float32
        compressed: (batch, seq_len, vocab_size) float32

    Returns:
        (batch, seq_len) tensor of linf errors
    """
    diff = (baseline - compressed).abs()
    return diff.max(dim=-1).values


def compute_margin(logits: torch.Tensor) -> torch.Tensor:
    """Compute top-1/top-2 margin per token position.

    Args:
        logits: (batch, seq_len, vocab_size) float32

    Returns:
        (batch, seq_len) tensor of margins
    """
    top_values, _ = logits.topk(k=2, dim=-1)
    margin = top_values[..., 0] - top_values[..., 1]
    return margin


def linf_is_safe(baseline: torch.Tensor, compressed: torch.Tensor) -> torch.Tensor:
    """L-infinity certificate: True where linf error < margin / 2.

    Args:
        baseline: (batch, seq_len, vocab_size) float32
        compressed: (batch, seq_len, vocab_size) float32

    Returns:
        (batch, seq_len) boolean tensor
    """
    margin = compute_margin(baseline)
    error = logit_linf_error(baseline, compressed)
    return error < margin / 2.0


def linf_bound_safe_rate(
    baseline: torch.Tensor, compressed: torch.Tensor
) -> float:
    """Fraction of tokens satisfying the L-infinity bound.

    This is an auxiliary metric. It is a conservative sufficient condition.
    Low values do NOT mean tokens changed.

    Args:
        baseline: (batch, seq_len, vocab_size) float32
        compressed: (batch, seq_len, vocab_size) float32

    Returns:
        float in [0, 1]
    """
    safe_mask = linf_is_safe(baseline, compressed)
    return safe_mask.float().mean().item()


def token_agreement(
    baseline_logits: torch.Tensor,
    compressed_logits: torch.Tensor,
) -> torch.Tensor:
    """Compare greedy top-1 token indices between baseline and compressed.

    Args:
        baseline_logits: (batch, seq_len, vocab_size) float32
        compressed_logits: (batch, seq_len, vocab_size) float32

    Returns:
        (batch, seq_len) boolean tensor
    """
    top1_baseline = baseline_logits.argmax(dim=-1)
    top1_compressed = compressed_logits.argmax(dim=-1)
    return top1_baseline == top1_compressed


def token_agreement_rate(
    baseline_logits: torch.Tensor,
    compressed_logits: torch.Tensor,
) -> float:
    """Fraction of tokens where greedy top-1 prediction matches.

    Args:
        baseline_logits: (batch, seq_len, vocab_size) float32
        compressed_logits: (batch, seq_len, vocab_size) float32

    Returns:
        float in [0, 1]
    """
    agree_mask = token_agreement(baseline_logits, compressed_logits)
    return agree_mask.float().mean().item()


def compute_post_margin(
    compressed_logits: torch.Tensor,
    baseline_top1_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute post-compression margin for the original top-1 token.

    post_margin_t = z'_t[a] - max_{j != a} z'_t[j]

    where a is the original top-1 token index.

    Args:
        compressed_logits: (batch, seq_len, vocab_size) float32
        baseline_top1_ids: (batch, seq_len) long tensor of original top-1 ids

    Returns:
        (batch, seq_len) tensor of post-compression margins
    """
    logit_at_top1 = compressed_logits.gather(
        dim=-1, index=baseline_top1_ids.unsqueeze(-1)
    ).squeeze(-1)

    mask = torch.zeros_like(compressed_logits, dtype=torch.bool)
    mask.scatter_(dim=-1, index=baseline_top1_ids.unsqueeze(-1), value=True)
    max_others = compressed_logits.masked_fill(mask, float("-inf")).max(dim=-1).values

    return logit_at_top1 - max_others


def direct_decision_cert_mask(
    compressed_logits: torch.Tensor,
    baseline_top1_ids: torch.Tensor,
) -> torch.Tensor:
    """Direct decision certificate: True where original top-1 remains top-1.

    direct_safe_t = z'_t[a] > max_{j != a} z'_t[j]

    Args:
        compressed_logits: (batch, seq_len, vocab_size) float32
        baseline_top1_ids: (batch, seq_len) original top-1 ids

    Returns:
        (batch, seq_len) boolean tensor
    """
    post_margin = compute_post_margin(compressed_logits, baseline_top1_ids)
    return post_margin > 0


def direct_decision_cert_rate(
    compressed_logits: torch.Tensor,
    baseline_top1_ids: torch.Tensor,
) -> tuple[float, torch.Tensor]:
    """Fraction of tokens where original top-1 remains top-1.

    Returns (rate, post_margins) where post_margins is the per-tensor
    post-compression margin for analysis.

    Args:
        compressed_logits: (batch, seq_len, vocab_size) float32
        baseline_top1_ids: (batch, seq_len) original top-1 ids

    Returns:
        (rate: float, post_margins: (batch, seq_len) float32 tensor)
    """
    post_margin = compute_post_margin(compressed_logits, baseline_top1_ids)
    rate = (post_margin > 0).float().mean().item()
    return rate, post_margin


def low_margin_ratio(
    logits: torch.Tensor, threshold: float = 0.1
) -> float:
    """Fraction of tokens with margin below threshold.

    Args:
        logits: (batch, seq_len, vocab_size) float32
        threshold: margin threshold

    Returns:
        float in [0, 1]
    """
    margin = compute_margin(logits)
    return (margin < threshold).float().mean().item()


def compute_certificate_metrics(
    baseline_logits: torch.Tensor,
    compressed_logits: torch.Tensor,
    baseline_top1_ids: torch.Tensor = None,
) -> dict:
    """Compute all certificate metrics at once.

    Args:
        baseline_logits: (batch, seq_len, vocab_size) float32
        compressed_logits: (batch, seq_len, vocab_size) float32
        baseline_top1_ids: (batch, seq_len) long, optional. If provided,
                           computes direct_decision_cert_rate.

    Returns:
        dict with all metrics
    """
    error = logit_linf_error(baseline_logits, compressed_logits)
    margin = compute_margin(baseline_logits)
    agree_mask = token_agreement(baseline_logits, compressed_logits)

    result = {
        "logit_linf_error_mean": error.float().mean().item(),
        "logit_linf_error_max": error.float().max().item(),
        "margin_mean": margin.float().mean().item(),
        "margin_min": margin.float().min().item(),
        "linf_bound_safe_rate": linf_bound_safe_rate(baseline_logits, compressed_logits),
        "token_agreement": agree_mask.float().mean().item(),
        "low_margin_ratio": (margin < 0.1).float().mean().item(),
    }

    if baseline_top1_ids is not None:
        dd_rate, post_margin = direct_decision_cert_rate(
            compressed_logits, baseline_top1_ids
        )
        result["direct_decision_cert_rate"] = dd_rate
        result["post_margin_mean"] = post_margin.float().mean().item()
        result["post_margin_median"] = post_margin.float().median().item()
        result["post_margin_q05"] = post_margin.float().quantile(0.05).item()

    return result


def wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    """Wilson score lower bound for binomial proportion confidence interval.

    Args:
        successes: number of successes (preserved tokens)
        total: total number of valid tokens
        z: z-score (1.96 for 95% confidence)

    Returns:
        Wilson lower bound in [0, 1]
    """
    if total == 0:
        return 0.0
    p = successes / total
    denominator = 1 + z**2 / total
    center = p + z**2 / (2 * total)
    margin = z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total)
    return max(0.0, (center - margin) / denominator)
