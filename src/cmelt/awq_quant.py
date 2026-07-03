"""Activation-aware quantization methods for C-MELT-QG Phase 4.

Implements three methods:
    A. Channel protection: top-p% channels by activation magnitude preserved at FP16
    B. Activation-scaled (AWQ-style): per-channel scale based on activation magnitude
    C. Mixed group sensitivity: adaptive group size per weight group

All methods build on top of the existing PackedIntLinear and activation_stats modules.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Any

from cmelt.quant import (
    PackedIntLinear, find_linear_modules, set_module_by_name,
    pack_weight, unpack_weight,
)


# ── Method A: Channel Protection ──


class ChannelProtectedLinear(nn.Module):
    """Linear layer with channel-level protection based on activation importance.

    Important channels (top-p% by activation magnitude) are kept at FP16.
    Other channels are quantized with asymmetric group-wise quantization.

    Args:
        base: original nn.Linear module
        protected_indices: indices of output channels to protect (FP16)
        bits: bit width for non-protected channels
        group_size: group size for non-protected channels
        symmetric: use symmetric quant (default: False for asymmetric)
    """

    def __init__(
        self,
        base: nn.Linear,
        protected_indices: torch.Tensor,
        bits: int = 8,
        group_size: int = 32,
        symmetric: bool = False,
    ):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.bits = bits
        self.group_size = group_size
        self.symmetric = symmetric

        self.register_buffer("protected_indices", protected_indices.long())
        all_indices = torch.arange(self.out_features, device=base.weight.device)
        self.register_buffer("quant_indices", torch.tensor(
            [i for i in range(self.out_features) if i not in protected_indices],
            dtype=torch.long, device=base.weight.device,
        ))

        w = base.weight.data.clone()
        w_protected = w[protected_indices].clone()
        w_quant = w[self.quant_indices].clone()

        self.register_buffer("weight_protected", w_protected.float())

        if w_quant.numel() > 0:
            packed, scale, zero_point = pack_weight(
                w_quant, bits=bits, group_size=group_size, symmetric=symmetric)
            self.register_buffer("weight_packed", packed)
            self.register_buffer("scale", scale)
            if zero_point is not None:
                self.register_buffer("zero_point", zero_point)
            else:
                self.zero_point = None
            self._dequantized_quant = None
        else:
            self.weight_packed = None
            self.scale = None
            self.zero_point = None
            self._dequantized_quant = None

        if base.bias is not None:
            self.register_buffer("bias", base.bias.data.clone())
        else:
            self.bias = None

    def invalidate_cache(self):
        self._dequantized_quant = None

    def _dequantize_quant(self) -> Optional[torch.Tensor]:
        if self._dequantized_quant is not None:
            return self._dequantized_quant
        if self.weight_packed is None:
            return None
        self._dequantized_quant = unpack_weight(
            self.weight_packed, self.scale, bits=self.bits,
            group_size=self.group_size,
            original_in_features=self.in_features,
            zero_point=self.zero_point,
        )
        return self._dequantized_quant

    def _build_full_weight(self, device: torch.device) -> torch.Tensor:
        w_q = self._dequantize_quant()
        if w_q is not None:
            dtype = w_q.dtype
        else:
            dtype = torch.float16
        w_full = torch.zeros(
            self.out_features, self.in_features,
            dtype=dtype, device=device,
        )
        w_full[self.protected_indices] = self.weight_protected.to(dtype).to(device)
        if w_q is not None:
            w_full[self.quant_indices] = w_q.to(device)
        return w_full

    def get_storage_bytes(self) -> int:
        total = 0
        total += self.weight_protected.numel() * self.weight_protected.element_size()
        if self.weight_packed is not None:
            if self.bits == 4:
                total += self.weight_packed.numel()
            else:
                total += self.weight_packed.numel() * self.weight_packed.element_size()
            total += self.scale.numel() * self.scale.element_size()
            if self.zero_point is not None:
                total += self.zero_point.numel() * self.zero_point.element_size()
        return total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._build_full_weight(x.device)
        return F.linear(x, w.to(x.dtype), self.bias)


def build_channel_protection_model(
    model: nn.Module,
    activation_stats: dict,
    protect_ratio: float = 0.1,
    bits: int = 8,
    group_size: int = 32,
    symmetric: bool = False,
) -> list[str]:
    """Replace target Linear modules with ChannelProtectedLinear.

    Args:
        model: model to modify in-place
        activation_stats: dict from activation_stats collector
        protect_ratio: fraction of channels to protect (e.g. 0.1 = top 10%)
        bits: bit width for non-protected channels
        group_size: group size for non-protected channels
        symmetric: use symmetric quantization

    Returns:
        list of module names that were replaced
    """
    target_suffixes = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    linear_modules = find_linear_modules(model, target_types=target_suffixes)
    replaced = []

    for full_name, module in linear_modules.items():
        suffix = None
        for s in target_suffixes:
            if full_name.endswith(s):
                suffix = s
                break
        if suffix is None:
            continue
        if full_name not in activation_stats:
            continue

        stats = activation_stats[full_name]
        mean_abs = torch.tensor(stats["mean_abs"])
        num_protect = max(1, int(mean_abs.shape[0] * protect_ratio))
        _, protected_idx = torch.topk(mean_abs, num_protect)

        protected = ChannelProtectedLinear(
            module, protected_idx, bits=bits, group_size=group_size, symmetric=symmetric,
        )
        set_module_by_name(model, full_name, protected)
        replaced.append(full_name)

    return replaced


# ── Method B: Activation-Scaled (AWQ-style) ──


def compute_awq_scale(
    weight: torch.Tensor,
    activation_mean_abs: torch.Tensor,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Compute per-channel AWQ scaling factor.

    scale_j = (mean_abs_activation_j) ** alpha

    Args:
        weight: (out_features, in_features) weight tensor
        activation_mean_abs: (out_features,) per-channel mean activation (must be >= 0)
        alpha: scaling exponent (0.5 is typical)

    Returns:
        (out_features,) per-channel scale factor
    """
    s = activation_mean_abs.abs() ** alpha
    s = s / (s.mean() + 1e-10)
    return s.clamp(min=1e-6)


def apply_awq_packing(
    model: nn.Module,
    activation_stats: dict,
    bits: int = 8,
    group_size: int = 32,
    symmetric: bool = False,
    alpha: float = 0.5,
    module_alpha: Optional[dict] = None,
    backend: str = "torch_dequant",
) -> list[str]:
    """Replace target Linear modules with AWQ-scaled PackedIntLinear.

    For each target module:
        1. Compute per-channel scale from activation stats
        2. Scale weight: W'[j] = W[j] * s_j
        3. Pack scaled weights into PackedIntLinear with awq_scale
        4. In forward: input is divided by awq_scale before F.linear

    Args:
        model: model to modify in-place
        activation_stats: dict from activation_stats collector
        bits: target bit width
        group_size: group size
        symmetric: use symmetric quantization
        alpha: global AWQ scaling exponent (fallback if module_alpha not set)
        module_alpha: optional dict mapping suffix -> alpha override,
                      e.g. {"q_proj": 0.70, "gate_proj": 0.50}
        backend: PackedIntLinear backend ("torch_dequant", "torch_dequant_nocache",
                  "torch_int8pack", "triton_groupwise_int8")

    Returns:
        list of module names that were replaced
    """
    target_suffixes = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    linear_modules = find_linear_modules(model, target_types=target_suffixes)
    replaced = []

    for full_name, module in linear_modules.items():
        suffix = None
        for s in target_suffixes:
            if full_name.endswith(s):
                suffix = s
                break
        if suffix is None:
            continue
        if full_name not in activation_stats:
            continue

        local_alpha = alpha
        if module_alpha is not None and suffix in module_alpha:
            local_alpha = module_alpha[suffix]

        stats = activation_stats[full_name]
        mean_abs = torch.tensor(stats["mean_abs"], device=module.weight.device, dtype=torch.float32)
        awq_scale = compute_awq_scale(module.weight.data.float(), mean_abs, alpha=local_alpha)

        packed = PackedIntLinear(
            module, bits=bits, group_size=group_size,
            symmetric=symmetric, awq_scale=awq_scale,
            backend=backend,
        )
        set_module_by_name(model, full_name, packed)
        replaced.append(full_name)

    return replaced


# ── Method C: Mixed Group Sensitivity ──


def compute_group_activation_scores(
    weight: torch.Tensor,
    activation_mean_abs: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Compute per-group activation sensitivity score.

    For each group (spanning out_features x group_size in_features),
    compute the mean activation of channels in that group.

    Args:
        weight: (out_features, in_features) weight tensor
        activation_mean_abs: (out_features,) per-channel mean activation
        group_size: group size

    Returns:
        (num_groups,) float tensor with group activation scores
    """
    out_features, in_features = weight.shape
    groups_per_row = (in_features + group_size - 1) // group_size
    padded_in = groups_per_row * group_size

    act_expanded = activation_mean_abs.reshape(out_features, 1, 1)
    group_scores = torch.zeros(groups_per_row, device=weight.device)
    for g in range(groups_per_row):
        start = g * group_size
        end = min(start + group_size, in_features)
        group_weight = weight[:, start:end].abs()
        group_scores[g] = (group_weight * act_expanded).mean()

    return group_scores


def apply_mixed_group_quant(
    model: nn.Module,
    activation_stats: dict,
    bits: int = 8,
    base_group_size: int = 32,
    fine_group_size: int = 16,
    outlier_threshold: float = 1.5,
    symmetric: bool = False,
) -> list[str]:
    """Apply mixed-group quantization based on activation sensitivity.

    Groups with high activation sensitivity get finer group_size (gs=16),
    others get base_group_size (gs=32).

    Implementation note: Since PackedIntLinear requires a single group_size,
    we apply two separate PackedIntLinear modules per layer and combine.
    This is experimental.

    Args:
        model: model to modify in-place
        activation_stats: dict from activation_stats collector
        bits: target bit width
        base_group_size: group size for low-sensitivity groups
        fine_group_size: group size for high-sensitivity groups
        outlier_threshold: multiplier to classify high-sensitivity groups
        symmetric: use symmetric quantization

    Returns:
        list of module names that were replaced
    """
    target_suffixes = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    linear_modules = find_linear_modules(model, target_types=target_suffixes)
    replaced = []

    for full_name, module in linear_modules.items():
        suffix = None
        for s in target_suffixes:
            if full_name.endswith(s):
                suffix = s
                break
        if suffix is None:
            continue

        # This method is a placeholder - full implementation would require
        # splitting the weight into fine/coarse groups per channel.
        # For now, we just apply base quantization as a fallback.
        packed = PackedIntLinear(
            module, bits=bits, group_size=base_group_size, symmetric=symmetric,
        )
        set_module_by_name(model, full_name, packed)
        replaced.append(full_name)

    return replaced


# ── Utility: verify AWQ model ──


def verify_awq_model(
    model: nn.Module,
    tokenizer,
    baseline_cache,
    baseline_ppl: Optional[float],
    device: str,
) -> dict:
    """Verify an AWQ-compressed model using baseline cache."""
    from cmelt.certificate import direct_decision_cert_rate, wilson_lower_bound
    from cmelt.model_loader import get_teacher_logits, reset_peak_memory, get_peak_memory

    reset_peak_memory()
    total_valid = 0
    total_dd_safe = 0
    total_agree = 0
    total_loss = 0.0
    total_tokens_ppl = 0

    for i in range(baseline_cache.num_prompts):
        input_ids = baseline_cache.input_ids[i].to(device)
        attention_mask = baseline_cache.attention_mask[i].to(device)
        baseline_top1_ids = baseline_cache.baseline_top1_id[i].to(device)

        compressed_logits = get_teacher_logits(model, input_ids, attention_mask)
        active = attention_mask.bool()
        valid_count = int(active.sum().item())
        total_valid += valid_count

        _, post_margin = direct_decision_cert_rate(compressed_logits, baseline_top1_ids)
        post_margin_active = post_margin[active]
        dd_safe = (post_margin_active > 0)
        total_dd_safe += int(dd_safe.sum().item())

        compressed_argmax = compressed_logits.argmax(dim=-1)
        agree_active = (compressed_argmax[active] == baseline_top1_ids[active])
        total_agree += int(agree_active.sum().item())

        shift_logits = compressed_logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(
            reduction="sum", ignore_index=tokenizer.pad_token_id,
        )
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        total_loss += loss.item()
        total_tokens_ppl += int(
            (shift_labels != tokenizer.pad_token_id).sum().item()
        )

        # Clear dequant cache to avoid OOM on large models (4B)
        del compressed_logits
        model.apply(lambda m: m.invalidate_cache() if hasattr(m, 'invalidate_cache') else None)

    peak_vram = get_peak_memory()
    dd_rate = total_dd_safe / total_valid if total_valid > 0 else 0.0
    ta_rate = total_agree / total_valid if total_valid > 0 else 0.0
    compressed_ppl = math.exp(total_loss / total_tokens_ppl) if total_tokens_ppl > 0 else float("inf")
    ppl_delta = compressed_ppl - (baseline_ppl if baseline_ppl else compressed_ppl)

    return {
        "direct_decision_cert_rate": dd_rate,
        "direct_decision_wilson_lower_95": wilson_lower_bound(total_dd_safe, total_valid, z=1.96),
        "token_agreement": ta_rate,
        "token_agreement_wilson_lower_95": wilson_lower_bound(total_agree, total_valid, z=1.96),
        "compressed_ppl": compressed_ppl,
        "baseline_ppl": baseline_ppl,
        "ppl_delta": ppl_delta,
        "peak_vram": peak_vram,
        "valid_token_count": total_valid,
        "flipped_token_count": total_valid - total_dd_safe,
    }


# ── Flipped Token Analysis ──


def _token_category(token_str: str) -> str:
    """Categorize a decoded token string."""
    if not token_str:
        return "other"
    if token_str.isdigit() or (token_str.startswith("-") and token_str[1:].isdigit()):
        return "number"
    if all(c in '{}[](),.:;\"\' \n\t\r' for c in token_str):
        return "punctuation"
    # Check for CJK
    if any('\uac00' <= c <= '\ud7af' or '\u1100' <= c <= '\u11ff' or '\u3130' <= c <= '\u318f' or
           '\u4e00' <= c <= '\u9fff' or '\u3000' <= c <= '\u303f' for c in token_str):
        return "korean_chinese"
    if any('а' <= c <= 'я' or 'А' <= c <= 'Я' for c in token_str):
        return "cyrillic"
    if any(c.isalpha() for c in token_str):
        # Check if looks like JSON/key
        if token_str.startswith('"') or token_str in ('true', 'false', 'null'):
            return "json"
        return "english"
    return "other"


def analyze_flipped_tokens(
    model: nn.Module,
    tokenizer: Any,
    baseline_cache: "Any",
    device: str,
) -> dict:
    """Analyze each flipped token and return detailed breakdown.

    Args:
        model: compressed model
        tokenizer: tokenizer with decode method
        baseline_cache: BaselineCache with per-prompt list data
        device: torch device

    Returns:
        dict with:
          - flipped_tokens: list of per-token dicts
          - summary: aggregated stats (counts by category, low-margin ratio, etc.)
    """
    from cmelt.certificate import direct_decision_cert_rate

    flipped_tokens = []

    for i in range(baseline_cache.num_prompts):
        input_ids = baseline_cache.input_ids[i].to(device)
        attention_mask = baseline_cache.attention_mask[i].to(device)
        baseline_top1_ids = baseline_cache.baseline_top1_id[i].to(device)
        baseline_margin = baseline_cache.baseline_margin[i].to(device)

        compressed_logits = model(input_ids, attention_mask=attention_mask).logits.float()
        _, post_margin = direct_decision_cert_rate(compressed_logits, baseline_top1_ids)

        active = attention_mask.bool()
        post_margin_active = post_margin[active]
        baseline_margin_active = baseline_margin[active]

        flipped_mask = (post_margin_active <= 0)
        flipped_indices = flipped_mask.nonzero(as_tuple=True)[0].cpu().tolist()

        input_ids_active = input_ids[active]

        for pos in flipped_indices:
            pos_int = int(pos)
            orig_token_id = int(baseline_top1_ids[active][pos_int].item())
            compressed_argmax = compressed_logits[active][pos_int].argmax(dim=-1).item()
            orig_margin = float(baseline_margin_active[pos_int].item())
            post_margin_val = float(post_margin_active[pos_int].item())

            token_str = tokenizer.decode([orig_token_id])
            category = _token_category(token_str)

            flipped_tokens.append({
                "prompt_id": i,
                "token_position": pos_int,
                "original_token_id": orig_token_id,
                "quantized_token_id": compressed_argmax,
                "original_margin": orig_margin,
                "post_margin": post_margin_val,
                "token_text": token_str,
                "category": category,
                "low_margin": orig_margin < 0.25,
            })

        del compressed_logits
        model.apply(lambda m: m.invalidate_cache() if hasattr(m, 'invalidate_cache') else None)

    # Summary stats
    total = len(flipped_tokens)
    categories: dict[str, int] = {}
    low_margin_count = 0
    for ft in flipped_tokens:
        cat = ft["category"]
        categories[cat] = categories.get(cat, 0) + 1
        if ft["low_margin"]:
            low_margin_count += 1

    sorted_by_margin = sorted(flipped_tokens, key=lambda x: x["original_margin"])
    margin_values = [ft["original_margin"] for ft in flipped_tokens]
    avg_margin = sum(margin_values) / len(margin_values) if margin_values else 0.0

    return {
        "flipped_tokens": flipped_tokens,
        "summary": {
            "total_flipped": total,
            "low_margin_count": low_margin_count,
            "low_margin_ratio": low_margin_count / total if total > 0 else 0.0,
            "avg_original_margin": avg_margin,
            "min_original_margin": min(margin_values) if margin_values else 0.0,
            "max_original_margin": max(margin_values) if margin_values else 0.0,
            "category_counts": categories,
        },
    }
