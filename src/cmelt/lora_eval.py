"""
LoRA Evaluation: verify cert metrics after LoRA training.

Provides:
    - compute_lora_metrics: full evaluation on a TopKCache
    - LoraVerifyResult: structured evaluation result
"""

import math
from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn

from cmelt.certificate import direct_decision_cert_rate, wilson_lower_bound
from cmelt.memory import theoretical_fp16_memory, theoretical_mixed_bit_memory


@dataclass
class LoraVerifyResult:
    model_id: str
    gpu_name: str
    direct_decision_cert_rate: float
    direct_decision_wilson_lower_95: float
    token_agreement: float
    token_agreement_wilson_lower_95: float
    compressed_ppl: float
    baseline_ppl: Optional[float]
    ppl_delta: float
    valid_token_count: int
    flipped_token_count: int
    peak_vram: int
    fp16_memory_mb: float
    mixed_memory_mb: float
    memory_reduction: float
    lora_param_count: int
    trainable_param_ratio: float
    lora_memory_overhead_kb: float


def compute_lora_metrics(
    model: nn.Module,
    tokenizer,
    topk_cache,
    baseline_ppl: Optional[float] = None,
    device: str = "cuda",
    gpu_name: str = "N/A",
    model_id: str = "unknown",
) -> LoraVerifyResult:
    """Compute verification metrics for LoRA-trained model.

    Iterates over each prompt individually (dynamic padding),
    computes cert metrics, PPL, and LoRA param stats.

    Args:
        model: Model with LoRALinear modules (eval mode).
        tokenizer: Tokenizer with pad_token_id.
        topk_cache: Teacher TopKCache with baseline data.
        baseline_ppl: Optional baseline PPL for delta.
        device: Torch device.
        gpu_name: GPU name string.
        model_id: Model identifier.

    Returns:
        LoraVerifyResult with all metrics.
    """
    from cmelt.model_loader import get_teacher_logits, reset_peak_memory, get_peak_memory
    from cmelt.lora import get_lora_param_count, trainable_param_ratio, get_lora_memory_overhead

    reset_peak_memory()

    inputs, masks, top1_ids, _, _, _ = topk_cache.to_device(device)
    total_valid = 0
    total_dd_safe = 0
    total_agree = 0
    total_loss = 0.0
    total_tokens_ppl = 0

    for i in range(topk_cache.num_prompts):
        student_logits = get_teacher_logits(model, inputs[i], masks[i])
        active = masks[i].bool()
        valid_count = int(active.sum().item())
        total_valid += valid_count

        _, post_margin = direct_decision_cert_rate(student_logits, top1_ids[i])
        post_margin_active = post_margin[active]
        dd_safe = (post_margin_active > 0)
        total_dd_safe += int(dd_safe.sum().item())

        compressed_argmax = student_logits.argmax(dim=-1)
        agree_active = (compressed_argmax[active] == top1_ids[i][active])
        total_agree += int(agree_active.sum().item())

        shift_logits = student_logits[:, :-1, :].contiguous()
        shift_labels = inputs[i][:, 1:].contiguous()
        loss_fct = nn.CrossEntropyLoss(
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

    peak_vram = get_peak_memory()

    dd_rate = total_dd_safe / total_valid if total_valid > 0 else 0.0
    ta_rate = total_agree / total_valid if total_valid > 0 else 0.0
    compressed_ppl = (
        math.exp(total_loss / total_tokens_ppl)
        if total_tokens_ppl > 0 else float("inf")
    )
    ppl_delta = compressed_ppl - (baseline_ppl if baseline_ppl else compressed_ppl)
    flipped_count = total_valid - total_dd_safe
    dd_wilson = wilson_lower_bound(total_dd_safe, total_valid, z=1.96)
    ta_wilson = wilson_lower_bound(total_agree, total_valid, z=1.96)

    fp16_mem = theoretical_fp16_memory(model)
    # Estimate mixed-bit memory from model's LoRALinear structure
    mixed_mem = estimate_mixed_memory(model)
    mem_ratio = fp16_mem / mixed_mem if mixed_mem > 0 else 1.0

    lora_pcount = get_lora_param_count(model)
    train_ratio = trainable_param_ratio(model)
    lora_mem_kb = get_lora_memory_overhead(model) / 1024.0

    return LoraVerifyResult(
        model_id=model_id,
        gpu_name=gpu_name,
        direct_decision_cert_rate=dd_rate,
        direct_decision_wilson_lower_95=dd_wilson,
        token_agreement=ta_rate,
        token_agreement_wilson_lower_95=ta_wilson,
        compressed_ppl=compressed_ppl,
        baseline_ppl=baseline_ppl,
        ppl_delta=ppl_delta,
        valid_token_count=total_valid,
        flipped_token_count=flipped_count,
        peak_vram=peak_vram,
        fp16_memory_mb=fp16_mem / 1024**2,
        mixed_memory_mb=mixed_mem / 1024**2,
        memory_reduction=mem_ratio,
        lora_param_count=lora_pcount,
        trainable_param_ratio=train_ratio,
        lora_memory_overhead_kb=lora_mem_kb,
    )


def estimate_mixed_memory(model: nn.Module) -> int:
    """Estimate mixed-bit memory (avoids double-counting tied weights)."""
    from cmelt.quant import PackedInt4Linear, PackedIntLinear
    total = 0
    seen_data_ptrs = set()
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            a_bytes = module.lora_A.numel() * module.lora_A.element_size()
            b_bytes = module.lora_B.numel() * module.lora_B.element_size()
            if hasattr(module, "base") and hasattr(module.base, "get_storage_bytes"):
                base_bytes = module.base.get_storage_bytes()
            else:
                base_bytes = module.in_features * module.out_features * 2
            total += base_bytes + a_bytes + b_bytes
        elif isinstance(module, (PackedInt4Linear, PackedIntLinear)):
            total += module.get_storage_bytes()
        elif isinstance(module, nn.Linear) and not hasattr(module, "lora_A"):
            ptr = module.weight.data_ptr()
            if ptr not in seen_data_ptrs:
                seen_data_ptrs.add(ptr)
                total += module.weight.numel() * module.weight.element_size()
                if module.bias is not None:
                    total += module.bias.numel() * module.bias.element_size()
        elif isinstance(module, nn.Embedding):
            ptr = module.weight.data_ptr()
            if ptr not in seen_data_ptrs:
                seen_data_ptrs.add(ptr)
                total += module.weight.numel() * module.weight.element_size()
    return total
