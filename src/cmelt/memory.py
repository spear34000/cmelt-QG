"""
Memory estimation utilities.

Computes:
    - FP16 theoretical memory
    - Mixed-bit theoretical memory
    - Real packed 4-bit memory
    - Peak VRAM measurement
    - VRAM reduction ratio
"""

import torch
from typing import Optional


def dtype_bytes(dtype: torch.dtype) -> int:
    """Get byte size of a torch dtype."""
    return dtype.itemsize


def theoretical_fp16_memory(model) -> int:
    """Compute theoretical FP16 memory for model parameters (bytes).

    Counts weights of Linear, Embedding, LoRALinear, and PackedInt4Linear modules.

    Args:
        model: the model

    Returns:
        total bytes if all quantizable params were FP16
    """
    total = 0
    seen_weights = set()
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            w = module.weight
            if id(w) not in seen_weights:
                seen_weights.add(id(w))
                total += w.numel() * 2
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            if hasattr(module, "weight") and module.weight is not None:
                if id(module.weight) not in seen_weights:
                    seen_weights.add(id(module.weight))
                    total += module.weight.numel() * 2
            elif hasattr(module, "base"):
                base = module.base
                if hasattr(base, "weight") and base.weight is not None:
                    w = base.weight
                elif hasattr(base, "in_features") and hasattr(base, "out_features"):
                    total += base.in_features * base.out_features * 2
                    continue
                else:
                    continue
                if id(w) not in seen_weights:
                    seen_weights.add(id(w))
                    total += w.numel() * 2
            total += module.lora_A.numel() * 2 + module.lora_B.numel() * 2
        if hasattr(module, "weight_int4") and hasattr(module, "scale"):
            out_f, in_f = module.in_features, module.out_features
            w_id = id(module.weight_int4)
            if w_id not in seen_weights:
                seen_weights.add(w_id)
                total += in_f * out_f * 2  # FP16 equivalent
    return total


def theoretical_mixed_bit_memory(
    model, bit_plan: dict[str, int], group_size: int = 128
) -> int:
    """Compute theoretical memory with a mixed-bit plan (bytes).

    Uses GPTQ-style approximation: memory = numel * bits / 8 + scale_memory.

    Scale memory = numel / group_size * 2 (FP16 scale)

    Args:
        model: the model
        bit_plan: dict mapping module_name -> bits
        group_size: quantization group size

    Returns:
        total bytes with mixed-bit quantization
    """
    total = 0
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            w = module.weight
            if name in bit_plan:
                bits = bit_plan[name]
                weight_bytes = w.numel() * bits / 8
                num_groups = w.numel() / group_size
                scale_bytes = num_groups * 2
                total += weight_bytes + scale_bytes
            else:
                total += w.numel() * 2
        elif hasattr(module, "weight_int4") and hasattr(module, "scale"):
            total += module.get_storage_bytes()
    return int(total)


def theoretical_packed_memory(model) -> int:
    """Compute actual memory of packed int4 modules (bytes).

    For PackedInt4Linear: uses get_storage_bytes().
    For Linear/Embedding: uses weight numel * dtype size.
    For LoRALinear: counts base weight (FP16 equivalent) + LoRA A/B.

    Args:
        model: the model

    Returns:
        total actual storage bytes
    """
    total = 0
    seen_ids = set()
    for module in model.modules():
        mid = id(module)
        if mid in seen_ids:
            continue
        seen_ids.add(mid)

        if hasattr(module, "weight_int4") and hasattr(module, "scale"):
            total += module.get_storage_bytes()
        elif isinstance(module, torch.nn.Linear):
            w = module.weight
            total += w.numel() * w.element_size()
            if module.bias is not None:
                total += module.bias.numel() * module.bias.element_size()
        elif isinstance(module, torch.nn.Embedding):
            total += module.weight.numel() * module.weight.element_size()
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            total += module.lora_A.numel() * module.lora_A.element_size()
            total += module.lora_B.numel() * module.lora_B.element_size()
    return total


def compute_memory_reduction(
    fp16_bytes: int, mixed_bytes: int
) -> float:
    """Compute memory reduction ratio.

    ratio = fp16_bytes / mixed_bytes

    Args:
        fp16_bytes: FP16 memory in bytes
        mixed_bytes: mixed-bit memory in bytes

    Returns:
        reduction ratio (>1 means reduction)
    """
    if mixed_bytes == 0:
        return 1.0
    return fp16_bytes / mixed_bytes


def measure_peak_vram() -> int:
    """Measure peak CUDA memory in bytes."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated()
    return 0


def format_bytes(bytes_val: int) -> str:
    """Format bytes to human-readable string."""
    if bytes_val < 1024:
        return f"{bytes_val} B"
    elif bytes_val < 1024**2:
        return f"{bytes_val / 1024:.1f} KB"
    elif bytes_val < 1024**3:
        return f"{bytes_val / 1024**2:.1f} MB"
    else:
        return f"{bytes_val / 1024**3:.2f} GB"
