"""
Certificate-Aware LoRA Correction for C-MELT-QG.

Provides:
    - LoRALinear: Linear wrapper with trainable LoRA low-rank factors
    - replace_linears: replace matching nn.Linear modules with LoRALinear
    - get_trainable_params: get LoRA A/B parameters
    - get_lora_param_count: count trainable LoRA parameters
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union
from cmelt.quant import PackedInt4Linear


class LoRALinear(nn.Module):
    """Linear layer with trainable LoRA residual.

    Wraps nn.Linear or PackedInt4Linear as base.
    forward: y = base(x) + (x @ A @ B) * (alpha / rank)

    When B is initialized to zero, output equals base output at init.
    """

    def __init__(
        self,
        base: nn.Module,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        if isinstance(base, nn.Linear):
            self._base_type = "linear"
            device = base.weight.device
        else:
            self._base_type = "packed_int4"
            device = base.weight_int4.device

        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)

        # LoRA params in float32 for AdamW stability
        self.lora_A = nn.Parameter(
            torch.randn(self.in_features, self.rank, device=device, dtype=torch.float32) * 0.02,
            requires_grad=True,
        )
        self.lora_B = nn.Parameter(
            torch.zeros(self.rank, self.out_features, device=device, dtype=torch.float32),
            requires_grad=True,
        )

        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(x)
        if self._base_type == "linear":
            base_out = F.linear(x, self.base.weight, self.base.bias)
        else:
            base_out = self.base(x)
        lora_delta = (self.lora_A @ self.lora_B).t().to(x.dtype) * self.scaling
        lora_out = F.linear(x, lora_delta, None)
        return base_out + lora_out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, scaling={self.scaling:.4f}, "
            f"base={self._base_type}"
        )


def replace_linears(
    model: nn.Module,
    target_suffixes: list[str],
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    pack_int4: bool = False,
    int4_group_size: int = 128,
) -> dict[str, tuple[str, nn.Module]]:
    """Replace nn.Linear modules matching target suffixes with LoRALinear.

    Args:
        model: The model to modify in-place.
        target_suffixes: List of module name suffixes to target
            (e.g., ["gate_proj", "up_proj"]).
        rank: LoRA rank.
        alpha: LoRA alpha scaling.
        dropout: LoRA dropout rate.
        pack_int4: If True, replace base Linear with PackedInt4Linear first
            for real memory savings.
        int4_group_size: Group size for int4 packing.

    Returns:
        dict mapping module names to (original_module_path, new_lora_module)
        for rollback support.
    """
    from cmelt.quant import PackedInt4Linear
    replacements = {}
    _replace_recursive(model, "", target_suffixes, rank, alpha, dropout, pack_int4,
                       int4_group_size, replacements)
    return replacements


def _replace_recursive(
    module: nn.Module,
    prefix: str,
    target_suffixes: list[str],
    rank: int,
    alpha: float,
    dropout: float,
    pack_int4: bool,
    int4_group_size: int,
    replacements: dict,
):
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        is_linear = isinstance(child, nn.Linear) and any(
            full_name.endswith(s) for s in target_suffixes
        )
        is_packed = (hasattr(child, "weight_int4") and
                     any(full_name.endswith(s) for s in target_suffixes))
        if is_linear or is_packed:
            if pack_int4 and isinstance(child, nn.Linear):
                packed = PackedInt4Linear(child, group_size=int4_group_size)
                base = packed
            else:
                base = child
            lora_linear = LoRALinear(base, rank=rank, alpha=alpha, dropout=dropout)
            setattr(module, name, lora_linear)
            replacements[full_name] = (full_name, lora_linear)
        else:
            _replace_recursive(child, full_name, target_suffixes, rank, alpha, dropout,
                               pack_int4, int4_group_size, replacements)


def get_trainable_params(model: nn.Module) -> list[nn.Parameter]:
    """Get all trainable (LoRA) parameters."""
    return [p for p in model.parameters() if p.requires_grad]


def get_lora_param_count(model: nn.Module) -> int:
    """Count total trainable LoRA parameters."""
    return sum(p.numel() for p in get_trainable_params(model))


def get_total_param_count(model: nn.Module) -> int:
    """Count total model parameters."""
    return sum(p.numel() for p in model.parameters())


def trainable_param_ratio(model: nn.Module) -> float:
    """Ratio of trainable to total parameters."""
    total = get_total_param_count(model)
    if total == 0:
        return 0.0
    return get_lora_param_count(model) / total


def merge_lora_weights(model: nn.Module):
    """Merge LoRA weights back into base weights.

    For PackedInt4Linear base, re-packs the merged weight.
    For nn.Linear base, directly modifies the weight.
    """
    from cmelt.quant import pack_int4, PackedInt4Linear
    for module in model.modules():
        if isinstance(module, LoRALinear):
            delta = (module.lora_A @ module.lora_B).t().to(torch.float16) * module.scaling
            if isinstance(module.base, PackedInt4Linear):
                w_deq = module.base._dequantize()
                merged = (w_deq + delta).to(torch.float16)
                packed, scale = pack_int4(merged, module.base.group_size)
                module.base.weight_int4.data.copy_(packed)
                module.base.scale.data.copy_(scale)
                module.base.invalidate_cache()
            elif isinstance(module.base, nn.Linear):
                merged = module.base.weight + delta.to(module.base.weight.dtype)
                module.base.weight.data.copy_(merged.data)
            module.lora_A.data.zero_()
            module.lora_B.data.zero_()


def unmerge_lora_weights(model: nn.Module):
    """Unmerge LoRA weights from base weights.

    For PackedInt4Linear base, re-packs the unmerged weight.
    """
    from cmelt.quant import pack_int4, PackedInt4Linear
    for module in model.modules():
        if isinstance(module, LoRALinear):
            delta = (module.lora_A @ module.lora_B).t().to(torch.float16) * module.scaling
            if isinstance(module.base, PackedInt4Linear):
                w_deq = module.base._dequantize()
                original = (w_deq - delta).to(torch.float16)
                packed, scale = pack_int4(original, module.base.group_size)
                module.base.weight_int4.data.copy_(packed)
                module.base.scale.data.copy_(scale)
                module.base.invalidate_cache()
            elif isinstance(module.base, nn.Linear):
                original = module.base.weight - delta.to(module.base.weight.dtype)
                module.base.weight.data.copy_(original.data)


def disable_lora(model: nn.Module):
    """Disable LoRA path (output = base only)."""  
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.lora_A.requires_grad_(False)
            module.lora_B.requires_grad_(False)


def enable_lora(model: nn.Module):
    """Enable LoRA path (output = base + lora)."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.lora_A.requires_grad_(True)
            module.lora_B.requires_grad_(True)


def get_lora_memory_overhead(model: nn.Module) -> int:
    """Compute memory overhead of LoRA parameters in bytes (actual dtype size)."""
    total = 0
    for p in get_trainable_params(model):
        total += p.numel() * p.element_size()
    return total
