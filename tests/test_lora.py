"""
Tests for LoRA module: LoRALinear, replacement, param count, initialization.
"""

import torch
import torch.nn as nn
import pytest


def _make_test_model():
    """Create a small test model with Linear layers."""
    return nn.Sequential(
        nn.Linear(64, 128),  # 0
        nn.Linear(128, 64),  # 1
        nn.Linear(64, 32),   # 2
    )


def test_lora_linear_output_shape():
    """LoRALinear output shape must equal Linear output shape."""
    from cmelt.lora import LoRALinear
    base = nn.Linear(64, 128)
    lora = LoRALinear(base, rank=8, alpha=16.0, dropout=0.0)
    x = torch.randn(4, 64)
    out = lora(x)
    assert out.shape == (4, 128), f"Expected (4, 128), got {out.shape}"


def test_lora_zero_init_equals_base():
    """When B is zero-initialized, output should equal base output."""
    from cmelt.lora import LoRALinear
    base = nn.Linear(64, 128)
    with torch.no_grad():
        base.weight.copy_(torch.randn(128, 64))
        if base.bias is not None:
            base.bias.copy_(torch.randn(128))
    lora = LoRALinear(base, rank=8, alpha=16.0, dropout=0.0)
    x = torch.randn(4, 64)
    base_out = base(x)
    lora_out = lora(x)
    assert torch.allclose(base_out, lora_out, atol=1e-6), (
        "LoRALinear with zero B should match base output"
    )


def test_lora_only_params_trainable():
    """Only LoRA A/B should be trainable after replacement."""
    from cmelt.lora import replace_linears, get_trainable_params
    model = _make_test_model()
    replace_linears(model, ["0", "1", "2"], rank=8, alpha=16, dropout=0.0)
    trainable = get_trainable_params(model)
    assert len(trainable) > 0, "Should have trainable LoRA params"
    for p in trainable:
        name = _find_param_name(model, p)
        assert "lora_A" in name or "lora_B" in name, (
            f"Trainable param should be LoRA, got {name}"
        )


def test_lora_rank_affects_param_count():
    """Different rank should produce different param counts."""
    from cmelt.lora import LoRALinear, get_lora_param_count

    base = nn.Linear(128, 256)
    lora_r4 = LoRALinear(base, rank=4, alpha=8, dropout=0.0)
    lora_r16 = LoRALinear(base, rank=16, alpha=32, dropout=0.0)

    # Build wrapper models to count params
    model_r4 = nn.Sequential(lora_r4)
    model_r16 = nn.Sequential(lora_r16)

    count_r4 = get_lora_param_count(model_r4)
    count_r16 = get_lora_param_count(model_r16)

    # r4 has 128*4 + 4*256 = 1536 params
    # r16 has 128*16 + 16*256 = 6144 params
    assert count_r4 == 128 * 4 + 4 * 256, f"Expected 1536, got {count_r4}"
    assert count_r16 == 128 * 16 + 16 * 256, f"Expected 6144, got {count_r16}"
    assert count_r16 > count_r4, "Higher rank should have more params"


def test_replace_does_not_affect_other_modules():
    """Replacing specific modules should not affect non-target modules."""
    from cmelt.lora import replace_linears, LoRALinear
    model = _make_test_model()
    # Replace only the first module (index 0)
    replace_linears(model, ["0"], rank=8)
    assert isinstance(model[0], LoRALinear)
    assert not isinstance(model[1], LoRALinear)
    assert not isinstance(model[2], LoRALinear)


def _find_param_name(model, target_param):
    for name, param in model.named_parameters():
        if param is target_param:
            return name
    return "unknown"


def test_base_weight_frozen():
    """Base weight should have requires_grad=False."""
    from cmelt.lora import LoRALinear
    base = nn.Linear(64, 128)
    lora = LoRALinear(base, rank=8)
    assert lora.base.weight.requires_grad is False
    assert lora.lora_A.requires_grad is True
    assert lora.lora_B.requires_grad is True
