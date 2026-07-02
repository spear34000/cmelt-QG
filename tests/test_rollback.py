"""
Tests for rollback correctness.

After a compression action is applied and then rolled back,
the module weight must equal the original weight exactly.
"""

import torch
import torch.nn as nn
from cmelt.quant import apply_fake_quant_to_module, restore_original_weight


def test_rollback_linear_weight():
    """After rollback, weight must equal original exactly."""
    module = nn.Linear(64, 128)
    original = module.weight.data.clone()

    orig_backup = apply_fake_quant_to_module(module, bits=4, group_size=32)
    assert not torch.equal(module.weight.data, original), "Weight should change after quant"

    restore_original_weight(module, orig_backup)
    assert torch.equal(module.weight.data, original), "Weight should be restored exactly"


def test_rollback_multiple_times():
    """Rollback should work correctly through multiple quant/restore cycles."""
    module = nn.Linear(32, 64)
    original = module.weight.data.clone()

    for bits in [4, 6, 8, 4, 3]:
        orig_backup = apply_fake_quant_to_module(module, bits, group_size=32)
        assert not torch.equal(module.weight.data, original), "Weight changed after quant"
        restore_original_weight(module, orig_backup)
        assert torch.equal(module.weight.data, original), "Weight restored after rollback"


def test_rollback_with_embedding():
    """Embedding module rollback should also work."""
    module = nn.Embedding(100, 64)
    original = module.weight.data.clone()

    orig_backup = apply_fake_quant_to_module(module, bits=8, group_size=32)
    assert not torch.equal(module.weight.data, original), "Embedding weight should change"

    restore_original_weight(module, orig_backup)
    assert torch.equal(module.weight.data, original), "Embedding weight should restore exactly"


def test_rollback_device_preservation():
    """Rollback should preserve device of weight."""
    if not torch.cuda.is_available():
        return

    module = nn.Linear(32, 64).cuda()
    original = module.weight.data.clone()

    orig_backup = apply_fake_quant_to_module(module, bits=4)
    restore_original_weight(module, orig_backup)

    assert module.weight.device.type == "cuda"
    assert torch.equal(module.weight.data.cpu(), original.cpu())


def test_rollback_dtype_preservation():
    """Rollback should preserve dtype of weight."""
    module = nn.Linear(32, 64).half()
    original = module.weight.data.clone()

    orig_backup = apply_fake_quant_to_module(module, bits=4)
    restore_original_weight(module, orig_backup)

    assert module.weight.dtype == torch.float16
    assert torch.equal(module.weight.data, original)
