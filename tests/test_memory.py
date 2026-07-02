"""
Tests for memory.py estimation.

Covers:
    - dtype_bytes
    - Lower bit count produces lower theoretical memory
    - compute_memory_reduction
    - format_bytes readability
"""

import torch
import torch.nn as nn
from cmelt.memory import (
    theoretical_fp16_memory,
    theoretical_mixed_bit_memory,
    compute_memory_reduction,
    format_bytes,
    dtype_bytes,
)


def test_dtype_bytes():
    """dtype_bytes must return correct byte sizes."""
    assert dtype_bytes(torch.float16) == 2
    assert dtype_bytes(torch.float32) == 4
    assert dtype_bytes(torch.bfloat16) == 2


def test_lower_bits_lower_memory():
    """Lower bit counts must produce lower theoretical memory."""
    model = nn.Sequential(
        nn.Linear(64, 128),
        nn.Linear(128, 64),
    )

    fp16_mem = theoretical_fp16_memory(model)

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            pass  # names are '0', '1' for Sequential children

    bit_plan_8bit = {"0": 8, "1": 8}
    bit_plan_4bit = {"0": 4, "1": 4}

    mem_8bit = theoretical_mixed_bit_memory(model, bit_plan_8bit)
    mem_4bit = theoretical_mixed_bit_memory(model, bit_plan_4bit)

    assert mem_4bit < mem_8bit, f"4-bit ({mem_4bit}) should be less than 8-bit ({mem_8bit})"
    assert mem_8bit < fp16_mem, f"8-bit ({mem_8bit}) should be less than FP16 ({fp16_mem})"


def test_mixed_bit_less_than_fp16():
    """Any bit plan with bits < 16 should be less than FP16 memory."""
    model = nn.Linear(64, 128)
    fp16_mem = theoretical_fp16_memory(model)

    for bits in [2, 3, 4, 6, 8]:
        mem = theoretical_mixed_bit_memory(model, {"": bits})
        assert mem < fp16_mem, f"{bits}-bit ({mem}) should be less than FP16 ({fp16_mem})"


def test_memory_reduction_ratio():
    """compute_memory_reduction must return ratio > 1 when mixed < fp16."""
    ratio = compute_memory_reduction(1000, 500)
    assert ratio == 2.0, f"Expected 2.0, got {ratio}"

    ratio_identity = compute_memory_reduction(1000, 1000)
    assert ratio_identity == 1.0


def test_format_bytes():
    """format_bytes must produce human-readable strings."""
    assert "B" in format_bytes(512)
    assert "KB" in format_bytes(2048)
    assert "MB" in format_bytes(2 * 1024 * 1024)
    assert "GB" in format_bytes(2 * 1024 * 1024 * 1024)
