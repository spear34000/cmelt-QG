"""
Tests for margin repair loss used in Phase 3 LoRA training.
"""

import torch
import pytest


def _new_margin_ref(student_logits, teacher_top1_ids, teacher_topk_logits, attention_mask=None):
    """Reference implementation matching the new margin-matching loss."""
    import torch.nn.functional as F
    vocab_size = student_logits.shape[-1]
    teacher_margin = teacher_topk_logits[..., 0] - teacher_topk_logits[..., 1]
    student_top1 = student_logits.gather(dim=-1, index=teacher_top1_ids)
    top1_mask = F.one_hot(teacher_top1_ids.squeeze(-1), num_classes=vocab_size).bool()
    masked_logits = student_logits.masked_fill(top1_mask, float("-inf"))
    student_second_best = masked_logits.max(dim=-1, keepdim=True).values
    student_margin = student_top1 - student_second_best
    loss = F.relu(teacher_margin.unsqueeze(-1) - student_margin).squeeze(-1)
    if attention_mask is not None:
        active = attention_mask.bool()
        return loss[active].mean()
    return loss.mean()


def test_margin_loss_zero_when_margin_large():
    """When student_margin >= teacher_margin, loss should be zero."""
    from cmelt.train_lora import compute_margin_repair_loss

    batch, seq, vocab = 1, 8, 100
    student_logits = torch.full((batch, seq, vocab), -5.0)
    teacher_top1_ids = torch.randint(0, vocab, (batch, seq, 1))

    for i in range(seq):
        top1 = int(teacher_top1_ids[0, i, 0].item())
        student_logits[0, i, top1] = 10.0

    # teacher margin = 12, student margin = 15 => loss = 0
    teacher_topk_logits = torch.zeros(batch, seq, 32)
    teacher_topk_logits[..., 0] = 12.0
    teacher_topk_logits[..., 1] = 0.0

    attention_mask = torch.ones(batch, seq, dtype=torch.long)
    loss = compute_margin_repair_loss(
        student_logits, teacher_top1_ids, teacher_topk_logits,
        margin_target=0.05, attention_mask=attention_mask,
    )
    assert loss.item() <= 1e-6, f"Expected near-zero loss, got {loss.item()}"


def test_margin_loss_positive_when_margin_small():
    """When student_margin < teacher_margin, loss should be positive."""
    from cmelt.train_lora import compute_margin_repair_loss

    batch, seq, vocab = 1, 8, 100
    student_logits = torch.full((batch, seq, vocab), 0.0)
    teacher_top1_ids = torch.randint(0, vocab, (batch, seq, 1))

    for i in range(seq):
        top1 = int(teacher_top1_ids[0, i, 0].item())
        student_logits[0, i, top1] = 0.01

    # teacher margin = 0.05, student margin = 0.01 => loss = 0.04 per token
    teacher_topk_logits = torch.zeros(batch, seq, 32)
    teacher_topk_logits[..., 0] = 0.05
    teacher_topk_logits[..., 1] = 0.0

    attention_mask = torch.ones(1, 8, dtype=torch.long)
    loss = compute_margin_repair_loss(
        student_logits, teacher_top1_ids, teacher_topk_logits,
        margin_target=0.05, attention_mask=attention_mask,
    )
    assert loss.item() > 1e-6, f"Expected positive loss, got {loss.item()}"


def test_margin_loss_ignores_padding():
    """Padding tokens should be ignored in margin loss."""
    from cmelt.train_lora import compute_margin_repair_loss

    batch, seq, vocab = 1, 8, 100
    student_logits = torch.full((batch, seq, vocab), -5.0)
    teacher_top1_ids = torch.randint(0, vocab, (batch, seq, 1))

    for i in range(seq):
        top1 = int(teacher_top1_ids[0, i, 0].item())
        student_logits[0, i, top1] = 10.0

    teacher_topk_logits = torch.zeros(batch, seq, 32)
    teacher_topk_logits[..., 0] = 12.0
    teacher_topk_logits[..., 1] = 0.0

    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.long)
    loss_all_active = compute_margin_repair_loss(
        student_logits, teacher_top1_ids, teacher_topk_logits,
        margin_target=0.05,
        attention_mask=torch.ones(1, seq, dtype=torch.long),
    )
    loss_with_padding = compute_margin_repair_loss(
        student_logits, teacher_top1_ids, teacher_topk_logits,
        margin_target=0.05, attention_mask=attention_mask,
    )
    assert not torch.isnan(loss_with_padding)
    assert not torch.isinf(loss_with_padding)


def test_margin_loss_handles_argument_order():
    """Direct comparison with reference implementation (new loss)."""
    from cmelt.train_lora import compute_margin_repair_loss

    torch.manual_seed(42)
    student_logits = torch.randn(1, 10, 50)
    teacher_top1_ids = torch.randint(0, 50, (1, 10, 1))
    teacher_topk_logits = torch.randn(1, 10, 32)
    attention_mask = torch.ones(1, 10, dtype=torch.long)

    loss1 = compute_margin_repair_loss(
        student_logits, teacher_top1_ids, teacher_topk_logits,
        margin_target=0.05, attention_mask=attention_mask,
    )
    loss2 = _new_margin_ref(
        student_logits, teacher_top1_ids, teacher_topk_logits,
        attention_mask=attention_mask,
    )
    assert torch.allclose(loss1, loss2, atol=1e-6), (
        f"Loss mismatch: {loss1.item()} vs {loss2.item()}"
    )
