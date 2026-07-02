"""
LoRA Training Loop for C-MELT-QG Phase 3.

Loss:
    L = lambda_ce * L_CE + lambda_topk * L_topk_distill + lambda_margin * L_margin_repair

Architecture:
    - Frozen quantized base model
    - Trainable LoRA A/B on target modules
    - Optimizer: AdamW on LoRA params only

Phase 3.1 additions:
    - Focused margin loss (token selection by low margin or flipped)
    - Loss presets (margin_strong, balanced, ppl_guarded)
    - Best checkpoint selection by eval objective
    - lora_best.pt / lora_last.pt checkpointing
"""

import math
import sys
import time
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


def compute_ce_loss(
    student_logits: torch.Tensor,
    target_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    """Compute causal LM cross-entropy loss (mean reduction)."""
    shift_logits = student_logits[:, :-1, :].contiguous()
    shift_labels = target_ids[:, 1:].contiguous()
    loss_fct = nn.CrossEntropyLoss(
        reduction="mean", ignore_index=ignore_index,
    )
    loss = loss_fct(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )
    return loss


def compute_topk_distill_loss(
    student_logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Compute top-k distillation KL loss."""
    student_topk_logits = student_logits.gather(dim=-1, index=teacher_topk_ids)
    student_topk_logits = student_topk_logits.float()
    teacher_topk_logits = teacher_topk_logits.float()

    teacher_topk_logits = teacher_topk_logits - teacher_topk_logits.max(dim=-1, keepdim=True).values
    student_topk_logits = student_topk_logits - student_topk_logits.max(dim=-1, keepdim=True).values

    p_teacher = F.softmax(teacher_topk_logits / temperature, dim=-1)
    q_student_log = F.log_softmax(student_topk_logits / temperature, dim=-1)

    p_teacher = torch.nan_to_num(p_teacher, nan=0.0, posinf=1.0, neginf=0.0)
    kl = F.kl_div(q_student_log, p_teacher, log_target=False, reduction="batchmean")
    kl = torch.nan_to_num(kl, nan=0.0, posinf=1e5, neginf=0.0)
    return kl * (temperature ** 2)


def compute_margin_repair_loss(
    student_logits: torch.Tensor,
    teacher_top1_ids: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    margin_target: float = 0.05,
    attention_mask: torch.Tensor = None,
) -> torch.Tensor:
    """Compute margin repair loss that directly optimises the certificate.

    For each token position:
        teacher_margin = teacher_logits[top1] - teacher_logits[top2]
        student_margin = student_logits[top1_teacher] - max_{j != top1_teacher} student_logits[j]
        loss = mean(max(0, teacher_margin - student_margin))
    """
    teacher_margin = teacher_topk_logits[..., 0] - teacher_topk_logits[..., 1]
    vocab_size = student_logits.shape[-1]
    top1_ids = teacher_top1_ids
    if top1_ids.dim() == 2:
        top1_ids = top1_ids.unsqueeze(-1)

    student_top1 = student_logits.gather(dim=-1, index=top1_ids)
    top1_mask = F.one_hot(top1_ids.squeeze(-1), num_classes=vocab_size).bool()
    masked_logits = student_logits.masked_fill(top1_mask, float("-inf"))
    student_second_best = masked_logits.max(dim=-1, keepdim=True).values
    student_margin = student_top1 - student_second_best

    loss = F.relu(teacher_margin.unsqueeze(-1) - student_margin).squeeze(-1)

    if attention_mask is not None:
        active = attention_mask.bool()
        return loss[active].mean()
    return loss.mean()


def compute_focused_margin_loss(
    student_logits: torch.Tensor,
    teacher_top1_ids: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    margin_target: float = 0.05,
    attention_mask: torch.Tensor = None,
    teacher_margins: torch.Tensor = None,
    margin_focus: dict = None,
) -> torch.Tensor:
    """Focused margin loss: applies margin repair only to at-risk tokens.

    margin_focus modes:
        mode="all": applies to all tokens (same as compute_margin_repair_loss)
        mode="low_margin_or_flipped": only tokens where original teacher margin
            < original_margin_threshold OR where student post_margin < post_margin_threshold

    Args:
        teacher_margins: pre-computed teacher margins (B, L, 1). If None, compute from teacher_topk_logits.
        margin_focus: dict with mode, original_margin_threshold, only_tokens_with_post_margin_below
    """
    if margin_focus is None:
        margin_focus = {"mode": "all"}

    teacher_margin = teacher_topk_logits[..., 0] - teacher_topk_logits[..., 1]
    vocab_size = student_logits.shape[-1]
    top1_ids = teacher_top1_ids
    if top1_ids.dim() == 2:
        top1_ids = top1_ids.unsqueeze(-1)

    student_top1 = student_logits.gather(dim=-1, index=top1_ids)
    top1_mask = F.one_hot(top1_ids.squeeze(-1), num_classes=vocab_size).bool()
    masked_logits = student_logits.masked_fill(top1_mask, float("-inf"))
    student_second_best = masked_logits.max(dim=-1, keepdim=True).values
    student_margin = student_top1 - student_second_best

    margin_gap = F.relu(teacher_margin.unsqueeze(-1) - student_margin).squeeze(-1)

    if attention_mask is not None:
        active = attention_mask.bool()

    mode = margin_focus.get("mode", "all")
    if mode == "all":
        if attention_mask is not None:
            return margin_gap[active].mean()
        return margin_gap.mean()

    # Build focus mask
    focus_mask = None
    if mode == "low_margin_or_flipped":
        threshold = margin_focus.get("original_margin_threshold", 0.25)
        post_threshold = margin_focus.get("only_tokens_with_post_margin_below", 0.05)
        # Tokens where teacher margin is low
        low_teacher = teacher_margin < threshold
        # Tokens where student post_margin is low (at risk of flipping)
        low_post = student_margin.squeeze(-1) < post_threshold
        focus_mask = low_teacher | low_post

    if focus_mask is None:
        # default: all tokens
        if attention_mask is not None:
            return margin_gap[active].mean()
        return margin_gap.mean()

    if attention_mask is not None:
        focus_mask = focus_mask & active
        if focus_mask.sum() > 0:
            return margin_gap[focus_mask].mean()
        else:
            return torch.tensor(0.0, device=student_logits.device)

    if focus_mask.sum() > 0:
        return margin_gap[focus_mask].mean()
    return torch.tensor(0.0, device=student_logits.device)


def compute_eval_score(
    model, tokenizer, eval_inputs, eval_masks, eval_top1_ids, eval_topk_logits,
    baseline_ppl, margin_focus, device,
) -> dict:
    """Compute eval score for checkpoint selection.

    score = direct_decision_cert_rate - 0.5 * max(0, ppl_delta) - 0.1 * flip_rate
    """
    import math
    from cmelt.certificate import direct_decision_cert_rate

    total_valid = 0
    total_dd_safe = 0
    total_loss = 0.0
    total_tokens_ppl = 0

    num_prompts = len(eval_inputs)
    for i in range(num_prompts):
        input_ids = eval_inputs[i]
        attention_mask = eval_masks[i]
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
        student_logits = outputs.logits.float()

        active = attention_mask.bool()
        valid_count = int(active.sum().item())
        total_valid += valid_count

        _, post_margin = direct_decision_cert_rate(student_logits, eval_top1_ids[i])
        post_margin_active = post_margin[active]
        dd_safe = (post_margin_active > 0)
        total_dd_safe += int(dd_safe.sum().item())

        shift_logits = student_logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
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

    cert_rate = total_dd_safe / total_valid if total_valid > 0 else 0.0
    compressed_ppl = (
        math.exp(total_loss / total_tokens_ppl)
        if total_tokens_ppl > 0 else float("inf")
    )
    ppl_delta = compressed_ppl - (baseline_ppl if baseline_ppl else compressed_ppl)
    flip_rate = (total_valid - total_dd_safe) / total_valid if total_valid > 0 else 0.0

    score = cert_rate - 0.5 * max(0.0, ppl_delta) - 0.1 * flip_rate

    return {
        "cert_rate": cert_rate,
        "ppl": compressed_ppl,
        "ppl_delta": ppl_delta,
        "flip_rate": flip_rate,
        "valid_tokens": total_valid,
        "score": score,
    }


def apply_fixed_bit_plan(model, bit_plan: dict, group_size: int = 64):
    """Apply a fixed bit plan to the model using fake quantization."""
    from cmelt.quant import apply_fake_quant_to_module, get_module_by_name
    for module_name, bits in bit_plan.items():
        module = get_module_by_name(model, module_name)
        if module is not None and hasattr(module, "weight"):
            apply_fake_quant_to_module(module, bits, group_size=group_size)


LOSS_PRESETS = {
    "margin_strong": {
        "lambda_ce": 0.2,
        "lambda_topk": 0.1,
        "lambda_margin": 20.0,
        "margin_target": 0.05,
    },
    "balanced": {
        "lambda_ce": 0.2,
        "lambda_topk": 0.3,
        "lambda_margin": 10.0,
        "margin_target": 0.03,
    },
    "ppl_guarded": {
        "lambda_ce": 0.5,
        "lambda_topk": 0.5,
        "lambda_margin": 5.0,
        "margin_target": 0.02,
    },
}


class LoraTrainer:
    """LoRA training manager for Phase 3.

    Usage:
        trainer = LoraTrainer(model, tokenizer, config, topk_cache, device)
        trainer.train()

    Phase 3.1 features:
        - Loss presets via distill.loss_preset config key
        - Focused margin loss via distill.margin_focus config
        - Best checkpoint selection via train.eval_every and output_dir
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        config: dict,
        topk_cache,
        device: str = "cuda",
        output_dir: str = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.topk_cache = topk_cache
        self.device = device
        self.output_dir = output_dir

        train_cfg = config.get("train", {})
        self.epochs = train_cfg.get("epochs", 1)
        self.max_steps = train_cfg.get("max_steps")
        self.lr = train_cfg.get("lr", 1e-4)
        self.weight_decay = train_cfg.get("weight_decay", 0.0)
        self.grad_accum_steps = train_cfg.get("grad_accum_steps", 4)
        self.max_grad_norm = train_cfg.get("max_grad_norm", 1.0)
        self.log_every = train_cfg.get("log_every", 10)
        self.eval_every = train_cfg.get("eval_every", 0)
        self.eval_subset_size = train_cfg.get("eval_subset_size", 0)

        distill_cfg = config.get("distill", {})

        # Loss preset overrides individual lambdas
        loss_preset_name = distill_cfg.get("loss_preset")
        if loss_preset_name and loss_preset_name in LOSS_PRESETS:
            preset = LOSS_PRESETS[loss_preset_name]
            self.lambda_ce = preset["lambda_ce"]
            self.lambda_topk = preset["lambda_topk"]
            self.lambda_margin = preset["lambda_margin"]
            self.margin_target = preset["margin_target"]
        else:
            self.lambda_ce = distill_cfg.get("lambda_ce", 0.2)
            self.lambda_topk = distill_cfg.get("lambda_topk", 1.0)
            self.lambda_margin = distill_cfg.get("lambda_margin", 2.0)
            self.margin_target = distill_cfg.get("margin_target", 0.05)

        self.temperature = distill_cfg.get("temperature", 2.0)
        self.top_k = distill_cfg.get("top_k", 32)
        self.margin_focus = distill_cfg.get("margin_focus", {"mode": "all"})

        self.ignore_index = tokenizer.pad_token_id

        # Best checkpoint tracking
        self.best_score = -float("inf")
        self.best_step = 0
        self.best_state = None

    def train(self) -> dict:
        """Run training loop. Returns training stats dict."""
        from cmelt.lora import get_trainable_params

        trainable_params = get_trainable_params(self.model)
        if not trainable_params:
            print("Warning: No trainable parameters found. Check LoRA target modules.")
            return {"steps": 0, "total_loss": 0.0, "final_loss": 0.0, "peak_vram": 0}

        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        # Move cache data to device once
        inputs, masks, top1_ids, topk_ids, topk_logits, margins = (
            self.topk_cache.to_device(self.device)
        )

        num_prompts = len(inputs)
        total_steps = 0
        running_loss = 0.0
        step_losses = []
        peak_vram = 0

        # Prepare eval subset (last eval_subset_size prompts)
        use_eval = self.eval_every > 0 and self.eval_subset_size > 0
        if use_eval:
            if self.eval_subset_size >= num_prompts:
                print(f"Warning: eval_subset_size {self.eval_subset_size} >= {num_prompts}, disabling eval")
                use_eval = False
            else:
                train_end = num_prompts - self.eval_subset_size
                eval_inputs = inputs[train_end:]
                eval_masks = masks[train_end:]
                eval_top1_ids = top1_ids[train_end:]
                eval_topk_logits = topk_logits[train_end:]
                # Train on first portion
                inputs = inputs[:train_end]
                masks = masks[:train_end]
                top1_ids = top1_ids[:train_end]
                topk_ids = topk_ids[:train_end]
                topk_logits = topk_logits[:train_end]
                margins = margins[:train_end]
                num_prompts = len(inputs)
                baseline_ppl = self.topk_cache.metadata.get("teacher_ppl", None)

        self.model.eval()
        self.model.zero_grad()
        for p in trainable_params:
            p.requires_grad = True
        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            old_cache = self.model.config.use_cache
            self.model.config.use_cache = False

        for epoch in range(self.epochs):
            print(f"\nEpoch {epoch + 1}/{self.epochs}")
            pbar = tqdm(range(num_prompts), desc="Training LoRA")

            for i in pbar:
                input_ids = inputs[i]
                attention_mask = masks[i]
                t_top1_id = top1_ids[i]
                t_topk_ids = topk_ids[i]
                t_topk_logits = topk_logits[i]
                t_margins = margins[i] if margins is not None else None

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
                student_logits = outputs.logits.float()

                if total_steps <= 1:
                    print(f"  student_logits: min={student_logits.min().item():.4f}, "
                          f"max={student_logits.max().item():.4f}, "
                          f"has_nan={torch.isnan(student_logits).any().item()}",
                          file=sys.stderr)

                loss_ce = compute_ce_loss(
                    student_logits, input_ids, attention_mask, self.ignore_index,
                )
                loss_topk = compute_topk_distill_loss(
                    student_logits, t_topk_ids, t_topk_logits, self.temperature,
                )
                loss_margin = compute_focused_margin_loss(
                    student_logits, t_top1_id, t_topk_logits,
                    self.margin_target, attention_mask,
                    teacher_margins=t_margins,
                    margin_focus=self.margin_focus,
                )

                if total_steps <= 1:
                    print(f"  losses: ce={loss_ce.item():.4f}, "
                          f"topk={loss_topk.item():.6f}, "
                          f"margin={loss_margin.item():.6f}",
                          file=sys.stderr)

                loss = (
                    self.lambda_ce * loss_ce
                    + self.lambda_topk * loss_topk
                    + self.lambda_margin * loss_margin
                )
                loss = loss / self.grad_accum_steps
                loss.backward()

                running_loss += loss.item() * self.grad_accum_steps
                total_steps += 1

                if total_steps % self.grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        trainable_params, self.max_grad_norm,
                    )
                    optimizer.step()
                    optimizer.zero_grad()

                if torch.cuda.is_available():
                    current_vram = torch.cuda.max_memory_allocated()
                    peak_vram = max(peak_vram, current_vram)

                if total_steps % self.log_every == 0:
                    avg_loss = running_loss / self.log_every
                    step_losses.append(avg_loss)
                    pbar.set_postfix({
                        "loss": f"{avg_loss:.4f}",
                        "ce": f"{loss_ce.item():.2f}",
                        "topk": f"{loss_topk.item():.4f}",
                        "margin": f"{loss_margin.item():.4f}",
                    })
                    running_loss = 0.0

                    # Eval at checkpoints
                    if use_eval and total_steps % self.eval_every == 0:
                        self._eval_and_save_best(
                            optimizer, eval_inputs, eval_masks,
                            eval_top1_ids, eval_topk_logits, baseline_ppl,
                            total_steps,
                        )

                if self.max_steps is not None and total_steps >= self.max_steps:
                    break

            if self.max_steps is not None and total_steps >= self.max_steps:
                break

            # Eval at end of epoch
            if use_eval:
                self._eval_and_save_best(
                    optimizer, eval_inputs, eval_masks,
                    eval_top1_ids, eval_topk_logits, baseline_ppl,
                    total_steps,
                )

        # Final optimizer step if gradients remain
        if total_steps % self.grad_accum_steps != 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, self.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()

        self.model.eval()
        final_loss = step_losses[-1] if step_losses else 0.0

        # Save last checkpoint
        self._save_lora_checkpoint("lora_last.pt")

        # Save best checkpoint if eval was used
        if use_eval and self.best_state is not None:
            self._save_lora_state("lora_best.pt", self.best_state)

        stats = {
            "epochs": epoch + 1,
            "steps": total_steps,
            "final_loss": final_loss,
            "peak_vram": peak_vram,
            "lr": self.lr,
            "grad_accum_steps": self.grad_accum_steps,
            "max_grad_norm": self.max_grad_norm,
            "best_step": self.best_step,
            "best_score": self.best_score if self.best_score != -float("inf") else None,
        }
        return stats

    def _eval_and_save_best(self, optimizer, eval_inputs, eval_masks,
                             eval_top1_ids, eval_topk_logits, baseline_ppl,
                             current_step):
        """Evaluate on eval subset, update best checkpoint."""
        self.model.eval()
        result = compute_eval_score(
            self.model, self.tokenizer, eval_inputs, eval_masks,
            eval_top1_ids, eval_topk_logits, baseline_ppl,
            self.margin_focus, self.device,
        )
        score = result["score"]
        print(f"\n  [Eval step={current_step}] cert={result['cert_rate']:.4f} "
              f"ppl_delta={result['ppl_delta']:+.4f} "
              f"flip_rate={result['flip_rate']:.4f} "
              f"score={score:.4f}")

        if score > self.best_score:
            self.best_score = score
            self.best_step = current_step
            # Save best state
            self.best_state = {}
            for name, module in self.model.named_modules():
                if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
                    self.best_state[name] = {
                        "lora_A": module.lora_A.data.cpu().clone(),
                        "lora_B": module.lora_B.data.cpu().clone(),
                        "rank": module.rank,
                        "alpha": module.alpha,
                    }
            print(f"    -> New best checkpoint (score={score:.4f})")

    def _get_lora_state(self):
        """Collect current LoRA state from model."""
        state = {}
        for name, module in self.model.named_modules():
            if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
                state[name] = {
                    "lora_A": module.lora_A.data.cpu().clone(),
                    "lora_B": module.lora_B.data.cpu().clone(),
                    "rank": module.rank,
                    "alpha": module.alpha,
                }
        return state

    def _save_lora_state(self, fname, state):
        """Save LoRA state to file."""
        if self.output_dir is None:
            return
        path = os.path.join(self.output_dir, fname)
        torch.save(state, path)
        print(f"  LoRA state saved to {path}")

    def _save_lora_checkpoint(self, fname):
        """Save current LoRA state as checkpoint."""
        state = self._get_lora_state()
        self._save_lora_state(fname, state)
