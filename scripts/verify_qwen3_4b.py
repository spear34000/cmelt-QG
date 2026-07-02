"""
Qwen3-4B verification: mixed packing + eval cert + generation test.
Conservative setup: max_length=128, 20 eval prompts, no LoRA.
"""
import json, os, sys, time, math
import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cmelt.model_loader import (
    load_model_and_tokenizer, get_teacher_logits,
    get_gpu_name, clear_cuda_cache, reset_peak_memory, get_peak_memory,
)
from cmelt.prompts import load_prompts
from cmelt.lora_search import build_lora_bit_plan
from cmelt.quant import apply_mixed_packing
from cmelt.certificate import direct_decision_cert_rate, wilson_lower_bound
from cmelt.memory import theoretical_fp16_memory

import yaml


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


MAX_LENGTH = 128
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.0
SEED = 42
EVAL_PATH = "data/eval_prompts.jsonl"
NUM_EVAL_PROMPTS = 20


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = "cuda"
    gpu_name = get_gpu_name()
    print(f"GPU: {gpu_name}")
    print(f"PyTorch: {torch.__version__}")

    # === Load model ===
    print("\n" + "=" * 60)
    print("Loading Qwen/Qwen3-4B...")
    print("=" * 60)
    model, tokenizer = load_model_and_tokenizer(
        model_id="Qwen/Qwen3-4B",
        dtype="float16",
        device_map="auto",
        trust_remote_code=True,
        enable_thinking=False,
        max_length=MAX_LENGTH,
    )
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    fp16_mem = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"Model loaded. FP16 memory (params only): {fp16_mem / 1024**2:.0f} MB")

    # === Apply mixed packing ===
    bit_plan = {
        "embed_tokens": 16,
        "lm_head": 16,
        "q_proj": 6,
        "k_proj": 6,
        "v_proj": 4,
        "o_proj": 4,
        "gate_proj": 4,
        "up_proj": 4,
        "down_proj": 4,
    }
    pack_int4_modules = ["v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    print(f"\nMixed packing:")
    print(f"  Int4 pack modules: {pack_int4_modules}")
    print(f"  Bit plan: {bit_plan}")
    apply_mixed_packing(model, bit_plan, pack_int4_modules,
                        group_size=64, int4_group_size=64)

    # Estimate memory after packing
    from cmelt.lora_eval import estimate_mixed_memory
    mixed_mem = estimate_mixed_memory(model)
    print(f"  Mixed memory estimate: {mixed_mem / 1024**2:.0f} MB")
    print(f"  Compression ratio: {fp16_mem / mixed_mem:.2f}x" if mixed_mem > 0 else "")

    # === Collect eval baseline ===
    print(f"\nLoading eval prompts...")
    eval_prompts = load_prompts(EVAL_PATH)
    eval_prompts = eval_prompts[:NUM_EVAL_PROMPTS]
    print(f"  {len(eval_prompts)} eval prompts (max_length={MAX_LENGTH})")

    # First, collect baseline logits from the FP16 model
    # We need to reload the model for baseline (without packing)
    print(f"\nReloading model for FP16 baseline...")
    del model
    clear_cuda_cache()
    torch.cuda.synchronize()

    model_base, _ = load_model_and_tokenizer(
        model_id="Qwen/Qwen3-4B",
        dtype="float16",
        device_map="auto",
        trust_remote_code=True,
        enable_thinking=False,
        max_length=MAX_LENGTH,
    )
    model_base.eval()

    # Collect baseline logits (teacher-forced)
    baseline_top1_ids = []
    baseline_margins = []
    input_ids_list = []
    attention_masks_list = []
    total_valid = 0
    total_loss = 0.0
    total_tokens_ppl = 0

    for i, prompt in enumerate(eval_prompts):
        inputs = tokenizer(
            prompt, return_tensors="pt",
            max_length=MAX_LENGTH, truncation=True, padding=False,
        )
        input_ids = inputs["input_ids"].to(model_base.device)
        attention_mask = inputs["attention_mask"].to(model_base.device)

        logits = get_teacher_logits(model_base, input_ids, attention_mask)
        top_values, top_ids = logits.topk(k=2, dim=-1)

        baseline_top1_ids.append(top_ids[..., 0].cpu())
        baseline_margins.append((top_values[..., 0] - top_values[..., 1]).cpu())
        input_ids_list.append(input_ids.cpu())
        attention_masks_list.append(attention_mask.cpu())

        active = attention_mask.bool()
        total_valid += int(active.sum().item())

        shift_logits = logits[:, :-1, :].contiguous()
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

        clear_cuda_cache()

    baseline_ppl = math.exp(total_loss / total_tokens_ppl) if total_tokens_ppl > 0 else float("inf")
    print(f"  Baseline PPL: {baseline_ppl:.4f}")
    print(f"  Valid tokens: {total_valid}")

    # Free baseline model
    del model_base
    clear_cuda_cache()
    torch.cuda.synchronize()

    # === Evaluate packed model ===
    print(f"\n" + "=" * 60)
    print("Evaluating mixed-packed model...")
    print("=" * 60)

    # Reload and pack again
    model_packed, _ = load_model_and_tokenizer(
        model_id="Qwen/Qwen3-4B",
        dtype="float16",
        device_map="auto",
        trust_remote_code=True,
        enable_thinking=False,
        max_length=MAX_LENGTH,
    )
    model_packed.eval()

    apply_mixed_packing(model_packed, bit_plan, pack_int4_modules,
                        group_size=64, int4_group_size=64)

    reset_peak_memory()
    total_valid_packed = 0
    total_dd_safe = 0
    total_agree = 0
    total_loss_packed = 0.0
    total_tokens_ppl_packed = 0

    for i in range(len(eval_prompts)):
        input_ids = input_ids_list[i].to(model_packed.device)
        attention_mask = attention_masks_list[i].to(model_packed.device)
        baseline_top1 = baseline_top1_ids[i].to(model_packed.device)

        packed_logits = get_teacher_logits(model_packed, input_ids, attention_mask)
        active = attention_mask.bool()
        valid_count = int(active.sum().item())
        total_valid_packed += valid_count

        _, post_margin = direct_decision_cert_rate(packed_logits, baseline_top1)
        post_margin_active = post_margin[active]
        dd_safe = (post_margin_active > 0)
        total_dd_safe += int(dd_safe.sum().item())

        packed_argmax = packed_logits.argmax(dim=-1)
        agree_active = (packed_argmax[active] == baseline_top1[active])
        total_agree += int(agree_active.sum().item())

        shift_logits = packed_logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(
            reduction="sum", ignore_index=tokenizer.pad_token_id,
        )
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        total_loss_packed += loss.item()
        total_tokens_ppl_packed += int(
            (shift_labels != tokenizer.pad_token_id).sum().item()
        )

        del packed_logits

    peak_vram = get_peak_memory()

    dd_rate = total_dd_safe / total_valid_packed if total_valid_packed > 0 else 0.0
    ta_rate = total_agree / total_valid_packed if total_valid_packed > 0 else 0.0
    compressed_ppl = (
        math.exp(total_loss_packed / total_tokens_ppl_packed)
        if total_tokens_ppl_packed > 0 else float("inf")
    )
    ppl_delta = compressed_ppl - baseline_ppl

    dd_wilson = wilson_lower_bound(total_dd_safe, total_valid_packed, z=1.96)
    ta_wilson = wilson_lower_bound(total_agree, total_valid_packed, z=1.96)
    flipped = total_valid_packed - total_dd_safe

    print(f"\n  Direct decision cert rate: {dd_rate:.6f}")
    print(f"  Direct decision Wilson lower: {dd_wilson:.6f}")
    print(f"  Token agreement: {ta_rate:.6f}")
    print(f"  Token agreement Wilson lower: {ta_wilson:.6f}")
    print(f"  Baseline PPL: {baseline_ppl:.4f}")
    print(f"  Compressed PPL: {compressed_ppl:.4f}")
    print(f"  PPL delta: {ppl_delta:+.4f}")
    print(f"  Valid tokens: {total_valid_packed}")
    print(f"  Flipped tokens: {flipped}")
    print(f"  Peak VRAM (evaluation): {peak_vram / 1024**2:.1f} MB")

    # === Generation test ===
    print(f"\n" + "=" * 60)
    print("Generation test (20 prompts, greedy)...")
    print("=" * 60)

    def generate(model, tokenizer, prompts, max_new_tokens=128):
        results = []
        for i, prompt in enumerate(prompts):
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            input_len = inputs.input_ids.shape[1]
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            output_ids = outputs[0][input_len:]
            text = tokenizer.decode(output_ids, skip_special_tokens=True)
            results.append(text)
            print(f"  [{i+1}/{len(prompts)}] generated {len(output_ids)} tokens")
        return results

    t0 = time.time()
    packed_outputs = generate(model_packed, tokenizer, eval_prompts, MAX_NEW_TOKENS)
    pack_time = time.time() - t0

    # Reload baseline for generation comparison
    print(f"\nReloading baseline for generation comparison...")
    # Instead of reloading, let's use the cached loaded baseline outputs from the packed model's generation
    # But we need baseline outputs. Since we freed the baseline model, let's reload.
    # Actually, we should generate with baseline first, then packed.
    # Let's restart: generate baseline, then packed.
    print("Restarting generation with baseline first, then packed...")

    del model_packed
    clear_cuda_cache()
    torch.cuda.synchronize()

    # Baseline generation
    model_base2, _ = load_model_and_tokenizer(
        model_id="Qwen/Qwen3-4B",
        dtype="float16",
        device_map="auto",
        trust_remote_code=True,
        enable_thinking=False,
        max_length=MAX_LENGTH,
    )
    model_base2.eval()

    t0 = time.time()
    base_outputs = generate(model_base2, tokenizer, eval_prompts, MAX_NEW_TOKENS)
    base_time = time.time() - t0

    del model_base2
    clear_cuda_cache()
    torch.cuda.synchronize()

    # Packed generation
    model_packed2, _ = load_model_and_tokenizer(
        model_id="Qwen/Qwen3-4B",
        dtype="float16",
        device_map="auto",
        trust_remote_code=True,
        enable_thinking=False,
        max_length=MAX_LENGTH,
    )
    model_packed2.eval()
    apply_mixed_packing(model_packed2, bit_plan, pack_int4_modules,
                        group_size=64, int4_group_size=64)

    t0 = time.time()
    packed_outputs2 = generate(model_packed2, tokenizer, eval_prompts, MAX_NEW_TOKENS)
    pack_time2 = time.time() - t0

    del model_packed2
    clear_cuda_cache()

    # === Comparison ===
    print(f"\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)

    identical = 0
    total_tokens_base = 0
    total_tokens_packed = 0
    matching_tokens = 0
    first5_match = 0
    first20_match = 0

    for i, prompt in enumerate(eval_prompts):
        b_text = base_outputs[i].strip()
        p_text = packed_outputs2[i].strip()
        is_identical = b_text == p_text
        if is_identical:
            identical += 1

        b_tokens = tokenizer.tokenize(b_text) if b_text else []
        p_tokens = tokenizer.tokenize(p_text) if p_text else []
        total_tokens_base += len(b_tokens)
        total_tokens_packed += len(p_tokens)
        min_len = min(len(b_tokens), len(p_tokens))
        for j in range(min_len):
            if b_tokens[j] == p_tokens[j]:
                matching_tokens += 1

        b_words = b_text.split()
        p_words = p_text.split()
        if b_words[:5] == p_words[:5]:
            first5_match += 1
        if b_words[:20] == p_words[:20]:
            first20_match += 1

        status = "IDENTICAL" if is_identical else "DIFFERENT"
        print(f"\n--- Prompt {i+1}: {status} ---")
        print(f"  Prompt: {prompt[:80]}...")
        print(f"  Baseline: {b_text[:120]}..." if len(b_text) > 120 else f"  Baseline: {b_text}")
        print(f"  Packed:   {p_text[:120]}..." if len(p_text) > 120 else f"  Packed:   {p_text}")

    token_agree = matching_tokens / max(total_tokens_base, 1)
    prompt_agree = identical / len(eval_prompts)
    print()
    print(f"Prompt agreement (identical): {identical}/{len(eval_prompts)} = {prompt_agree:.2%}")
    print(f"Token-level agreement: {matching_tokens}/{max(total_tokens_base, total_tokens_packed)} = {token_agree:.2%}")
    print(f"First 5 word agreement: {first5_match}/{len(eval_prompts)} = {first5_match/len(eval_prompts):.2%}")
    print(f"First 20 word agreement: {first20_match}/{len(eval_prompts)} = {first20_match/len(eval_prompts):.2%}")
    print(f"Baseline generation: {base_time:.1f}s")
    print(f"Mixed-packed generation: {pack_time2:.1f}s")
    print(f"Speed ratio: {pack_time2/base_time:.2f}x")

    # === Summary ===
    print(f"\n" + "=" * 60)
    print("Qwen3-4B VERIFICATION SUMMARY")
    print("=" * 60)
    print(f"Eval cert: {dd_rate:.6f}")
    print(f"Eval flips: {flipped}")
    print(f"PPL delta: {ppl_delta:+.4f}")
    print(f"Generation identical: {identical}/{len(eval_prompts)}")
    print(f"Token agreement: {token_agree:.2%}")
    print(f"Memory (theoretical): {fp16_mem/1024**2:.0f} MB -> {mixed_mem/1024**2:.0f} MB ({fp16_mem/mixed_mem:.2f}x)" if mixed_mem > 0 else "")
    print(f"Peak VRAM (eval forward): {peak_vram/1024**2:.1f} MB")
    print(f"Speed ratio: {pack_time2/base_time:.2f}x")


if __name__ == "__main__":
    main()
