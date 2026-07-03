"""
Phase 8: Qwen3-4B AWQ E torch_int8pack Generation + Certificate Evaluation

1. Generation eval: FP16 vs AWQ torch_int8pack vs AWQ torch_dequant (20 prompts)
2. Certificate eval: torch_int8pack on 60 prompts
Works without any LoRA or LoRA.
"""
import json, os, sys, time, math, re
import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cmelt.model_loader import (
    load_model_and_tokenizer, get_gpu_name, clear_cuda_cache,
    reset_peak_memory, get_peak_memory, get_teacher_logits,
)
from cmelt.prompts import load_prompts
from cmelt.certificate import direct_decision_cert_rate, wilson_lower_bound
from cmelt.activation_stats import load_activation_stats
from cmelt.awq_quant import apply_awq_packing
from cmelt.memory import theoretical_fp16_memory
import yaml

SEED = 42
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.0

EVAL_PROMPTS_PATH = "data/eval_prompts_long.jsonl"
CALIB_LONG_PATH = "data/calib_prompts_long.jsonl"
CONFIG_PHASE7 = "configs/phase6/qwen3_4b_awq_E.yaml"
CONFIG_PHASE8 = "configs/phase8/qwen3_4b_awq_E_torch_int8pack.yaml"
OUTPUT_DIR = "outputs/phase8"

os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def generate(model, tokenizer, prompts, max_new_tokens=128, temperature=0.0,
             invalidate_between=False, device="cuda"):
    results = []
    for i, prompt in enumerate(prompts):
        if invalidate_between:
            model.apply(
                lambda m: m.invalidate_cache() if hasattr(m, 'invalidate_cache') else None
            )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        input_len = inputs.input_ids.shape[1]
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=(temperature > 0),
                pad_token_id=tokenizer.eos_token_id,
            )
        output_ids = outputs[0][input_len:]
        text = tokenizer.decode(output_ids, skip_special_tokens=True)
        results.append(text)
        print(f"  [{i+1}/{len(prompts)}] generated {len(output_ids)} tokens")
    return results

def compare_generations(base_texts, comp_texts, tokenizer):
    identical = 0
    matching_tokens = 0
    total_tokens = 0
    first20_matches = 0
    total_first20 = 0
    for i, (b, c) in enumerate(zip(base_texts, comp_texts)):
        bs, cs = b.strip(), c.strip()
        if bs == cs:
            identical += 1
        b_toks = tokenizer.tokenize(bs) if bs else []
        c_toks = tokenizer.tokenize(cs) if cs else []
        min_len = min(len(b_toks), len(c_toks))
        for j in range(min_len):
            if b_toks[j] == c_toks[j]:
                matching_tokens += 1
        total_tokens += min_len
        f20 = min(20, min_len)
        for j in range(f20):
            if b_toks[j] == c_toks[j]:
                first20_matches += 1
        total_first20 += f20
        status = "IDENTICAL" if bs == cs else "DIFFERENT"
        print(f"\n--- Prompt {i+1}: {status} ---")
        print(f"  Baseline: {bs[:100]}...")
        print(f"  Compressed: {cs[:100]}...")
    return {
        "identical_count": identical,
        "prompt_count": len(base_texts),
        "identical_rate": identical / len(base_texts) if base_texts else 0,
        "token_agreement": matching_tokens / max(total_tokens, 1),
        "first20_agreement": first20_matches / max(total_first20, 1),
        "matching_tokens": matching_tokens,
        "total_tokens": total_tokens,
    }

def run_generation_eval():
    print("=" * 70)
    print("PHASE 8a: Generation Evaluation — FP16 vs torch_dequant vs torch_int8pack")
    print("=" * 70)

    config_deq = load_config(CONFIG_PHASE7)
    config_i8p = load_config(CONFIG_PHASE8)
    model_cfg = config_i8p.get("model", {})
    quant_cfg = config_i8p.get("quant", {})
    awq_cfg = config_i8p.get("awq", {})
    runtime_cfg = config_i8p.get("runtime", {})
    max_length = runtime_cfg.get("max_length", 512)
    device = runtime_cfg.get("device", "cuda")

    prompts = load_prompts(EVAL_PROMPTS_PATH)[:20]
    print(f"\nLoaded {len(prompts)} eval prompts.")

    # ── Step 1: FP16 Baseline ──
    print("\n" + "-" * 50)
    print("STEP 1: FP16 BASELINE")
    print("-" * 50)
    model_base, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map="cuda",
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model_base.eval()
    fp16_mem = theoretical_fp16_memory(model_base)
    base_alloc = torch.cuda.memory_allocated()
    print(f"  FP16 memory: {fp16_mem / 1024**2:.1f} MB (allocated: {base_alloc/1024**2:.0f} MB)")

    t0 = time.time()
    base_outputs = generate(model_base, tokenizer, prompts, MAX_NEW_TOKENS, TEMPERATURE)
    base_time = time.time() - t0
    base_peak = torch.cuda.max_memory_allocated()
    print(f"  FP16: {base_time:.1f}s, peak VRAM: {base_peak / 1024**2:.0f} MB")
    del model_base
    clear_cuda_cache()

    # ── Step 2: torch_dequant (Phase 7 backend) ──
    print("\n" + "-" * 50)
    print("STEP 2: AWQ torch_dequant GENERATION")
    print("-" * 50)
    stats = load_activation_stats(os.path.join("outputs", "phase6"), prefix="activation_stats")
    print(f"  Loaded stats for {len(stats)} modules.")

    torch.cuda.reset_peak_memory_stats()
    model_dq, _ = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map="cuda",
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model_dq.eval()

    replaced_dq = apply_awq_packing(
        model_dq, stats, bits=8, group_size=32,
        symmetric=False, alpha=0.60,
        module_alpha={"o_proj": 0.70, "down_proj": 0.70},
        backend="torch_dequant",
    )
    print(f"  Replaced {len(replaced_dq)} modules (torch_dequant).")

    dq_alloc = torch.cuda.memory_allocated()
    print(f"  After AWQ packing: {dq_alloc/1024**2:.0f} MB")
    t0 = time.time()
    dq_outputs = generate(model_dq, tokenizer, prompts, MAX_NEW_TOKENS, TEMPERATURE,
                          invalidate_between=True, device=device)
    dq_time = time.time() - t0
    dq_peak = torch.cuda.max_memory_allocated()
    print(f"  torch_dequant: {dq_time:.1f}s, peak VRAM: {dq_peak / 1024**2:.0f} MB")

    del model_dq
    clear_cuda_cache()

    # ── Step 3: torch_int8pack (Phase 8 backend) ──
    print("\n" + "-" * 50)
    print("STEP 3: AWQ torch_int8pack GENERATION")
    print("-" * 50)
    torch.cuda.reset_peak_memory_stats()
    model_i8p, _ = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map="cuda",
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model_i8p.eval()

    replaced_i8p = apply_awq_packing(
        model_i8p, stats, bits=8, group_size=32,
        symmetric=False, alpha=0.60,
        module_alpha={"o_proj": 0.70, "down_proj": 0.70},
        backend="torch_int8pack",
    )
    print(f"  Replaced {len(replaced_i8p)} modules (torch_int8pack).")

    i8p_alloc = torch.cuda.memory_allocated()
    print(f"  After AWQ packing: {i8p_alloc/1024**2:.0f} MB")
    # torch_int8pack only: PYTORCH_NO_CUDA_MEMORY_CACHING to avoid allocator thrashing
    os.environ["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
    torch.cuda.empty_cache()
    t0 = time.time()
    i8p_outputs = generate(model_i8p, tokenizer, prompts, MAX_NEW_TOKENS, TEMPERATURE,
                           invalidate_between=True, device=device)
    i8p_time = time.time() - t0
    i8p_peak = torch.cuda.max_memory_allocated()
    print(f"  torch_int8pack: {i8p_time:.1f}s, peak VRAM: {i8p_peak / 1024**2:.0f} MB")

    del model_i8p
    clear_cuda_cache()

    # ── Compare ──
    print("\n" + "=" * 50)
    print("COMPARISON RESULTS")
    print("=" * 50)

    gen_fp16_vs_dq = compare_generations(base_outputs, dq_outputs, tokenizer)
    gen_fp16_vs_i8p = compare_generations(base_outputs, i8p_outputs, tokenizer)
    gen_dq_vs_i8p = compare_generations(dq_outputs, i8p_outputs, tokenizer)

    results = {
        "num_prompts": len(prompts),
        "fp16": {
            "time_s": base_time,
            "peak_vram_mb": base_peak / 1024**2,
            "memory_mb": fp16_mem / 1024**2,
        },
        "torch_dequant": {
            "identical_rate": gen_fp16_vs_dq["identical_rate"],
            "token_agreement": gen_fp16_vs_dq["token_agreement"],
            "first20_agreement": gen_fp16_vs_dq["first20_agreement"],
            "identical_count": gen_fp16_vs_dq["identical_count"],
            "time_s": dq_time,
            "peak_vram_mb": dq_peak / 1024**2,
            "speed_ratio_vs_fp16": dq_time / base_time if base_time > 0 else float("inf"),
        },
        "torch_int8pack": {
            "identical_rate": gen_fp16_vs_i8p["identical_rate"],
            "token_agreement": gen_fp16_vs_i8p["token_agreement"],
            "first20_agreement": gen_fp16_vs_i8p["first20_agreement"],
            "identical_count": gen_fp16_vs_i8p["identical_count"],
            "time_s": i8p_time,
            "peak_vram_mb": i8p_peak / 1024**2,
            "speed_ratio_vs_fp16": i8p_time / base_time if base_time > 0 else float("inf"),
        },
        "dequant_vs_int8pack": {
            "identical_rate": gen_dq_vs_i8p["identical_rate"],
            "token_agreement": gen_dq_vs_i8p["token_agreement"],
            "identical_count": gen_dq_vs_i8p["identical_count"],
        },
    }

    print(f"\n{'='*60}")
    print(f"  FP16 vs torch_dequant:")
    print(f"    Identical: {gen_fp16_vs_dq['identical_count']}/{gen_fp16_vs_dq['prompt_count']} = {gen_fp16_vs_dq['identical_rate']:.2%}")
    print(f"    Token agreement: {gen_fp16_vs_dq['token_agreement']:.2%}")
    print(f"    Speed ratio: {dq_time/base_time:.2f}x")
    print(f"    Peak VRAM: {dq_peak/1024**2:.0f} MB")
    print(f"\n  FP16 vs torch_int8pack:")
    print(f"    Identical: {gen_fp16_vs_i8p['identical_count']}/{gen_fp16_vs_i8p['prompt_count']} = {gen_fp16_vs_i8p['identical_rate']:.2%}")
    print(f"    Token agreement: {gen_fp16_vs_i8p['token_agreement']:.2%}")
    print(f"    Speed ratio: {i8p_time/base_time:.2f}x")
    print(f"    Peak VRAM: {i8p_peak/1024**2:.0f} MB")
    print(f"\n  torch_dequant vs torch_int8pack:")
    print(f"    Identical: {gen_dq_vs_i8p['identical_count']}/{gen_dq_vs_i8p['prompt_count']} = {gen_dq_vs_i8p['identical_rate']:.2%}")
    print(f"    Token agreement: {gen_dq_vs_i8p['token_agreement']:.2%}")
    print(f"{'='*60}")

    # Save outputs
    for label, outputs in [("baseline", base_outputs), ("dequant", dq_outputs), ("int8pack", i8p_outputs)]:
        with open(os.path.join(OUTPUT_DIR, f"gen_{label}_outputs.txt"), "w") as f:
            for i, (p, o) in enumerate(zip(prompts, outputs)):
                f.write(f"=== Prompt {i+1} ===\n{p}\n--- Output ---\n{o}\n\n")

    with open(os.path.join(OUTPUT_DIR, "generation_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {OUTPUT_DIR}/generation_results.json")

    return results, gen_fp16_vs_dq, gen_fp16_vs_i8p, gen_dq_vs_i8p


def _token_category(token_str: str) -> str:
    if not token_str:
        return "empty"
    if re.match(r'^[a-zA-Z]{2,}$', token_str):
        return "English"
    if re.match(r'^[a-zA-Z]$', token_str):
        return "single_letter"
    if re.match(r'^[0-9]+$', token_str):
        return "number"
    if re.match(r'^[0-9.]+$', token_str):
        return "numeric"
    if re.match(r'^[^\w\s]$', token_str) or token_str in ('.', ',', '!', '?', ':', ';', '"', "'", '(', ')', '[', ']', '{', '}', '-', '_'):
        return "punctuation"
    if re.match(r'^[가-힣]+$', token_str):
        return "Korean"
    if re.match(r'^[가-힣 ]+$', token_str):
        return "Korean_phrase"
    if re.match(r'^[\u4e00-\u9fff]+$', token_str):
        return "Chinese"
    if token_str.startswith(' '):
        inner = _token_category(token_str.strip())
        return f"space_prefix_{inner}" if inner != 'empty' else "space"
    return "other"


def run_certificate_eval():
    print("\n" + "=" * 70)
    print("PHASE 8b: Certificate Evaluation — Qwen3-4B AWQ torch_int8pack")
    print("=" * 70)

    config = load_config(CONFIG_PHASE8)
    model_cfg = config.get("model", {})
    quant_cfg = config.get("quant", {})
    awq_cfg = config.get("awq", {})
    runtime_cfg = config.get("runtime", {})
    max_length = runtime_cfg.get("max_length", 512)
    device = runtime_cfg.get("device", "cuda")

    stats = load_activation_stats(os.path.join("outputs", "phase6"), prefix="activation_stats")
    print(f"  Loaded activation stats for {len(stats)} modules.")

    calib_prompts = load_prompts(CALIB_LONG_PATH)
    heldout_prompts = calib_prompts[40:]
    calib_prompts = calib_prompts[:40]
    print(f"\n  Calibration prompts: {len(calib_prompts)}")
    print(f"  Heldout prompts: {len(heldout_prompts)}")

    # ── Collect Baseline ──
    print("\n" + "-" * 50)
    print("Collecting FP16 baseline...")
    print("-" * 50)

    reset_peak_memory()
    model_base, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map="cuda",
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model_base.eval()
    fp16_mem = theoretical_fp16_memory(model_base)

    all_prompts = calib_prompts + heldout_prompts
    all_input_ids = []
    all_attention_masks = []
    all_baseline_logits = []

    for i, prompt in enumerate(all_prompts):
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length, padding=True)
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        with torch.no_grad():
            outputs = model_base(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits.float().cpu()
        all_input_ids.append(input_ids.cpu())
        all_attention_masks.append(attention_mask.cpu())
        all_baseline_logits.append(logits)
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(all_prompts)}] collected")
            clear_cuda_cache()

    baseline_peak = get_peak_memory()
    print(f"  Baseline collected: {len(all_prompts)} prompts, peak VRAM: {baseline_peak/1024**2:.1f} MB")

    # Baseline PPL
    total_loss = 0.0
    total_tokens = 0
    for i in range(len(calib_prompts)):
        logits = all_baseline_logits[i]
        input_ids = all_input_ids[i]
        attention_mask = all_attention_masks[i]
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(reduction="sum", ignore_index=tokenizer.pad_token_id)
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        total_loss += loss.item()
        total_tokens += int((shift_labels != tokenizer.pad_token_id).sum().item())
    baseline_ppl = math.exp(total_loss / total_tokens) if total_tokens > 0 else float("inf")
    print(f"  Baseline PPL: {baseline_ppl:.4f} ({total_tokens} tokens)")

    del model_base
    clear_cuda_cache()

    # ── AWQ torch_int8pack Forward ──
    print("\n" + "-" * 50)
    print("Running AWQ torch_int8pack forward...")
    print("-" * 50)

    reset_peak_memory()
    model_comp, tokenizer2 = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map="cuda",
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model_comp.eval()

    replaced = apply_awq_packing(
        model_comp, stats, bits=8, group_size=32,
        symmetric=False, alpha=0.60,
        module_alpha={"o_proj": 0.70, "down_proj": 0.70},
        backend="torch_int8pack",
    )
    print(f"  Replaced {len(replaced)} modules.")

    total_dd_safe = 0
    total_valid = 0
    total_agree = 0
    total_loss_comp = 0.0
    total_ppl_tokens = 0
    flipped_categories = []
    modules_replaced = len(replaced)

    for i in range(len(all_prompts)):
        input_ids = all_input_ids[i].to(device)
        attention_mask = all_attention_masks[i].to(device)
        baseline_logits = all_baseline_logits[i].to(device)

        with torch.no_grad():
            outputs = model_comp(input_ids=input_ids, attention_mask=attention_mask)
        compressed_logits = outputs.logits.float()

        active = attention_mask.bool()
        valid_count = int(active.sum().item())
        total_valid += valid_count

        baseline_top1 = baseline_logits.argmax(dim=-1)
        _, post_margin = direct_decision_cert_rate(compressed_logits, baseline_top1)
        dd_safe = (post_margin[active] > 0)
        total_dd_safe += int(dd_safe.sum().item())

        comp_argmax = compressed_logits.argmax(dim=-1)
        agree = (comp_argmax[active] == baseline_top1[active])
        total_agree += int(agree.sum().item())

        flipped_mask = ~dd_safe
        if flipped_mask.any():
            for pos in torch.where(flipped_mask)[0]:
                tok_id = int(baseline_top1[0, pos].item())
                tok_str = tokenizer2.decode([tok_id])
                cat = _token_category(tok_str)
                flipped_categories.append({
                    "prompt_index": i, "position": int(pos),
                    "token_id": tok_id, "token_str": tok_str,
                    "category": cat, "is_calib": i < len(calib_prompts),
                })

        shift_logits = compressed_logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(reduction="sum", ignore_index=tokenizer2.pad_token_id)
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        total_loss_comp += loss.item()
        total_ppl_tokens += int((shift_labels != tokenizer2.pad_token_id).sum().item())

        del outputs, compressed_logits
        model_comp.apply(lambda m: m.invalidate_cache() if hasattr(m, 'invalidate_cache') else None)
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(all_prompts)}] processed")
            clear_cuda_cache()

    comp_peak = get_peak_memory()
    dd_rate = total_dd_safe / total_valid if total_valid > 0 else 0.0
    ta_rate = total_agree / total_valid if total_valid > 0 else 0.0
    compressed_ppl = math.exp(total_loss_comp / total_ppl_tokens) if total_ppl_tokens > 0 else float("inf")
    ppl_delta = compressed_ppl - baseline_ppl

    cat_counts = {}
    for fc in flipped_categories:
        c = fc["category"]
        cat_counts[c] = cat_counts.get(c, 0) + 1

    cert_results = {
        "num_prompts_total": len(all_prompts),
        "num_calib_prompts": len(calib_prompts),
        "num_heldout_prompts": len(heldout_prompts),
        "valid_tokens": total_valid,
        "baseline_ppl": baseline_ppl,
        "compressed_ppl": compressed_ppl,
        "ppl_delta": ppl_delta,
        "cert_rate": dd_rate,
        "wilson_lower": wilson_lower_bound(total_dd_safe, total_valid, z=1.96),
        "token_agreement": ta_rate,
        "flipped_tokens": total_valid - total_dd_safe,
        "flipped_categories": cat_counts,
        "num_flipped_calib": sum(1 for fc in flipped_categories if fc["is_calib"]),
        "num_flipped_heldout": sum(1 for fc in flipped_categories if not fc["is_calib"]),
        "compressed_peak_vram_mb": comp_peak / 1024**2,
        "fp16_memory_mb": fp16_mem / 1024**2,
        "modules_replaced": modules_replaced,
        "memory_ratio_vs_fp16": (comp_peak / 1024**2) / (fp16_mem / 1024**2) if fp16_mem > 0 else 0,
    }

    print(f"\n  Valid tokens: {total_valid}")
    print(f"  Cert rate: {dd_rate:.6f}")
    print(f"  Wilson lower 95%: {wilson_lower_bound(total_dd_safe, total_valid, z=1.96):.6f}")
    print(f"  Token agreement: {ta_rate:.6f}")
    print(f"  Baseline PPL: {baseline_ppl:.4f}")
    print(f"  Compressed PPL: {compressed_ppl:.4f}")
    print(f"  PPL delta: {ppl_delta:.4f}")
    print(f"  Flipped tokens: {total_valid - total_dd_safe} / {total_valid}")
    print(f"  Flipped categories: {cat_counts}")
    print(f"  Peak VRAM (compressed): {comp_peak/1024**2:.1f} MB")
    print(f"  FP16 memory: {fp16_mem/1024**2:.1f} MB")
    print(f"  Memory ratio vs FP16: {cert_results['memory_ratio_vs_fp16']:.2f}x")
    print(f"  Modules replaced: {modules_replaced}")

    with open(os.path.join(OUTPUT_DIR, "certificate_results.json"), "w", encoding="utf-8") as f:
        json.dump(cert_results, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "flipped_token_details.json"), "w", encoding="utf-8") as f:
        json.dump(flipped_categories, f, indent=2)

    del model_comp
    clear_cuda_cache()

    return cert_results


if __name__ == "__main__":
    print(f"\nPhase 8: Qwen3-4B AWQ E torch_int8pack Evaluation")
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"Torch: {torch.__version__}")
    print(f"Transformers: ...")

    # 8a: Generation eval (FP16 vs dequant vs int8pack)
    gen_results, gen_dq, gen_i8p, gen_dq_vs_i8p = run_generation_eval()
    clear_cuda_cache()

    # Save combined
    combined = {
        "generation": gen_results,
        "certificate": os.path.join(OUTPUT_DIR, "certificate_results.json"),
    }
    with open(os.path.join(OUTPUT_DIR, "phase8_combined_results.json"), "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, default=str)

    # Final summary
    print("\n" + "=" * 70)
    print("PHASE 8 GENERATION FINAL SUMMARY")
    print("=" * 70)
    print(f"\n  FP16 vs torch_dequant:")
    print(f"    Identical: {gen_dq['identical_count']}/{gen_dq['prompt_count']} = {gen_dq['identical_rate']:.2%}")
    print(f"    Token agreement: {gen_dq['token_agreement']:.2%}")
    print(f"    Speed ratio: {gen_results['torch_dequant']['speed_ratio_vs_fp16']:.2f}x")
    print(f"    Peak VRAM: {gen_results['torch_dequant']['peak_vram_mb']:.0f} MB")
    print(f"\n  FP16 vs torch_int8pack:")
    print(f"    Identical: {gen_i8p['identical_count']}/{gen_i8p['prompt_count']} = {gen_i8p['identical_rate']:.2%}")
    print(f"    Token agreement: {gen_i8p['token_agreement']:.2%}")
    print(f"    Speed ratio: {gen_results['torch_int8pack']['speed_ratio_vs_fp16']:.2f}x")
    print(f"    Peak VRAM: {gen_results['torch_int8pack']['peak_vram_mb']:.0f} MB")
    print(f"\n  Dequant vs int8pack:")
    print(f"    Identical: {gen_dq_vs_i8p['identical_count']}/{gen_dq_vs_i8p['prompt_count']} = {gen_dq_vs_i8p['identical_rate']:.2%}")
    print(f"    Token agreement: {gen_dq_vs_i8p['token_agreement']:.2%}")

    print(f"\n  Results saved to {OUTPUT_DIR}/")
