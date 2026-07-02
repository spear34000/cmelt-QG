"""
Phase 7: Qwen3-4B AWQ E Generation + Certificate Evaluation

1. Generation eval: FP16 baseline vs AWQ compressed (20 prompts)
2. Larger certificate eval: 60 prompts heldout
3. VRAM analysis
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
from cmelt.logits import BaselineCache
from cmelt.certificate import direct_decision_cert_rate, wilson_lower_bound
from cmelt.activation_stats import load_activation_stats
from cmelt.awq_quant import apply_awq_packing, verify_awq_model
from cmelt.memory import theoretical_fp16_memory
import yaml

SEED = 42
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.0

EVAL_PROMPTS_PATH = "data/eval_prompts_long.jsonl"
CALIB_LONG_PATH = "data/calib_prompts_long.jsonl"
CONFIG_PATH = "configs/phase6/qwen3_4b_awq_E.yaml"
OUTPUT_DIR = "outputs/phase7"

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
    total_base_tokens = 0
    total_comp_tokens = 0
    matching_tokens = 0
    first20_matches = 0
    total_first20 = 0

    for i, (b, c) in enumerate(zip(base_texts, comp_texts)):
        bs, cs = b.strip(), c.strip()
        if bs == cs:
            identical += 1

        b_toks = tokenizer.tokenize(bs) if bs else []
        c_toks = tokenizer.tokenize(cs) if cs else []
        total_base_tokens += len(b_toks)
        total_comp_tokens += len(c_toks)
        min_len = min(len(b_toks), len(c_toks))
        for j in range(min_len):
            if b_toks[j] == c_toks[j]:
                matching_tokens += 1

        f20 = min(20, min_len)
        for j in range(f20):
            if b_toks[j] == c_toks[j]:
                first20_matches += 1
        total_first20 += f20

        status = "IDENTICAL" if bs == cs else "DIFFERENT"
        print(f"\n--- Prompt {i+1}: {status} ---")
        print(f"  Baseline: {bs[:100]}...")
        print(f"  Compressed: {cs[:100]}...")

    prompt_agree = identical / len(base_texts)
    token_agree = matching_tokens / max(total_base_tokens, 1)
    first20_agree = first20_matches / max(total_first20, 1)
    return {
        "identical_count": identical,
        "prompt_count": len(base_texts),
        "identical_rate": prompt_agree,
        "token_agreement": token_agree,
        "first20_agreement": first20_agree,
        "total_base_tokens": total_base_tokens,
        "total_comp_tokens": total_comp_tokens,
        "matching_tokens": matching_tokens,
    }

def run_generation_eval():
    print("=" * 70)
    print("PHASE 7a: Generation Evaluation — Qwen3-4B FP16 vs AWQ E")
    print("=" * 70)

    config = load_config(CONFIG_PATH)
    model_cfg = config.get("model", {})
    quant_cfg = config.get("quant", {})
    awq_cfg = config.get("awq", {})
    runtime_cfg = config.get("runtime", {})
    max_length = runtime_cfg.get("max_length", 256)
    device = runtime_cfg.get("device", "cuda")

    prompts = load_prompts(EVAL_PROMPTS_PATH)
    print(f"\nLoaded {len(prompts)} eval prompts.")

    # ── Step 1: FP16 Baseline Generation ──
    print("\n" + "-" * 50)
    print("STEP 1: FP16 BASELINE GENERATION")
    print("-" * 50)
    reset_peak_memory()
    model_base, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "cuda"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model_base.eval()
    fp16_mem = theoretical_fp16_memory(model_base)
    print(f"  FP16 theoretical memory: {fp16_mem / 1024**2:.1f} MB")

    t0 = time.time()
    base_outputs = generate(model_base, tokenizer, prompts, MAX_NEW_TOKENS, TEMPERATURE)
    base_time = time.time() - t0
    fp16_peak = get_peak_memory()
    print(f"  FP16 generation: {base_time:.1f}s, peak VRAM: {fp16_peak / 1024**2:.1f} MB")

    # Save baseline outputs
    with open(os.path.join(OUTPUT_DIR, "baseline_outputs.txt"), "w", encoding="utf-8") as f:
        for i, (p, o) in enumerate(zip(prompts, base_outputs)):
            f.write(f"=== Prompt {i+1} ===\n{p}\n--- Output ---\n{o}\n\n")

    # Free baseline
    del model_base
    clear_cuda_cache()
    print("  Baseline model freed.")

    # ── Step 2: AWQ Compressed Generation ──
    print("\n" + "-" * 50)
    print("STEP 2: AWQ COMPRESSED GENERATION")
    print("-" * 50)

    stats = load_activation_stats(os.path.join("outputs", "phase6"), prefix="activation_stats")
    print(f"  Loaded activation stats for {len(stats)} modules.")

    reset_peak_memory()
    model_comp, tokenizer2 = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "cuda"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model_comp.eval()

    bits = quant_cfg.get("bits", 8)
    group_size = quant_cfg.get("group_size", 32)
    symmetric = quant_cfg.get("symmetric", False)
    alpha = awq_cfg.get("alpha", 0.5)
    module_alpha = awq_cfg.get("module_alpha", None)

    backend = quant_cfg.get("backend", "torch_dequant")
    ma_str = f", module_alpha={module_alpha}" if module_alpha else ""
    print(f"  Applying AWQ scaling (alpha={alpha}, gs={group_size}{ma_str})...")
    replaced = apply_awq_packing(
        model_comp, stats, bits=bits, group_size=group_size,
        symmetric=symmetric, alpha=alpha, module_alpha=module_alpha,
        backend=backend,
    )
    print(f"  Replaced {len(replaced)} modules.")

    reset_peak_memory()
    t0 = time.time()
    comp_outputs = generate(model_comp, tokenizer2, prompts, MAX_NEW_TOKENS, TEMPERATURE,
                            invalidate_between=True)
    comp_time = time.time() - t0
    comp_peak = get_peak_memory()
    print(f"  AWQ generation: {comp_time:.1f}s, peak VRAM: {comp_peak / 1024**2:.1f} MB")

    # Save compressed outputs
    with open(os.path.join(OUTPUT_DIR, "compressed_outputs.txt"), "w", encoding="utf-8") as f:
        for i, (p, o) in enumerate(zip(prompts, comp_outputs)):
            f.write(f"=== Prompt {i+1} ===\n{p}\n--- Output ---\n{o}\n\n")

    # ── Step 3: Compare ──
    print("\n" + "-" * 50)
    print("STEP 3: COMPARISON")
    print("-" * 50)
    gen_metrics = compare_generations(base_outputs, comp_outputs, tokenizer2)

    gen_results = {
        "identical_count": gen_metrics["identical_count"],
        "prompt_count": gen_metrics["prompt_count"],
        "identical_rate": gen_metrics["identical_rate"],
        "token_agreement": gen_metrics["token_agreement"],
        "first20_agreement": gen_metrics["first20_agreement"],
        "fp16_time_s": base_time,
        "compressed_time_s": comp_time,
        "speed_ratio": comp_time / base_time if base_time > 0 else float("inf"),
        "fp16_peak_vram_mb": fp16_peak / 1024**2,
        "compressed_peak_vram_mb": comp_peak / 1024**2,
        "fp16_memory_mb": fp16_mem / 1024**2,
    }

    print(f"\n  Identical generation: {gen_metrics['identical_count']}/{gen_metrics['prompt_count']} = {gen_metrics['identical_rate']:.2%}")
    print(f"  Token agreement: {gen_metrics['token_agreement']:.2%}")
    print(f"  First 20 token agreement: {gen_metrics['first20_agreement']:.2%}")
    print(f"  FP16: {base_time:.1f}s (peak VRAM: {fp16_peak/1024**2:.1f} MB)")
    print(f"  AWQ:  {comp_time:.1f}s (peak VRAM: {comp_peak/1024**2:.1f} MB)")
    print(f"  Speed ratio: {comp_time / base_time:.2f}x")

    # Save gen results
    with open(os.path.join(OUTPUT_DIR, "generation_results.json"), "w", encoding="utf-8") as f:
        json.dump(gen_results, f, indent=2, ensure_ascii=False)

    del model_comp
    clear_cuda_cache()

    return gen_results


def run_certificate_eval():
    print("\n" + "=" * 70)
    print("PHASE 7b: Larger Certificate Evaluation — Qwen3-4B AWQ E")
    print("=" * 70)

    config = load_config(CONFIG_PATH)
    model_cfg = config.get("model", {})
    quant_cfg = config.get("quant", {})
    awq_cfg = config.get("awq", {})
    runtime_cfg = config.get("runtime", {})
    max_length = runtime_cfg.get("max_length", 256)
    device = runtime_cfg.get("device", "cuda")

    stats = load_activation_stats(os.path.join("outputs", "phase6"), prefix="activation_stats")
    print(f"  Loaded activation stats for {len(stats)} modules.")

    # Load 60 long calib prompts for heldout eval
    calib_prompts = load_prompts(CALIB_LONG_PATH)
    # Use first 40 prompts for baseline collection (keep 20 as real heldout)
    heldout_prompts = calib_prompts[40:]  # 20 prompts heldout
    calib_prompts = calib_prompts[:40]    # 40 prompts for collective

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
        device_map="cuda",  # must be cuda for teacher-forced forward
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model_base.eval()
    fp16_mem = theoretical_fp16_memory(model_base)

    # Use teacher-forced forward on ALL prompts (calib + heldout)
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

    del model_base
    clear_cuda_cache()

    # Compute baseline PPL from first 40 (calibration)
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
    print(f"  Baseline PPL (40 calib): {baseline_ppl:.4f} ({total_tokens} tokens)")

    # ── AWQ Compressed Forward ──
    print("\n" + "-" * 50)
    print("Running AWQ compressed forward...")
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

    bits = quant_cfg.get("bits", 8)
    group_size = quant_cfg.get("group_size", 32)
    symmetric = quant_cfg.get("symmetric", False)
    alpha = awq_cfg.get("alpha", 0.5)
    module_alpha = awq_cfg.get("module_alpha", None)

    backend = quant_cfg.get("backend", "torch_dequant")
    replaced = apply_awq_packing(
        model_comp, stats, bits=bits, group_size=group_size,
        symmetric=symmetric, alpha=alpha, module_alpha=module_alpha,
        backend=backend,
    )
    print(f"  Replaced {len(replaced)} modules.")

    # Compute compressed metrics per prompt
    total_dd_safe = 0
    total_valid = 0
    total_agree = 0
    total_loss_comp = 0.0
    total_ppl_tokens = 0
    flipped_categories = []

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

        # Find flipped tokens
        flipped_mask = ~dd_safe
        if flipped_mask.any():
            for pos in torch.where(flipped_mask)[0]:
                tok_id = int(baseline_top1[0, pos].item())
                tok_str = tokenizer2.decode([tok_id])
                cat = _token_category(tok_str)
                flipped_categories.append({
                    "prompt_index": i,
                    "position": int(pos),
                    "token_id": tok_id,
                    "token_str": tok_str,
                    "category": cat,
                    "is_calib": i < len(calib_prompts),
                })

        # PPL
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

    # Category counts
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
    }

    print(f"\n  Valid tokens: {total_valid}")
    print(f"  Cert rate: {dd_rate:.6f}")
    print(f"  Wilson lower 95%: {wilson_lower_bound(total_dd_safe, total_valid, z=1.96):.6f}")
    print(f"  Token agreement: {ta_rate:.6f}")
    print(f"  PPL delta: {ppl_delta:.4f}")
    print(f"  Flipped tokens: {total_valid - total_dd_safe}")
    print(f"  Flipped categories: {cat_counts}")
    print(f"  Peak VRAM (compressed): {comp_peak/1024**2:.1f} MB")
    print(f"  FP16 memory: {fp16_mem/1024**2:.1f} MB")

    with open(os.path.join(OUTPUT_DIR, "certificate_results.json"), "w", encoding="utf-8") as f:
        json.dump(cert_results, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "flipped_token_details.json"), "w", encoding="utf-8") as f:
        json.dump(flipped_categories, f, indent=2)

    del model_comp
    clear_cuda_cache()

    return cert_results


def _token_category(token_str: str) -> str:
    """Categorize a decoded token string."""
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


def analyze_vram(gen_results, cert_results):
    print("\n" + "=" * 70)
    print("PHASE 7c: VRAM Analysis")
    print("=" * 70)

    fp16_model_mb = gen_results.get("fp16_memory_mb", 7672)
    fp16_gen_peak = gen_results.get("fp16_peak_vram_mb", 0)
    comp_gen_peak = gen_results.get("compressed_peak_vram_mb", 0)
    cert_peak = cert_results.get("compressed_peak_vram_mb", 0)

    print(f"\n  FP16 model size:       {fp16_model_mb:.0f} MB")
    print(f"  FP16 generation peak:  {fp16_gen_peak:.0f} MB")
    print(f"  AWQ generation peak:   {comp_gen_peak:.0f} MB")
    print(f"  AWQ cert eval peak:    {cert_peak:.0f} MB")
    print(f"  RTX 4060 limit:        8192 MB")

    over = max(fp16_gen_peak, comp_gen_peak, cert_peak) > 8192
    print(f"\n  Exceeds 8GB limit:     {'YES' if over else 'NO'}")

    print(f"\n  VRAM breakdown (AWQ compressed):")
    print(f"    Packed model:     ~{fp16_model_mb * 0.5:.0f} MB (int8 weights)")
    print(f"    Scale/ZP/AWQ:     ~{fp16_model_mb * 0.14:.0f} MB")
    print(f"    Dequant cache:    ~{fp16_model_mb:.0f} MB (cached during forward)")
    print(f"    Peak measured:    ~{comp_gen_peak:.0f} MB")

    vram_analysis = {
        "fp16_model_mb": fp16_model_mb,
        "fp16_generation_peak_mb": fp16_gen_peak,
        "awq_generation_peak_mb": comp_gen_peak,
        "awq_cert_eval_peak_mb": cert_peak,
        "rtx_4060_limit_mb": 8192,
        "exceeds_8gb": over,
        "packed_model_estimate_mb": fp16_model_mb * 0.5,
        "dequant_cache_estimate_mb": fp16_model_mb,
    }
    return vram_analysis


if __name__ == "__main__":
    print(f"\nPhase 7: Qwen3-4B AWQ E Evaluation")
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"Torch: {torch.__version__}")

    # 7a: Generation eval
    gen_results = run_generation_eval()
    clear_cuda_cache()

    # 7b: Larger cert eval
    cert_results = run_certificate_eval()
    clear_cuda_cache()

    # 7c: VRAM analysis
    vram_analysis = analyze_vram(gen_results, cert_results)

    # Save combined results
    combined = {
        "generation": gen_results,
        "certificate": cert_results,
        "vram": vram_analysis,
    }
    with open(os.path.join(OUTPUT_DIR, "phase7_combined_results.json"), "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, default=str)

    # Print final summary
    print("\n" + "=" * 70)
    print("PHASE 7 FINAL SUMMARY")
    print("=" * 70)
    print(f"\n  Generation:")
    print(f"    Identical: {gen_results['identical_count']}/{gen_results['prompt_count']} = {gen_results['identical_rate']:.2%}")
    print(f"    Token agreement: {gen_results['token_agreement']:.2%}")
    print(f"    Speed ratio (AWQ/FP16): {gen_results['speed_ratio']:.2f}x")
    print(f"    FP16 peak VRAM: {gen_results['fp16_peak_vram_mb']:.0f} MB")
    print(f"    AWQ peak VRAM:  {gen_results['compressed_peak_vram_mb']:.0f} MB")

    print(f"\n  Certificate:")
    print(f"    Cert rate: {cert_results['cert_rate']:.6f}")
    print(f"    Wilson lower: {cert_results['wilson_lower']:.6f}")
    print(f"    Token agreement: {cert_results['token_agreement']:.6f}")
    print(f"    PPL delta: {cert_results['ppl_delta']:.4f}")
    print(f"    Flipped: {cert_results['flipped_tokens']} / {cert_results['valid_tokens']}")
    print(f"    Calib flipped: {cert_results['num_flipped_calib']}, Heldout flipped: {cert_results['num_flipped_heldout']}")

    print(f"\n  VRAM:")
    print(f"    Exceeds 8GB: {'YES' if cert_results['compressed_peak_vram_mb'] > 8192 else 'NO'}")
    print(f"    Peak AWQ: {cert_results['compressed_peak_vram_mb']:.0f} MB")

    print(f"\n  Results saved to {OUTPUT_DIR}/")
