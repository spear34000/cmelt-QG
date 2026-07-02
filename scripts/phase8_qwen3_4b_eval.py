"""
Phase 8: Qwen3-4B AWQ E with torch_int8pack backend — Full Validation

1. Cert/PPL eval (same heldout as Phase 7)
2. Generation eval (20 prompts)
3. VRAM/speed analysis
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
from cmelt.certificate import direct_decision_cert_rate, wilson_lower_bound, compute_certificate_metrics
from cmelt.activation_stats import load_activation_stats
from cmelt.awq_quant import apply_awq_packing, verify_awq_model
from cmelt.memory import theoretical_fp16_memory
import yaml

SEED = 42
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.0

EVAL_PROMPTS_PATH = "data/eval_prompts_long.jsonl"
CALIB_LONG_PATH = "data/calib_prompts_long.jsonl"
PHASE7_BASELINE = "outputs/phase7/baseline_cache.pt"
CONFIG_PATH = "configs/phase8/qwen3_4b_awq_E_torch_int8pack.yaml"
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

    prompt_agree = identical / len(base_texts) if base_texts else 0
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
    print("PHASE 8a: Generation Evaluation — Qwen3-4B FP16 vs AWQ E (torch_int8pack)")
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

    # Step 1: FP16 Baseline Generation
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
    base_peak = get_peak_memory()
    print(f"  FP16 generation: {base_time:.1f}s, peak VRAM: {base_peak / 1024**2:.1f} MB")

    # Save base outputs
    with open(os.path.join(OUTPUT_DIR, "base_outputs.txt"), "w", encoding="utf-8") as f:
        for i, (p, o) in enumerate(zip(prompts, base_outputs)):
            f.write(f"=== Prompt {i+1} ===\n{p}\n--- Output ---\n{o}\n\n")

    # Step 2: torch_int8pack AWQ Generation
    print("\n" + "-" * 50)
    print("STEP 2: TORCH_INT8PACK AWQ GENERATION")
    print("-" * 50)
    del model_base
    clear_cuda_cache()

    # Load activation stats
    try:
        stats = load_activation_stats("outputs/phase6", prefix="activation_stats")
    except FileNotFoundError:
        stats = load_activation_stats("outputs/phase7", prefix="activation_stats")
    print(f"Loaded activation stats for {len(stats)} modules.")

    bits = quant_cfg.get("bits", 8)
    group_size = quant_cfg.get("group_size", 32)
    symmetric = quant_cfg.get("symmetric", False)
    alpha = awq_cfg.get("alpha", 0.5)
    module_alpha = awq_cfg.get("module_alpha", None)
    backend = quant_cfg.get("backend", "torch_int8pack")

    model_comp, tokenizer2 = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "cuda"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model_comp.eval()

    ma_str = f", module_alpha={module_alpha}" if module_alpha else ""
    print(f"  Applying AWQ scaling (alpha={alpha}, gs={group_size}{ma_str})...")
    print(f"  Backend: {backend}")
    replaced = apply_awq_packing(
        model_comp, stats, bits=bits, group_size=group_size,
        symmetric=symmetric, alpha=alpha, module_alpha=module_alpha,
        backend=backend,
    )
    print(f"  Replaced {len(replaced)} modules.")

    reset_peak_memory()
    t0 = time.time()
    comp_outputs = generate(model_comp, tokenizer2, prompts, MAX_NEW_TOKENS, TEMPERATURE,
                            invalidate_between=False)
    comp_time = time.time() - t0
    comp_peak = get_peak_memory()
    print(f"  AWQ generation: {comp_time:.1f}s, peak VRAM: {comp_peak / 1024**2:.1f} MB")

    # Save compressed outputs
    with open(os.path.join(OUTPUT_DIR, "compressed_outputs.txt"), "w", encoding="utf-8") as f:
        for i, (p, o) in enumerate(zip(prompts, comp_outputs)):
            f.write(f"=== Prompt {i+1} ===\n{p}\n--- Output ---\n{o}\n\n")

    # Step 3: Compare
    print("\n" + "-" * 50)
    print("STEP 3: COMPARISON")
    print("-" * 50)
    metrics = compare_generations(base_outputs, comp_outputs, tokenizer)
    speed_ratio = comp_time / base_time if base_time > 0 else float('inf')

    print(f"\n{'=' * 50}")
    print("GENERATION COMPARISON SUMMARY")
    print(f"{'=' * 50}")
    print(f"  Identical prompts:        {metrics['identical_count']}/{metrics['prompt_count']}")
    print(f"  Identical rate:           {metrics['identical_rate']:.4f}")
    print(f"  First-20 token agreement: {metrics['first20_agreement']:.4f}")
    print(f"  Full token agreement:     {metrics['token_agreement']:.4f}")
    print(f"  FP16 total tokens:        {metrics['total_base_tokens']}")
    print(f"  AWQ total tokens:         {metrics['total_comp_tokens']}")
    print(f"  Matching tokens:          {metrics['matching_tokens']}")
    print(f"  FP16 speed:               {base_time:.1f}s")
    print(f"  AWQ speed:                {comp_time:.1f}s")
    print(f"  Speed ratio vs FP16:      {speed_ratio:.2f}x")
    print(f"  FP16 peak VRAM:           {base_peak / 1024**2:.1f} MB")
    print(f"  AWQ peak VRAM:            {comp_peak / 1024**2:.1f} MB")

    result = {
        "step": "generation",
        "backend": backend,
        "identical_rate": metrics['identical_rate'],
        "first20_agreement": metrics['first20_agreement'],
        "token_agreement": metrics['token_agreement'],
        "fp16_total_tokens": metrics['total_base_tokens'],
        "awq_total_tokens": metrics['total_comp_tokens'],
        "matching_tokens": metrics['matching_tokens'],
        "fp16_speed_s": base_time,
        "awq_speed_s": comp_time,
        "speed_ratio_vs_fp16": speed_ratio,
        "fp16_peak_vram_mb": base_peak / 1024**2,
        "awq_peak_vram_mb": comp_peak / 1024**2,
        "modules_replaced": len(replaced),
    }

    with open(os.path.join(OUTPUT_DIR, "generation_results.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Results saved to {OUTPUT_DIR}/generation_results.json")
    return result


def run_cert_eval():
    print("\n" + "=" * 70)
    print("PHASE 8b: Certificate/PPL Evaluation — Qwen3-4B AWQ E (torch_int8pack)")
    print("=" * 70)

    config = load_config(CONFIG_PATH)
    model_cfg = config.get("model", {})
    quant_cfg = config.get("quant", {})
    awq_cfg = config.get("awq", {})
    runtime_cfg = config.get("runtime", {})
    max_length = runtime_cfg.get("max_length", 256)
    device = runtime_cfg.get("device", "cuda")
    backend = quant_cfg.get("backend", "torch_dequant")
    bits = quant_cfg.get("bits", 8)
    group_size = quant_cfg.get("group_size", 32)
    symmetric = quant_cfg.get("symmetric", False)
    alpha = awq_cfg.get("alpha", 0.5)
    module_alpha = awq_cfg.get("module_alpha", None)

    # Load Phase 7 baseline cache (same model, same prompts)
    if not os.path.exists(PHASE7_BASELINE):
        print(f"Error: baseline cache not found at {PHASE7_BASELINE}")
        return None
    baseline_cache = BaselineCache.load(PHASE7_BASELINE)
    baseline_ppl = baseline_cache.metadata.get("baseline_ppl", None)
    print(f"  Loaded baseline cache: {baseline_cache.num_prompts} prompts, {baseline_cache.metadata}")

    # Load calibration prompts for cert eval (same as Phase 7)
    calib_prompts = load_prompts(CALIB_LONG_PATH)
    print(f"  Loaded {len(calib_prompts)} calibration prompts for cert eval.")

    # Load activation stats
    try:
        stats = load_activation_stats("outputs/phase6", prefix="activation_stats")
    except FileNotFoundError:
        stats = load_activation_stats("outputs/phase7", prefix="activation_stats")
    print(f"  Loaded activation stats for {len(stats)} modules.")

    # Load model and apply AWQ
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "cuda"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model.eval()

    replaced = apply_awq_packing(
        model, stats, bits=bits, group_size=group_size,
        symmetric=symmetric, alpha=alpha, module_alpha=module_alpha,
        backend=backend,
    )
    print(f"  Replaced {len(replaced)} modules.")

    # Verify: compute cert metrics
    print("  Running verification...")
    metrics = verify_awq_model(model, tokenizer, baseline_cache, baseline_ppl, device)
    fp16_mem = theoretical_fp16_memory(model)
    mem_ratio = fp16_mem / metrics.get("peak_vram", fp16_mem) if metrics.get("peak_vram", 0) > 0 else 1.0

    print(f"\n{'=' * 50}")
    print("CERTIFICATE/PPL RESULTS")
    print(f"{'=' * 50}")
    print(f"  Direct decision cert rate: {metrics['direct_decision_cert_rate']:.6f}")
    print(f"  Direct decision Wilson lower: {metrics['direct_decision_wilson_lower_95']:.6f}")
    print(f"  Token agreement: {metrics['token_agreement']:.6f}")
    print(f"  Token agreement Wilson lower: {metrics['token_agreement_wilson_lower_95']:.6f}")
    print(f"  Compressed PPL: {metrics['compressed_ppl']:.4f}")
    print(f"  Baseline PPL: {baseline_ppl:.4f}" if baseline_ppl else "  Baseline PPL: N/A")
    print(f"  PPL delta: {metrics['ppl_delta']:.4f}")
    print(f"  Valid tokens: {metrics['valid_token_count']}")
    print(f"  Flipped tokens: {metrics['flipped_token_count']}")
    print(f"  Peak VRAM: {metrics.get('peak_vram', 0) / 1024**2:.1f} MB")
    print(f"  Memory ratio vs FP16: {mem_ratio:.2f}x")

    result = {
        "step": "certificate",
        "backend": backend,
        "direct_decision_cert_rate": metrics["direct_decision_cert_rate"],
        "direct_decision_wilson_lower_95": metrics["direct_decision_wilson_lower_95"],
        "token_agreement": metrics["token_agreement"],
        "token_agreement_wilson_lower_95": metrics["token_agreement_wilson_lower_95"],
        "compressed_ppl": metrics["compressed_ppl"],
        "baseline_ppl": baseline_ppl,
        "ppl_delta": metrics["ppl_delta"],
        "valid_token_count": metrics["valid_token_count"],
        "flipped_token_count": metrics["flipped_token_count"],
        "peak_vram_mb": metrics.get("peak_vram", 0) / 1024**2,
        "fp16_mem_mb": fp16_mem / 1024**2,
        "memory_ratio_vs_fp16": mem_ratio,
        "modules_replaced": len(replaced),
    }

    with open(os.path.join(OUTPUT_DIR, "certificate_results.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Results saved to {OUTPUT_DIR}/certificate_results.json")
    return result


def backend_accuracy_check():
    """Compare torch_int8pack output vs torch_dequant on module-level."""
    import torch.nn as nn
    from cmelt.quant import PackedIntLinear, unpack_weight

    print("\n" + "=" * 70)
    print("BACKEND ACCURACY CHECK: torch_int8pack vs torch_dequant")
    print("=" * 70)

    shapes = [
        (256, 128, "small"),
        (2560, 2560, "qkv"),
        (9728, 2560, "gate_up"),
        (2560, 9728, "down"),
    ]
    bs = 1

    for out_f, in_f, label in shapes:
        base = nn.Linear(in_f, out_f, bias=True, device="cuda", dtype=torch.float16)

        m_dq = PackedIntLinear(
            nn.Linear(in_f, out_f, bias=False, device="cuda", dtype=torch.float16),
            bits=8, group_size=32, symmetric=False, backend="torch_dequant",
        )
        m_i8 = PackedIntLinear(
            nn.Linear(in_f, out_f, bias=False, device="cuda", dtype=torch.float16),
            bits=8, group_size=32, symmetric=False, backend="torch_int8pack",
        )
        m_i8.weight_packed.data.copy_(m_dq.weight_packed.data)
        m_i8.scale.data.copy_(m_dq.scale.data)
        m_i8.zero_point.data.copy_(m_dq.zero_point.data)

        x = torch.randn(bs, in_f, device="cuda", dtype=torch.float16)
        y_dq = m_dq(x)
        y_i8 = m_i8(x)
        diff = (y_i8 - y_dq).abs().max().item()
        print(f"  {label:>8} ({out_f:>5}x{in_f:<5}): max diff = {diff:.6f}")

    print("  Done.")


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode in ("all", "accuracy"):
        backend_accuracy_check()
    if mode in ("all", "gen", "generation"):
        run_generation_eval()
        clear_cuda_cache()
    if mode in ("all", "cert", "certificate"):
        run_cert_eval()
