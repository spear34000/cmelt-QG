"""
Phase 9: Qwen3-4B AWQ E triton_groupwise_int8 Full Evaluation

Linux/WSL2: runs both cert eval and generation eval with the Triton kernel.
Windows: runs fallback path (torch_dequant) for comparison.

Usage:
    python scripts/phase9_qwen3_4b_eval.py [--gen-only] [--cert-only]
"""
import json, os, sys, time, math, re
import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cmelt.model_loader import (
    load_model_and_tokenizer, clear_cuda_cache,
    reset_peak_memory, get_peak_memory,
)
from cmelt.prompts import load_prompts
from cmelt.certificate import direct_decision_cert_rate, wilson_lower_bound
from cmelt.activation_stats import load_activation_stats
from cmelt.awq_quant import apply_awq_packing
from cmelt.memory import theoretical_fp16_memory
from cmelt.triton_kernels import _HAS_TRITON
import yaml

SEED = 42
MAX_NEW_TOKENS = 64
TEMPERATURE = 0.0

EVAL_PROMPTS_PATH = "data/eval_prompts_long.jsonl"
CALIB_LONG_PATH = "data/calib_prompts_long.jsonl"
CONFIG_PATH = "configs/phase9/qwen3_4b_awq_E_triton_groupwise.yaml"
OUTPUT_DIR = "outputs/phase9"

os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def generate(model, tokenizer, prompts, max_new_tokens=64, temperature=0.0,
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
                **inputs, max_new_tokens=max_new_tokens,
                temperature=temperature, do_sample=(temperature > 0),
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

def _token_category(token_str):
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

def run_generation_eval():
    print("\n" + "=" * 70)
    print("PHASE 9a: Generation Evaluation")
    print("=" * 70)

    config = load_config(CONFIG_PATH)
    model_cfg = config.get("model", {})
    runtime_cfg = config.get("runtime", {})
    max_length = runtime_cfg.get("max_length", 512)

    prompts = load_prompts(EVAL_PROMPTS_PATH)[:10]
    print(f"  {len(prompts)} prompts, {MAX_NEW_TOKENS} tokens each")

    # FP16 baseline
    print("\n--- FP16 BASELINE ---")
    torch.cuda.reset_peak_memory_stats()
    model_base, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"], dtype=model_cfg.get("dtype", "float16"),
        device_map="cuda", trust_remote_code=True,
        enable_thinking=False, max_length=max_length,
    )
    model_base.eval()
    fp16_mem = theoretical_fp16_memory(model_base)
    print(f"  Memory: {fp16_mem/1024**2:.0f} MB")

    t0 = time.time()
    base_outputs = generate(model_base, tokenizer, prompts, MAX_NEW_TOKENS, TEMPERATURE)
    base_time = time.time() - t0
    base_peak = torch.cuda.max_memory_allocated()
    print(f"  FP16: {base_time:.1f}s, peak VRAM: {base_peak/1024**2:.0f} MB")
    del model_base
    clear_cuda_cache()

    # AWQ triton_groupwise_int8
    print("\n--- AWQ triton_groupwise_int8 ---")
    stats = load_activation_stats(os.path.join("outputs", "phase6"), prefix="activation_stats")
    print(f"  Stats: {len(stats)} modules")

    torch.cuda.reset_peak_memory_stats()
    model_comp, tokenizer2 = load_model_and_tokenizer(
        model_id=model_cfg["id"], dtype=model_cfg.get("dtype", "float16"),
        device_map="cuda", trust_remote_code=True,
        enable_thinking=False, max_length=max_length,
    )
    model_comp.eval()

    backend = config.get("quant", {}).get("quant_backend", "triton_groupwise_int8")
    replaced = apply_awq_packing(
        model_comp, stats, bits=8, group_size=32,
        symmetric=False, alpha=0.60,
        module_alpha={"o_proj": 0.70, "down_proj": 0.70},
        backend=backend,
    )
    print(f"  Replaced {len(replaced)} modules ({backend})")
    print(f"  Resolved backend: {next((m._backend_resolved for n,m in model_comp.named_modules() if hasattr(m, '_backend_resolved') and m._backend_resolved not in ('torch_dequant','torch_int8pack')), 'N/A')}")
    print(f"  After packing: {torch.cuda.memory_allocated()/1024**2:.0f} MB")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    comp_outputs = generate(model_comp, tokenizer2, prompts, MAX_NEW_TOKENS, TEMPERATURE)
    comp_time = time.time() - t0
    comp_peak = torch.cuda.max_memory_allocated()
    print(f"  {backend}: {comp_time:.1f}s, peak VRAM: {comp_peak/1024**2:.0f} MB")

    del model_comp
    clear_cuda_cache()

    # Compare
    print("\n" + "=" * 60)
    gen = compare_generations(base_outputs, comp_outputs, tokenizer)
    print("=" * 60)
    print(f"\n  Identical: {gen['identical_count']}/{gen['prompt_count']} = {gen['identical_rate']:.2%}")
    print(f"  Token agreement: {gen['token_agreement']:.2%}")
    print(f"  First-20 agreement: {gen['first20_agreement']:.2%}")
    print(f"  FP16: {base_time:.1f}s, peak VRAM: {base_peak/1024**2:.0f} MB")
    print(f"  AWQ:  {comp_time:.1f}s, peak VRAM: {comp_peak/1024**2:.0f} MB")
    print(f"  Speed ratio: {comp_time/base_time:.2f}x" if base_time > 0 else "  Speed ratio: N/A")

    # Save
    gen_results = {
        "backend": backend,
        "triton_available": _HAS_TRITON,
        "num_prompts": len(prompts),
        "max_new_tokens": MAX_NEW_TOKENS,
        "identical_rate": gen["identical_rate"],
        "token_agreement": gen["token_agreement"],
        "first20_agreement": gen["first20_agreement"],
        "fp16_time_s": base_time,
        "compressed_time_s": comp_time,
        "speed_ratio": comp_time / base_time if base_time > 0 else float("inf"),
        "fp16_peak_vram_mb": base_peak / 1024**2,
        "compressed_peak_vram_mb": comp_peak / 1024**2,
        "fp16_memory_mb": fp16_mem / 1024**2,
    }
    with open(os.path.join(OUTPUT_DIR, "generation_results.json"), "w") as f:
        json.dump(gen_results, f, indent=2)
    print(f"\n  Saved to {OUTPUT_DIR}/generation_results.json")
    return gen_results

def run_certificate_eval():
    print("\n" + "=" * 70)
    print("PHASE 9b: Certificate Evaluation")
    print("=" * 70)

    config = load_config(CONFIG_PATH)
    model_cfg = config.get("model", {})
    quant_cfg = config.get("quant", {})
    awq_cfg = config.get("awq", {})
    runtime_cfg = config.get("runtime", {})
    max_length = runtime_cfg.get("max_length", 512)
    device = runtime_cfg.get("device", "cuda")

    stats = load_activation_stats(os.path.join("outputs", "phase6"), prefix="activation_stats")
    print(f"  Stats: {len(stats)} modules")

    calib_prompts = load_prompts(CALIB_LONG_PATH)
    heldout_prompts = calib_prompts[40:]
    calib_prompts = calib_prompts[:40]
    all_prompts = calib_prompts + heldout_prompts
    print(f"  Calib: {len(calib_prompts)}, Heldout: {len(heldout_prompts)}")

    # FP16 baseline
    print("\n--- FP16 BASELINE ---")
    reset_peak_memory()
    model_base, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"], dtype=model_cfg.get("dtype", "float16"),
        device_map="cuda", trust_remote_code=True,
        enable_thinking=False, max_length=max_length,
    )
    model_base.eval()
    fp16_mem = theoretical_fp16_memory(model_base)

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
    print(f"  Baseline collected: peak VRAM: {baseline_peak/1024**2:.1f} MB")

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

    # AWQ triton_groupwise_int8 forward
    print("\n--- AWQ triton_groupwise_int8 FORWARD ---")
    backend = quant_cfg.get("quant_backend", "triton_groupwise_int8")
    reset_peak_memory()
    model_comp, tokenizer2 = load_model_and_tokenizer(
        model_id=model_cfg["id"], dtype=model_cfg.get("dtype", "float16"),
        device_map="cuda", trust_remote_code=True,
        enable_thinking=False, max_length=max_length,
    )
    model_comp.eval()

    replaced = apply_awq_packing(
        model_comp, stats, bits=8, group_size=32,
        symmetric=False, alpha=0.60,
        module_alpha={"o_proj": 0.70, "down_proj": 0.70},
        backend=backend,
    )
    print(f"  Replaced {len(replaced)} modules ({backend})")
    print(f"  After packing: {torch.cuda.memory_allocated()/1024**2:.0f} MB")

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
        "backend": backend,
        "triton_available": _HAS_TRITON,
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
        "memory_ratio_vs_fp16": (comp_peak / 1024**2) / (fp16_mem / 1024**2) if fp16_mem > 0 else 0,
        "modules_replaced": len(replaced),
    }

    print(f"\n  Valid tokens: {total_valid}")
    print(f"  Cert rate: {dd_rate:.6f}")
    print(f"  Wilson lower: {wilson_lower_bound(total_dd_safe, total_valid, z=1.96):.6f}")
    print(f"  Token agreement: {ta_rate:.6f}")
    print(f"  Baseline PPL: {baseline_ppl:.4f}")
    print(f"  Compressed PPL: {compressed_ppl:.4f}")
    print(f"  PPL delta: {ppl_delta:.4f}")
    print(f"  Flipped: {total_valid - total_dd_safe} / {total_valid}")
    print(f"  Flipped categories: {cat_counts}")
    print(f"  Peak VRAM: {comp_peak/1024**2:.1f} MB")
    print(f"  Memory ratio vs FP16: {cert_results['memory_ratio_vs_fp16']:.2f}x")
    print(f"  Modules replaced: {len(replaced)}")

    with open(os.path.join(OUTPUT_DIR, "certificate_results.json"), "w", encoding="utf-8") as f:
        json.dump(cert_results, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "flipped_token_details.json"), "w", encoding="utf-8") as f:
        json.dump(flipped_categories, f, indent=2)

    del model_comp
    clear_cuda_cache()
    return cert_results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen-only", action="store_true")
    parser.add_argument("--cert-only", action="store_true")
    args = parser.parse_args()

    print(f"Phase 9: Qwen3-4B AWQ E {CONFIG_PATH.split('/')[-1]}")
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"Torch: {torch.__version__}")
    print(f"Triton available: {_HAS_TRITON}")
    print(f"Platform: Linux (Triton active)" if sys.platform.startswith("linux") else f"Platform: Windows (Triton fallback to PyTorch)")

    gen_results, cert_results = None, None
    if not args.cert_only:
        gen_results = run_generation_eval()
        clear_cuda_cache()
    if not args.gen_only:
        cert_results = run_certificate_eval()
        clear_cuda_cache()

    combined = {"generation": gen_results, "certificate": cert_results}
    with open(os.path.join(OUTPUT_DIR, "phase9_combined_results.json"), "w") as f:
        json.dump(combined, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print("PHASE 9 FINAL SUMMARY")
    print("=" * 70)
    if gen_results:
        print(f"\n  Generation:")
        print(f"    Identical: {gen_results['identical_rate']:.2%}")
        print(f"    Token agreement: {gen_results['token_agreement']:.2%}")
        print(f"    Speed ratio: {gen_results['speed_ratio']:.2f}x")
        print(f"    Peak VRAM: {gen_results['compressed_peak_vram_mb']:.0f} MB")
    if cert_results:
        print(f"\n  Certificate:")
        print(f"    Cert rate: {cert_results['cert_rate']:.6f}")
        print(f"    PPL delta: {cert_results['ppl_delta']:.4f}")
        print(f"    Flipped: {cert_results['flipped_tokens']}/{cert_results['valid_tokens']}")
        print(f"    Peak VRAM: {cert_results['compressed_peak_vram_mb']:.0f} MB")
    print(f"\n  Results saved to {OUTPUT_DIR}/")
