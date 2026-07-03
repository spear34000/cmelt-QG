"""
Phase 8: Quick generation comparison — FP16 baseline vs AWQ torch_int8pack
10 prompts, max_new_tokens=64 to reduce runtime.
"""
import json, os, sys, time
import torch, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cmelt.model_loader import load_model_and_tokenizer, clear_cuda_cache
from cmelt.prompts import load_prompts
from cmelt.activation_stats import load_activation_stats
from cmelt.awq_quant import apply_awq_packing

SEED = 42
MAX_NEW_TOKENS = 64
TEMPERATURE = 0.0
NUM_PROMPTS = 10
EVAL_PATH = "data/eval_prompts_long.jsonl"
OUTPUT_DIR = "outputs/phase8"

torch.manual_seed(SEED)
np.random.seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)

def generate(model, tokenizer, prompts, max_new_tokens=64, temperature=0.0, device="cuda"):
    results = []
    for i, prompt in enumerate(prompts):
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
        print(f"  Baseline:    {bs[:120]}...")
        print(f"  Int8Pack:    {cs[:120]}...")
    return {
        "identical_count": identical,
        "prompt_count": len(base_texts),
        "identical_rate": identical / len(base_texts) if base_texts else 0,
        "token_agreement": matching_tokens / max(total_tokens, 1),
        "first20_agreement": first20_matches / max(total_first20, 1),
        "matching_tokens": matching_tokens,
        "total_tokens": total_tokens,
    }

if __name__ == "__main__":
    print(f"Phase 8 Gen Quick — {NUM_PROMPTS} prompts, {MAX_NEW_TOKENS} tokens")
    print(f"Device: {torch.cuda.get_device_name(0)}")

    prompts = load_prompts(EVAL_PATH)[:NUM_PROMPTS]

    # FP16 baseline
    print("\n--- FP16 BASELINE ---")
    model_base, tokenizer = load_model_and_tokenizer(
        "Qwen/Qwen3-4B", dtype="float16", device_map="cuda",
        trust_remote_code=True, enable_thinking=False, max_length=512,
    )
    model_base.eval()
    torch.cuda.reset_peak_memory_stats()
    print(f"  Allocated: {torch.cuda.memory_allocated()/1024**2:.0f} MB")

    t0 = time.time()
    base_outputs = generate(model_base, tokenizer, prompts, MAX_NEW_TOKENS, TEMPERATURE)
    base_time = time.time() - t0
    base_peak = torch.cuda.max_memory_allocated()
    print(f"  FP16: {base_time:.1f}s, peak VRAM: {base_peak/1024**2:.0f} MB")

    with open(os.path.join(OUTPUT_DIR, "gen_baseline_outputs.txt"), "w") as f:
        for i, (p, o) in enumerate(zip(prompts, base_outputs)):
            f.write(f"=== Prompt {i+1} ===\n{p}\n--- Output ---\n{o}\n\n")

    del model_base
    clear_cuda_cache()

    # AWQ torch_int8pack
    print("\n--- AWQ torch_int8pack ---")
    torch.cuda.reset_peak_memory_stats()
    model_i8, tokenizer2 = load_model_and_tokenizer(
        "Qwen/Qwen3-4B", dtype="float16", device_map="cuda",
        trust_remote_code=True, enable_thinking=False, max_length=512,
    )
    model_i8.eval()

    stats = load_activation_stats(os.path.join("outputs", "phase6"), prefix="activation_stats")
    replaced = apply_awq_packing(
        model_i8, stats, bits=8, group_size=32, symmetric=False,
        alpha=0.60, module_alpha={"o_proj": 0.70, "down_proj": 0.70},
        backend="torch_int8pack",
    )
    print(f"  Replaced {len(replaced)} modules (torch_int8pack)")
    i8_alloc = torch.cuda.memory_allocated()
    print(f"  After packing: {i8_alloc/1024**2:.0f} MB")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    t0 = time.time()
    i8_outputs = generate(model_i8, tokenizer2, prompts, MAX_NEW_TOKENS, TEMPERATURE)
    i8_time = time.time() - t0
    i8_peak = torch.cuda.max_memory_allocated()
    print(f"  torch_int8pack: {i8_time:.1f}s, peak VRAM: {i8_peak/1024**2:.0f} MB")

    with open(os.path.join(OUTPUT_DIR, "gen_int8pack_outputs.txt"), "w") as f:
        for i, (p, o) in enumerate(zip(prompts, i8_outputs)):
            f.write(f"=== Prompt {i+1} ===\n{p}\n--- Output ---\n{o}\n\n")

    del model_i8
    clear_cuda_cache()

    # Compare
    print("\n" + "=" * 60)
    gen = compare_generations(base_outputs, i8_outputs, tokenizer)
    print("=" * 60)
    print(f"\n  Identical: {gen['identical_count']}/{gen['prompt_count']} = {gen['identical_rate']:.2%}")
    print(f"  Token agreement: {gen['token_agreement']:.2%}")
    print(f"  First-20 token agreement: {gen['first20_agreement']:.2%}")
    print(f"  FP16: {base_time:.1f}s, peak VRAM: {base_peak/1024**2:.0f} MB")
    print(f"  Int8Pack: {i8_time:.1f}s, peak VRAM: {i8_peak/1024**2:.0f} MB")
    print(f"  Speed ratio: {i8_time/base_time:.2f}x")
    print(f"  VRAM ratio: {i8_peak/base_peak:.2f}x")

    results = {
        "num_prompts": NUM_PROMPTS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "fp16": {"time_s": base_time, "peak_vram_mb": base_peak/1024**2},
        "torch_int8pack": {
            "time_s": i8_time, "peak_vram_mb": i8_peak/1024**2,
            "speed_ratio": i8_time/base_time,
            "vram_ratio": i8_peak/base_peak,
            "identical_rate": gen["identical_rate"],
            "token_agreement": gen["token_agreement"],
            "first20_agreement": gen["first20_agreement"],
            "matching_tokens": gen["matching_tokens"],
            "total_tokens": gen["total_tokens"],
        },
    }
    with open(os.path.join(OUTPUT_DIR, "generation_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {OUTPUT_DIR}/generation_results.json")
