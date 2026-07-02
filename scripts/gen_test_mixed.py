"""
Generation test: compare baseline vs mixed-packed model (Config 20) on eval prompts.
"""
import json, os, sys, time
import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cmelt.model_loader import load_model_and_tokenizer, clear_cuda_cache
from cmelt.prompts import load_prompts
from cmelt.lora_search import build_lora_bit_plan
from cmelt.quant import apply_mixed_packing
import yaml

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

NUM_PROMPTS = 20
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.0
SEED = 42

CONFIG_PATH = "configs/lora_sweeps_phase37/20_mixed64_packed_nolora_700calib.yaml"
EVAL_PATH = "data/eval_prompts.jsonl"

def generate(model, tokenizer, prompts, max_new_tokens=128, temperature=0.0):
    results = []
    for i, prompt in enumerate(prompts):
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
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

def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    config = load_config(CONFIG_PATH)
    model_cfg = config.get("model", {})
    lora_cfg = config.get("lora", {})
    runtime_cfg = config.get("runtime", {})
    max_length = runtime_cfg.get("max_length", 512)

    prompts = load_prompts(EVAL_PATH)
    prompts = prompts[:NUM_PROMPTS]

    # === Baseline model ===
    print("=" * 60)
    print("Loading BASELINE model...")
    print("=" * 60)
    model_base, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "cuda:0"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model_base.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    t0 = time.time()
    base_outputs = generate(model_base, tokenizer, prompts, MAX_NEW_TOKENS, TEMPERATURE)
    base_time = time.time() - t0
    print(f"Baseline generation: {base_time:.1f}s")

    del model_base
    clear_cuda_cache()

    # === Mixed-packed model (no LoRA) ===
    print()
    print("=" * 60)
    print("Loading MIXED-PACKED model...")
    print("=" * 60)
    model_packed, _ = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "cuda:0"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model_packed.eval()

    # Apply mixed packing
    bit_plan = build_lora_bit_plan(config)
    pack_int4_modules = lora_cfg.get("pack_int4_modules", [])
    print(f"  Mixed packing: {pack_int4_modules}")
    print(f"  Bit plan: {bit_plan}")
    apply_mixed_packing(model_packed, bit_plan, pack_int4_modules,
        group_size=lora_cfg.get("group_size", config.get("quant", {}).get("group_size", 64)),
        int4_group_size=lora_cfg.get("int4_group_size", 128))

    t0 = time.time()
    packed_outputs = generate(model_packed, tokenizer, prompts, MAX_NEW_TOKENS, TEMPERATURE)
    packed_time = time.time() - t0
    print(f"Mixed-packed generation: {packed_time:.1f}s")

    # === Compare ===
    print()
    print("=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)

    identical = 0
    total_tokens_base = 0
    total_tokens_packed = 0
    matching_tokens = 0
    first5_match = 0
    first20_match = 0

    for i, prompt in enumerate(prompts):
        b_text = base_outputs[i].strip()
        p_text = packed_outputs[i].strip()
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

        # First-N word overlap (using tokenizer decode on spaces)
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
    prompt_agree = identical / len(prompts)
    print()
    print(f"Prompt agreement (identical): {identical}/{len(prompts)} = {prompt_agree:.2%}")
    print(f"Token-level agreement: {matching_tokens}/{max(total_tokens_base, total_tokens_packed)} = {token_agree:.2%}")
    print(f"First 5 word agreement: {first5_match}/{len(prompts)} = {first5_match/len(prompts):.2%}")
    print(f"First 20 word agreement: {first20_match}/{len(prompts)} = {first20_match/len(prompts):.2%}")
    print(f"Baseline generation: {base_time:.1f}s")
    print(f"Mixed-packed generation: {packed_time:.1f}s")
    print(f"Speed ratio: {packed_time/base_time:.2f}x")

    results = []
    for i, prompt in enumerate(prompts):
        results.append({
            "prompt": prompt,
            "baseline": base_outputs[i],
            "packed": packed_outputs[i],
            "identical": base_outputs[i].strip() == packed_outputs[i].strip(),
        })
    out_path = "outputs/gen_test_mixed_pack_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "num_prompts": NUM_PROMPTS,
            "max_new_tokens": MAX_NEW_TOKENS,
            "prompt_agreement": prompt_agree,
            "token_agreement": token_agree,
            "first5_word_agreement": first5_match / len(prompts),
            "first20_word_agreement": first20_match / len(prompts),
            "baseline_time_sec": base_time,
            "packed_time_sec": packed_time,
            "speed_ratio": packed_time / base_time,
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out_path}")

if __name__ == "__main__":
    main()
