"""
Generation test: compare baseline vs packed+LoRA model outputs on eval prompts.
"""
import json, os, sys, time
import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cmelt.model_loader import load_model_and_tokenizer, clear_cuda_cache
from cmelt.prompts import load_prompts
from cmelt.lora import replace_linears
import yaml
def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

NUM_PROMPTS = 20
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.0  # greedy
SEED = 42

CONFIG_PATH = "configs/lora_sweeps/17_all4bit_packed_k4_rank8_500calib.yaml"
CHECKPOINT_PATH = "outputs/lora_sweep_phase3_2/lora_last.pt"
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

    # Free baseline VRAM
    del model_base
    clear_cuda_cache()

    # === Packed + LoRA model ===
    print()
    print("=" * 60)
    print("Loading PACKED + LoRA model...")
    print("=" * 60)
    model_lora, _ = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "cuda:0"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model_lora.eval()

    # Apply packed int4
    pack_int4 = lora_cfg.get("pack_int4", False)
    int4_group_size = lora_cfg.get("int4_group_size", 128)
    target_suffixes = lora_cfg.get("target_modules",
        ["gate_proj", "up_proj", "down_proj", "o_proj"])
    rank = lora_cfg.get("rank", 8)
    alpha = lora_cfg.get("alpha", 16)
    dropout = lora_cfg.get("dropout", 0.0)

    replace_linears(model_lora, target_suffixes, rank=rank, alpha=alpha, dropout=dropout,
                    pack_int4=pack_int4, int4_group_size=int4_group_size)
    model_lora.requires_grad_(False)
    for name, module in model_lora.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            module.lora_A.requires_grad_(True)
            module.lora_B.requires_grad_(True)

    # Load LoRA weights
    lora_state = torch.load(CHECKPOINT_PATH, map_location="cpu")
    loaded_count = 0
    for name, module in model_lora.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B") and name in lora_state:
            sd = lora_state[name]
            module.lora_A.data.copy_(sd["lora_A"].to(model_lora.device))
            module.lora_B.data.copy_(sd["lora_B"].to(model_lora.device))
            loaded_count += 1
    print(f"  Loaded LoRA weights for {loaded_count} modules")

    t0 = time.time()
    lora_outputs = generate(model_lora, tokenizer, prompts, MAX_NEW_TOKENS, TEMPERATURE)
    lora_time = time.time() - t0
    print(f"Packed+LoRA generation: {lora_time:.1f}s")

    # === Compare ===
    print()
    print("=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)

    identical = 0
    total_tokens_base = 0
    total_tokens_lora = 0
    matching_tokens = 0

    for i, prompt in enumerate(prompts):
        b_text = base_outputs[i].strip()
        l_text = lora_outputs[i].strip()
        is_identical = b_text == l_text
        if is_identical:
            identical += 1

        # Token-level agreement
        b_tokens = tokenizer.tokenize(b_text) if b_text else []
        l_tokens = tokenizer.tokenize(l_text) if l_text else []
        total_tokens_base += len(b_tokens)
        total_tokens_lora += len(l_tokens)
        min_len = min(len(b_tokens), len(l_tokens))
        for j in range(min_len):
            if b_tokens[j] == l_tokens[j]:
                matching_tokens += 1

        status = "IDENTICAL" if is_identical else "DIFFERENT"
        print(f"\n--- Prompt {i+1}: {status} ---")
        print(f"  Prompt: {prompt[:80]}...")
        print(f"  Baseline: {b_text[:120]}..." if len(b_text) > 120 else f"  Baseline: {b_text}")
        print(f"  LoRA:     {l_text[:120]}..." if len(l_text) > 120 else f"  LoRA:     {l_text}")

    token_agree = matching_tokens / max(total_tokens_base, 1)
    prompt_agree = identical / len(prompts)
    print()
    print(f"Prompt agreement: {identical}/{len(prompts)} = {prompt_agree:.2%}")
    print(f"Token agreement: {matching_tokens}/{max(total_tokens_base, total_tokens_lora)} = {token_agree:.2%}")
    print(f"Baseline generation: {base_time:.1f}s")
    print(f"Packed+LoRA generation: {lora_time:.1f}s")
    print(f"Speed ratio: {lora_time/base_time:.2f}x")

    # Save results
    results = []
    for i, prompt in enumerate(prompts):
        results.append({
            "prompt": prompt,
            "baseline": base_outputs[i],
            "lora": lora_outputs[i],
            "identical": base_outputs[i].strip() == lora_outputs[i].strip(),
        })
    out_path = "outputs/gen_test_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "num_prompts": NUM_PROMPTS,
            "prompt_agreement": prompt_agree,
            "token_agreement": token_agree,
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
