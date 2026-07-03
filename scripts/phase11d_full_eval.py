"""Phase 11d: Packed checkpoint full evaluation (1.7B + 4B)."""
import json, os, sys, time, math
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from transformers import AutoTokenizer, AutoModelForCausalLM
from cmelt.packed_checkpoint import load_packed_model
from cmelt.model_loader import get_teacher_logits, reset_peak_memory, get_peak_memory, clear_cuda_cache
from cmelt.certificate import direct_decision_cert_rate, wilson_lower_bound

device = "cuda"
EVAL_DIR = "outputs/phase11d"
os.makedirs(EVAL_DIR, exist_ok=True)

RESULTS = {}


def section(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print('='*70)


def load_packed(model_id, packed_dir, max_length=256):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    print(f"  Loading {model_id} on CPU...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="cpu",
        trust_remote_code=True,
    )
    model.eval()
    print(f"  Loading packed from {packed_dir}...")
    model = load_packed_model(model, packed_dir, device=device)
    print(f"  Model on {device}, {sum(1 for _ in model.modules())} modules")
    return model, tokenizer


def cert_eval(model, tokenizer, cache, label, max_prompts=None):
    """Run cert/PPL eval using cached baseline inputs."""
    n_prompts = len(cache["input_ids"])
    if max_prompts:
        n_prompts = min(n_prompts, max_prompts)

    reset_peak_memory()
    total_valid = 0
    total_dd_safe = 0
    total_agree = 0
    total_loss = 0.0
    total_ppl_tokens = 0

    for i in range(n_prompts):
        input_ids = cache["input_ids"][i].to(device)
        attention_mask = cache["attention_mask"][i].to(device)
        baseline_top1 = cache["baseline_top1_id"][i].to(device)

        logits = get_teacher_logits(model, input_ids, attention_mask)
        active = attention_mask.bool()
        valid = int(active.sum().item())
        total_valid += valid

        _, post_margin = direct_decision_cert_rate(logits, baseline_top1)
        dd_safe = (post_margin[active] > 0)
        total_dd_safe += int(dd_safe.sum().item())

        argmax = logits.argmax(dim=-1)
        agree = (argmax[active] == baseline_top1[active])
        total_agree += int(agree.sum().item())

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(reduction="sum", ignore_index=tokenizer.pad_token_id)
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        total_loss += loss.item()
        total_ppl_tokens += int((shift_labels != tokenizer.pad_token_id).sum().item())

        del logits
        torch.cuda.empty_cache()

    peak_vram = get_peak_memory()
    compressed_ppl = math.exp(total_loss / total_ppl_tokens) if total_ppl_tokens > 0 else 0.0
    dd_rate = total_dd_safe / total_valid if total_valid > 0 else 0.0
    ta_rate = total_agree / total_valid if total_valid > 0 else 0.0

    flipped = total_valid - total_dd_safe
    wilson = wilson_lower_bound(total_dd_safe, total_valid)

    results = {
        "label": label,
        "num_prompts": n_prompts,
        "valid_tokens": total_valid,
        "cert_rate": round(dd_rate, 6),
        "wilson_lower": round(wilson, 6),
        "token_agreement": round(ta_rate, 6),
        "compressed_ppl": round(compressed_ppl, 4),
        "flipped_tokens": flipped,
        "peak_vram_mb": round(peak_vram / 1024**2, 1),
    }

    print(f"\n  [{label}]")
    print(f"    Prompts:           {n_prompts}")
    print(f"    Valid tokens:      {total_valid}")
    print(f"    Cert rate:         {dd_rate:.6f}")
    print(f"    Wilson lower:      {wilson:.6f}")
    print(f"    Token agreement:   {ta_rate:.6f}")
    print(f"    Compressed PPL:    {compressed_ppl:.4f}")
    print(f"    Flipped tokens:    {flipped}")
    print(f"    Peak VRAM:         {peak_vram/1024**2:.0f} MB")
    return results


def generate_texts(model, tokenizer, prompts, max_new_tokens=128, label=""):
    reset_peak_memory()
    times = []
    outputs = []
    for i, prompt in enumerate(prompts):
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        input_len = inputs.input_ids.shape[1]
        t0 = time.time()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                temperature=0.0, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        elapsed = time.time() - t0
        times.append(elapsed)
        text = tokenizer.decode(out_ids[0][input_len:], skip_special_tokens=True)
        outputs.append(text)
        print(f"    [{i+1}/{len(prompts)}] generated {out_ids.shape[1]-input_len} tokens in {elapsed:.1f}s")
    peak = get_peak_memory()
    avg_speed = max_new_tokens / (sum(times) / len(times)) if times else 0
    return outputs, {
        "label": label,
        "num_prompts": len(prompts),
        "total_time_s": round(sum(times), 1),
        "avg_time_s": round(sum(times) / len(times), 1),
        "avg_tokens_per_s": round(avg_speed, 1),
        "peak_vram_mb": round(peak / 1024**2, 1),
    }


def compare_generations(base_texts, comp_texts, tokenizer):
    identical = 0
    total_base_tokens = 0
    total_comp_tokens = 0
    matching_tokens = 0
    first20_matches = 0
    total_first20 = 0
    examples = []

    for i, (b, c) in enumerate(zip(base_texts, comp_texts)):
        bs, cs = b.strip(), c.strip()
        match = (bs == cs)
        if match:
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

        examples.append({
            "prompt_index": i,
            "match": match,
            "baseline_preview": bs[:120],
            "compressed_preview": cs[:120],
        })

    return {
        "identical_count": identical,
        "prompt_count": len(base_texts),
        "identical_rate": round(identical / len(base_texts), 4),
        "token_agreement": round(matching_tokens / max(total_base_tokens, 1), 4),
        "first20_agreement": round(first20_matches / max(total_first20, 1), 4),
        "total_base_tokens": total_base_tokens,
        "total_comp_tokens": total_comp_tokens,
        "matching_tokens": matching_tokens,
        "examples": examples,
    }


# ═══════════════════════════════════════════════════════════════════════
# STEP 1: Equivalence — Packed vs in-memory (1.7B, small)
# ═══════════════════════════════════════════════════════════════════════
section("STEP 1: Packed vs In-Memory Equivalence (1.7B)")

model_id_17b = "Qwen/Qwen3-1.7B"
tokenizer_eq = AutoTokenizer.from_pretrained(model_id_17b, trust_remote_code=True)
tokenizer_eq.pad_token = tokenizer_eq.eos_token

# Build in-memory cuda_groupwise_int8
print("\n  Building in-memory cuda_groupwise_int8...")
model_mem = AutoModelForCausalLM.from_pretrained(
    model_id_17b, torch_dtype=torch.float16, device_map=device,
    trust_remote_code=True,
)
model_mem.eval()
from cmelt.activation_stats import collect_activation_stats
from cmelt.awq_quant import apply_awq_packing
from cmelt.logits import BaselineCache

stats = collect_activation_stats(model_mem, tokenizer_eq, ["What is AI?"], max_length=64, device=device, clear_cache=True)
replaced = apply_awq_packing(model_mem, stats, bits=8, group_size=32, symmetric=False, alpha=0.6,
                              module_alpha={"o_proj": 0.70, "down_proj": 0.70},
                              backend="cuda_groupwise_int8")
print(f"  In-memory: {len(replaced)} modules packed")
torch.cuda.empty_cache()

# Build packed model from disk
print("\n  Building packed model from disk...")
model_packed, _ = load_packed(model_id_17b, "outputs/phase11c/qwen3_1_7b/packed")

# Compare on a few prompts
prompts_eq = []
with open("data/eval_prompts_mini.jsonl") as f:
    for line in f:
        prompts_eq.append(json.loads(line)["text"])
        if len(prompts_eq) >= 3:
            break

eq_results = []
for prompt in prompts_eq:
    inputs = tokenizer_eq(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        logits_mem = model_mem(**inputs).logits
        logits_packed = model_packed(**inputs).logits
    diff = (logits_mem - logits_packed).abs()
    eq_results.append({
        "prompt": prompt[:50],
        "max_diff": round(diff.max().item(), 6),
        "mean_diff": round(diff.mean().item(), 8),
        "gen_match": bool((logits_mem.argmax(dim=-1) == logits_packed.argmax(dim=-1)).all().item()),
    })
    print(f"  Prompt: {prompt[:50]}...")
    print(f"    Max logit diff:  {diff.max().item():.6f}")
    print(f"    Mean logit diff: {diff.mean().item():.8f}")
    print(f"    Gen match:       {eq_results[-1]['gen_match']}")
    del logits_mem, logits_packed
    torch.cuda.empty_cache()

del model_mem, model_packed
clear_cuda_cache()

RESULTS["equivalence"] = eq_results


# ═══════════════════════════════════════════════════════════════════════
# STEP 2: 1.7B Packed Cert/PPL (eval_prompts_mini.jsonl, 5 prompts)
# ═══════════════════════════════════════════════════════════════════════
section("STEP 2: 1.7B Packed Cert/PPL Eval")

model_17b, tokenizer_17b = load_packed(model_id_17b, "outputs/phase11c/qwen3_1_7b/packed")

prompts_17b = []
with open("data/eval_prompts_mini.jsonl") as f:
    for line in f:
        prompts_17b.append(json.loads(line)["text"])

# Build cache (FP16 baseline)
print("\n  Collecting FP16 baseline...")
cache_17b_input_ids = []
cache_17b_attention_mask = []
cache_17b_top1 = []

model_fp16_17b = AutoModelForCausalLM.from_pretrained(
    model_id_17b, torch_dtype=torch.float16, device_map=device,
    trust_remote_code=True,
)
model_fp16_17b.eval()

total_loss = 0.0
total_ppl_tokens = 0
for prompt in prompts_17b:
    inputs = tokenizer_17b(prompt, return_tensors="pt", max_length=128, truncation=True).to(device)
    logits = get_teacher_logits(model_fp16_17b, **inputs)
    topvals, topids = logits.topk(k=2, dim=-1)

    cache_17b_input_ids.append(inputs["input_ids"].cpu())
    cache_17b_attention_mask.append(inputs["attention_mask"].cpu())
    cache_17b_top1.append(topids[..., 0].cpu())

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = inputs["input_ids"][:, 1:].contiguous()
    loss_fct = torch.nn.CrossEntropyLoss(reduction="sum", ignore_index=tokenizer_17b.pad_token_id)
    loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
    total_loss += loss.item()
    total_ppl_tokens += int((shift_labels != tokenizer_17b.pad_token_id).sum().item())

    del logits
    torch.cuda.empty_cache()

baseline_ppl_17b = math.exp(total_loss / total_ppl_tokens) if total_ppl_tokens > 0 else 0.0
print(f"  Baseline PPL: {baseline_ppl_17b:.4f}")

del model_fp16_17b
clear_cuda_cache()

cache_17b = {
    "input_ids": cache_17b_input_ids,
    "attention_mask": cache_17b_attention_mask,
    "baseline_top1_id": cache_17b_top1,
}
r_17b = cert_eval(model_17b, tokenizer_17b, cache_17b, "1.7B Packed (5 prompts, max_len=128)")
r_17b["baseline_ppl"] = round(baseline_ppl_17b, 4)
r_17b["ppl_delta"] = round(r_17b["compressed_ppl"] - baseline_ppl_17b, 4)
print(f"    Baseline PPL:      {baseline_ppl_17b:.4f}")
print(f"    PPL delta:         {r_17b['ppl_delta']:.4f}")

RESULTS["1.7B_cert"] = r_17b

del model_17b
clear_cuda_cache()


# ═══════════════════════════════════════════════════════════════════════
# STEP 3: 4B Packed Cert/PPL (eval_prompts_long.jsonl, 20 prompts)
# ═══════════════════════════════════════════════════════════════════════
section("STEP 3: 4B Packed Cert/PPL Eval")

model_id_4b = "Qwen/Qwen3-4B"
model_4b, tokenizer_4b = load_packed(model_id_4b, "outputs/phase11c/qwen3_4b/packed", max_length=256)

# Load Phase 7 cached baseline (60 prompts)
print("\n  Loading Phase 7 baseline cache (60 prompts)...")
cache_4b = torch.load("outputs/phase7/baseline_cache.pt", map_location="cpu")
print(f"  Loaded {len(cache_4b['input_ids'])} prompts")
print(f"  Baseline PPL (from metadata): {cache_4b['metadata'].get('baseline_ppl', 'unknown')}")

r_4b = cert_eval(model_4b, tokenizer_4b, cache_4b, "4B Packed (60 prompts, max_len=256)")
r_4b["baseline_ppl"] = round(cache_4b["metadata"].get("baseline_ppl", 0), 4)
r_4b["ppl_delta"] = round(r_4b["compressed_ppl"] - cache_4b["metadata"].get("baseline_ppl", 0), 4)
print(f"    Baseline PPL:      {r_4b['baseline_ppl']:.4f}")
print(f"    PPL delta:         {r_4b['ppl_delta']:.4f}")

RESULTS["4B_cert"] = r_4b

del model_4b
clear_cuda_cache()


# ═══════════════════════════════════════════════════════════════════════
# STEP 4: 4B Generation Eval (10 prompts, max_new_tokens=128)
# ═══════════════════════════════════════════════════════════════════════
section("STEP 4: 4B Generation Eval")

# Load packed 4B again for generation
model_4b_gen, tokenizer_4b_gen = load_packed(model_id_4b, "outputs/phase11c/qwen3_4b/packed", max_length=512)

# Load prompts
gen_prompts = []
with open("data/eval_prompts_long.jsonl") as f:
    for line in f:
        gen_prompts.append(json.loads(line)["text"])

# Use first 10 for generation
gen_prompts = gen_prompts[:10]
print(f"\n  Using {len(gen_prompts)} prompts for generation eval")

# Load Phase 7 FP16 baseline outputs
print("\n  Loading Phase 7 FP16 baseline outputs...")
base_outputs = []
with open("outputs/phase7/baseline_outputs.txt", "r", encoding="utf-8") as f:
    content = f.read()
sections = content.split("=== Prompt ")[1:]
for sec in sections[:10]:
    lines = sec.strip().split("\n")
    output_lines = []
    in_output = False
    for line in lines:
        if line.startswith("--- Output ---"):
            in_output = True
            continue
        if in_output and not line.startswith("=== Prompt "):
            output_lines.append(line)
    base_outputs.append("\n".join(output_lines).strip())

print(f"  Loaded {len(base_outputs)} baseline outputs")

# Generate with packed model
print("\n  Generating with packed 4B...")
comp_outputs, gen_metrics = generate_texts(
    model_4b_gen, tokenizer_4b_gen, gen_prompts,
    max_new_tokens=128, label="4B Packed",
)

# Compare
print("\n  Comparing against FP16 baseline...")
gen_comparison = compare_generations(base_outputs, comp_outputs, tokenizer_4b_gen)

print(f"\n    Identical generations: {gen_comparison['identical_count']}/{gen_comparison['prompt_count']} = {gen_comparison['identical_rate']:.2%}")
print(f"    Token agreement:       {gen_comparison['token_agreement']:.2%}")
print(f"    First-20 agreement:    {gen_comparison['first20_agreement']:.2%}")
print(f"    Speed:                 {gen_metrics['avg_tokens_per_s']} tok/s")
print(f"    Peak VRAM:             {gen_metrics['peak_vram_mb']:.0f} MB")

for ex in gen_comparison["examples"]:
    status = "IDENTICAL" if ex["match"] else "DIFFERENT"
    print(f"\n    Prompt {ex['prompt_index']+1}: {status}")
    print(f"      Baseline:  {ex['baseline_preview'][:100]}...")
    print(f"      Compressed: {ex['compressed_preview'][:100]}...")

RESULTS["4B_generation"] = gen_comparison
RESULTS["4B_generation_speed"] = gen_metrics

del model_4b_gen
clear_cuda_cache()


# ═══════════════════════════════════════════════════════════════════════
# STEP 5: 4B VRAM Breakdown
# ═══════════════════════════════════════════════════════════════════════
section("STEP 5: VRAM Analysis")

vram_analysis = {
    "rtx_4060_limit_mb": 8192,
    "fp16_model_theoretical_mb": 7672,
    "packed_checkpoint_disk_mb": round(os.path.getsize("outputs/phase11c/qwen3_4b/packed/packed_tensors.safetensors") / 1024**2, 1),
    "4B_cert_peak_mb": RESULTS["4B_cert"]["peak_vram_mb"],
    "4B_generation_peak_mb": RESULTS["4B_generation_speed"]["peak_vram_mb"],
    "load_peak_mb": 4904,
    "generation_peak_mb": RESULTS["4B_generation_speed"]["peak_vram_mb"],
    "cert_eval_peak_mb": RESULTS["4B_cert"]["peak_vram_mb"],
    "fits_in_8gb_4060": (
        RESULTS["4B_cert"]["peak_vram_mb"] < 8000
        and RESULTS["4B_generation_speed"]["peak_vram_mb"] < 8000
    ),
}

print(f"\n  RTX 4060 8GB limit:       {vram_analysis['rtx_4060_limit_mb']} MB")
print(f"  FP16 model (theoretical): {vram_analysis['fp16_model_theoretical_mb']} MB")
print(f"  Packed checkpoint (disk): {vram_analysis['packed_checkpoint_disk_mb']} MB")
print(f"  4B Load peak:             {vram_analysis['load_peak_mb']} MB")
print(f"  4B Cert eval peak:        {vram_analysis['cert_eval_peak_mb']} MB")
print(f"  4B Generation peak:       {vram_analysis['generation_peak_mb']} MB")
print(f"  Fits in 8GB:              {vram_analysis['fits_in_8gb_4060']}")

RESULTS["vram"] = vram_analysis


# ═══════════════════════════════════════════════════════════════════════
# STEP 6: Summary
# ═══════════════════════════════════════════════════════════════════════
section("PHASE 11d FINAL SUMMARY")

# 1.7B metrics
r17 = RESULTS["1.7B_cert"]
print(f"\n  1.7B Packed:")
print(f"    Cert rate:         {r17['cert_rate']}")
print(f"    Token agreement:   {r17['token_agreement']}")
print(f"    PPL delta:         {r17['ppl_delta']}")
print(f"    Flipped tokens:    {r17['flipped_tokens']}/{r17['valid_tokens']}")
print(f"    Peak VRAM:         {r17['peak_vram_mb']} MB")

# 4B metrics
r4c = RESULTS["4B_cert"]
print(f"\n  4B Packed:")
print(f"    Cert rate:         {r4c['cert_rate']}")
print(f"    Wilson lower:      {r4c['wilson_lower']}")
print(f"    Token agreement:   {r4c['token_agreement']}")
print(f"    PPL delta:         {r4c['ppl_delta']}")
print(f"    Flipped tokens:    {r4c['flipped_tokens']}/{r4c['valid_tokens']}")
print(f"    Cert eval VRAM:    {r4c['peak_vram_mb']} MB")

r4g = RESULTS["4B_generation"]
r4s = RESULTS["4B_generation_speed"]
print(f"\n  4B Generation vs FP16:")
print(f"    Identical rate:    {r4g['identical_rate']:.2%}")
print(f"    Token agreement:   {r4g['token_agreement']:.2%}")
print(f"    First-20 agree:    {r4g['first20_agreement']:.2%}")
print(f"    Avg tokens/sec:    {r4s['avg_tokens_per_s']}")
print(f"    Generation VRAM:   {r4s['peak_vram_mb']} MB")

# Phase 7 comparison
print(f"\n  Phase 7 (torch_dequant) comparison:")
print(f"    Phase 7 cert rate:       0.991412")
print(f"    Phase 7 flipped:         79/9199")
print(f"    Phase 7 generation VRAM: 12045 MB")
print(f"    Phase 7 cert VRAM:       12603 MB")
print(f"    Phase 7 gen identical:   70%")
print(f"    Phase 7 PPL delta:       +0.351")
print(f"    Speed ratio:             1.55x of FP16")

v = RESULTS["vram"]
print(f"\n  Final verdict:")
print(f"    VRAM fits 8GB:           {v['fits_in_8gb_4060']}")
print(f"    Cert rate >= 0.990:      {r4c['cert_rate'] >= 0.990}")
print(f"    PPL delta reasonable:    {r4c['ppl_delta'] < 0.5}")
print(f"    Generation sane:         {r4g['identical_rate'] > 0.3}")

# Save all results
with open(os.path.join(EVAL_DIR, "phase11d_results.json"), "w") as f:
    json.dump(RESULTS, f, indent=2, default=str)
print(f"\n  Results saved to {EVAL_DIR}/phase11d_results.json")
