"""Phase 11d: 4B generation eval using packed checkpoint."""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from transformers import AutoTokenizer, AutoModelForCausalLM
from cmelt.packed_checkpoint import load_packed_model
from cmelt.model_loader import reset_peak_memory, get_peak_memory, clear_cuda_cache

device = "cuda"

# Load packed 4B
print("Loading packed 4B for generation...")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B", torch_dtype=torch.float16, device_map="cpu",
    trust_remote_code=True,
)
model.eval()
model = load_packed_model(model, "outputs/phase11c/qwen3_4b/packed", device=device)

# Load prompts (first 10 from eval_prompts_long)
gen_prompts = []
with open("data/eval_prompts_long.jsonl") as f:
    for line in f:
        gen_prompts.append(json.loads(line)["text"])
gen_prompts = gen_prompts[:10]
print(f"  {len(gen_prompts)} prompts")

# Load Phase 7 FP16 baseline outputs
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

# Generate
reset_peak_memory()
comp_outputs = []
times = []
for i, prompt in enumerate(gen_prompts):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs.input_ids.shape[1]
    t0 = time.time()
    with torch.no_grad():
        out_ids = model.generate(
            **inputs, max_new_tokens=128,
            temperature=0.0, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.time() - t0
    times.append(elapsed)
    text = tokenizer.decode(out_ids[0][input_len:], skip_special_tokens=True)
    comp_outputs.append(text)
    print(f"  [{i+1}/10] generated {out_ids.shape[1]-input_len} tokens in {elapsed:.1f}s")
    torch.cuda.empty_cache()

gen_peak = get_peak_memory()

# Compare
identical = 0
total_base_tokens = 0
total_matching = 0
first20_matches = 0
total_first20 = 0
examples = []

for i, (b, c) in enumerate(zip(base_outputs, comp_outputs)):
    bs, cs = b.strip(), c.strip()
    match = (bs == cs)
    if match:
        identical += 1

    b_toks = tokenizer.tokenize(bs) if bs else []
    c_toks = tokenizer.tokenize(cs) if cs else []
    total_base_tokens += len(b_toks)
    min_len = min(len(b_toks), len(c_toks))
    for j in range(min_len):
        if b_toks[j] == c_toks[j]:
            total_matching += 1

    f20 = min(20, min_len)
    for j in range(f20):
        if b_toks[j] == c_toks[j]:
            first20_matches += 1
    total_first20 += f20

    examples.append({
        "index": i,
        "match": match,
        "baseline": bs[:120],
        "packed": cs[:120],
    })
    print(f"\n  Prompt {i+1}: {'IDENTICAL' if match else 'DIFFERENT'}")
    print(f"    Baseline: {bs[:100]}...")
    print(f"    Packed:   {cs[:100]}...")

gen_metrics = {
    "identical_count": identical,
    "prompt_count": len(gen_prompts),
    "identical_rate": round(identical / len(gen_prompts), 4),
    "token_agreement": round(total_matching / max(total_base_tokens, 1), 4),
    "first20_agreement": round(first20_matches / max(total_first20, 1), 4),
    "total_base_tokens": total_base_tokens,
    "matching_tokens": total_matching,
    "total_time_s": round(sum(times), 1),
    "avg_time_s": round(sum(times) / len(times), 1),
    "avg_tokens_per_s": round(128 / (sum(times)/len(times)), 1),
    "peak_vram_mb": round(gen_peak / 1024**2, 1),
}

print(f"\n{'='*60}")
print("4B PACKED GENERATION RESULTS")
print(f"{'='*60}")
print(f"  Identical generations: {gen_metrics['identical_count']}/{gen_metrics['prompt_count']} = {gen_metrics['identical_rate']:.2%}")
print(f"  Token agreement:       {gen_metrics['token_agreement']:.2%}")
print(f"  First-20 agreement:    {gen_metrics['first20_agreement']:.2%}")
print(f"  Total time:            {gen_metrics['total_time_s']}s")
print(f"  Avg time/prompt:       {gen_metrics['avg_time_s']}s")
print(f"  Avg tokens/sec:        {gen_metrics['avg_tokens_per_s']}")
print(f"  Peak VRAM:             {gen_metrics['peak_vram_mb']} MB")

# Save results
os.makedirs("outputs/phase11d", exist_ok=True)
with open("outputs/phase11d/gen_results.json", "w") as f:
    json.dump(gen_metrics, f, indent=2)
with open("outputs/phase11d/gen_packed_outputs.txt", "w", encoding="utf-8") as f:
    for i, (p, o) in enumerate(zip(gen_prompts, comp_outputs)):
        f.write(f"=== Prompt {i+1} ===\n{p}\n--- Output ---\n{o}\n\n")
print(f"\n  Saved to outputs/phase11d/")
