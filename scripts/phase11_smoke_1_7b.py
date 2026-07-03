"""Phase 11b smoke test: Qwen3-1.7B + cuda_groupwise_int8 backend."""
import torch, gc, time, json, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from transformers import AutoTokenizer, AutoModelForCausalLM
from cmelt.activation_stats import collect_activation_stats
from cmelt.awq_quant import compute_awq_scale, apply_awq_packing
from cmelt.quant import PackedIntLinear

print("=== Phase 11b Smoke Test: Qwen3-1.7B + cuda_groupwise_int8 ===")
print()

device = "cuda"
model_id = "Qwen/Qwen3-1.7B"
print(f"Loading {model_id}...")
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.float16, device_map=device,
    trust_remote_code=True,
)
model.eval()
t1 = time.time()
print(f"  Loaded in {t1-t0:.1f}s")

# Collect stats (mini calibration)
print()
print("Collecting activation stats (8 prompts, max_len=128)...")
prompts = []
with open("data/calib_prompts_mini.jsonl", "r") as f:
    for line in f:
        prompts.append(json.loads(line)["text"])
        if len(prompts) >= 8:
            break

stats = collect_activation_stats(
    model, tokenizer, prompts, max_length=128,
    device=device, clear_cache=True,
)
print(f"  Collected stats for {len(stats)} modules")

# Apply AWQ packing (compute_awq_scale is called internally by apply_awq_packing)
print()
print("Applying AWQ + cuda_groupwise_int8 packing...")
torch.cuda.reset_peak_memory_stats()
replaced = apply_awq_packing(
    model, stats, bits=8, group_size=32,
    symmetric=False, alpha=0.60,
    module_alpha={"o_proj": 0.70, "down_proj": 0.70},
    backend="cuda_groupwise_int8",
)
t2 = time.time()
peak_pack = torch.cuda.max_memory_allocated() / 1024**2
print(f"  Replaced {len(replaced)} modules in {t2-t1:.1f}s")
print(f"  Peak VRAM during packing: {peak_pack:.0f} MB")

# Forward smoke test
print()
print("Running forward smoke test...")
prompt = "The capital of France is"
inputs = tokenizer(prompt, return_tensors="pt").to(device)
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    outputs = model(**inputs)
logits = outputs.logits
peak_fwd = torch.cuda.max_memory_allocated() / 1024**2
print(f"  Logits shape: {logits.shape}")
print(f"  Logits dtype: {logits.dtype}")
print(f"  Logits finite: {logits.isfinite().all().item()}")
print(f"  Logits range: [{logits.min().item():.2f}, {logits.max().item():.2f}]")
print(f"  Peak VRAM forward: {peak_fwd:.0f} MB")

# Generation test
print()
print("Running generation smoke (10 tokens)...")
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    gen_ids = model.generate(
        inputs.input_ids, max_new_tokens=10,
        do_sample=False, pad_token_id=tokenizer.eos_token_id,
    )
peak_gen = torch.cuda.max_memory_allocated() / 1024**2
gen_text = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
print(f"  Generated: \"{gen_text}\"")
print(f"  Generation output length: {gen_ids.shape[1]} tokens")
print(f"  Peak VRAM generation: {peak_gen:.0f} MB")

# Report backend resolution
count_cuda = 0
count_other = 0
for name, mod in model.named_modules():
    if isinstance(mod, PackedIntLinear):
        if mod._backend_resolved == "cuda_groupwise_int8":
            count_cuda += 1
        else:
            count_other += 1
print(f"  Backend resolution: cuda_groupwise_int8={count_cuda}, other={count_other}")

# Summary
print()
print("=" * 60)
logits_ok = logits.isfinite().all().item()
gen_ok = gen_text is not None and len(gen_text) > 20
backends_ok = count_cuda > 0 and count_other == 0
all_ok = logits_ok and gen_ok and backends_ok

print(f"  Logits finite:        {'PASS' if logits_ok else 'FAIL'}")
print(f"  Generation sane:      {'PASS' if gen_ok else 'FAIL'}")
print(f"  Backend all cuda_gw:  {'PASS' if backends_ok else 'FAIL'}")
print(f"  Peak VRAM forward:    {peak_fwd:.0f} MB")
print(f"  Peak VRAM generation: {peak_gen:.0f} MB")
print()
print(f"  {'=== SMOKE TEST PASSED ===' if all_ok else '=== SMOKE TEST FAILED ==='}")
