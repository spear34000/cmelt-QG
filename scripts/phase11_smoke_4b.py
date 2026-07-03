"""Phase 11b 4B smoke: Qwen3-4B + cuda_groupwise_int8 (short)."""
import torch, json, sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from transformers import AutoTokenizer, AutoModelForCausalLM
from cmelt.activation_stats import collect_activation_stats
from cmelt.awq_quant import apply_awq_packing

device = "cuda"
model_id = "Qwen/Qwen3-4B"
print(f"Loading {model_id}...")
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.float16, device_map=device,
    trust_remote_code=True,
)
model.eval()
print(f"  Loaded in {time.time()-t0:.1f}s")

base_mem = torch.cuda.max_memory_allocated(device) / 1024**2
print(f"  Base model VRAM: {base_mem:.0f} MB")

# ── Load prompts
prompts = []
with open("data/eval_prompts_mini.jsonl", "r") as f:
    for line in f:
        prompts.append(json.loads(line)["text"])
        if len(prompts) >= 4:
            break
print(f"  {len(prompts)} prompts")

# ── Collect activation stats (very small)
print("\nCollecting activation stats (4 prompts, max_len=64)...")
stats = collect_activation_stats(
    model, tokenizer, prompts, max_length=64,
    device=device, clear_cache=True,
)
print(f"  Stats for {len(stats)} modules")

# ── Apply AWQ + cuda_groupwise_int8
print("\nApplying AWQ + cuda_groupwise_int8 packing...")
replaced = apply_awq_packing(
    model, stats, bits=8, group_size=32,
    symmetric=False, alpha=0.60,
    module_alpha={"o_proj": 0.70, "down_proj": 0.70},
    backend="cuda_groupwise_int8",
)
torch.cuda.empty_cache()
print(f"  Replaced {len(replaced)} modules")
packing_mem = torch.cuda.max_memory_allocated(device) / 1024**2
print(f"  Peak VRAM during packing: {packing_mem:.0f} MB")

# ── Forward smoke
print("\nRunning forward smoke test...")
inp = tokenizer("The capital of France is", return_tensors="pt").to(device)
with torch.no_grad():
    out = model(**inp)
logits = out.logits
print(f"  Logits shape: {logits.shape}")
print(f"  Logits finite: {torch.isfinite(logits).all().item()}")
print(f"  Logits range: [{logits.min().item():.2f}, {logits.max().item():.2f}]")
fwd_mem = torch.cuda.max_memory_allocated(device) / 1024**2
print(f"  Peak VRAM forward: {fwd_mem:.0f} MB")

# ── Generation smoke (5 tokens)
print("\nRunning generation smoke (5 tokens)...")
gen_out = model.generate(
    **inp, max_new_tokens=5, do_sample=False, pad_token_id=tokenizer.eos_token_id,
)
gen_text = tokenizer.decode(gen_out[0])
print(f"  Generated: \"{gen_text}\"")
print(f"  Generation output length: {gen_out.shape[1]} tokens")
gen_mem = torch.cuda.max_memory_allocated(device) / 1024**2
print(f"  Peak VRAM generation: {gen_mem:.0f} MB")

# Check backends
from cmelt.quant import PackedIntLinear
n_cuda = sum(1 for m in model.modules() if isinstance(m, PackedIntLinear) and m._backend_resolved == "cuda_groupwise_int8")
n_other = sum(1 for m in model.modules() if isinstance(m, PackedIntLinear) and m._backend_resolved != "cuda_groupwise_int8")
print(f"  Backend resolution: cuda_groupwise_int8={n_cuda}, other={n_other}")

print("\n" + "=" * 60)
results = {
    "logits_finite": bool(torch.isfinite(logits).all().item()),
    "generation_sane": "Paris" in gen_text,
    "backend_all_cuda_gw": n_other == 0,
    "peak_vram_forward_mb": fwd_mem,
    "peak_vram_generation_mb": gen_mem,
}
for k, v in results.items():
    status = "PASS" if v else "FAIL"
    if isinstance(v, bool):
        print(f"  {k:40s}: {status}")
    else:
        print(f"  {k:40s}: {v}")

print(f"\n  {'=== SMOKE TEST PASSED ===' if all(v or not isinstance(v, bool) for k, v in results.items() if isinstance(v, bool)) else '=== SMOKE TEST FAILED ==='}")
