"""Run Phase 8 certificate eval with torch_int8pack backend."""
import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from cmelt.model_loader import load_model_and_tokenizer
from cmelt.logits import BaselineCache
from cmelt.activation_stats import load_activation_stats
from cmelt.awq_quant import apply_awq_packing, verify_awq_model
from cmelt.memory import theoretical_fp16_memory

torch.manual_seed(42)

baseline_cache = BaselineCache.load("outputs/phase7/baseline_cache.pt")
baseline_ppl = baseline_cache.metadata.get("baseline_ppl", None)
print(f"Loaded cache: {baseline_cache.num_prompts} prompts, baseline_ppl={baseline_ppl}")

stats = load_activation_stats("outputs/phase6", prefix="activation_stats")
model, tokenizer = load_model_and_tokenizer(
    model_id="Qwen/Qwen3-4B", dtype="float16", device_map="cuda",
    trust_remote_code=True, enable_thinking=False, max_length=256)
model.eval()
print(f"Model loaded: {torch.cuda.memory_allocated() / 1024**2:.0f} MB")

t0 = time.time()
replaced = apply_awq_packing(model, stats, bits=8, group_size=32,
    symmetric=False, alpha=0.60,
    module_alpha={"o_proj": 0.70, "down_proj": 0.70},
    backend="torch_int8pack")
print(f"Packed {len(replaced)} modules in {time.time() - t0:.1f}s")
torch.cuda.empty_cache()

metrics = verify_awq_model(model, tokenizer, baseline_cache, baseline_ppl, "cuda")
fp16_mem = theoretical_fp16_memory(model)
mem_ratio = fp16_mem / metrics["peak_vram"] if metrics["peak_vram"] > 0 else 1.0

print()
print("=== CERTIFICATE/PPL RESULTS ===")
print(f"  Valid tokens: {metrics['valid_token_count']}")
print(f"  Cert rate: {metrics['direct_decision_cert_rate']:.6f}")
print(f"  Wilson lower (95%): {metrics['direct_decision_wilson_lower_95']:.6f}")
print(f"  Token agreement: {metrics['token_agreement']:.6f}")
print(f"  Baseline PPL: {baseline_ppl:.6f}")
print(f"  Compressed PPL: {metrics['compressed_ppl']:.4f}")
print(f"  PPL delta: {metrics['ppl_delta']:.6f}")
print(f"  Flipped tokens: {metrics['flipped_token_count']}/{metrics['valid_token_count']}")
print(f"  Peak VRAM: {metrics.get('peak_vram', 0) / 1024**2:.1f} MB")
print(f"  Memory ratio vs FP16: {mem_ratio:.2f}x")

result = {
    "valid_tokens": metrics["valid_token_count"],
    "cert_rate": metrics["direct_decision_cert_rate"],
    "wilson_lower_95": metrics["direct_decision_wilson_lower_95"],
    "token_agreement": metrics["token_agreement"],
    "baseline_ppl": baseline_ppl,
    "compressed_ppl": metrics["compressed_ppl"],
    "ppl_delta": metrics["ppl_delta"],
    "flipped_tokens": metrics["flipped_token_count"],
    "peak_vram_mb": metrics.get("peak_vram", 0) / 1024**2,
    "memory_ratio_vs_fp16": mem_ratio,
    "modules_replaced": len(replaced),
}
os.makedirs("outputs/phase8", exist_ok=True)
with open("outputs/phase8/certificate_results.json", "w") as f:
    json.dump(result, f, indent=2)
print(f"\nResults saved to outputs/phase8/certificate_results.json")
