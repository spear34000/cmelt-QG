"""
End-to-end pipeline: all6_packed on Qwen3-1.7B.

1. Collect baseline (256 calib prompts)
2. Apply all6_packed (6-bit PackedIntLinear, gs=64)
3. Measure cert, flips, PPL, VRAM, memory
4. Generation comparison (20 eval prompts, greedy)
5. Save results to JSON
"""
import json, math, os, sys, time, gc
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import numpy as np

from cmelt.model_loader import (
    load_model_and_tokenizer, get_teacher_logits,
    get_gpu_name, clear_cuda_cache, reset_peak_memory, get_peak_memory,
)
from cmelt.prompts import load_prompts
from cmelt.quant import apply_mixed_packing, PackedIntLinear
from cmelt.certificate import direct_decision_cert_rate, wilson_lower_bound
from cmelt.lora_eval import estimate_mixed_memory

SEED = 42
MAX_LENGTH = 128
MAX_NEW_TOKENS = 128
NUM_CALIB = 256
NUM_EVAL = 20
torch.manual_seed(SEED)
np.random.seed(SEED)
device = "cuda"

def teacher_forward(model, tokenizer, prompt, max_len=MAX_LENGTH):
    ins = tokenizer(prompt, return_tensors="pt", max_length=max_len, truncation=True, padding=False)
    iid = ins["input_ids"].to(device)
    msk = ins["attention_mask"].to(device)
    logits = get_teacher_logits(model, iid, msk)
    return iid, msk, logits

def compute_ppl(logits, input_ids, mask, tokenizer):
    active = mask.bool()
    sl = logits[:, :-1, :].contiguous()
    slb = input_ids[:, 1:].contiguous()
    lf = torch.nn.CrossEntropyLoss(reduction="sum", ignore_index=tokenizer.pad_token_id)
    loss = lf(sl.view(-1, sl.size(-1)), slb.view(-1)).item()
    tokens = int((slb != tokenizer.pad_token_id).sum().item())
    return loss, tokens

def collect_baseline(model, tokenizer, prompts):
    top1_ids, margins, iids, masks = [], [], [], []
    total_loss, total_tokens = 0.0, 0
    for p in prompts:
        iid, msk, logits = teacher_forward(model, tokenizer, p)
        topv, topi = logits.topk(k=2, dim=-1)
        top1_ids.append(topi[..., 0].cpu())
        margins.append((topv[..., 0] - topv[..., 1]).cpu())
        iids.append(iid.cpu())
        masks.append(msk.cpu())
        loss, tokens = compute_ppl(logits, iid, msk, tokenizer)
        total_loss += loss
        total_tokens += tokens
        clear_cuda_cache()
    ppl = math.exp(total_loss / total_tokens) if total_tokens > 0 else float("inf")
    return top1_ids, margins, iids, masks, ppl, total_tokens

def evaluate_packed(model, tokenizer, baseline_data):
    top1_ids, margins, iids, masks, baseline_ppl, _ = baseline_data
    total_v, total_s, total_a, total_loss, total_t = 0, 0, 0, 0.0, 0
    for i in range(len(top1_ids)):
        iid = iids[i].to(device); msk = masks[i].to(device); b1 = top1_ids[i].to(device)
        logits = get_teacher_logits(model, iid, msk)
        active = msk.bool(); vc = int(active.sum().item()); total_v += vc
        _, pm = direct_decision_cert_rate(logits, b1)
        safe = (pm[active] > 0)
        total_s += int(safe.sum().item())
        ca = logits.argmax(dim=-1)
        total_a += int((ca[active] == b1[active]).sum().item())
        loss, tokens = compute_ppl(logits, iid, msk, tokenizer)
        total_loss += loss; total_t += tokens
        del logits
    cert = total_s / total_v if total_v > 0 else 0.0
    ta = total_a / total_v if total_v > 0 else 0.0
    ppl = math.exp(total_loss / total_t) if total_t > 0 else float("inf")
    return cert, ta, ppl, total_v - total_s, total_v

def generate(model, tokenizer, prompts, max_new=MAX_NEW_TOKENS):
    results, times = [], []
    for p in prompts:
        ins = tokenizer(p, return_tensors="pt").to(device)
        inp_len = ins.input_ids.shape[1]
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**ins, max_new_tokens=max_new, temperature=0.0,
                                 do_sample=False, pad_token_id=tokenizer.eos_token_id)
        times.append(time.time() - t0)
        results.append(tokenizer.decode(out[0][inp_len:], skip_special_tokens=True))
    return results, sum(times)

# ====== LOAD ======
print("=" * 60)
print("PIPELINE: all8_packed per-channel asym on Qwen3-1.7B")
print("=" * 60)
print(f"GPU: {get_gpu_name()}")
print(f"PyTorch: {torch.__version__}")

# Load calib + eval prompts
calib_prompts = load_prompts("data/calib_prompts.jsonl")[:NUM_CALIB]
eval_prompts = load_prompts("data/eval_prompts.jsonl")[:NUM_EVAL]
print(f"Calib: {len(calib_prompts)}, Eval: {len(eval_prompts)}, max_len={MAX_LENGTH}")

# Load model
print("\nLoading model...")
model, tokenizer = load_model_and_tokenizer(
    "Qwen/Qwen3-1.7B", "float16", "cuda:0", True, False, MAX_LENGTH)
model.eval()
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

fp16_params_mem = sum(p.numel() * p.element_size() for p in model.parameters())
print(f"FP16 params: {fp16_params_mem / 1024**2:.0f} MB")

# ====== BASELINES (before packing) ======
print(f"\nCollecting calib baseline on {NUM_CALIB} prompts...")
reset_peak_memory()
calib_baseline = collect_baseline(model, tokenizer, calib_prompts)
baseline_peak = get_peak_memory()
print(f"  PPL: {calib_baseline[4]:.4f}, Valid tokens: {calib_baseline[5]}")
print(f"  Peak VRAM: {baseline_peak / 1024**2:.1f} MB")

print(f"\nCollecting eval baseline on {NUM_EVAL} prompts...")
eval_baseline = collect_baseline(model, tokenizer, eval_prompts)
print(f"  PPL: {eval_baseline[4]:.4f}, Valid tokens: {eval_baseline[5]}")

# ====== PACKING ======
print("\nApplying all6_packed...")
bp = {k: 8 for k in ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]}
bp["embed_tokens"] = 16
bp["lm_head"] = 16
pm = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
# Per-channel: group_size=8192 so it maps to per-output-channel for all modules
apply_mixed_packing(model, bp, pm, group_size=8192, int4_group_size=8192, symmetric=False)

packed_count = sum(1 for m in model.modules() if isinstance(m, (PackedIntLinear,)))
print(f"  PackedIntLinear modules: {packed_count}")
mixed_mem = estimate_mixed_memory(model)
ratio = fp16_params_mem / mixed_mem if mixed_mem > 0 else 1.0
print(f"  Memory: {fp16_params_mem/1024**2:.0f} MB -> {mixed_mem/1024**2:.0f} MB ({ratio:.2f}x)")

# ====== CALIB VERIFY ======
print(f"\nVerifying on calib ({NUM_CALIB} prompts)...")
reset_peak_memory()
calib_cert, calib_ta, calib_ppl, calib_flips, calib_valid = evaluate_packed(
    model, tokenizer, calib_baseline)
calib_peak = get_peak_memory()
calib_ppl_d = calib_ppl - calib_baseline[4]
print(f"  Cert: {calib_cert:.6f}, Token agreement: {calib_ta:.6f}")
print(f"  PPL: {calib_baseline[4]:.4f} -> {calib_ppl:.4f} (d={calib_ppl_d:+.4f})")
print(f"  Flips: {calib_flips}/{calib_valid} ({calib_flips/max(calib_valid,1)*100:.1f}%)")
print(f"  Peak VRAM: {calib_peak / 1024**2:.1f} MB")

# ====== EVAL VERIFY ======
print(f"\nVerifying on eval ({NUM_EVAL} prompts)...")
eval_cert, eval_ta, eval_ppl, eval_flips, eval_valid = evaluate_packed(
    model, tokenizer, eval_baseline)
eval_ppl_d = eval_ppl - eval_baseline[4]
print(f"  Cert: {eval_cert:.6f}, Token agreement: {eval_ta:.6f}")
print(f"  PPL: {eval_baseline[4]:.4f} -> {eval_ppl:.4f} (d={eval_ppl_d:+.4f})")
print(f"  Flips: {eval_flips}/{eval_valid} ({eval_flips/max(eval_valid,1)*100:.1f}%)")

calib_wilson = wilson_lower_bound(calib_valid - calib_flips, calib_valid, z=1.96)
eval_wilson = wilson_lower_bound(eval_valid - eval_flips, eval_valid, z=1.96)

# ====== GENERATION COMPARISON ======
print(f"\nGeneration comparison ({NUM_EVAL} eval prompts, greedy)...")

# Generate with packed model
reset_peak_memory()
packed_outputs, pack_time = generate(model, tokenizer, eval_prompts)
gen_peak = get_peak_memory()

# Reload baseline model for comparison
print("Reloading baseline for generation...")
del model; clear_cuda_cache(); gc.collect()
model_base, _ = load_model_and_tokenizer(
    "Qwen/Qwen3-1.7B", "float16", "cuda:0", True, False, MAX_LENGTH)
model_base.eval()
base_outputs, base_time = generate(model_base, tokenizer, eval_prompts)
del model_base; clear_cuda_cache()

# Compare
identical = 0
matching_tokens = 0
total_base_t = 0
total_pack_t = 0
tokenize = tokenizer.tokenize

print()
for i in range(NUM_EVAL):
    b = base_outputs[i].strip()
    p = packed_outputs[i].strip()
    same = b == p
    if same: identical += 1
    bt = tokenize(b) if b else []
    pt = tokenize(p) if p else []
    total_base_t += len(bt)
    total_pack_t += len(pt)
    for j in range(min(len(bt), len(pt))):
        if bt[j] == pt[j]:
            matching_tokens += 1
    status = "IDENTICAL" if same else "DIFFERENT"
    print(f"  [{i+1}] {status}")
    print(f"    Base: {b[:100]}...")
    print(f"    Pack: {p[:100]}...")

token_agree_gen = matching_tokens / max(total_base_t, total_pack_t, 1)
prompt_agree = identical / NUM_EVAL
speed_ratio = pack_time / base_time if base_time > 0 else 0

print()
print(f"  Identical prompts: {identical}/{NUM_EVAL} = {prompt_agree:.2%}")
print(f"  Token-level agreement: {matching_tokens}/{max(total_base_t,total_pack_t)} = {token_agree_gen:.2%}")
print(f"  Baseline gen: {base_time:.1f}s, Packed gen: {pack_time:.1f}s")
print(f"  Speed ratio: {speed_ratio:.2f}x")
print(f"  Gen peak VRAM: {gen_peak / 1024**2:.1f} MB")

# ====== SAVE RESULTS ======
output_dir = "outputs/pipeline_all8_packed_perchannel_asym"
os.makedirs(output_dir, exist_ok=True)

results = {
    "config": "all8_packed_perchannel_asym",
    "model_id": "Qwen/Qwen3-1.7B",
    "gpu": get_gpu_name(),
    "torch_version": torch.__version__,
    "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    "seed": SEED,
    "max_length": MAX_LENGTH,
    "max_new_tokens": MAX_NEW_TOKENS,
    "calib_prompts": NUM_CALIB,
    "eval_prompts": NUM_EVAL,
    "bit_plan": bp,
    "pack_modules": pm,
    "group_size": 8192,
    "int4_group_size": 8192,
    "quant_mode": "per_channel_asymmetric",
    "symmetric": False,
    "memory": {
        "fp16_params_mb": round(fp16_params_mem / 1024**2, 1),
        "mixed_estimate_mb": round(mixed_mem / 1024**2, 1),
        "compression_ratio": round(ratio, 3),
        "calib_peak_vram_mb": round(calib_peak / 1024**2, 1),
        "gen_peak_vram_mb": round(gen_peak / 1024**2, 1),
    },
    "calib_metrics": {
        "cert": round(calib_cert, 6),
        "token_agreement": round(calib_ta, 6),
        "baseline_ppl": round(calib_baseline[4], 4),
        "compressed_ppl": round(calib_ppl, 4),
        "ppl_delta": round(calib_ppl_d, 4),
        "flipped_tokens": calib_flips,
        "valid_tokens": calib_valid,
        "wilson_lower_95": round(calib_wilson, 6),
    },
    "eval_metrics": {
        "cert": round(eval_cert, 6),
        "token_agreement": round(eval_ta, 6),
        "baseline_ppl": round(eval_baseline[4], 4),
        "compressed_ppl": round(eval_ppl, 4),
        "ppl_delta": round(eval_ppl_d, 4),
        "flipped_tokens": eval_flips,
        "valid_tokens": eval_valid,
        "wilson_lower_95": round(eval_wilson, 6),
    },
    "generation": {
        "identical_prompts": identical,
        "total_prompts": NUM_EVAL,
        "prompt_agreement": round(prompt_agree, 4),
        "token_agreement": round(token_agree_gen, 4),
        "matching_tokens": matching_tokens,
        "total_base_tokens": total_base_t,
        "total_packed_tokens": total_pack_t,
        "baseline_time_s": round(base_time, 1),
        "packed_time_s": round(pack_time, 1),
        "speed_ratio": round(speed_ratio, 2),
    },
    "note": "Per-channel asymmetric. gs=16 asym at outputs/pipeline_all8_packed_gs16_asym. gs=32 asym at outputs/pipeline_all8_packed_gs32_asym. Previous Config 20 results INVALIDATED.",
}

with open(os.path.join(output_dir, "pipeline_results.json"), "w") as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {output_dir}/pipeline_results.json")
print("=" * 60)
print("PIPELINE COMPLETE")
print("=" * 60)
