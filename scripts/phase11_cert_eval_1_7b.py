"""Phase 11b small cert/PPL eval: Qwen3-1.7B + cuda_groupwise_int8."""
import torch, gc, json, math, sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from transformers import AutoTokenizer, AutoModelForCausalLM
from cmelt.activation_stats import collect_activation_stats
from cmelt.awq_quant import apply_awq_packing
from cmelt.certificate import direct_decision_cert_rate
from cmelt.logits import BaselineCache
from cmelt.model_loader import get_teacher_logits, reset_peak_memory, get_peak_memory

device = "cuda"
model_id = "Qwen/Qwen3-1.7B"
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

# ── Load prompts
print("\nLoading eval prompts...")
prompts = []
with open("data/eval_prompts_mini.jsonl", "r") as f:
    for line in f:
        prompts.append(json.loads(line)["text"])
        if len(prompts) >= 16:
            break
print(f"  {len(prompts)} prompts")

# ── Build baseline cache manually
print("\nCollecting baseline cache...")
max_length = 128
cache = BaselineCache()
cache.input_ids = []
cache.attention_mask = []
cache.baseline_top1_id = []
cache.baseline_top2_id = []
cache.baseline_top1_logit = []
cache.baseline_top2_logit = []
cache.baseline_margin = []

total_loss = 0.0
total_tokens_ppl = 0

for prompt in prompts:
    inputs = tokenizer(
        prompt, return_tensors="pt",
        max_length=max_length, truncation=True, padding=False,
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    logits = get_teacher_logits(model, input_ids, attention_mask)
    top_values, top_ids = logits.topk(k=2, dim=-1)

    cache.input_ids.append(input_ids.cpu())
    cache.attention_mask.append(attention_mask.cpu())
    cache.baseline_top1_id.append(top_ids[..., 0].cpu())
    cache.baseline_top2_id.append(top_ids[..., 1].cpu())
    cache.baseline_top1_logit.append(top_values[..., 0].cpu())
    cache.baseline_top2_logit.append(top_values[..., 1].cpu())
    cache.baseline_margin.append((top_values[..., 0] - top_values[..., 1]).cpu())

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    loss_fct = torch.nn.CrossEntropyLoss(reduction="sum", ignore_index=tokenizer.pad_token_id)
    loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
    total_loss += loss.item()
    total_tokens_ppl += int((shift_labels != tokenizer.pad_token_id).sum().item())

    del logits
    torch.cuda.empty_cache()

baseline_ppl = math.exp(total_loss / total_tokens_ppl) if total_tokens_ppl > 0 else float("inf")
print(f"  Baseline PPL: {baseline_ppl:.4f}")
print(f"  Valid tokens: {cache.get_total_valid_tokens()}")

# ── Collect activation stats for AWQ
print("\nCollecting activation stats (8 prompts, max_len=128)...")
stats = collect_activation_stats(
    model, tokenizer, prompts[:8], max_length=128,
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

# ── Certificate eval
print("\n" + "=" * 60)
print("CERTIFICATE EVALUATION")
print("=" * 60)

reset_peak_memory()
total_valid = 0
total_dd_safe = 0
total_agree = 0
total_loss = 0.0
total_tokens_ppl = 0

for i in range(cache.num_prompts):
    input_ids = cache.input_ids[i].to(device)
    attention_mask = cache.attention_mask[i].to(device)
    baseline_top1_ids = cache.baseline_top1_id[i].to(device)

    with torch.no_grad():
        compressed_logits = get_teacher_logits(model, input_ids, attention_mask)
    active = attention_mask.bool()
    valid_count = int(active.sum().item())
    total_valid += valid_count

    _, post_margin = direct_decision_cert_rate(compressed_logits, baseline_top1_ids)
    dd_safe = (post_margin[active] > 0)
    total_dd_safe += int(dd_safe.sum().item())

    compressed_argmax = compressed_logits.argmax(dim=-1)
    agree = (compressed_argmax[active] == baseline_top1_ids[active])
    total_agree += int(agree.sum().item())

    shift_logits = compressed_logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    loss_fct = torch.nn.CrossEntropyLoss(reduction="sum", ignore_index=tokenizer.pad_token_id)
    loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
    total_loss += loss.item()
    total_tokens_ppl += int((shift_labels != tokenizer.pad_token_id).sum().item())

    del compressed_logits
    torch.cuda.empty_cache()

peak_vram = get_peak_memory()
dd_rate = total_dd_safe / total_valid if total_valid > 0 else 0.0
ta_rate = total_agree / total_valid if total_valid > 0 else 0.0
compressed_ppl = math.exp(total_loss / total_tokens_ppl) if total_tokens_ppl > 0 else float("inf")
ppl_delta = compressed_ppl - baseline_ppl
flipped = total_valid - total_dd_safe

print(f"  Valid tokens:        {total_valid}")
print(f"  Cert rate (dd):      {dd_rate:.6f}")
print(f"  Token agreement:     {ta_rate:.6f}")
print(f"  Compressed PPL:      {compressed_ppl:.4f}")
print(f"  Baseline PPL:        {baseline_ppl:.4f}")
print(f"  PPL delta:           {ppl_delta:.4f}")
print(f"  Flipped tokens:      {flipped}")
print(f"  Peak VRAM:           {peak_vram/1024**2:.0f} MB")

pass_safe = dd_rate >= 0.995
pass_agree = ta_rate >= 0.990
pass_ppl = ppl_delta <= 0.03
print(f"\n  Safe rate >= 0.995:     {'PASS' if pass_safe else 'FAIL'} ({dd_rate:.6f})")
print(f"  Token agreement >= 0.99: {'PASS' if pass_agree else 'FAIL'} ({ta_rate:.6f})")
print(f"  PPL delta <= 0.03:       {'PASS' if pass_ppl else 'FAIL'} ({ppl_delta:.4f})")
print(f"\n  {'=== EVAL PASSED ===' if (pass_safe and pass_agree and pass_ppl) else '=== EVAL FAILED ==='}")
