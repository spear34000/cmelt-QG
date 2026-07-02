import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from cmelt.model_loader import load_model_and_tokenizer, get_teacher_logits
from cmelt.prompts import load_prompts
from cmelt.logits import BaselineCache

torch.manual_seed(42)
device = "cuda"

all_prompts = load_prompts("data/calib_prompts_long.jsonl")
calib_prompts = all_prompts[:40]  # Match Phase 7: first 40 for PPL
heldout_prompts = all_prompts[40:]  # Last 20 for heldout (will process separately)
print(f"Loaded {len(calib_prompts)} calib + {len(heldout_prompts)} heldout = {len(all_prompts)} total")

model, tokenizer = load_model_and_tokenizer(
    model_id="Qwen/Qwen3-4B",
    dtype="float16",
    device_map="cuda",
    trust_remote_code=True,
    enable_thinking=False,
    max_length=256,
)
model.eval()

cache = BaselineCache()
cache.input_ids = []
cache.attention_mask = []
cache.baseline_top1_id = []
cache.baseline_top2_id = []
cache.baseline_top1_logit = []
cache.baseline_top2_logit = []
cache.baseline_margin = []

for i, prompt in enumerate(all_prompts):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)
    logits = get_teacher_logits(model, inputs.input_ids, inputs.attention_mask)
    logits = logits.squeeze(0)
    sorted_vals, sorted_idx = logits.sort(dim=-1, descending=True)
    top1_id = sorted_idx[:, 0].unsqueeze(0)
    top2_id = sorted_idx[:, 1].unsqueeze(0)
    top1_logit = sorted_vals[:, 0].unsqueeze(0).float()
    top2_logit = sorted_vals[:, 1].unsqueeze(0).float()
    margin = top1_logit - top2_logit
    cache.input_ids.append(inputs.input_ids.cpu())
    cache.attention_mask.append(inputs.attention_mask.cpu())
    cache.baseline_top1_id.append(top1_id.cpu())
    cache.baseline_top2_id.append(top2_id.cpu())
    cache.baseline_top1_logit.append(top1_logit.cpu())
    cache.baseline_top2_logit.append(top2_logit.cpu())
    cache.baseline_margin.append(margin.cpu())
    if i < 40:
        ce = torch.nn.CrossEntropyLoss()(logits[:-1], inputs.input_ids[0, 1:])
        ppl = ce.exp().item()
        if i == 0:
            ppl_sum = ppl
        else:
            ppl_sum += ppl
    print(f"  [{i+1}/{len(all_prompts)}] L={logits.shape[0]}")

# Compute baseline PPL from first 40 prompts only (matching Phase 7)
if len(calib_prompts) > 0:
    cache.metadata["baseline_ppl"] = ppl_sum / len(calib_prompts)
    print(f"Baseline PPL (first {len(calib_prompts)} prompts): {cache.metadata['baseline_ppl']:.4f}")
cache.metadata["num_prompts"] = len(all_prompts)
cache.metadata["max_length"] = 256
print(f"Baseline PPL: {cache.metadata['baseline_ppl']:.4f}")

os.makedirs("outputs/phase7", exist_ok=True)
cache.save("outputs/phase7/baseline_cache.pt")
print("Saved baseline cache to outputs/phase7/baseline_cache.pt")
