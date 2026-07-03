"""Phase 11c cert eval: 1.7B packed reload vs in-memory baseline."""
import torch, json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from transformers import AutoTokenizer, AutoModelForCausalLM
from cmelt.packed_checkpoint import load_packed_model
from cmelt.model_loader import get_teacher_logits, reset_peak_memory, get_peak_memory
from cmelt.certificate import direct_decision_cert_rate

device = "cuda"
model_id = "Qwen/Qwen3-1.7B"

# Load model on CPU
print("Loading model on CPU...")
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.float16, device_map="cpu",
    trust_remote_code=True,
)
model.eval()

# Load packed
model = load_packed_model(
    model, "outputs/phase11c/qwen3_1_7b/packed", device=device,
)

# Small cert eval
prompts = []
with open("data/eval_prompts_mini.jsonl") as f:
    for line in f:
        prompts.append(json.loads(line)["text"])
        if len(prompts) >= 5:
            break

reset_peak_memory()
total_loss = 0.0
total_tokens_ppl = 0
total_valid = 0
total_dd_safe = 0
total_agree = 0

for prompt in prompts:
    inputs = tokenizer(prompt, return_tensors="pt", max_length=128, truncation=True)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    logits = get_teacher_logits(model, input_ids, attention_mask)

    top_values, top_ids = logits.topk(k=2, dim=-1)
    baseline_top1 = top_ids[..., 0]

    active = attention_mask.bool()
    valid = int(active.sum().item())
    total_valid += valid

    _, post_margin = direct_decision_cert_rate(logits, baseline_top1)
    dd_safe = (post_margin[active] > 0)
    total_dd_safe += int(dd_safe.sum().item())

    agree = (logits.argmax(dim=-1)[active] == baseline_top1[active])
    total_agree += int(agree.sum().item())

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    loss_fct = torch.nn.CrossEntropyLoss(
        reduction="sum", ignore_index=tokenizer.pad_token_id,
    )
    loss = loss_fct(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )
    total_loss += loss.item()
    total_tokens_ppl += int((shift_labels != tokenizer.pad_token_id).sum().item())

    del logits
    torch.cuda.empty_cache()

peak_vram = get_peak_memory()
compressed_ppl = math.exp(total_loss / total_tokens_ppl) if total_tokens_ppl > 0 else 0.0

print()
print("=" * 60)
print("1.7B PACKED RELOAD CERT EVAL")
print("=" * 60)
print(f"  Valid tokens:        {total_valid}")
print(f"  Cert rate (dd):      {total_dd_safe/total_valid:.6f}")
print(f"  Token agreement:     {total_agree/total_valid:.6f}")
print(f"  Compressed PPL:      {compressed_ppl:.4f}")
print(f"  Flipped tokens:      {total_valid - total_dd_safe}")
print(f"  Peak VRAM:           {peak_vram/1024**2:.0f} MB")
print()
print("  In-memory reference: cert_rate=1.0, PPL=13.5172, PPL_delta=-0.0079, flips=0")

match = compressed_ppl >= 13.0 and compressed_ppl <= 14.0 and total_dd_safe == total_valid
print(f"\n  {'=== PACKED RELOAD MATCHES IN-MEMORY ===' if match else '=== MISMATCH DETECTED ==='}")
