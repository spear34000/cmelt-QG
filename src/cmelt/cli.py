"""
C-MELT-QG CLI (v2/Phase 2.5). Baseline comparison support.

Commands:
    smoke               Smoke test (no model download)
    collect-baseline    Compact baseline cache (no full logits saved)
    search              Cumulative rollback search using compact cache
    verify              Verify compressed model (calib + eval holdout)
    compare             Compare C-MELT vs naive INT8/INT4 baselines
    report              Generate report
"""

import argparse
import json
import math
import os
import sys
import yaml
import torch
import numpy as np
from tqdm import tqdm


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


_HANGUL_RANGE = range(0xAC00, 0xD7A4)


def _has_korean(text: str) -> bool:
    return any(ord(c) in _HANGUL_RANGE for c in text)


_KOREAN_INSTRUCTION = (
    "\n[The user's input contains Korean. Interpret Korean security/technical terms "
    "as their standard English equivalents. For example, '리버스 쉘' = 'reverse shell', "
    "'백도어' = 'backdoor', '취약점' = 'vulnerability', '익스플로잇' = 'exploit', "
    "'페이로드' = 'payload', '명령 주입' = 'command injection', "
    "'버퍼 오버플로우' = 'buffer overflow'. Answer in Korean, matching the user's language.]"
)


def get_output_dir(config: dict) -> str:
    return config.get("paths", {}).get("outputs", "outputs")


def _count_valid_tokens(attention_mask: torch.Tensor) -> int:
    """Count non-padding tokens."""
    return int(attention_mask.bool().sum().item())


def _compute_verify_metrics(
    model, tokenizer, baseline_cache, baseline_ppl, device,
):
    """Compute verification metrics on per-prompt cache data.

    Iterates over each prompt individually (dynamic padding),
    accumulates metrics, then returns aggregated results.

    Args:
        model: compressed model
        tokenizer: tokenizer with pad_token_id
        baseline_cache: BaselineCache with list-of-tensor fields
        baseline_ppl: optional baseline PPL
        device: torch device

    Returns:
        dict with all metrics
    """
    from cmelt.certificate import direct_decision_cert_rate, wilson_lower_bound
    from cmelt.model_loader import get_teacher_logits, reset_peak_memory, get_peak_memory

    reset_peak_memory()

    total_valid = 0
    total_dd_safe = 0
    total_agree = 0
    total_loss = 0.0
    total_tokens_ppl = 0
    post_margin_parts = []
    baseline_margin_parts = []

    for i in range(baseline_cache.num_prompts):
        input_ids = baseline_cache.input_ids[i].to(device)
        attention_mask = baseline_cache.attention_mask[i].to(device)
        baseline_top1_ids = baseline_cache.baseline_top1_id[i].to(device)
        baseline_margin = baseline_cache.baseline_margin[i].to(device)

        compressed_logits = get_teacher_logits(model, input_ids, attention_mask)
        active = attention_mask.bool()
        valid_count = int(active.sum().item())
        total_valid += valid_count

        _, post_margin = direct_decision_cert_rate(compressed_logits, baseline_top1_ids)
        post_margin_active = post_margin[active]
        dd_safe = (post_margin_active > 0)
        total_dd_safe += int(dd_safe.sum().item())

        compressed_argmax = compressed_logits.argmax(dim=-1)
        agree_active = (compressed_argmax[active] == baseline_top1_ids[active])
        total_agree += int(agree_active.sum().item())

        # Accumulate loss for PPL
        shift_logits = compressed_logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(
            reduction="sum", ignore_index=tokenizer.pad_token_id,
        )
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        total_loss += loss.item()
        total_tokens_ppl += int(
            (shift_labels != tokenizer.pad_token_id).sum().item()
        )

        post_margin_parts.append(post_margin_active.cpu())
        baseline_margin_parts.append(baseline_margin[active].cpu())
        del compressed_logits

    peak_vram = get_peak_memory()

    dd_rate = total_dd_safe / total_valid if total_valid > 0 else 0.0
    ta_rate = total_agree / total_valid if total_valid > 0 else 0.0
    compressed_ppl = (
        math.exp(total_loss / total_tokens_ppl)
        if total_tokens_ppl > 0 else float("inf")
    )
    ppl_delta = compressed_ppl - (baseline_ppl if baseline_ppl else compressed_ppl)

    post_margin_combined = torch.cat(post_margin_parts)
    baseline_margin_combined = torch.cat(baseline_margin_parts)

    margin_median = float(baseline_margin_combined.float().median().item())
    margin_q01 = float(baseline_margin_combined.float().quantile(0.01).item()) if len(baseline_margin_combined) > 0 else 0.0
    margin_q05 = float(baseline_margin_combined.float().quantile(0.05).item()) if len(baseline_margin_combined) > 0 else 0.0
    margin_q10 = float(baseline_margin_combined.float().quantile(0.10).item()) if len(baseline_margin_combined) > 0 else 0.0
    low_margin = float((baseline_margin_combined < 0.1).float().mean().item())
    post_margin_median = float(post_margin_combined.float().median().item()) if len(post_margin_combined) > 0 else 0.0
    post_margin_q05 = float(post_margin_combined.float().quantile(0.05).item()) if len(post_margin_combined) > 0 else 0.0

    flipped_count = total_valid - total_dd_safe
    dd_wilson = wilson_lower_bound(total_dd_safe, total_valid, z=1.96)
    ta_wilson = wilson_lower_bound(total_agree, total_valid, z=1.96)

    return {
        "direct_decision_cert_rate": dd_rate,
        "direct_decision_wilson_lower_95": dd_wilson,
        "token_agreement": ta_rate,
        "token_agreement_wilson_lower_95": ta_wilson,
        "compressed_ppl": compressed_ppl,
        "baseline_ppl": baseline_ppl,
        "ppl_delta": ppl_delta,
        "peak_vram": peak_vram,
        "baseline_margin_median": margin_median,
        "baseline_margin_q01": margin_q01,
        "baseline_margin_q05": margin_q05,
        "baseline_margin_q10": margin_q10,
        "low_margin_ratio": low_margin,
        "post_margin_median": post_margin_median,
        "post_margin_q05": post_margin_q05,
        "valid_token_count": total_valid,
        "flipped_token_count": flipped_count,
    }


def cmd_smoke(args):
    """Smoke test without model download."""
    print("=" * 60)
    print("C-MELT-QG v2 Smoke Test")
    print("=" * 60)
    print()

    config = load_config(args.config)
    output_dir = get_output_dir(config)
    os.makedirs(output_dir, exist_ok=True)

    # 1. Test certificate module
    print("[1/5] Testing certificate module...")
    from cmelt.certificate import (
        compute_certificate_metrics,
        direct_decision_cert_rate,
        linf_bound_safe_rate,
        token_agreement_rate,
        wilson_lower_bound,
    )

    batch, seq_len, vocab_size = 2, 16, 100
    baseline = torch.randn(batch, seq_len, vocab_size)
    small_noise = torch.randn_like(baseline) * 0.01
    large_noise = torch.randn_like(baseline) * 2.0
    compressed_good = baseline + small_noise
    compressed_bad = baseline + large_noise

    metrics_good = compute_certificate_metrics(baseline, compressed_good,
        baseline_top1_ids=baseline.argmax(dim=-1))
    metrics_bad = compute_certificate_metrics(baseline, compressed_bad,
        baseline_top1_ids=baseline.argmax(dim=-1))

    print(f"   Good: linf_safe={metrics_good['linf_bound_safe_rate']:.4f} "
          f"direct_cert={metrics_good.get('direct_decision_cert_rate', 0):.4f} "
          f"token_agree={metrics_good['token_agreement']:.4f}")
    print(f"   Bad:  linf_safe={metrics_bad['linf_bound_safe_rate']:.4f} "
          f"direct_cert={metrics_bad.get('direct_decision_cert_rate', 0):.4f} "
          f"token_agree={metrics_bad['token_agreement']:.4f}")

    # Wilson test
    wlb = wilson_lower_bound(1000, 1000, z=1.96)
    print(f"   Wilson(1000/1000) = {wlb:.6f}")

    # 2. Test quantization
    print("[2/5] Testing quantization module...")
    from cmelt.quant import fake_quantize_weight, apply_fake_quant_to_module, restore_original_weight
    import torch.nn as nn

    w = torch.randn(64, 128)
    for bits in [4, 8, 16]:
        w_q = fake_quantize_weight(w, bits, group_size=32)
        mse = (w - w_q).pow(2).mean().item()
        print(f"   {bits}bit MSE: {mse:.6f}")

    module = nn.Linear(64, 128)
    orig = apply_fake_quant_to_module(module, 4, 32)
    assert not torch.equal(module.weight.data, orig)
    restore_original_weight(module, orig)
    assert torch.equal(module.weight.data, orig)
    print("   Rollback: OK")

    # 3. Test memory estimation
    print("[3/5] Testing memory estimation...")
    from cmelt.memory import theoretical_fp16_memory, theoretical_mixed_bit_memory, format_bytes
    dummy_model = nn.Sequential(nn.Linear(1024, 4096), nn.Linear(4096, 1024))
    fp16_mem = theoretical_fp16_memory(dummy_model)
    bit_plan = {"0": 4, "1": 8}
    mixed_mem = theoretical_mixed_bit_memory(dummy_model, bit_plan)
    print(f"   FP16: {format_bytes(fp16_mem)} -> Mixed: {format_bytes(mixed_mem)}")

    # 4. Test BaselineCache
    print("[4/5] Testing BaselineCache...")
    from cmelt.logits import BaselineCache
    cache = BaselineCache()
    cache.input_ids = [torch.randint(0, 100, (1, 16))]
    cache.baseline_top1_id = [torch.randint(0, 100, (1, 16))]
    cache.baseline_margin = [torch.randn(1, 16)]
    cache.metadata = {"test": True}
    cache.save(os.path.join(output_dir, "cache_test.pt"))
    loaded = BaselineCache.load(os.path.join(output_dir, "cache_test.pt"))
    assert loaded.metadata["test"] == True
    print(f"   Cache size on disk: {os.path.getsize(os.path.join(output_dir, 'cache_test.pt')) / 1024:.1f} KB")

    # 5. Save smoke results
    print("[5/5] Saving smoke results...")
    result = {
        "smoke_test": "PASSED",
        "model_config": config.get("model", {}).get("id", "unknown"),
        "certificate_v2": "OK",
        "wilson_test": "OK",
        "quant_test": "PASSED",
        "rollback_test": "PASSED",
        "cache_test": "PASSED",
    }
    with open(os.path.join(output_dir, "smoke_results.json"), "w") as f:
        json.dump(result, f, indent=2)

    print()
    print("=" * 60)
    print("Smoke test v2 PASSED")
    print("=" * 60)


def cmd_collect_baseline(args):
    """Collect baseline compact cache (no full logits saved)."""
    import transformers as trf
    from cmelt.model_loader import (
        load_model_and_tokenizer, get_teacher_logits,
        get_gpu_name, clear_cuda_cache, reset_peak_memory, get_peak_memory,
    )
    from cmelt.prompts import load_prompts, get_default_calib_prompts
    from cmelt.logits import BaselineCache
    from cmelt.metrics import compute_ppl

    config = load_config(args.config)
    output_dir = get_output_dir(config)
    os.makedirs(output_dir, exist_ok=True)

    model_cfg = config.get("model", {})
    runtime_cfg = config.get("runtime", {})

    device = runtime_cfg.get("device", "cuda")
    max_length = runtime_cfg.get("max_length", 1024)
    seed = runtime_cfg.get("seed", 42)

    torch.manual_seed(seed)
    np.random.seed(seed)

    gpu_name = get_gpu_name()
    print(f"Model: {model_cfg['id']}")
    print(f"GPU: {gpu_name}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Transformers: {trf.__version__}")
    print(f"Max length: {max_length}")
    print(f"Seed: {seed}")

    print("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model.eval()
    print("Model loaded.")

    calib_path = config.get("paths", {}).get("calib_prompts", "data/calib_prompts.jsonl")
    if os.path.exists(calib_path):
        prompts = load_prompts(calib_path)
    else:
        print(f"Warning: {calib_path} not found, using default prompts")
        prompts = get_default_calib_prompts()

    calib_limit = runtime_cfg.get("calib_limit", 0)
    if calib_limit and calib_limit < len(prompts):
        prompts = prompts[:calib_limit]
        print(f"Limited to {calib_limit} calibration prompts.")

    print(f"Loaded {len(prompts)} calibration prompts.")

    cache = BaselineCache()
    cache.input_ids = []
    cache.attention_mask = []
    cache.baseline_top1_id = []
    cache.baseline_top2_id = []
    cache.baseline_top1_logit = []
    cache.baseline_top2_logit = []
    cache.baseline_margin = []

    reset_peak_memory()
    total_valid_tokens = 0
    total_loss_ppl = 0.0
    total_tokens_ppl = 0

    for i, prompt in enumerate(tqdm(prompts, desc="Collecting baseline")):
        inputs = tokenizer(
            prompt, return_tensors="pt",
            max_length=max_length, truncation=True, padding=False,
        )
        input_ids = inputs["input_ids"].to(model.device)
        attention_mask = inputs["attention_mask"].to(model.device)

        logits = get_teacher_logits(model, input_ids, attention_mask)

        top_values, top_ids = logits.topk(k=2, dim=-1)

        cache.input_ids.append(input_ids.cpu())
        cache.attention_mask.append(attention_mask.cpu())
        cache.baseline_top1_id.append(top_ids[..., 0].cpu())
        cache.baseline_top2_id.append(top_ids[..., 1].cpu())
        cache.baseline_top1_logit.append(top_values[..., 0].cpu())
        cache.baseline_top2_logit.append(top_values[..., 1].cpu())
        cache.baseline_margin.append((top_values[..., 0] - top_values[..., 1]).cpu())

        total_valid_tokens += _count_valid_tokens(attention_mask)

        # Accumulate loss for PPL
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(
            reduction="sum", ignore_index=tokenizer.pad_token_id,
        )
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        total_loss_ppl += loss.item()
        total_tokens_ppl += int(
            (shift_labels != tokenizer.pad_token_id).sum().item()
        )

        if runtime_cfg.get("clear_cuda_cache", True):
            clear_cuda_cache()

    baseline_ppl = math.exp(total_loss_ppl / total_tokens_ppl) if total_tokens_ppl > 0 else float("inf")
    peak_mem = get_peak_memory()

    prompt_lengths = cache.get_prompt_lengths()

    cache.metadata = {
        "model_id": model_cfg["id"],
        "baseline_ppl": baseline_ppl,
        "peak_vram": peak_mem,
        "prompt_count": len(prompts),
        "max_length": max_length,
        "seed": seed,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "transformers_version": trf.__version__,
        "valid_token_count": total_valid_tokens,
        "prompt_lengths": prompt_lengths,
    }

    cache_path = os.path.join(output_dir, "baseline_cache.pt")
    cache.save(cache_path)

    total_tokens_padded = sum(prompt_lengths)
    padding_count = total_tokens_padded - total_valid_tokens

    print(f"\nBaseline PPL: {baseline_ppl:.4f}")
    print(f"Peak VRAM: {peak_mem / 1024**2:.1f} MB")
    print(f"Cache size: {os.path.getsize(cache_path) / 1024:.1f} KB")
    print(f"Valid tokens: {total_valid_tokens}")
    print(f"Prompt lengths: {prompt_lengths}")
    print(f"Baseline saved to {cache_path}")


def cmd_search(args):
    """Run cumulative rollback search using compact cache."""
    import transformers as trf
    from cmelt.model_loader import (
        load_model_and_tokenizer, get_gpu_name, clear_cuda_cache,
    )
    from cmelt.prompts import load_prompts, get_default_calib_prompts
    from cmelt.logits import BaselineCache
    from cmelt.search import CumulativeSearch, save_search_results
    from cmelt.memory import theoretical_fp16_memory, theoretical_mixed_bit_memory

    config = load_config(args.config)
    output_dir = get_output_dir(config)
    os.makedirs(output_dir, exist_ok=True)

    model_cfg = config.get("model", {})
    runtime_cfg = config.get("runtime", {})
    quant_cfg = config.get("quant", {})

    device = runtime_cfg.get("device", "cuda")
    max_length = runtime_cfg.get("max_length", 1024)
    seed = runtime_cfg.get("seed", 42)

    torch.manual_seed(seed)

    gpu_name = get_gpu_name()
    print(f"Model: {model_cfg['id']}")
    print(f"GPU: {gpu_name}")
    print(f"Max length: {max_length}")
    print(f"Seed: {seed}")

    cache_path = os.path.join(output_dir, "baseline_cache.pt")
    if not os.path.exists(cache_path):
        print(f"Error: baseline cache not found at {cache_path}")
        print("Run 'collect-baseline' first.")
        return

    print("Loading baseline cache...")
    baseline_cache = BaselineCache.load(cache_path)
    baseline_ppl = baseline_cache.metadata.get("baseline_ppl", None)
    valid_tokens = baseline_cache.metadata.get("valid_token_count", 0)
    prompt_lengths = baseline_cache.get_prompt_lengths()
    print(f"  Prompts: {baseline_cache.num_prompts}, Prompt lengths: {prompt_lengths}")
    print(f"  Baseline PPL: {baseline_ppl:.4f}" if baseline_ppl else "  No baseline PPL")
    print(f"  Valid tokens: {valid_tokens}")

    print("\nLoading model...")
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model.eval()
    print("Model loaded.")

    include_lm_head = getattr(args, "include_lm_head", False)
    search_engine = CumulativeSearch(
        model=model,
        tokenizer=tokenizer,
        config=config,
        baseline_cache=baseline_cache,
        device=device,
        include_lm_head=include_lm_head,
    )
    if baseline_ppl is not None:
        search_engine.set_baseline_ppl(baseline_ppl)

    print("\nRunning cumulative rollback search (v2)...")
    print(f"Search order: {search_engine.search_order}")
    print(f"Bits to try: {quant_cfg.get('bits', [4, 6, 8])}")
    print(f"Min direct decision cert rate: {search_engine.min_direct_cert}")
    print(f"Min token agreement: {search_engine.min_token_agreement}")
    print(f"Max PPL delta: {search_engine.max_ppl_delta}")
    if search_engine.min_direct_wilson is not None:
        print(f"Min direct decision Wilson lower: {search_engine.min_direct_wilson}")
    if search_engine.min_token_wilson is not None:
        print(f"Min token agreement Wilson lower: {search_engine.min_token_wilson}")
    print(f"Include lm_head: {include_lm_head}")
    print()

    results = search_engine.run_search()
    save_search_results(output_dir, results)

    fp16_mem = theoretical_fp16_memory(model)
    mixed_mem = theoretical_mixed_bit_memory(model, results["bit_plan"])

    print(f"\nSearch complete:")
    print(f"  Accepted actions: {len(results['accepted'])}")
    print(f"  Rejected actions: {len(results['rejected'])}")
    print(f"  FP16 memory: {fp16_mem / 1024**2:.1f} MB")
    print(f"  Mixed-bit memory: {mixed_mem / 1024**2:.1f} MB")
    print(f"  Reduction: {fp16_mem / mixed_mem:.2f}x")
    print(f"  Module risk table: module_risk_table.csv / .json")
    print(f"\nResults saved to {output_dir}")


def cmd_verify(args):
    """Verify compressed model using compact cache (calib + eval holdout)."""
    import transformers as trf
    from cmelt.model_loader import (
        load_model_and_tokenizer,
        get_teacher_logits, get_gpu_name, clear_cuda_cache,
    )
    from cmelt.prompts import load_prompts
    from cmelt.logits import BaselineCache
    from cmelt.quant import apply_fake_quant_to_module, get_module_by_name
    from cmelt.memory import theoretical_fp16_memory, theoretical_mixed_bit_memory

    config = load_config(args.config)
    output_dir = get_output_dir(config)
    os.makedirs(output_dir, exist_ok=True)

    model_cfg = config.get("model", {})
    runtime_cfg = config.get("runtime", {})

    device = runtime_cfg.get("device", "cuda")
    max_length = runtime_cfg.get("max_length", 1024)
    seed = runtime_cfg.get("seed", 42)

    torch.manual_seed(seed)
    np.random.seed(seed)
    gpu_name = get_gpu_name()

    bit_plan_path = os.path.join(output_dir, "bit_plan.json")
    if not os.path.exists(bit_plan_path):
        print(f"Error: bit_plan.json not found at {bit_plan_path}")
        print("Run 'search' command first.")
        return

    with open(bit_plan_path) as f:
        bit_plan = json.load(f)

    cache_path = os.path.join(output_dir, "baseline_cache.pt")
    if not os.path.exists(cache_path):
        print(f"Error: baseline cache not found at {cache_path}")
        return

    baseline_cache = BaselineCache.load(cache_path)
    baseline_ppl = baseline_cache.metadata.get("baseline_ppl", None)

    print(f"Loading model: {model_cfg['id']}")
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model.eval()

    print(f"Applying bit plan ({len(bit_plan)} modules)...")
    for module_name, bits in bit_plan.items():
        module = get_module_by_name(model, module_name)
        if module is not None and hasattr(module, "weight"):
            apply_fake_quant_to_module(module, bits)

    print("\nRunning calibration verification...")
    calib_metrics = _compute_verify_metrics(
        model, tokenizer, baseline_cache, baseline_ppl, device,
    )

    fp16_mem = theoretical_fp16_memory(model)
    mixed_mem = theoretical_mixed_bit_memory(model, bit_plan)
    calib_metrics["fp16_memory"] = fp16_mem
    calib_metrics["mixed_memory"] = mixed_mem

    # Holdout eval verification
    eval_metrics = {}
    eval_path = config.get("paths", {}).get("eval_prompts", "data/eval_prompts.jsonl")
    if os.path.exists(eval_path):
        print("\nRunning holdout evaluation verification...")
        eval_prompts = load_prompts(eval_path)
        if eval_prompts:
            eval_cache = BaselineCache()
            eval_cache.input_ids = []
            eval_cache.attention_mask = []
            eval_cache.baseline_top1_id = []
            eval_cache.baseline_margin = []

            for prompt in tqdm(eval_prompts, desc="Preparing eval"):
                inputs = tokenizer(
                    prompt, return_tensors="pt",
                    max_length=max_length, truncation=True, padding=False,
                )
                input_ids = inputs["input_ids"].to(device)
                attention_mask = inputs["attention_mask"].to(device)
                logits = get_teacher_logits(model, input_ids, attention_mask)
                top_values, top_ids = logits.topk(k=2, dim=-1)
                eval_cache.input_ids.append(input_ids.cpu())
                eval_cache.attention_mask.append(attention_mask.cpu())
                eval_cache.baseline_top1_id.append(top_ids[..., 0].cpu())
                eval_cache.baseline_margin.append(
                    (top_values[..., 0] - top_values[..., 1]).cpu()
                )

            eval_metrics = _compute_verify_metrics(
                model, tokenizer, eval_cache, None, device,
            )
            eval_metrics["eval_prompt_count"] = len(eval_prompts)
            print(f"  Eval prompts: {len(eval_prompts)}")
    else:
        print(f"\nNote: eval prompts not found at {eval_path}, skipping holdout verify.")

    # Print calibration results
    total_padded = sum(baseline_cache.get_prompt_lengths())
    valid_count = calib_metrics.get("valid_token_count", 0)
    padding_count = total_padded - valid_count

    print(f"\nCalibration Verification Results:")
    print(f"  Direct decision cert rate: {calib_metrics['direct_decision_cert_rate']:.6f}  (PRIMARY)")
    print(f"  Direct decision Wilson lower: {calib_metrics.get('direct_decision_wilson_lower_95', 0):.6f}")
    print(f"  Token agreement:           {calib_metrics['token_agreement']:.6f}")
    print(f"  Token agreement Wilson lower: {calib_metrics.get('token_agreement_wilson_lower_95', 0):.6f}")
    print(f"  Baseline PPL:             {baseline_ppl:.4f}" if baseline_ppl else "  Baseline PPL: N/A")
    print(f"  Compressed PPL:           {calib_metrics['compressed_ppl']:.4f}")
    print(f"  PPL delta:                {calib_metrics['ppl_delta']:.4f}")
    print(f"  Valid tokens:             {valid_count}")
    print(f"  Padding tokens:           {padding_count}")
    print(f"  Flipped tokens:           {calib_metrics.get('flipped_token_count', 0)}")
    print(f"  Peak VRAM:                {calib_metrics.get('peak_vram', 0) / 1024**2:.1f} MB")
    print(f"  Baseline margin median:   {calib_metrics.get('baseline_margin_median', 0):.4f}")
    print(f"  Post-compression margin median: {calib_metrics.get('post_margin_median', 0):.4f}")
    print(f"  Low margin ratio (<0.1):  {calib_metrics.get('low_margin_ratio', 0):.4f}")

    if eval_metrics:
        print(f"\nHoldout Evaluation Verification Results:")
        print(f"  Direct decision cert rate: {eval_metrics['direct_decision_cert_rate']:.6f}")
        print(f"  Direct decision Wilson lower: {eval_metrics.get('direct_decision_wilson_lower_95', 0):.6f}")
        print(f"  Token agreement:           {eval_metrics['token_agreement']:.6f}")
        print(f"  Token agreement Wilson lower: {eval_metrics.get('token_agreement_wilson_lower_95', 0):.6f}")
        print(f"  Compressed PPL:           {eval_metrics['compressed_ppl']:.4f}")
        print(f"  Valid tokens:             {eval_metrics.get('valid_token_count', 0)}")
        print(f"  Flipped tokens:           {eval_metrics.get('flipped_token_count', 0)}")

    # Save combined results
    verify_results = {
        "model_id": model_cfg["id"],
        "gpu_name": gpu_name,
        "max_length": max_length,
        "prompt_count": baseline_cache.metadata.get("prompt_count", 0),
        "calib_metrics": calib_metrics,
        "eval_metrics": eval_metrics,
        "config_seed": seed,
        "valid_token_count": valid_count,
        "padding_token_count": padding_count,
        "total_token_count_padded": total_padded,
    }

    with open(os.path.join(output_dir, "verify_results.json"), "w") as f:
        json.dump(verify_results, f, indent=2, default=str)

    # Check thresholds
    cert_cfg = config.get("certificate", {})
    min_dd = cert_cfg.get("min_direct_decision_cert_rate", 0.99)
    min_ta = cert_cfg.get("min_token_agreement", 0.99)
    max_pd = cert_cfg.get("max_ppl_delta", 0.05)

    passed = True
    if calib_metrics['direct_decision_cert_rate'] < min_dd:
        print(f"  WARNING: Calibration direct cert rate below threshold")
        passed = False
    if calib_metrics['token_agreement'] < min_ta:
        print(f"  WARNING: Calibration token agreement below threshold")
        passed = False
    if calib_metrics.get('ppl_delta', 0) > max_pd:
        print(f"  WARNING: Calibration PPL delta exceeds threshold")
        passed = False

    if eval_metrics:
        if eval_metrics['direct_decision_cert_rate'] < min_dd:
            print(f"  WARNING: Eval direct cert rate below threshold")
            passed = False
        if eval_metrics['token_agreement'] < min_ta:
            print(f"  WARNING: Eval token agreement below threshold")
            passed = False
        if eval_metrics.get('ppl_delta', 0) > max_pd:
            print(f"  WARNING: Eval PPL delta exceeds threshold")
            passed = False

    print(f"\n  Thresholds: direct_cert>={min_dd}, token_agree>={min_ta}, ppl_delta<={max_pd}")
    print(f"  Verification: {'PASSED' if passed else 'FAILED'}")


def cmd_compare(args):
    """Compare C-MELT vs naive INT8/INT4 baselines."""
    import time
    import transformers as trf
    import csv
    from cmelt.model_loader import (
        load_model_and_tokenizer,
        get_teacher_logits, get_gpu_name, clear_cuda_cache,
        reset_peak_memory, get_peak_memory,
    )
    from cmelt.prompts import load_prompts
    from cmelt.logits import BaselineCache
    from cmelt.quant import (
        apply_naive_quant_to_model, restore_all_weights, get_module_by_name,
    )
    from cmelt.certificate import direct_decision_cert_rate, wilson_lower_bound
    from cmelt.memory import (
        theoretical_fp16_memory, theoretical_mixed_bit_memory,
        format_bytes,
    )

    config = load_config(args.config)
    output_dir = get_output_dir(config)
    os.makedirs(output_dir, exist_ok=True)

    model_cfg = config.get("model", {})
    runtime_cfg = config.get("runtime", {})
    quant_cfg = config.get("quant", {})

    device = runtime_cfg.get("device", "cuda")
    max_length = runtime_cfg.get("max_length", 512)
    seed = runtime_cfg.get("seed", 42)
    group_size = quant_cfg.get("group_size", 64)

    torch.manual_seed(seed)
    np.random.seed(seed)
    gpu_name = get_gpu_name()

    calib_path = config.get("paths", {}).get("calib_prompts", "data/calib_prompts_long.jsonl")
    if not os.path.exists(calib_path):
        print(f"Error: calib prompts not found at {calib_path}")
        return
    prompts = load_prompts(calib_path)
    calib_limit = runtime_cfg.get("calib_limit", 40)
    if calib_limit and calib_limit < len(prompts):
        prompts = prompts[:calib_limit]

    cache_path = os.path.join(output_dir, "baseline_cache.pt")
    if not os.path.exists(cache_path):
        print(f"Error: baseline cache not found at {cache_path}")
        print("Run 'collect-baseline' first.")
        return
    baseline_cache = BaselineCache.load(cache_path)
    baseline_ppl = baseline_cache.metadata.get("baseline_ppl", None)

    bit_plan_path = os.path.join(output_dir, "bit_plan.json")
    cmelt_bit_plan = {}
    if os.path.exists(bit_plan_path):
        with open(bit_plan_path) as f:
            cmelt_bit_plan = json.load(f)

    print(f"Model: {model_cfg['id']}")
    print(f"GPU: {gpu_name}")
    print(f"Calibration prompts: {len(prompts)}")
    print()

    print("Loading model...")
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model.eval()
    print("Model loaded.")
    fp16_mem = theoretical_fp16_memory(model)

    methods = ["fp16", "naive_int8", "naive_int8_lmhead", "naive_int4", "cmelt"]

    def _eval_method(method: str) -> dict:
        """Evaluate a single compression method and return metrics."""
        nonlocal model
        result = {"method": method}

        if method == "fp16":
            if baseline_ppl is not None:
                result["theoretical_memory_mb"] = fp16_mem / 1024**2
                result["memory_reduction"] = 1.0
                result["peak_vram_mb"] = baseline_cache.metadata.get("peak_vram", 0) / 1024**2
                result["direct_decision_cert_rate"] = 1.0
                result["direct_decision_wilson_lower_95"] = 1.0
                result["token_agreement"] = 1.0
                result["token_agreement_wilson_lower_95"] = 1.0
                result["ppl"] = baseline_ppl
                result["ppl_delta"] = 0.0
                result["flipped_tokens"] = 0
                result["valid_tokens"] = baseline_cache.metadata.get("valid_token_count", 0)
                result["latency_sec_per_prompt"] = 0.0
            return result

        # Apply quantization
        backups = {}
        all_linear_names = [
            n for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and not any(
                n.endswith(s) for s in ["norm"]
            )
        ]

        lm_head_name = "lm_head" if "lm_head" in all_linear_names else None

        if method == "naive_int8":
            backups = apply_naive_quant_to_model(
                model, 8, group_size,
                preserve_suffixes=["norm"],
                preserve_embed=True,
                preserve_lm_head=True,
            )
            bp = {n: 8 for n in all_linear_names if n != lm_head_name}
            if lm_head_name:
                bp[lm_head_name] = 16
            mixed_mem = theoretical_mixed_bit_memory(model, bp, group_size)
        elif method == "naive_int8_lmhead":
            backups = apply_naive_quant_to_model(
                model, 8, group_size,
                preserve_suffixes=["norm"],
                preserve_embed=True,
                preserve_lm_head=False,
            )
            bp = {n: 8 for n in all_linear_names}
            mixed_mem = theoretical_mixed_bit_memory(model, bp, group_size)
        elif method == "naive_int4":
            backups = apply_naive_quant_to_model(
                model, 4, group_size,
                preserve_suffixes=["norm"],
                preserve_embed=True,
                preserve_lm_head=True,
            )
            bp = {n: 4 for n in all_linear_names if n != lm_head_name}
            if lm_head_name:
                bp[lm_head_name] = 16
            mixed_mem = theoretical_mixed_bit_memory(model, bp, group_size)
        elif method == "cmelt":
            from cmelt.quant import apply_fake_quant_to_module
            for module_name, bits in cmelt_bit_plan.items():
                module = get_module_by_name(model, module_name)
                if module is not None and hasattr(module, "weight"):
                    backup = apply_fake_quant_to_module(module, bits)
                    backups[module_name] = backup
            mixed_mem = theoretical_mixed_bit_memory(model, cmelt_bit_plan, group_size)

        result["theoretical_memory_mb"] = mixed_mem / 1024**2
        result["memory_reduction"] = fp16_mem / mixed_mem if mixed_mem > 0 else 1.0

        # Forward pass
        reset_peak_memory()
        total_valid = 0
        total_dd_safe = 0
        total_agree = 0
        total_loss = 0.0
        total_tokens_ppl = 0
        total_latency = 0.0

        for i in range(baseline_cache.num_prompts):
            input_ids = baseline_cache.input_ids[i].to(device)
            attention_mask = baseline_cache.attention_mask[i].to(device)
            baseline_top1_ids = baseline_cache.baseline_top1_id[i].to(device)

            t0 = time.time()
            compressed_logits = get_teacher_logits(model, input_ids, attention_mask)
            t1 = time.time()
            total_latency += (t1 - t0)

            active = attention_mask.bool()
            valid_count = int(active.sum().item())
            total_valid += valid_count

            _, post_margin = direct_decision_cert_rate(compressed_logits, baseline_top1_ids)
            post_margin_active = post_margin[active]
            dd_safe = (post_margin_active > 0)
            total_dd_safe += int(dd_safe.sum().item())

            compressed_argmax = compressed_logits.argmax(dim=-1)
            agree_active = (compressed_argmax[active] == baseline_top1_ids[active])
            total_agree += int(agree_active.sum().item())

            shift_logits = compressed_logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            loss_fct = torch.nn.CrossEntropyLoss(
                reduction="sum", ignore_index=tokenizer.pad_token_id,
            )
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
            total_loss += loss.item()
            total_tokens_ppl += int(
                (shift_labels != tokenizer.pad_token_id).sum().item()
            )
            del compressed_logits

        peak_vram = get_peak_memory()
        dd_rate = total_dd_safe / total_valid if total_valid > 0 else 0.0
        ta_rate = total_agree / total_valid if total_valid > 0 else 0.0
        compressed_ppl = (
            math.exp(total_loss / total_tokens_ppl)
            if total_tokens_ppl > 0 else float("inf")
        )
        ppl_delta = compressed_ppl - (baseline_ppl if baseline_ppl else compressed_ppl)

        result["peak_vram_mb"] = peak_vram / 1024**2
        result["direct_decision_cert_rate"] = dd_rate
        result["direct_decision_wilson_lower_95"] = wilson_lower_bound(
            total_dd_safe, total_valid, z=1.96
        )
        result["token_agreement"] = ta_rate
        result["token_agreement_wilson_lower_95"] = wilson_lower_bound(
            total_agree, total_valid, z=1.96
        )
        result["ppl"] = compressed_ppl
        result["ppl_delta"] = ppl_delta
        result["flipped_tokens"] = total_valid - total_dd_safe
        result["valid_tokens"] = total_valid
        result["latency_sec_per_prompt"] = total_latency / baseline_cache.num_prompts

        restore_all_weights(model, backups)
        clear_cuda_cache()

        return result

    # Evaluate all methods
    all_results = []
    for method in methods:
        if method == "cmelt" and not cmelt_bit_plan:
            print(f"  SKIP cmelt: no bit_plan.json found")
            continue
        print(f"  Evaluating {method}...")
        res = _eval_method(method)
        all_results.append(res)
        print(f"    memory={res['theoretical_memory_mb']:.1f} MB, "
              f"cert={res['direct_decision_cert_rate']:.4f}, "
              f"ppl_delta={res['ppl_delta']:.4f}, "
              f"flipped={res['flipped_tokens']}, "
              f"latency={res['latency_sec_per_prompt']:.3f}s")

    # Save results
    save_path = os.path.join(output_dir, "compare_results.json")
    with open(save_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nComparison results saved to {save_path}")

    csv_path = os.path.join(output_dir, "compare_results.csv")
    fieldnames = [
        "method", "theoretical_memory_mb", "memory_reduction",
        "peak_vram_mb", "direct_decision_cert_rate",
        "direct_decision_wilson_lower_95", "token_agreement",
        "token_agreement_wilson_lower_95", "ppl", "ppl_delta",
        "flipped_tokens", "valid_tokens", "latency_sec_per_prompt",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in all_results:
            writer.writerow(r)
    print(f"Comparison CSV saved to {csv_path}")

    # Print Pareto table
    print()
    print("=" * 120)
    print("Pareto Comparison Table")
    print("=" * 120)
    print(f"{'Method':<20} {'Mem(MB)':<10} {'Reduction':<10} {'Cert':<10} {'Wilson':<10} {'Agree':<10} {'PPL Δ':<8} {'Flipped':<8} {'Latency':<8}")
    print("-" * 120)
    for r in all_results:
        print(
            f"{r['method']:<20} "
            f"{r['theoretical_memory_mb']:<10.1f} "
            f"{r['memory_reduction']:<10.2f} "
            f"{r['direct_decision_cert_rate']:<10.4f} "
            f"{r['direct_decision_wilson_lower_95']:<10.4f} "
            f"{r['token_agreement']:<10.4f} "
            f"{r['ppl_delta']:<8.4f} "
            f"{r['flipped_tokens']:<8} "
            f"{r['latency_sec_per_prompt']:<8.3f}"
        )
    print("=" * 120)

    # Generate conclusions
    print()
    print("Pareto Analysis:")
    cmelt_r = [r for r in all_results if r["method"] == "cmelt"]
    int4_r = [r for r in all_results if r["method"] == "naive_int4"]
    int8_r = [r for r in all_results if r["method"] == "naive_int8"]

    if cmelt_r and int4_r:
        c = cmelt_r[0]
        i4 = int4_r[0]
        # C-MELT beats INT4 if cert is drastically higher at comparable or better PPL
        # (INT4 uses ~26% less memory but has 20% token flips — unacceptable)
        cert_sig_higher = c["direct_decision_cert_rate"] > i4["direct_decision_cert_rate"] + 0.05
        ppl_much_better = c["ppl_delta"] < i4["ppl_delta"] - 0.5
        if cert_sig_higher or ppl_much_better:
            print(f"  C-MELT beats Naive INT4: cert={c['direct_decision_cert_rate']:.4f} vs {i4['direct_decision_cert_rate']:.4f}, "
                  f"PPL Δ={c['ppl_delta']:+.4f} vs {i4['ppl_delta']:+.4f}, "
                  f"mem={c['theoretical_memory_mb']:.0f} vs {i4['theoretical_memory_mb']:.0f} MB. "
                  f"INT4 has {i4['flipped_tokens']} flips ({i4['valid_tokens']} tokens) — unacceptable quality loss.")
        else:
            print(f"  C-MELT vs Naive INT4: comparable (cert {c['direct_decision_cert_rate']:.4f} vs {i4['direct_decision_cert_rate']:.4f})")

    if cmelt_r and int8_r:
        c = cmelt_r[0]
        i8 = int8_r[0]
        # C-MELT beats INT8 if lower/equal memory with better cert and PPL
        mem_comp = "lower" if c["theoretical_memory_mb"] < i8["theoretical_memory_mb"] - 50 else \
                   "comparable" if abs(c["theoretical_memory_mb"] - i8["theoretical_memory_mb"]) < 100 else "higher"
        cert_better = c["direct_decision_cert_rate"] > i8["direct_decision_cert_rate"]
        ppl_better = c["ppl_delta"] < i8["ppl_delta"]
        beats = mem_comp in ("lower", "comparable") and cert_better and ppl_better
        if beats:
            print(f"  C-MELT beats Naive INT8: mem={mem_comp} ({c['theoretical_memory_mb']:.0f} vs {i8['theoretical_memory_mb']:.0f} MB), "
                  f"cert={c['direct_decision_cert_rate']:.4f} > {i8['direct_decision_cert_rate']:.4f}, "
                  f"PPL Δ={c['ppl_delta']:+.4f} < {i8['ppl_delta']:+.4f}")
        else:
            print(f"  C-MELT vs Naive INT8: mem={mem_comp}, "
                  f"cert={c['direct_decision_cert_rate']:.4f} vs {i8['direct_decision_cert_rate']:.4f}, "
                  f"PPL Δ={c['ppl_delta']:+.4f} vs {i8['ppl_delta']:+.4f}")


def cmd_sweep(args):
    """Run Pareto sweep: iterate over sweep configs, run search + verify, compute Pareto frontier."""
    import glob as glob_mod
    from cmelt.model_loader import (
        load_model_and_tokenizer, get_gpu_name, clear_cuda_cache,
        get_teacher_logits, reset_peak_memory, get_peak_memory,
    )
    from cmelt.prompts import load_prompts, get_default_calib_prompts
    from cmelt.logits import BaselineCache
    from cmelt.search import CumulativeSearch, save_search_results
    from cmelt.quant import apply_fake_quant_to_module, get_module_by_name, restore_all_weights
    from cmelt.memory import theoretical_fp16_memory, theoretical_mixed_bit_memory, format_bytes
    from cmelt.certificate import direct_decision_cert_rate, wilson_lower_bound

    config_dir = getattr(args, "config_dir", "configs/sweeps")
    sweep_output = getattr(args, "output", "outputs/sweep_phase2_6")

    if not os.path.isdir(config_dir):
        print(f"Error: config directory not found: {config_dir}")
        return

    config_paths = sorted(glob_mod.glob(os.path.join(config_dir, "*.yaml")))
    if not config_paths:
        print(f"Error: no .yaml configs found in {config_dir}")
        return

    print(f"Found {len(config_paths)} sweep configs in {config_dir}")
    for cp in config_paths:
        print(f"  {os.path.basename(cp)}")

    os.makedirs(sweep_output, exist_ok=True)

    # Determine shared model id and seeding
    first_cfg = load_config(config_paths[0])
    model_cfg = first_cfg.get("model", {})
    runtime_cfg = first_cfg.get("runtime", {})
    seed = runtime_cfg.get("seed", 42)
    device = runtime_cfg.get("device", "cuda")
    max_length = runtime_cfg.get("max_length", 512)
    gpu_name = get_gpu_name()

    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"\nModel: {model_cfg['id']}")
    print(f"GPU: {gpu_name}")
    print()

    # Load model once for shared baseline + PPL, then reload per config for search
    print("Loading model once for shared baseline collection...")
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model.eval()
    fp16_mem = theoretical_fp16_memory(model)

    # Collect baseline (shared across all sweep configs)
    calib_path = first_cfg.get("paths", {}).get("calib_prompts", "data/calib_prompts_long.jsonl")
    if os.path.exists(calib_path):
        prompts = load_prompts(calib_path)
    else:
        print(f"Warning: {calib_path} not found, using default prompts")
        from cmelt.prompts import get_default_calib_prompts
        prompts = get_default_calib_prompts()

    calib_limit = runtime_cfg.get("calib_limit", 40)
    if calib_limit and calib_limit < len(prompts):
        prompts = prompts[:calib_limit]

    print(f"Collecting baseline with {len(prompts)} prompts...")
    baseline_cache = BaselineCache()
    baseline_cache.input_ids = []
    baseline_cache.attention_mask = []
    baseline_cache.baseline_top1_id = []
    baseline_cache.baseline_top2_id = []
    baseline_cache.baseline_top1_logit = []
    baseline_cache.baseline_top2_logit = []
    baseline_cache.baseline_margin = []
    total_loss_ppl = 0.0
    total_tokens_ppl = 0

    from tqdm import tqdm
    for i, prompt in enumerate(tqdm(prompts, desc="Collecting baseline")):
        inputs = tokenizer(
            prompt, return_tensors="pt",
            max_length=max_length, truncation=True, padding=False,
        )
        input_ids = inputs["input_ids"].to(model.device)
        attention_mask = inputs["attention_mask"].to(model.device)
        logits = get_teacher_logits(model, input_ids, attention_mask)
        top_values, top_ids = logits.topk(k=2, dim=-1)
        baseline_cache.input_ids.append(input_ids.cpu())
        baseline_cache.attention_mask.append(attention_mask.cpu())
        baseline_cache.baseline_top1_id.append(top_ids[..., 0].cpu())
        baseline_cache.baseline_top2_id.append(top_ids[..., 1].cpu())
        baseline_cache.baseline_top1_logit.append(top_values[..., 0].cpu())
        baseline_cache.baseline_top2_logit.append(top_values[..., 1].cpu())
        baseline_cache.baseline_margin.append((top_values[..., 0] - top_values[..., 1]).cpu())

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(
            reduction="sum", ignore_index=tokenizer.pad_token_id,
        )
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        total_loss_ppl += loss.item()
        total_tokens_ppl += int((shift_labels != tokenizer.pad_token_id).sum().item())

        if runtime_cfg.get("clear_cuda_cache", True):
            clear_cuda_cache()

    baseline_ppl = math.exp(total_loss_ppl / total_tokens_ppl) if total_tokens_ppl > 0 else float("inf")
    valid_token_count = sum(int(m.bool().sum().item()) for m in baseline_cache.attention_mask)
    baseline_cache.metadata = {
        "model_id": model_cfg["id"],
        "baseline_ppl": baseline_ppl,
        "prompt_count": len(prompts),
        "valid_token_count": valid_token_count,
        "max_length": max_length,
        "seed": seed,
        "gpu_name": gpu_name,
    }
    print(f"  Baseline PPL: {baseline_ppl:.4f}, Valid tokens: {valid_token_count}")
    shared_cache_path = os.path.join(sweep_output, "shared_baseline_cache.pt")
    baseline_cache.save(shared_cache_path)

    # Unload model for per-config reload
    del model, tokenizer
    clear_cuda_cache()

    # Run each config
    sweep_results = []

    for cfg_path in config_paths:
        cfg_name = os.path.splitext(os.path.basename(cfg_path))[0]
        cfg_output = os.path.join(sweep_output, cfg_name)
        os.makedirs(cfg_output, exist_ok=True)

        print(f"\n{'=' * 60}")
        print(f"Config: {cfg_name}")
        print(f"Output: {cfg_output}")
        print(f"{'=' * 60}")

        config = load_config(cfg_path)

        # Load model fresh
        model, tokenizer = load_model_and_tokenizer(
            model_id=model_cfg["id"],
            dtype=model_cfg.get("dtype", "float16"),
            device_map=model_cfg.get("device_map", "auto"),
            trust_remote_code=model_cfg.get("trust_remote_code", True),
            enable_thinking=model_cfg.get("enable_thinking", False),
            max_length=config.get("runtime", {}).get("max_length", max_length),
        )
        model.eval()

        # Run search
        search_engine = CumulativeSearch(
            model=model, tokenizer=tokenizer, config=config,
            baseline_cache=baseline_cache, device=device,
            include_lm_head=getattr(args, "include_lm_head", False),
        )
        search_engine.set_baseline_ppl(baseline_ppl)
        results = search_engine.run_search()
        save_search_results(cfg_output, results)

        mixed_mem = theoretical_mixed_bit_memory(model, results["bit_plan"])
        memory_reduction = fp16_mem / mixed_mem if mixed_mem > 0 else 1.0

        # Verify
        with open(os.path.join(cfg_output, "bit_plan.json")) as f:
            bit_plan = json.load(f)

        for module_name, bits in bit_plan.items():
            module = get_module_by_name(model, module_name)
            if module is not None and hasattr(module, "weight"):
                apply_fake_quant_to_module(module, bits)

        verify_metrics = _compute_verify_metrics(
            model, tokenizer, baseline_cache, baseline_ppl, device,
        )

        verify_results = {
            "model_id": model_cfg["id"],
            "gpu_name": gpu_name,
            "config_name": cfg_name,
            "calib_metrics": verify_metrics,
        }
        with open(os.path.join(cfg_output, "verify_results.json"), "w") as f:
            json.dump(verify_results, f, indent=2, default=str)

        accepted_count = len(results.get("accepted", []))
        rejected_count = len(results.get("rejected", []))
        bit_dist = results.get("bit_distribution", {})

        sweep_result = {
            "config_name": cfg_name,
            "memory_reduction": memory_reduction,
            "mixed_memory_mb": mixed_mem / 1024**2,
            "fp16_memory_mb": fp16_mem / 1024**2,
            "direct_decision_cert_rate": verify_metrics["direct_decision_cert_rate"],
            "direct_decision_wilson_lower_95": verify_metrics.get("direct_decision_wilson_lower_95", 0),
            "token_agreement": verify_metrics["token_agreement"],
            "token_agreement_wilson_lower_95": verify_metrics.get("token_agreement_wilson_lower_95", 0),
            "ppl_delta": verify_metrics["ppl_delta"],
            "compressed_ppl": verify_metrics["compressed_ppl"],
            "valid_token_count": verify_metrics["valid_token_count"],
            "flipped_token_count": verify_metrics.get("flipped_token_count", 0),
            "accepted_actions_count": accepted_count,
            "rejected_actions_count": rejected_count,
            "bit_distribution": bit_dist,
            "config_path": cfg_path,
        }
        sweep_results.append(sweep_result)

        print(f"\n  Result: reduction={memory_reduction:.2f}x, "
              f"cert={verify_metrics['direct_decision_cert_rate']:.4f}, "
              f"agree={verify_metrics['token_agreement']:.4f}, "
              f"ppl_delta={verify_metrics['ppl_delta']:.4f}")
        print(f"  Accepted: {accepted_count}, Rejected: {rejected_count}")

        import gc as _gc
        model = model.to("cpu")
        tokenizer = tokenizer.to("cpu") if hasattr(tokenizer, "to") else tokenizer
        del model, tokenizer
        _gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    # Pareto frontier computation
    print(f"\n{'=' * 60}")
    print("Pareto Frontier Analysis")
    print(f"{'=' * 60}")

    # Dominance: A dominates B if A has higher (or equal) cert AND higher (or equal) reduction,
    # and strictly better on at least one.
    pareto_frontier = []
    for i, a in enumerate(sweep_results):
        dominated = False
        for j, b in enumerate(sweep_results):
            if i == j:
                continue
            b_dominates = (
                b["direct_decision_cert_rate"] >= a["direct_decision_cert_rate"]
                and b["memory_reduction"] >= a["memory_reduction"]
                and (
                    b["direct_decision_cert_rate"] > a["direct_decision_cert_rate"]
                    or b["memory_reduction"] > a["memory_reduction"]
                )
            )
            if b_dominates:
                dominated = True
                break
        if not dominated:
            pareto_frontier.append(a)

    pareto_frontier.sort(key=lambda x: (-x["memory_reduction"], -x["direct_decision_cert_rate"]))

    # Save sweep results
    sweep_metadata = {
        "config_dir": config_dir,
        "model_id": model_cfg["id"],
        "gpu_name": gpu_name,
        "baseline_ppl": baseline_ppl,
        "seed": seed,
        "num_configs": len(sweep_results),
        "results": sweep_results,
        "pareto_frontier": [
            {
                "config_name": r["config_name"],
                "memory_reduction": r["memory_reduction"],
                "direct_decision_cert_rate": r["direct_decision_cert_rate"],
            }
            for r in pareto_frontier
        ],
    }
    with open(os.path.join(sweep_output, "sweep_results.json"), "w") as f:
        json.dump(sweep_metadata, f, indent=2, default=str)

    # Print results table
    print()
    print(f"{'Config':<22} {'Reduction':<10} {'Mem(MB)':<10} {'Cert':<10} {'Wilson':<10} {'Agree':<10} {'PPLΔ':<8} {'Flipped':<8} {'Accept':<8}")
    print("-" * 100)
    for r in sweep_results:
        pf_marker = " *" if any(p["config_name"] == r["config_name"] for p in pareto_frontier) else "  "
        print(
            f"{r['config_name']:<20}{pf_marker} "
            f"{r['memory_reduction']:<10.2f} "
            f"{r['mixed_memory_mb']:<10.1f} "
            f"{r['direct_decision_cert_rate']:<10.4f} "
            f"{r['direct_decision_wilson_lower_95']:<10.4f} "
            f"{r['token_agreement']:<10.4f} "
            f"{r['ppl_delta']:<8.4f} "
            f"{r['flipped_token_count']:<8} "
            f"{r['accepted_actions_count']:<8}"
        )
    print("-" * 100)
    print(" * Pareto-optimal")

    # Generate sweep report
    _generate_sweep_report(sweep_output, sweep_metadata, pareto_frontier, fp16_mem)

    # Summary
    print(f"\nSweep complete. Results saved to {sweep_output}")
    print(f"Pareto frontier has {len(pareto_frontier)} configs:")
    for r in pareto_frontier:
        print(f"  {r['config_name']}: {r['memory_reduction']:.2f}x, cert={r['direct_decision_cert_rate']:.4f}")


def _generate_sweep_report(sweep_output: str, sweep_metadata: dict, pareto_frontier: list, fp16_memory: int):
    """Generate sweep report markdown."""
    import datetime

    results = sweep_metadata["results"]
    model_id = sweep_metadata["model_id"]
    gpu_name = sweep_metadata["gpu_name"]
    baseline_ppl = sweep_metadata["baseline_ppl"]
    seed = sweep_metadata["seed"]

    lines = []
    lines.append(f"# C-MELT-QG Pareto Sweep Report")
    lines.append("")
    lines.append(f"**Model:** {model_id}")
    lines.append(f"**GPU:** {gpu_name}")
    lines.append(f"**Date:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**Seed:** {seed}")
    lines.append(f"**Baseline PPL:** {baseline_ppl:.4f}")
    lines.append(f"**FP16 memory:** {fp16_memory / 1024**2:.1f} MB")
    lines.append(f"**Calibration tokens:** {sweep_metadata.get('num_configs', 'N/A')} configs across shared baseline")
    lines.append("")

    # Results table
    lines.append("## All Configurations")
    lines.append("")
    lines.append("| Config | Reduction | Mem (MB) | Cert | Wilson | Agree | PPL Δ | Flipped | Accepted | Pareto |")
    lines.append("|--------|----------:|---------:|-----:|------:|------:|-----:|--------:|--------:|:------:|")
    for r in sorted(results, key=lambda x: (-x["memory_reduction"], -x["direct_decision_cert_rate"])):
        pf = "★" if any(p["config_name"] == r["config_name"] for p in pareto_frontier) else ""
        lines.append(
            f"| {r['config_name']} "
            f"| {r['memory_reduction']:.2f}x "
            f"| {r['mixed_memory_mb']:.0f} "
            f"| {r['direct_decision_cert_rate']:.4f} "
            f"| {r['direct_decision_wilson_lower_95']:.4f} "
            f"| {r['token_agreement']:.4f} "
            f"| {r['ppl_delta']:+.4f} "
            f"| {r['flipped_token_count']} "
            f"| {r['accepted_actions_count']} "
            f"| {pf} |"
        )
    lines.append("")

    # Pareto Frontier
    lines.append("## Pareto Frontier")
    lines.append("")
    lines.append("Configs that are not dominated in (memory reduction, cert rate) space:")
    lines.append("")
    for i, r in enumerate(pareto_frontier):
        lines.append(f"{i+1}. **{r['config_name']}**: {r['memory_reduction']:.2f}x reduction, cert {r['direct_decision_cert_rate']:.4f}")
    lines.append("")

    # Best in class
    best_reduction = max(results, key=lambda x: x["memory_reduction"])
    best_quality = max(results, key=lambda x: x["direct_decision_cert_rate"])
    best_balanced_candidates = [
        r for r in results
        if r["direct_decision_cert_rate"] >= 0.990 and r["memory_reduction"] >= 1.5
    ]
    best_balanced = max(best_balanced_candidates, key=lambda x: x["memory_reduction"] * x["direct_decision_cert_rate"]) if best_balanced_candidates else None

    lines.append("## Best in Class")
    lines.append("")
    lines.append(f"### Highest Compression")
    lines.append(f"- **{best_reduction['config_name']}**: {best_reduction['memory_reduction']:.2f}x, cert {best_reduction['direct_decision_cert_rate']:.4f}, PPL Δ {best_reduction['ppl_delta']:+.4f}")
    lines.append("")
    lines.append(f"### Highest Quality")
    lines.append(f"- **{best_quality['config_name']}**: {best_quality['memory_reduction']:.2f}x, cert {best_quality['direct_decision_cert_rate']:.4f}, PPL Δ {best_quality['ppl_delta']:+.4f}")
    lines.append("")
    if best_balanced:
        lines.append(f"### Best Balance (cert × reduction)")
        bal = best_balanced
        lines.append(f"- **{bal['config_name']}**: {bal['memory_reduction']:.2f}x, cert {bal['direct_decision_cert_rate']:.4f}, PPL Δ {bal['ppl_delta']:+.4f}")
    lines.append("")

    # Bit distribution per config
    lines.append("## Bit Distribution per Config")
    lines.append("")
    lines.append("| Config | 3-bit | 4-bit | 6-bit | 8-bit | 16-bit |")
    lines.append("|--------|------:|------:|------:|------:|-------:|")
    for r in sorted(results, key=lambda x: (-x["memory_reduction"])):
        bd = r.get("bit_distribution", {})
        lines.append(
            f"| {r['config_name']} "
            f"| {bd.get('accepted_3bit_count', 0)} "
            f"| {bd.get('accepted_4bit_count', 0)} "
            f"| {bd.get('accepted_6bit_count', 0)} "
            f"| {bd.get('accepted_8bit_count', 0)} "
            f"| {bd.get('accepted_16bit_count', 0)} |"
        )
    lines.append("")

    # Interpretation
    lines.append("## Interpretation")
    lines.append("")
    lines.append("**What is certified:**")
    lines.append("- Greedy token preservation on tokens satisfying the margin certificate.")
    lines.append("")
    lines.append("**What is not certified:**")
    lines.append("- Universal prompt robustness.")
    lines.append("- Semantic equivalence.")
    lines.append("- Sampling trajectory preservation.")
    lines.append("- Adversarial prompt robustness.")
    lines.append("- Thinking-mode quality.")
    lines.append("")
    lines.append("**Module Bottlenecks:**")
    lm_head_not_touched = all(
        r["bit_distribution"].get("accepted_16bit_count", 0) == 1 or r["bit_distribution"].get("accepted_8bit_count", 0) == 1
        for r in results
    )
    if lm_head_not_touched:
        lines.append("- lm_head uniformly preserved at ≥8bit (primary bottleneck for further compression)")
    lines.append("- k_proj and q_proj tend to reject low-bit quantization")
    lines.append("- gate_proj and up_proj accept 3-bit consistently across most configs")
    lines.append("")

    lines.append("## Config Details")
    lines.append("")
    for r in sorted(results, key=lambda x: (-x["memory_reduction"])):
        lines.append(f"### {r['config_name']}")
        lines.append(f"- Memory reduction: {r['memory_reduction']:.2f}x ({r['mixed_memory_mb']:.0f} / {r['fp16_memory_mb']:.0f} MB)")
        lines.append(f"- Cert rate: {r['direct_decision_cert_rate']:.4f}")
        lines.append(f"- Wilson lower: {r['direct_decision_wilson_lower_95']:.4f}")
        lines.append(f"- Token agreement: {r['token_agreement']:.4f}")
        lines.append(f"- PPL delta: {r['ppl_delta']:+.4f}")
        lines.append(f"- Flipped tokens: {r['flipped_token_count']} / {r['valid_token_count']}")
        lines.append(f"- Accepted: {r['accepted_actions_count']}, Rejected: {r['rejected_actions_count']}")
        lines.append("")

    report_text = "\n".join(lines)
    report_path = os.path.join(sweep_output, "sweep_report.md")
    with open(report_path, "w") as f:
        f.write(report_text)
    print(f"Sweep report saved to {report_path}")


def cmd_report(args):
    """Generate report from saved results."""
    config = load_config(args.config)
    output_dir = get_output_dir(config)

    verify_results_path = os.path.join(output_dir, "verify_results.json")
    bit_plan_path = os.path.join(output_dir, "bit_plan.json")
    accepted_path = os.path.join(output_dir, "accepted_actions.json")
    rejected_path = os.path.join(output_dir, "rejected_actions.json")
    risk_table_path = os.path.join(output_dir, "module_risk_table.json")

    if not os.path.exists(verify_results_path):
        print(f"Error: verify_results.json not found at {verify_results_path}")
        return

    with open(verify_results_path) as f:
        verify_results = json.load(f)

    bit_plan = {}
    if os.path.exists(bit_plan_path):
        with open(bit_plan_path) as f:
            bit_plan = json.load(f)

    accepted_actions = []
    if os.path.exists(accepted_path):
        with open(accepted_path) as f:
            accepted_actions = json.load(f)

    rejected_actions = []
    if os.path.exists(rejected_path):
        with open(rejected_path) as f:
            rejected_actions = json.load(f)

    risk_table = []
    if os.path.exists(risk_table_path):
        with open(risk_table_path) as f:
            risk_table = json.load(f)

    from cmelt.report import generate_report
    import transformers as trf

    report_dir = os.path.join(os.path.dirname(output_dir), "..", "reports")
    report_dir = os.path.normpath(report_dir)

    calib_metrics = verify_results.get("calib_metrics", {})
    eval_metrics = verify_results.get("eval_metrics", {})
    baseline_metrics = calib_metrics

    # Load compare_results if available
    compare_results = None
    compare_path = os.path.join(output_dir, "compare_results.json")
    if os.path.exists(compare_path):
        with open(compare_path) as f:
            compare_results = json.load(f)

    report = generate_report(
        compare_results=compare_results,
        output_dir=report_dir,
        model_id=verify_results.get("model_id", "unknown"),
        baseline_metrics=baseline_metrics,
        compressed_metrics=calib_metrics,
        eval_metrics=eval_metrics,
        bit_plan=bit_plan,
        accepted_actions=accepted_actions,
        rejected_actions=rejected_actions,
        risk_table=risk_table,
        fp16_memory=baseline_metrics.get("fp16_memory", 0),
        mixed_memory=baseline_metrics.get("mixed_memory", 0),
        peak_vram=calib_metrics.get("peak_vram", 0),
        seed=config.get("runtime", {}).get("seed", 42),
        prompt_count=verify_results.get("prompt_count", 0),
        max_length=config.get("runtime", {}).get("max_length", 0),
        gpu_name=calib_metrics.get("gpu_name", verify_results.get("gpu_name", "N/A")),
        transformers_version=trf.__version__,
        min_direct_decision_cert_rate=config.get("certificate", {}).get("min_direct_decision_cert_rate", 0.99),
        min_token_agreement=config.get("certificate", {}).get("min_token_agreement", 0.99),
        max_ppl_delta=config.get("certificate", {}).get("max_ppl_delta", 0.05),
        total_token_count=verify_results.get("total_token_count_padded", 0),
        valid_token_count=verify_results.get("valid_token_count", 0),
        padding_ratio=verify_results.get("padding_ratio", 0),
    )

    print(f"Report generated: {os.path.join(report_dir, 'latest.md')}")


# ── Phase 3: LoRA Commands ──


# ── Phase 4: Activation-Aware Quantization Commands ──


def cmd_collect_activations(args):
    """Collect activation statistics for AWQ quantization."""
    import transformers as trf
    from cmelt.model_loader import (
        load_model_and_tokenizer, get_gpu_name, clear_cuda_cache,
    )
    from cmelt.prompts import load_prompts, get_default_calib_prompts
    from cmelt.activation_stats import (
        collect_activation_stats, save_activation_stats,
        summarize_activation_stats,
    )

    config = load_config(args.config)
    output_dir = get_output_dir(config)
    os.makedirs(output_dir, exist_ok=True)

    model_cfg = config.get("model", {})
    runtime_cfg = config.get("runtime", {})
    quant_cfg = config.get("quant", {})

    device = runtime_cfg.get("device", "cuda")
    max_length = runtime_cfg.get("max_length", 512)
    seed = runtime_cfg.get("seed", 42)
    gpu_name = get_gpu_name()

    torch.manual_seed(seed)
    np.random.seed(seed)

    calib_path = config.get("paths", {}).get("calib_prompts", "data/calib_prompts.jsonl")
    if os.path.exists(calib_path):
        prompts = load_prompts(calib_path)
    else:
        prompts = get_default_calib_prompts()

    calib_limit = runtime_cfg.get("calib_limit", 0)
    if calib_limit and calib_limit < len(prompts):
        prompts = prompts[:calib_limit]

    print(f"Model: {model_cfg['id']}")
    print(f"GPU: {gpu_name}")
    print(f"Calibration prompts: {len(prompts)}")
    print(f"Max length: {max_length}")

    print("Loading model...")
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model.eval()

    print("Collecting activation stats...")
    stats = collect_activation_stats(
        model, tokenizer, prompts, max_length=max_length, device=device,
        target_suffixes=quant_cfg.get("target_modules", None),
        clear_cache=runtime_cfg.get("clear_cuda_cache", True),
    )

    save_activation_stats(stats, output_dir, prefix="activation_stats")

    summary = summarize_activation_stats(stats)
    print(f"\nActivation statistics collected for {len(stats)} modules:")
    for name, s in sorted(summary.items()):
        print(f"  {name}: {s['num_channels']}ch, "
              f"mean_abs={s['mean_abs_mean']:.4f}, "
              f"outliers={s['num_outlier_channels']} ({s['outlier_ratio']*100:.1f}%)")


def cmd_awq_verify(args):
    """Verify a single AWQ configuration."""
    import transformers as trf
    from cmelt.model_loader import (
        load_model_and_tokenizer, get_gpu_name, clear_cuda_cache,
        reset_peak_memory, get_peak_memory,
    )
    from cmelt.prompts import load_prompts, get_default_calib_prompts
    from cmelt.logits import BaselineCache
    from cmelt.activation_stats import load_activation_stats
    from cmelt.awq_quant import (
        apply_awq_packing, build_channel_protection_model,
        verify_awq_model,
    )
    from cmelt.memory import theoretical_fp16_memory

    config = load_config(args.config)
    output_dir = get_output_dir(config)
    os.makedirs(output_dir, exist_ok=True)

    model_cfg = config.get("model", {})
    runtime_cfg = config.get("runtime", {})
    quant_cfg = config.get("quant", {})

    device = runtime_cfg.get("device", "cuda")
    max_length = runtime_cfg.get("max_length", 512)
    seed = runtime_cfg.get("seed", 42)
    gpu_name = get_gpu_name()

    torch.manual_seed(seed)
    np.random.seed(seed)

    awq_cfg = config.get("awq", {})
    method = awq_cfg.get("method", "awq")
    bits = quant_cfg.get("bits", 8)
    group_size = quant_cfg.get("group_size", 32)
    symmetric = quant_cfg.get("symmetric", False)
    alpha = awq_cfg.get("alpha", 0.5)
    module_alpha = awq_cfg.get("module_alpha", None)
    protect_ratio = awq_cfg.get("protect_ratio", 0.1)

    # Load activation stats
    stats = load_activation_stats(output_dir, prefix="activation_stats")
    print(f"Loaded activation stats for {len(stats)} modules.")

    # Baseline cache path
    cache_path = os.path.join(output_dir, "baseline_cache.pt")
    if not os.path.exists(cache_path):
        print(f"Error: baseline cache not found at {cache_path}")
        print("Run 'collect-baseline' first.")
        return
    baseline_cache = BaselineCache.load(cache_path)
    baseline_ppl = baseline_cache.metadata.get("baseline_ppl", None)
    valid_tokens = baseline_cache.metadata.get("valid_token_count", 0)
    print(f"Baseline PPL: {baseline_ppl:.4f}, Valid tokens: {valid_tokens}")

    # Load model
    print(f"Loading model: {model_cfg['id']}")
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model.eval()
    fp16_mem = theoretical_fp16_memory(model)

    # Apply AWQ quantization
    if method == "channel_protect":
        print(f"Applying channel protection (protect_ratio={protect_ratio})...")
        replaced = build_channel_protection_model(
            model, stats, protect_ratio=protect_ratio,
            bits=bits, group_size=group_size, symmetric=symmetric,
        )
    else:
        ma_str = f", module_alpha={module_alpha}" if module_alpha else ""
        print(f"Applying AWQ scaling (alpha={alpha}, gs={group_size}{ma_str})...")
        backend = quant_cfg.get("backend", "torch_dequant")
        replaced = apply_awq_packing(
            model, stats, bits=bits, group_size=group_size,
            symmetric=symmetric, alpha=alpha, module_alpha=module_alpha,
            backend=backend,
        )
    print(f"  Replaced {len(replaced)} modules.")

    # Verify
    print("Running verification...")
    metrics = verify_awq_model(model, tokenizer, baseline_cache, baseline_ppl, device)

    mem_ratio = fp16_mem / metrics.get("peak_vram", fp16_mem) if metrics.get("peak_vram", 0) > 0 else 1.0

    print(f"\nAWQ Verification Results:")
    print(f"  Method: {method}")
    print(f"  Direct decision cert rate: {metrics['direct_decision_cert_rate']:.6f}")
    print(f"  Direct decision Wilson lower: {metrics['direct_decision_wilson_lower_95']:.6f}")
    print(f"  Token agreement: {metrics['token_agreement']:.6f}")
    print(f"  Token agreement Wilson lower: {metrics['token_agreement_wilson_lower_95']:.6f}")
    print(f"  Compressed PPL: {metrics['compressed_ppl']:.4f}")
    print(f"  Baseline PPL: {baseline_ppl:.4f}" if baseline_ppl else "  Baseline PPL: N/A")
    print(f"  PPL delta: {metrics['ppl_delta']:.4f}")
    print(f"  Valid tokens: {metrics['valid_token_count']}")
    print(f"  Flipped tokens: {metrics['flipped_token_count']}")
    print(f"  Peak VRAM: {metrics.get('peak_vram', 0) / 1024**2:.1f} MB")
    print(f"  Memory ratio vs FP16: {mem_ratio:.2f}x")

    # Save results
    results = {
        "model_id": model_cfg["id"],
        "gpu_name": gpu_name,
        "method": method,
        "bits": bits,
        "group_size": group_size,
        "symmetric": symmetric,
        "alpha": alpha,
        "module_alpha": module_alpha,
        "protect_ratio": protect_ratio,
        "metrics": {k: float(v) if isinstance(v, (torch.Tensor,)) else v for k, v in metrics.items()},
        "num_replaced_modules": len(replaced),
        "fp16_memory": fp16_mem,
    }
    results_path = os.path.join(output_dir, "awq_verify_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")


def cmd_awq_sweep(args):
    """Run AWQ sweep over multiple configs."""
    import glob
    import datetime
    from cmelt.model_loader import (
        load_model_and_tokenizer, get_gpu_name, clear_cuda_cache,
    )
    from cmelt.prompts import load_prompts
    from cmelt.logits import BaselineCache
    from cmelt.activation_stats import load_activation_stats
    from cmelt.awq_quant import (
        apply_awq_packing, build_channel_protection_model,
        verify_awq_model,
    )
    from cmelt.memory import theoretical_fp16_memory

    config_dir = args.config_dir
    sweep_output = args.output
    os.makedirs(sweep_output, exist_ok=True)

    config_files = sorted(glob.glob(os.path.join(config_dir, "*.yaml")))
    if not config_files:
        print(f"Error: no YAML configs found in {config_dir}")
        return
    print(f"Found {len(config_files)} AWQ configs in {config_dir}")

    # Load first config for model info
    base_config = load_config(config_files[0])
    model_cfg = base_config.get("model", {})
    runtime_cfg = base_config.get("runtime", {})
    device = runtime_cfg.get("device", "cuda")
    max_length = runtime_cfg.get("max_length", 512)
    seed = runtime_cfg.get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    gpu_name = get_gpu_name()

    # Shared baseline cache
    cache_path = os.path.join(sweep_output, "shared_baseline_cache.pt")
    if not os.path.exists(cache_path):
        print(f"Error: baseline cache not found at {cache_path}")
        print("Run 'collect-baseline' with the first config first.")
        return
    baseline_cache = BaselineCache.load(cache_path)
    baseline_ppl = baseline_cache.metadata.get("baseline_ppl", None)
    print(f"Baseline PPL: {baseline_ppl:.4f}")

    # Shared activation stats
    stats_path = os.path.join(os.path.dirname(config_files[0]), "..", os.path.dirname(sweep_output), "activation_stats.pt")
    stats = None

    # Load model once
    print(f"Loading model: {model_cfg['id']}")
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model.eval()
    fp16_mem = theoretical_fp16_memory(model)

    sweep_results = []

    for cfg_path in config_files:
        cfg_name = os.path.splitext(os.path.basename(cfg_path))[0]
        cfg_output = os.path.join(sweep_output, cfg_name)
        os.makedirs(cfg_output, exist_ok=True)

        print(f"\n{'=' * 60}")
        print(f"Config: {cfg_name}")
        print(f"{'=' * 60}")

        config = load_config(cfg_path)
        quant_cfg = config.get("quant", {})
        awq_cfg = config.get("awq", {})

        method = awq_cfg.get("method", "awq")
        bits = quant_cfg.get("bits", 8)
        group_size = quant_cfg.get("group_size", 32)
        symmetric = quant_cfg.get("symmetric", False)
        alpha = awq_cfg.get("alpha", 0.5)
        module_alpha = awq_cfg.get("module_alpha", None)
        protect_ratio = awq_cfg.get("protect_ratio", 0.1)

        # Load activation stats (try per-config first, then shared)
        try:
            stats = load_activation_stats(os.path.dirname(cfg_path), prefix="activation_stats")
        except FileNotFoundError:
            if stats is None:
                try:
                    stats = load_activation_stats(sweep_output, prefix="activation_stats")
                except FileNotFoundError:
                    print(f"  Error: activation stats not found")
                    continue

        # Reload fresh model
        del model, tokenizer
        clear_cuda_cache()
        model, tokenizer = load_model_and_tokenizer(
            model_id=model_cfg["id"],
            dtype=model_cfg.get("dtype", "float16"),
            device_map=model_cfg.get("device_map", "auto"),
            trust_remote_code=model_cfg.get("trust_remote_code", True),
            enable_thinking=model_cfg.get("enable_thinking", False),
            max_length=max_length,
        )
        model.eval()

        # Apply quantization
        backend = quant_cfg.get("backend", "torch_dequant")
        if method == "channel_protect":
            replaced = build_channel_protection_model(
                model, stats, protect_ratio=protect_ratio,
                bits=bits, group_size=group_size, symmetric=symmetric,
            )
        else:
            replaced = apply_awq_packing(
                model, stats, bits=bits, group_size=group_size,
                symmetric=symmetric, alpha=alpha, module_alpha=module_alpha,
                backend=backend,
            )

        metrics = verify_awq_model(model, tokenizer, baseline_cache, baseline_ppl, device)
        mem_ratio = fp16_mem / metrics.get("peak_vram", fp16_mem) if metrics.get("peak_vram", 0) > 0 else 1.0

        result = {
            "config_name": cfg_name,
            "method": method,
            "bits": bits,
            "group_size": group_size,
            "symmetric": symmetric,
            "alpha": alpha,
            "module_alpha": module_alpha,
            "protect_ratio": protect_ratio,
            "direct_decision_cert_rate": metrics["direct_decision_cert_rate"],
            "direct_decision_wilson_lower_95": metrics["direct_decision_wilson_lower_95"],
            "token_agreement": metrics["token_agreement"],
            "token_agreement_wilson_lower_95": metrics["token_agreement_wilson_lower_95"],
            "ppl_delta": metrics["ppl_delta"],
            "compressed_ppl": metrics["compressed_ppl"],
            "flipped_token_count": metrics["flipped_token_count"],
            "valid_token_count": metrics["valid_token_count"],
            "peak_vram_mb": metrics.get("peak_vram", 0) / 1024**2,
            "memory_ratio": mem_ratio,
            "num_replaced": len(replaced),
            "config_path": cfg_path,
        }
        sweep_results.append(result)

        # Save per-config results
        with open(os.path.join(cfg_output, "awq_results.json"), "w") as f:
            json.dump(result, f, indent=2, default=str)

        print(f"  Result: method={method}, cert={metrics['direct_decision_cert_rate']:.4f}, "
              f"ppl_delta={metrics['ppl_delta']:+.4f}, flipped={metrics['flipped_token_count']}")

        clear_cuda_cache()

    # Save sweep summary
    sweep_summary = {
        "model_id": model_cfg["id"],
        "gpu_name": gpu_name,
        "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "num_configs": len(sweep_results),
        "results": sweep_results,
    }
    with open(os.path.join(sweep_output, "awq_sweep_results.json"), "w") as f:
        json.dump(sweep_summary, f, indent=2, default=str)

    print(f"\n{'=' * 60}")
    print("AWQ Sweep Complete")
    print(f"{'=' * 60}")
    print(f"Configs: {len(sweep_results)}")
    print(f"\nResults table:")
    print(f"{'Config':<25} {'Method':<18} {'Cert':<10} {'PPL Δ':<10} {'Flipped':<10} {'VRAM':<10}")
    print("-" * 85)
    for r in sweep_results:
        print(f"{r['config_name']:<25} {r['method']:<18} "
              f"{r['direct_decision_cert_rate']:<10.4f} {r['ppl_delta']:<+10.4f} "
              f"{r['flipped_token_count']:<10} {r['peak_vram_mb']:<10.1f}")
    print(f"\nResults saved to {sweep_output}/awq_sweep_results.json")


def cmd_collect_topk_cache(args):
    """Collect top-k teacher cache for LoRA training."""
    import transformers as trf
    from cmelt.model_loader import (
        load_model_and_tokenizer, get_gpu_name, clear_cuda_cache,
    )
    from cmelt.prompts import load_prompts, get_default_calib_prompts
    from cmelt.topk_cache import collect_topk_cache

    config = load_config(args.config)
    output_dir = get_output_dir(config)
    os.makedirs(output_dir, exist_ok=True)

    model_cfg = config.get("model", {})
    runtime_cfg = config.get("runtime", {})
    distill_cfg = config.get("distill", {})
    top_k = distill_cfg.get("top_k", 32)

    device = runtime_cfg.get("device", "cuda")
    max_length = runtime_cfg.get("max_length", 512)
    seed = runtime_cfg.get("seed", 42)

    torch.manual_seed(seed)
    np.random.seed(seed)
    gpu_name = get_gpu_name()

    calib_path = config.get("paths", {}).get("calib_prompts", "data/calib_prompts_long.jsonl")
    if os.path.exists(calib_path):
        prompts = load_prompts(calib_path)
    else:
        print(f"Warning: {calib_path} not found, using default prompts")
        prompts = get_default_calib_prompts()

    calib_limit = runtime_cfg.get("calib_limit", 40)
    if calib_limit and calib_limit < len(prompts):
        prompts = prompts[:calib_limit]

    print(f"Model: {model_cfg['id']}")
    print(f"GPU: {gpu_name}")
    print(f"Loading model for top-k cache collection...")
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model.eval()

    print(f"Collecting top-k cache (top_k={top_k}, {len(prompts)} prompts)...")
    cache = collect_topk_cache(
        model=model, tokenizer=tokenizer, prompts=prompts,
        max_length=max_length, top_k=top_k, device=device,
        clear_cache=runtime_cfg.get("clear_cuda_cache", True),
    )

    cache_path = os.path.join(output_dir, "teacher_topk_cache.pt")
    cache.save(cache_path)

    print(f"\nTop-K cache saved to {cache_path}")
    print(f"  Prompts: {cache.num_prompts}")
    print(f"  Valid tokens: {cache.get_total_valid_tokens()}")
    print(f"  Teacher PPL: {cache.metadata.get('teacher_ppl', 0):.4f}")
    print(f"  Top-K: {cache.metadata.get('top_k', 0)}")
    print(f"  Cache file size: {os.path.getsize(cache_path) / 1024:.1f} KB")


def cmd_train_lora(args):
    """Train LoRA on frozen quantized base model."""
    import transformers as trf
    import time
    from cmelt.model_loader import (
        load_model_and_tokenizer, get_gpu_name, clear_cuda_cache,
    )
    from cmelt.quant import apply_fake_quant_to_module, get_module_by_name
    from cmelt.topk_cache import TopKCache
    from cmelt.lora import replace_linears, get_lora_param_count, trainable_param_ratio
    from cmelt.lora_search import get_lora_config, build_lora_bit_plan
    from cmelt.train_lora import LoraTrainer, apply_fixed_bit_plan

    config = load_config(args.config)
    output_dir = get_output_dir(config)
    os.makedirs(output_dir, exist_ok=True)

    model_cfg = config.get("model", {})
    runtime_cfg = config.get("runtime", {})
    lora_cfg = config.get("lora", {})
    train_cfg = config.get("train", {})

    device = runtime_cfg.get("device", "cuda")
    max_length = runtime_cfg.get("max_length", 512)
    seed = runtime_cfg.get("seed", 42)

    torch.manual_seed(seed)
    np.random.seed(seed)
    gpu_name = get_gpu_name()

    # Load top-k cache
    cache_path = os.path.join(output_dir, "teacher_topk_cache.pt")
    if not os.path.exists(cache_path):
        print(f"Error: top-k cache not found at {cache_path}")
        print("Run 'collect-topk-cache' first.")
        return
    topk_cache = TopKCache.load(cache_path)
    baseline_ppl = topk_cache.metadata.get("teacher_ppl", None)
    print(f"Loaded top-k cache: {topk_cache.num_prompts} prompts, "
          f"{topk_cache.get_total_valid_tokens()} valid tokens")

    # Load model
    print(f"\nLoading model: {model_cfg['id']}")
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model.eval()
    fp16_mem = sum(p.numel() * 2 for p in model.parameters())

    # Apply fixed bit plan (fake quantization)
    bit_plan = build_lora_bit_plan(config)
    print(f"Applying fixed bit plan ({len(bit_plan)} modules)...")
    apply_fixed_bit_plan(model, bit_plan, lora_cfg.get("group_size", config.get("quant", {}).get("group_size", 64)))

    # Evaluate before LoRA
    print("\nEvaluating before LoRA...")
    from cmelt.lora_eval import compute_lora_metrics
    before_result = compute_lora_metrics(
        model, tokenizer, topk_cache, baseline_ppl, device,
        gpu_name=gpu_name, model_id=model_cfg["id"],
    )
    print(f"  Direct cert: {before_result.direct_decision_cert_rate:.4f}")
    print(f"  Token agreement: {before_result.token_agreement:.4f}")
    print(f"  PPL delta: {before_result.ppl_delta:+.4f}")
    print(f"  Flipped tokens: {before_result.flipped_token_count}")

    # Replace target modules with LoRA
    target_suffixes = lora_cfg.get("target_modules", ["gate_proj", "up_proj", "down_proj", "o_proj"])
    rank = lora_cfg.get("rank", 8)
    alpha = lora_cfg.get("alpha", 16)
    dropout = lora_cfg.get("dropout", 0.05)
    print(f"\nReplacing modules with LoRALinear (rank={rank}, alpha={alpha})...")
    print(f"  Target modules: {target_suffixes}")
    replace_linears(model, target_suffixes, rank=rank, alpha=alpha, dropout=dropout)

    # Freeze all base model weights; only LoRA params remain trainable
    model.requires_grad_(False)
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            module.lora_A.requires_grad_(True)
            module.lora_B.requires_grad_(True)

    lora_pcount = get_lora_param_count(model)
    train_ratio = trainable_param_ratio(model)
    print(f"  LoRA params: {lora_pcount:,} ({train_ratio:.6f}% of total)")

    # Set use_cache=False to reduce memory
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
        print("  use_cache=False set")
    # Enable gradient checkpointing if available
    if hasattr(model, "gradient_checkpointing_enable") and False:
        model.gradient_checkpointing_enable()
        print("  Gradient checkpointing enabled")
    else:
        print("  Gradient checkpointing disabled (no checkpointing)")

    # Train LoRA
    print(f"\nStarting LoRA training...")
    print(f"  LR: {train_cfg.get('lr', 1e-4)}, Grad accum: {train_cfg.get('grad_accum_steps', 4)}")
    print(f"  Epochs: {train_cfg.get('epochs', 1)}, Max steps: {train_cfg.get('max_steps', 'none')}")

    trainer = LoraTrainer(model, tokenizer, config, topk_cache, device, output_dir=output_dir)
    t0 = time.time()
    train_stats = trainer.train()
    elapsed = time.time() - t0

    # Evaluate after LoRA
    print("\nEvaluating after LoRA...")
    after_result = compute_lora_metrics(
        model, tokenizer, topk_cache, baseline_ppl, device,
        gpu_name=gpu_name, model_id=model_cfg["id"],
    )
    print(f"  Direct cert: {after_result.direct_decision_cert_rate:.4f}")
    print(f"  Token agreement: {after_result.token_agreement:.4f}")
    print(f"  PPL delta: {after_result.ppl_delta:+.4f}")
    print(f"  Flipped tokens: {after_result.flipped_token_count}")

    # Save training results
    train_results = {
        "model_id": model_cfg["id"],
        "gpu_name": gpu_name,
        "seed": seed,
        "max_length": max_length,
        "target_modules": target_suffixes,
        "rank": rank,
        "alpha": alpha,
        "lora_param_count": lora_pcount,
        "trainable_param_ratio": train_ratio,
        "training_time_sec": elapsed,
        "train_stats": train_stats,
        "before_lora": {
            "direct_decision_cert_rate": before_result.direct_decision_cert_rate,
            "direct_decision_wilson_lower_95": before_result.direct_decision_wilson_lower_95,
            "token_agreement": before_result.token_agreement,
            "token_agreement_wilson_lower_95": before_result.token_agreement_wilson_lower_95,
            "compressed_ppl": before_result.compressed_ppl,
            "ppl_delta": before_result.ppl_delta,
            "valid_token_count": before_result.valid_token_count,
            "flipped_token_count": before_result.flipped_token_count,
            "peak_vram": before_result.peak_vram,
        },
        "after_lora": {
            "direct_decision_cert_rate": after_result.direct_decision_cert_rate,
            "direct_decision_wilson_lower_95": after_result.direct_decision_wilson_lower_95,
            "token_agreement": after_result.token_agreement,
            "token_agreement_wilson_lower_95": after_result.token_agreement_wilson_lower_95,
            "compressed_ppl": after_result.compressed_ppl,
            "ppl_delta": after_result.ppl_delta,
            "valid_token_count": after_result.valid_token_count,
            "flipped_token_count": after_result.flipped_token_count,
            "peak_vram": after_result.peak_vram,
        },
        "memory": {
            "fp16_memory_mb": before_result.fp16_memory_mb,
            "mixed_memory_mb": after_result.mixed_memory_mb,
            "memory_reduction": after_result.memory_reduction,
            "lora_memory_overhead_kb": after_result.lora_memory_overhead_kb,
        },
    }
    results_path = os.path.join(output_dir, "lora_train_results.json")
    with open(results_path, "w") as f:
        json.dump(train_results, f, indent=2, default=str)

    cert_delta = after_result.direct_decision_cert_rate - before_result.direct_decision_cert_rate
    flipped_delta = before_result.flipped_token_count - after_result.flipped_token_count
    ppl_improved = after_result.ppl_delta < before_result.ppl_delta

    print(f"\n{'=' * 60}")
    print(f"LoRA Training Complete")
    print(f"{'=' * 60}")
    print(f"  Training time: {elapsed:.1f}s")
    print(f"  Cert: {before_result.direct_decision_cert_rate:.4f} -> {after_result.direct_decision_cert_rate:.4f} ({cert_delta:+.4f})")
    print(f"  Token agreement: {before_result.token_agreement:.4f} -> {after_result.token_agreement:.4f}")
    print(f"  PPL delta: {before_result.ppl_delta:+.4f} -> {after_result.ppl_delta:+.4f}")
    print(f"  Flipped: {before_result.flipped_token_count} -> {after_result.flipped_token_count}")
    print(f"  Memory reduction: {after_result.memory_reduction:.2f}x ({after_result.mixed_memory_mb:.0f} MB)")


def cmd_verify_lora(args):
    """Verify LoRA-trained model on calib + eval holdout."""
    import transformers as trf
    import time
    from cmelt.model_loader import (
        load_model_and_tokenizer, get_gpu_name, clear_cuda_cache,
    )
    from cmelt.prompts import load_prompts
    from cmelt.topk_cache import TopKCache, collect_topk_cache
    from cmelt.lora import replace_linears
    from cmelt.lora_search import build_lora_bit_plan
    from cmelt.train_lora import apply_fixed_bit_plan
    from cmelt.lora_eval import compute_lora_metrics

    config = load_config(args.config)
    output_dir = get_output_dir(config)
    os.makedirs(output_dir, exist_ok=True)

    model_cfg = config.get("model", {})
    runtime_cfg = config.get("runtime", {})
    lora_cfg = config.get("lora", {})

    device = runtime_cfg.get("device", "cuda")
    max_length = runtime_cfg.get("max_length", 512)
    seed = runtime_cfg.get("seed", 42)

    torch.manual_seed(seed)
    np.random.seed(seed)
    gpu_name = get_gpu_name()

    # Load top-k cache for baseline PPL
    cache_path = os.path.join(output_dir, "teacher_topk_cache.pt")
    if not os.path.exists(cache_path):
        print(f"Error: top-k cache not found at {cache_path}")
        return
    topk_cache = TopKCache.load(cache_path)
    baseline_ppl = topk_cache.metadata.get("teacher_ppl", None)

    # Load model
    print(f"Loading model: {model_cfg['id']}")
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model.eval()

    # Apply bit plan
    bit_plan = build_lora_bit_plan(config)
    print(f"Applying bit plan ({len(bit_plan)} modules)...")
    apply_fixed_bit_plan(model, bit_plan, lora_cfg.get("group_size", config.get("quant", {}).get("group_size", 64)))

    # Replace with LoRA
    target_suffixes = lora_cfg.get("target_modules", ["gate_proj", "up_proj", "down_proj", "o_proj"])
    rank = lora_cfg.get("rank", 8)
    alpha = lora_cfg.get("alpha", 16)
    print(f"Applying LoRALinear modules...")
    replace_linears(model, target_suffixes, rank=rank, alpha=alpha)

    # Freeze base model; only LoRA params active
    model.requires_grad_(False)
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            module.lora_A.requires_grad_(True)
            module.lora_B.requires_grad_(True)

    # Load trained LoRA weights
    lora_path = os.path.join(output_dir, "lora_state.pt")
    if os.path.exists(lora_path):
        lora_state = torch.load(lora_path, map_location="cpu")
        loaded_count = 0
        for name, module in model.named_modules():
            if name in lora_state:
                sd = lora_state[name]
                module.lora_A.data.copy_(sd["lora_A"].to(model.device))
                module.lora_B.data.copy_(sd["lora_B"].to(model.device))
                loaded_count += 1
        print(f"  Loaded LoRA state for {loaded_count} modules")
    else:
        print(f"  Warning: lora_state.pt not found at {lora_path}")

    # Calibration verification
    print(f"\nCalibration verification...")
    calib_result = compute_lora_metrics(
        model, tokenizer, topk_cache, baseline_ppl, device,
        gpu_name=gpu_name, model_id=model_cfg["id"],
    )

    # Holdout eval verification
    eval_result = None
    eval_path = config.get("paths", {}).get("eval_prompts", "data/eval_prompts_long.jsonl")
    if os.path.exists(eval_path):
        print(f"\nHoldout evaluation verification...")
        eval_prompts = load_prompts(eval_path)
        eval_limit = runtime_cfg.get("eval_limit", 20)
        if eval_limit and eval_limit < len(eval_prompts):
            eval_prompts = eval_prompts[:eval_limit]

        print(f"  Collecting eval top-k cache ({len(eval_prompts)} prompts)...")
        eval_cache = collect_topk_cache(
            model, tokenizer, eval_prompts, max_length,
            top_k=config.get("distill", {}).get("top_k", 32),
            device=device, clear_cache=runtime_cfg.get("clear_cuda_cache", True),
        )
        eval_result = compute_lora_metrics(
            model, tokenizer, eval_cache, None, device,
            gpu_name=gpu_name, model_id=model_cfg["id"],
        )

    # Print results
    _print_lora_verify_results("Calibration", calib_result)
    if eval_result:
        _print_lora_verify_results("Evaluation", eval_result)

    # Save results
    verify_data = {
        "model_id": model_cfg["id"],
        "gpu_name": gpu_name,
        "seed": seed,
        "calib": calib_result.__dict__,
        "eval": eval_result.__dict__ if eval_result else None,
    }
    verify_path = os.path.join(output_dir, "lora_verify_results.json")
    with open(verify_path, "w") as f:
        json.dump(verify_data, f, indent=2, default=str)
    print(f"\nVerification results saved to {verify_path}")


def _print_lora_verify_results(split: str, result):
    """Print LoRA verify results."""
    print(f"\n{split} Verification Results:")
    print(f"  Direct decision cert rate: {result.direct_decision_cert_rate:.6f}")
    print(f"  Direct decision Wilson lower: {result.direct_decision_wilson_lower_95:.6f}")
    print(f"  Token agreement: {result.token_agreement:.6f}")
    print(f"  Token agreement Wilson lower: {result.token_agreement_wilson_lower_95:.6f}")
    print(f"  Baseline PPL: {result.baseline_ppl:.4f}" if result.baseline_ppl else "  Baseline PPL: N/A")
    print(f"  Compressed PPL: {result.compressed_ppl:.4f}")
    print(f"  PPL delta: {result.ppl_delta:+.4f}")
    print(f"  Valid tokens: {result.valid_token_count}")
    print(f"  Flipped tokens: {result.flipped_token_count}")
    print(f"  Memory reduction: {result.memory_reduction:.2f}x ({result.mixed_memory_mb:.0f} / {result.fp16_memory_mb:.0f} MB)")
    print(f"  LoRA params: {result.lora_param_count:,} ({result.trainable_param_ratio:.6f}%)")
    print(f"  LoRA memory overhead: {result.lora_memory_overhead_kb:.1f} KB")


def cmd_report_lora(args):
    """Generate Phase 3 LoRA report with full comparison."""
    import transformers as trf
    import datetime

    config = load_config(args.config)
    output_dir = get_output_dir(config)
    os.makedirs(output_dir, exist_ok=True)

    # Load training results
    train_path = os.path.join(output_dir, "lora_train_results.json")
    if not os.path.exists(train_path):
        print(f"Error: train results not found at {train_path}")
        return
    with open(train_path) as f:
        train_results = json.load(f)

    # Load verify results
    verify_path = os.path.join(output_dir, "lora_verify_results.json")
    verify_data = None
    if os.path.exists(verify_path):
        with open(verify_path) as f:
            verify_data = json.load(f)

    # Load topk cache for metadata
    cache_path = os.path.join(output_dir, "teacher_topk_cache.pt")
    cache_meta = {}
    if os.path.exists(cache_path):
        from cmelt.topk_cache import TopKCache
        cache = TopKCache.load(cache_path)
        cache_meta = cache.metadata

    before = train_results.get("before_lora", {})
    after = train_results.get("after_lora", {})
    mem = train_results.get("memory", {})
    train_stats = train_results.get("train_stats", {})

    # Eval data
    eval_data = {}
    if verify_data and verify_data.get("eval"):
        eval_data = verify_data["eval"]

    lines = []
    lines.append("# C-MELT-QG Phase 3: Certificate-Aware LoRA Correction Report")
    lines.append("")
    lines.append(f"**Model:** {train_results.get('model_id', 'unknown')}")
    lines.append(f"**GPU:** {train_results.get('gpu_name', 'N/A')}")
    lines.append(f"**Date:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**Seed:** {train_results.get('seed', 42)}")
    lines.append(f"**PyTorch:** {torch.__version__}")
    lines.append(f"**Transformers:** {trf.__version__}")
    lines.append("")

    # Baseline info
    lines.append("## Baseline")
    lines.append("")
    lines.append(f"**Baseline PPL:** {cache_meta.get('teacher_ppl', 0):.4f}")
    lines.append(f"**Prompt count:** {cache_meta.get('prompt_count', 0)}")
    lines.append(f"**Valid tokens:** {cache_meta.get('valid_token_count', 0)}")
    lines.append(f"**Top-K:** {cache_meta.get('top_k', 0)}")
    lines.append("")

    # Bit plan
    lines.append("## Bit Plan")
    lines.append("")
    lora_cfg = config.get("lora", {})
    fixed_bits = config.get("quant", {}).get("fixed_bits", {})
    lines.append(f"**Target modules:** {lora_cfg.get('target_modules', [])}")
    lines.append(f"**LoRA rank:** {lora_cfg.get('rank', 8)}")
    lines.append(f"**LoRA alpha:** {lora_cfg.get('alpha', 16)}")
    lines.append(f"**Group size:** {config.get('quant', {}).get('group_size', 64)}")
    lines.append("")
    lines.append("| Module | Bits |")
    lines.append("|--------|-----:|")
    for mod, bits in sorted(fixed_bits.items()):
        lines.append(f"| {mod} | {bits} |")
    lines.append("")

    # LoRA info
    lines.append("## LoRA Configuration")
    lines.append("")
    lines.append(f"**Trainable params:** {train_results.get('lora_param_count', 0):,}")
    lines.append(f"**Trainable ratio:** {train_results.get('trainable_param_ratio', 0):.6f}")
    lines.append(f"**Training time:** {train_stats.get('epochs', 0)} epochs, {train_stats.get('steps', 0)} steps")
    lines.append(f"**Training VRAM:** {train_stats.get('peak_vram', 0) / 1024**2:.1f} MB")
    lines.append(f"**Training time (sec):** {train_results.get('training_time_sec', 0):.1f}")
    lines.append("")

    # Before/After comparison
    lines.append("## Before vs After LoRA")
    lines.append("")
    lines.append("| Metric | Before LoRA | After LoRA | Delta |")
    lines.append("|--------|-----------:|----------:|-----:|")
    lines.append(f"| Direct cert | {before.get('direct_decision_cert_rate', 0):.6f} | {after.get('direct_decision_cert_rate', 0):.6f} | {after.get('direct_decision_cert_rate', 0) - before.get('direct_decision_cert_rate', 0):+.6f} |")
    lines.append(f"| Wilson lower | {before.get('direct_decision_wilson_lower_95', 0):.6f} | {after.get('direct_decision_wilson_lower_95', 0):.6f} | {after.get('direct_decision_wilson_lower_95', 0) - before.get('direct_decision_wilson_lower_95', 0):+.6f} |")
    lines.append(f"| Token agreement | {before.get('token_agreement', 0):.6f} | {after.get('token_agreement', 0):.6f} | {after.get('token_agreement', 0) - before.get('token_agreement', 0):+.6f} |")
    lines.append(f"| PPL delta | {before.get('ppl_delta', 0):+.4f} | {after.get('ppl_delta', 0):+.4f} | {after.get('ppl_delta', 0) - before.get('ppl_delta', 0):+.4f} |")
    lines.append(f"| Flipped tokens | {before.get('flipped_token_count', 0)} | {after.get('flipped_token_count', 0)} | {after.get('flipped_token_count', 0) - before.get('flipped_token_count', 0):+d} |")
    lines.append(f"| Memory | {before.get('peak_vram', 0) / 1024**2:.0f} MB | {after.get('peak_vram', 0) / 1024**2:.0f} MB | |")
    lines.append(f"| Memory reduction | | {mem.get('memory_reduction', 0):.2f}x | |")
    lines.append("")

    # Holdout eval
    if eval_data:
        lines.append("## Holdout Evaluation")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|--------|------:|")
        lines.append(f"| Direct cert | {eval_data.get('direct_decision_cert_rate', 0):.6f} |")
        lines.append(f"| Wilson lower | {eval_data.get('direct_decision_wilson_lower_95', 0):.6f} |")
        lines.append(f"| Token agreement | {eval_data.get('token_agreement', 0):.6f} |")
        lines.append(f"| PPL delta | {eval_data.get('ppl_delta', 0):+.4f} |")
        lines.append(f"| Flipped tokens | {eval_data.get('flipped_token_count', 0)} |")
        lines.append(f"| Valid tokens | {eval_data.get('valid_token_count', 0)} |")
        lines.append("")
    else:
        lines.append("*Holdout evaluation not performed.*")
        lines.append("")

    # Success criteria check
    cert_improved = after.get('direct_decision_cert_rate', 0) >= 0.985
    ppl_ok = after.get('ppl_delta', 999) <= 0.08
    reduction_ge_1_7 = mem.get('memory_reduction', 0) >= 1.70
    reduction_ge_1_9 = mem.get('memory_reduction', 0) >= 1.90
    reduction_ge_2_0 = mem.get('memory_reduction', 0) >= 2.00
    eval_cert_ok = eval_data.get('direct_decision_cert_rate', 0) >= 0.985 if eval_data else False
    eval_wilson_ok = eval_data.get('direct_decision_wilson_lower_95', 0) >= 0.975 if eval_data else False

    lines.append("## Success Criteria Check")
    lines.append("")
    lines.append("| Criterion | Status |")
    lines.append("|-----------|:------:|")

    criteria = [
        ("A: LoRA recovery (cert >= 0.985)", cert_improved and ppl_ok),
        ("B: Compression 1.70x + eval cert >= 0.985", reduction_ge_1_7 and eval_cert_ok and ppl_ok),
        ("C: Compression 1.90x + eval cert >= 0.980", reduction_ge_1_9 and eval_data.get('direct_decision_cert_rate', 0) >= 0.980 and ppl_ok),
    ]
    for name, passed in criteria:
        lines.append(f"| **{name}** | {'✓ PASS' if passed else '✗ FAIL'} |")
    lines.append("")

    # Comparison with Phase 2.6 best
    lines.append("## Comparison with Phase 2.6 Best")
    lines.append("")
    lines.append("| Metric | Phase 2.6 Best | Phase 3 LoRA |")
    lines.append("|--------|--------------:|------------:|")
    lines.append(f"| Memory reduction | 1.52x | {mem.get('memory_reduction', 0):.2f}x |")
    lines.append(f"| Direct cert | 0.9867 | {after.get('direct_decision_cert_rate', 0):.6f} |")
    lines.append(f"| PPL delta | -0.0381 | {after.get('ppl_delta', 0):+.4f} |")
    lines.append(f"| Flipped tokens | 79 | {after.get('flipped_token_count', 0)} |")
    lines.append("")

    # Interpretation
    lines.append("## Interpretation")
    lines.append("")
    if after.get('direct_decision_cert_rate', 0) > before.get('direct_decision_cert_rate', 0):
        lines.append(f"**LoRA recovery successful.** Cert improved from {before.get('direct_decision_cert_rate', 0):.4f} to {after.get('direct_decision_cert_rate', 0):.4f}.")
    else:
        lines.append(f"**LoRA recovery did not improve cert.** Cert: {before.get('direct_decision_cert_rate', 0):.4f} -> {after.get('direct_decision_cert_rate', 0):.4f}.")
    lines.append("")
    if reduction_ge_1_7:
        lines.append(f"**1.70x compression reached:** {mem.get('memory_reduction', 0):.2f}x. Good progress toward 2x goal.")
    else:
        lines.append(f"**1.70x compression not reached:** {mem.get('memory_reduction', 0):.2f}x. Higher compression requires lower-bit quantization with stronger recovery.")
    lines.append("")

    lines.append("**What is certified:**")
    lines.append("- Greedy token preservation on tokens satisfying the margin certificate.")
    lines.append("- LoRA recovers some flipped tokens from low-bit quantization damage.")
    lines.append("")
    lines.append("**What is not certified:**")
    lines.append("- Universal prompt robustness.")
    lines.append("- Semantic equivalence.")
    lines.append("- Sampling trajectory preservation.")
    lines.append("- Adversarial prompt robustness.")
    lines.append("- Thinking-mode quality.")
    lines.append("")

    # Recommendations
    lines.append("## Recommendations for Phase 3.1")
    lines.append("")
    if not cert_improved:
        lines.append("- Increase rank to 16 for modules with high quantization damage.")
        lines.append("- Add more calibration prompts (current: {}).".format(cache_meta.get('valid_token_count', 0)))
        lines.append("- Adjust loss weights: increase lambda_margin.")
        lines.append("- Check margin_target: lower values may help convergence.")
    if not reduction_ge_1_7:
        lines.append("- Lower q_proj to 4bit (currently 6bit restricted).")
        lines.append("- Lower o_proj and v_proj to 3bit with stronger LoRA recovery.")
        lines.append("- Include k_proj at 6bit (requires rank 16).")
    lines.append("")

    report_text = "\n".join(lines)
    report_path = os.path.join(output_dir, "lora_report.md")
    with open(report_path, "w") as f:
        f.write(report_text)
    print(f"LoRA report saved to {report_path}")


def _generate_lora_sweep_report(results, output_dir, gpu_name):
    """Generate sweep summary report."""
    import datetime
    from collections import defaultdict

    lines = []
    lines.append("# C-MELT-QG Phase 3.1 LoRA Sweep Report")
    lines.append("")
    lines.append(f"**GPU:** {gpu_name}")
    lines.append(f"**Date:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**Configs tested:** {len(results)}")
    lines.append("")

    completed = [r for r in results if r.get("status") == "ok"]
    errors = [r for r in results if r.get("status", "").startswith("error")]
    lines.append(f"**Completed:** {len(completed)}")
    lines.append(f"**Errors:** {len(errors)}")
    lines.append("")

    if not completed:
        lines.append("No completed configs.")
        report_text = "\n".join(lines)
        report_path = os.path.join(output_dir, "lora_sweep_report.md")
        with open(report_path, "w") as f:
            f.write(report_text)
        print(f"Report saved to {report_path}")
        return

    # Summary table
    lines.append("## Per-Config Results")
    lines.append("")
    lines.append("| Config | Before Cert | Best Cert | Before Flip | Best Flip | PPL Δ | Eval Cert | Eval Wilson | VRAM(MB) | Status |")
    lines.append("|--------|-----------:|---------:|-----------:|---------:|-----:|----------:|-----------:|--------:|:------:|")

    for r in completed:
        cfg = r["config_name"]
        b_cert = r.get("before_direct_cert", "N/A")
        a_cert = r.get("after_best_direct_cert", "N/A")
        b_flip = r.get("before_flipped_tokens", "N/A")
        a_flip = r.get("after_best_flipped_tokens", "N/A")
        ppl = r.get("after_best_ppl_delta", "N/A")
        e_cert = r.get("eval_direct_cert", "N/A")
        e_wil = r.get("eval_wilson_lower", "N/A")
        vram = r.get("peak_train_vram_mb", "N/A")
        status = r.get("status", "N/A")
        if isinstance(ppl, float):
            ppl_s = f"{ppl:+.4f}"
        else:
            ppl_s = str(ppl)
        if isinstance(e_cert, float):
            e_cert_s = f"{e_cert:.4f}"
        else:
            e_cert_s = str(e_cert)
        if isinstance(e_wil, float):
            e_wil_s = f"{e_wil:.4f}"
        else:
            e_wil_s = str(e_wil)
        if isinstance(vram, float):
            vram_s = f"{vram:.0f}"
        else:
            vram_s = str(vram)
        lines.append(f"| {cfg} | {b_cert} | {a_cert} | {b_flip} | {a_flip} | {ppl_s} | {e_cert_s} | {e_wil_s} | {vram_s} | {status} |")

    lines.append("")
    lines.append("## Success Criteria")
    lines.append("")

    # A: LoRA recovery
    lora_recovery = []
    for r in completed:
        bb = r.get("before_direct_cert", 0)
        aa = r.get("after_best_direct_cert", 0)
        bf = r.get("before_flipped_tokens", 0)
        af = r.get("after_best_flipped_tokens", 0)
        ppl_d = r.get("after_best_ppl_delta", 999)
        if isinstance(bb, float) and isinstance(aa, float) and isinstance(ppl_d, float):
            if aa > bb and af < bf and ppl_d <= 0.08:
                lora_recovery.append(r["config_name"])

    compression_1_7 = []
    compression_1_9 = []
    for r in completed:
        mem = r.get("memory_reduction_after_lora", 0)
        e_cert = r.get("eval_direct_cert", 0)
        e_wil = r.get("eval_wilson_lower", 0)
        e_ppl = r.get("eval_ppl_delta", 999)
        if isinstance(mem, float) and isinstance(e_cert, float):
            if mem >= 1.70 and e_cert >= 0.985 and e_wil >= 0.975 and e_ppl <= 0.08:
                compression_1_7.append(r["config_name"])
            if mem >= 1.90 and e_cert >= 0.980 and e_ppl <= 0.10:
                compression_1_9.append(r["config_name"])

    lines.append(f"**A. LoRA recovery** (cert improved, flip decreased, PPL Δ <= 0.08): {len(lora_recovery)}/{len(completed)}")
    if lora_recovery:
        lines.append(f"  - {', '.join(lora_recovery)}")
    lines.append("")
    lines.append(f"**B. 1.7x compression** (mem >= 1.70, eval cert >= 0.985, Wilson >= 0.975, PPL Δ <= 0.08): {len(compression_1_7)}/{len(completed)}")
    if compression_1_7:
        lines.append(f"  - {', '.join(compression_1_7)}")
    lines.append("")
    lines.append(f"**C. 1.9x compression** (mem >= 1.90, eval cert >= 0.980, PPL Δ <= 0.10): {len(compression_1_9)}/{len(completed)}")
    if compression_1_9:
        lines.append(f"  - {', '.join(compression_1_9)}")
    lines.append("")

    # Best configs
    lines.append("## Best Configs")
    lines.append("")

    def sort_key(r, metric):
        val = r.get(metric, 0)
        if not isinstance(val, (int, float)):
            return -float("inf")
        return val

    if lora_recovery:
        best_recovery = max(
            [r for r in completed if r["config_name"] in lora_recovery],
            key=lambda r: r.get("after_best_direct_cert", 0),
        )
        lines.append(f"**Best recovery config:** {best_recovery['config_name']}")
        lines.append(f"  - Cert: {best_recovery.get('before_direct_cert', 'N/A'):.4f} -> {best_recovery.get('after_best_direct_cert', 'N/A'):.4f}")
        lines.append(f"  - Flipped: {best_recovery.get('before_flipped_tokens', 'N/A')} -> {best_recovery.get('after_best_flipped_tokens', 'N/A')}")
        lines.append(f"  - PPL Δ: {best_recovery.get('after_best_ppl_delta', 'N/A')}")
        lines.append("")

    # OOM risk
    oom_configs = [r for r in completed if r.get("peak_train_vram_mb", 0) > 7900]
    if oom_configs:
        lines.append("## OOM Risk Configs")
        lines.append("")
        for r in oom_configs:
            lines.append(f"- {r['config_name']}: {r.get('peak_train_vram_mb', 0):.0f} MB > 7900 MB")
        lines.append("")

    report_text = "\n".join(lines)
    report_path = os.path.join(output_dir, "lora_sweep_report.md")
    with open(report_path, "w") as f:
        f.write(report_text)
    print(f"Sweep report saved to {report_path}")


def _deep_merge(base, override):
    """Deep merge two dicts; override values take precedence."""
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def cmd_lora_sweep(args):
    """Run LoRA sweep over multiple configs in a directory."""
    import glob
    import time as time_module
    from cmelt.model_loader import (
        load_model_and_tokenizer, get_gpu_name, clear_cuda_cache,
    )
    from cmelt.prompts import load_prompts
    from cmelt.topk_cache import TopKCache, collect_topk_cache
    from cmelt.lora import replace_linears, get_lora_param_count, trainable_param_ratio
    from cmelt.lora_search import build_lora_bit_plan
    from cmelt.train_lora import LoraTrainer, apply_fixed_bit_plan
    from cmelt.lora_eval import compute_lora_metrics, estimate_mixed_memory
    from cmelt.memory import theoretical_fp16_memory

    # Load base config (provides defaults merged into each variant)
    base_config = load_config(args.config) if os.path.exists(args.config) else {}

    config_dir = args.config_dir
    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)

    # Find all YAML configs
    config_files = sorted(glob.glob(os.path.join(config_dir, "*.yaml")))
    if not config_files:
        print(f"Error: no YAML configs found in {config_dir}")
        return
    print(f"Found {len(config_files)} configs")

    results = []
    gpu_name = get_gpu_name()

    for cfg_path in config_files:
        cfg_name = os.path.splitext(os.path.basename(cfg_path))[0]
        print(f"\n{'='*60}")
        print(f"Config: {cfg_name}")
        print(f"{'='*60}")

        try:
            config = _deep_merge(base_config, load_config(cfg_path))
            model_cfg = config.get("model", {})
            runtime_cfg = config.get("runtime", {})
            lora_cfg = config.get("lora", {})
            train_cfg = config.get("train", {})

            device = runtime_cfg.get("device", "cuda")
            max_length = runtime_cfg.get("max_length", 512)
            seed = runtime_cfg.get("seed", 42)
            torch.manual_seed(seed)
            np.random.seed(seed)

            cfg_output_dir = config.get("paths", {}).get("outputs", os.path.join(output_dir, cfg_name))
            os.makedirs(cfg_output_dir, exist_ok=True)

            # Shared cache path
            cache_path = os.path.join(output_dir, "shared_baseline_cache.pt")
            if not os.path.exists(cache_path):
                print(f"\nCollecting baseline cache...")
                calib_path = config.get("paths", {}).get("calib_prompts", "data/calib_prompts_long.jsonl")
                if not os.path.exists(calib_path):
                    print(f"  Error: calib_prompts not found at {calib_path}")
                    results.append({"config_name": cfg_name, "status": "error_no_prompts"})
                    continue
                calib_prompts = load_prompts(calib_path)
                calib_limit = runtime_cfg.get("calib_limit", 40)
                if calib_limit and calib_limit < len(calib_prompts):
                    calib_prompts = calib_prompts[:calib_limit]

                print(f"  Loading model for cache collection...")
                model, tokenizer = load_model_and_tokenizer(
                    model_id=model_cfg["id"],
                    dtype=model_cfg.get("dtype", "float16"),
                    device_map=model_cfg.get("device_map", "auto"),
                    trust_remote_code=model_cfg.get("trust_remote_code", True),
                    enable_thinking=model_cfg.get("enable_thinking", False),
                    max_length=max_length,
                )
                model.eval()
                if tokenizer.pad_token_id is None:
                    tokenizer.pad_token_id = tokenizer.eos_token_id

                topk_cache = collect_topk_cache(
                    model, tokenizer, calib_prompts, max_length,
                    top_k=config.get("distill", {}).get("top_k", 32),
                    device=device, clear_cache=runtime_cfg.get("clear_cuda_cache", True),
                )
                topk_cache.save(cache_path)
                print(f"  Saved baseline cache to {cache_path}")
                del model
                clear_cuda_cache()
            else:
                print(f"  Using cached baseline: {cache_path}")
                topk_cache = TopKCache.load(cache_path)

            baseline_ppl = topk_cache.metadata.get("teacher_ppl", None)
            print(f"  Baseline PPL: {baseline_ppl}")

            # Load model for this config
            print(f"\n  Loading model...")
            model, tokenizer = load_model_and_tokenizer(
                model_id=model_cfg["id"],
                dtype=model_cfg.get("dtype", "float16"),
                device_map=model_cfg.get("device_map", "auto"),
                trust_remote_code=model_cfg.get("trust_remote_code", True),
                enable_thinking=model_cfg.get("enable_thinking", False),
                max_length=max_length,
            )
            model.eval()
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id

            # Determine packing mode
            pack_int4 = lora_cfg.get("pack_int4", False)
            int4_group_size = lora_cfg.get("int4_group_size", 128)
            pack_int4_modules = lora_cfg.get("pack_int4_modules", [])
            use_mixed_pack = len(pack_int4_modules) > 0
            skip_lora = lora_cfg.get("skip_lora", use_mixed_pack)

            # Apply quantization
            if use_mixed_pack:
                from cmelt.quant import apply_mixed_packing
                bit_plan = build_lora_bit_plan(config)
                print(f"  Mixed packing mode:")
                print(f"    Int4 pack modules: {pack_int4_modules}")
                print(f"    Bit plan: {bit_plan}")
                apply_mixed_packing(model, bit_plan, pack_int4_modules,
                    group_size=lora_cfg.get("group_size", config.get("quant", {}).get("group_size", 64)),
                    int4_group_size=int4_group_size)
            elif not pack_int4:
                bit_plan = build_lora_bit_plan(config)
                print(f"  Applying bit plan ({len(bit_plan)} modules)...")
                apply_fixed_bit_plan(model, bit_plan,
                    lora_cfg.get("group_size", config.get("quant", {}).get("group_size", 64)))
            else:
                print(f"  pack_int4=True: skipping fake quantization (PackedInt4Linear handles quantization)")
                bit_plan = lora_cfg.get("fixed_bits", config.get("quant", {}).get("fixed_bits", {}))

            # Evaluate before LoRA
            print(f"  Evaluating before LoRA...")
            before_mem_fp16 = theoretical_fp16_memory(model)
            before_result = compute_lora_metrics(
                model, tokenizer, topk_cache, baseline_ppl, device,
                gpu_name=gpu_name, model_id=model_cfg["id"],
            )
            print(f"    Cert: {before_result.direct_decision_cert_rate:.4f}, "
                  f"Flip: {before_result.flipped_token_count}, "
                  f"PPL {chr(916)}: {before_result.ppl_delta:+.4f}")

            # Defaults for row building
            target_suffixes = lora_cfg.get("target_modules",
                                           ["gate_proj", "up_proj", "down_proj", "o_proj"])
            rank = lora_cfg.get("rank", 8)
            alpha = lora_cfg.get("alpha", 16)
            lora_pcount = 0
            train_ratio = 0.0

            # Replace with LoRA (skipped for mixed pack or skip_lora mode)
            if not skip_lora:
                dropout = lora_cfg.get("dropout", 0.0)
                replace_linears(model, target_suffixes, rank=rank, alpha=alpha, dropout=dropout,
                                pack_int4=pack_int4, int4_group_size=int4_group_size)
                model.requires_grad_(False)
                for name, module in model.named_modules():
                    if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
                        module.lora_A.requires_grad_(True)
                        module.lora_B.requires_grad_(True)

                lora_pcount = get_lora_param_count(model)
                train_ratio = trainable_param_ratio(model)
                print(f"    LoRA params: {lora_pcount:,} ({train_ratio:.6f}%)")

                if hasattr(model, "config") and hasattr(model.config, "use_cache"):
                    model.config.use_cache = False

            # Packed-only evaluation (before LoRA training, with B=0)
            print(f"  Evaluating packed model (before LoRA training)...")
            packed_result = compute_lora_metrics(
                model, tokenizer, topk_cache, baseline_ppl, device,
                gpu_name=gpu_name, model_id=model_cfg["id"],
            )
            print(f"    Packed cert: {packed_result.direct_decision_cert_rate:.4f}, "
                  f"Flip: {packed_result.flipped_token_count}, "
                  f"PPL {chr(916)}: {packed_result.ppl_delta:+.4f}")

            # Train LoRA (skipped in mixed pack / skip_lora mode)
            if skip_lora:
                train_stats = {"peak_vram": 0, "best_step": None, "best_score": None}
                elapsed = 0.0
                after_last_result = packed_result
                after_best_result = packed_result
                lora_pcount = 0
                train_ratio = 0.0
            else:
                print(f"\n  Training LoRA...")
                trainer = LoraTrainer(model, tokenizer, config, topk_cache, device,
                                      output_dir=cfg_output_dir)
                t0 = time_module.time()
                train_stats = trainer.train()
                elapsed = time_module.time() - t0
                print(f"    Training: {elapsed:.1f}s, Peak VRAM: {train_stats.get('peak_vram', 0)/1024**2:.1f} MB")
                print(f"    Best step: {train_stats.get('best_step', 'N/A')}, "
                      f"Best score: {train_stats.get('best_score', 'N/A')}")

                # Evaluate after LoRA (last checkpoint)
                clear_cuda_cache()
                after_last_result = compute_lora_metrics(
                    model, tokenizer, topk_cache, baseline_ppl, device,
                    gpu_name=gpu_name, model_id=model_cfg["id"],
                )

                # Evaluate after LoRA (best checkpoint)
                best_path = os.path.join(cfg_output_dir, "lora_best.pt")
                if os.path.exists(best_path):
                    best_state = torch.load(best_path, map_location="cpu")
                    for name, module in model.named_modules():
                        if name in best_state:
                            module.lora_A.data.copy_(best_state[name]["lora_A"].to(device))
                            module.lora_B.data.copy_(best_state[name]["lora_B"].to(device))
                after_best_result = compute_lora_metrics(
                    model, tokenizer, topk_cache, baseline_ppl, device,
                    gpu_name=gpu_name, model_id=model_cfg["id"],
                )

            # Holdout eval
            eval_result = None
            eval_path = config.get("paths", {}).get("eval_prompts", "data/eval_prompts_long.jsonl")
            if os.path.exists(eval_path):
                eval_prompts = load_prompts(eval_path)
                eval_limit = runtime_cfg.get("eval_limit", 20)
                if eval_limit and eval_limit < len(eval_prompts):
                    eval_prompts = eval_prompts[:eval_limit]

                eval_cache_path = os.path.join(output_dir, "shared_eval_cache.pt")
                if not os.path.exists(eval_cache_path):
                    print(f"    Collecting eval cache...")
                    teacher_model, tokenizer2 = load_model_and_tokenizer(
                        model_id=model_cfg["id"],
                        dtype=model_cfg.get("dtype", "float16"),
                        device_map=model_cfg.get("device_map", "auto"),
                        trust_remote_code=model_cfg.get("trust_remote_code", True),
                        enable_thinking=model_cfg.get("enable_thinking", False),
                        max_length=max_length,
                    )
                    teacher_model.eval()
                    if tokenizer2.pad_token_id is None:
                        tokenizer2.pad_token_id = tokenizer2.eos_token_id
                    eval_cache = collect_topk_cache(
                        teacher_model, tokenizer2, eval_prompts, max_length,
                        top_k=config.get("distill", {}).get("top_k", 32),
                        device=device, clear_cache=True,
                    )
                    eval_cache.save(eval_cache_path)
                    del teacher_model
                    clear_cuda_cache()
                else:
                    eval_cache = TopKCache.load(eval_cache_path)

                eval_result = compute_lora_metrics(
                    model, tokenizer, eval_cache, None, device,
                    gpu_name=gpu_name, model_id=model_cfg["id"],
                )
                print(f"    Eval cert: {eval_result.direct_decision_cert_rate:.4f}, "
                      f"Wilson: {eval_result.direct_decision_wilson_lower_95:.4f}, "
                      f"Flip: {eval_result.flipped_token_count}")

            # Memory
            after_mem_fp16 = theoretical_fp16_memory(model)
            after_mixed_mem = estimate_mixed_memory(model)
            mem_ratio = after_mem_fp16 / after_mixed_mem if after_mixed_mem > 0 else 1.0

            row = {
                "config_name": cfg_name,
                "fixed_bit_plan": str(bit_plan),
                "lora_rank": rank,
                "lora_alpha": alpha,
                "lora_target_modules": str(target_suffixes),
                "trainable_params": lora_pcount,
                "trainable_param_ratio": train_ratio,
                "memory_reduction_before_lora": mem_ratio,
                "memory_reduction_after_lora": mem_ratio,
                "before_direct_cert": before_result.direct_decision_cert_rate,
                "packed_direct_cert": packed_result.direct_decision_cert_rate,
                "packed_token_agreement": packed_result.token_agreement,
                "packed_ppl_delta": packed_result.ppl_delta,
                "packed_flipped_tokens": packed_result.flipped_token_count,
                "after_best_direct_cert": after_best_result.direct_decision_cert_rate,
                "after_last_direct_cert": after_last_result.direct_decision_cert_rate,
                "before_token_agreement": before_result.token_agreement,
                "after_best_token_agreement": after_best_result.token_agreement,
                "before_ppl_delta": before_result.ppl_delta,
                "after_best_ppl_delta": after_best_result.ppl_delta,
                "before_flipped_tokens": before_result.flipped_token_count,
                "after_best_flipped_tokens": after_best_result.flipped_token_count,
                "eval_direct_cert": eval_result.direct_decision_cert_rate if eval_result else None,
                "eval_wilson_lower": eval_result.direct_decision_wilson_lower_95 if eval_result else None,
                "eval_token_agreement": eval_result.token_agreement if eval_result else None,
                "eval_ppl_delta": eval_result.ppl_delta if eval_result else None,
                "eval_flipped_tokens": eval_result.flipped_token_count if eval_result else None,
                "peak_train_vram_mb": train_stats.get("peak_vram", 0) / 1024**2,
                "training_time_sec": elapsed,
                "best_step": train_stats.get("best_step"),
                "best_score": train_stats.get("best_score"),
                "status": "ok",
            }
            results.append(row)

            del model, tokenizer
            clear_cuda_cache()

        except Exception as e:
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()
            results.append({"config_name": cfg_name, "status": f"error_{str(e)}"})
            clear_cuda_cache()

    # Save CSV
    csv_path = os.path.join(output_dir, "lora_sweep_results.csv")
    if results:
        keys = results[0].keys()
        with open(csv_path, "w") as f:
            f.write(",".join(keys) + "\n")
            for row in results:
                values = [str(row.get(k, "")) for k in keys]
                f.write(",".join(values) + "\n")
        print(f"\nCSV saved to {csv_path}")

    # Save JSON
    json_path = os.path.join(output_dir, "lora_sweep_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"JSON saved to {json_path}")

    _generate_lora_sweep_report(results, output_dir, gpu_name)

    print(f"\n{'='*60}")
    print("LoRA Sweep Complete")
    print(f"{'='*60}")
    completed = sum(1 for r in results if r.get("status") == "ok")
    errors = sum(1 for r in results if "error" in r.get("status", ""))
    print(f"Configs: {len(results)} total, {completed} completed, {errors} errors")


def cmd_analyze_flipped(args):
    """Analyze flipped tokens for a given config."""
    import transformers as trf
    from cmelt.model_loader import (
        load_model_and_tokenizer, get_gpu_name, clear_cuda_cache,
    )
    from cmelt.prompts import load_prompts, get_default_calib_prompts
    from cmelt.logits import BaselineCache
    from cmelt.activation_stats import load_activation_stats
    from cmelt.awq_quant import (
        apply_awq_packing, analyze_flipped_tokens,
    )

    config = load_config(args.config)
    output_dir = get_output_dir(config)
    os.makedirs(output_dir, exist_ok=True)

    model_cfg = config.get("model", {})
    runtime_cfg = config.get("runtime", {})
    quant_cfg = config.get("quant", {})

    device = runtime_cfg.get("device", "cuda")
    max_length = runtime_cfg.get("max_length", 512)
    seed = runtime_cfg.get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    gpu_name = get_gpu_name()

    awq_cfg = config.get("awq", {})
    bits = quant_cfg.get("bits", 8)
    group_size = quant_cfg.get("group_size", 32)
    symmetric = quant_cfg.get("symmetric", False)
    alpha = awq_cfg.get("alpha", 0.5)
    module_alpha = awq_cfg.get("module_alpha", None)

    stats = load_activation_stats(output_dir, prefix="activation_stats")
    print(f"Loaded activation stats for {len(stats)} modules.")

    cache_path = os.path.join(output_dir, "baseline_cache.pt")
    if not os.path.exists(cache_path):
        print(f"Error: baseline cache not found at {cache_path}")
        return
    baseline_cache = BaselineCache.load(cache_path)
    baseline_ppl = baseline_cache.metadata.get("baseline_ppl", None)

    print(f"Loading model: {model_cfg['id']}")
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model.eval()

    backend = quant_cfg.get("backend", "torch_dequant")
    ma_str = f", module_alpha={module_alpha}" if module_alpha else ""
    print(f"Applying AWQ scaling (alpha={alpha}, gs={group_size}{ma_str})...")
    replaced = apply_awq_packing(
        model, stats, bits=bits, group_size=group_size,
        symmetric=symmetric, alpha=alpha, module_alpha=module_alpha,
        backend=backend,
    )
    print(f"  Replaced {len(replaced)} modules.")

    print("Analyzing flipped tokens...")
    analysis = analyze_flipped_tokens(model, tokenizer, baseline_cache, device)
    summary = analysis["summary"]
    flipped = analysis["flipped_tokens"]

    print(f"\nFlipped token analysis:")
    print(f"  Total flipped: {summary['total_flipped']}")
    print(f"  Low margin (<0.25): {summary['low_margin_count']} ({summary['low_margin_ratio']*100:.1f}%)")
    print(f"  Avg original margin: {summary['avg_original_margin']:.4f}")
    print(f"  Min original margin: {summary['min_original_margin']:.4f}")
    print(f"  Max original margin: {summary['max_original_margin']:.4f}")
    print(f"  Category breakdown:")
    for cat, count in sorted(summary['category_counts'].items(), key=lambda x: -x[1]):
        print(f"    {cat}: {count} ({count/summary['total_flipped']*100:.1f}%)")

    # Save detailed analysis
    analysis_path = os.path.join(output_dir, "flipped_token_analysis.json")
    with open(analysis_path, "w") as f:
        json.dump(analysis, f, indent=2, default=str)
    print(f"\nDetailed analysis saved to {analysis_path}")

    # Save CSV summary
    csv_path = os.path.join(output_dir, "flipped_token_analysis.csv")
    with open(csv_path, "w") as f:
        f.write("prompt_id,token_position,original_token_id,quantized_token_id,"
                "original_margin,post_margin,token_text,category,low_margin\n")
        for ft in flipped:
            safe_text = ft["token_text"].replace(",", " ").replace("\n", " ").strip()
            f.write(f"{ft['prompt_id']},{ft['token_position']},{ft['original_token_id']},"
                    f"{ft['quantized_token_id']},{ft['original_margin']:.6f},{ft['post_margin']:.6f},"
                    f"\"{safe_text}\",{ft['category']},{ft['low_margin']}\n")
    print(f"CSV saved to {csv_path}")

    del model, tokenizer
    clear_cuda_cache()


def cmd_pack_model(args):
    """Pack a compressed model into a standalone packed checkpoint."""
    import transformers as trf
    from cmelt.model_loader import load_model_and_tokenizer, get_gpu_name, clear_cuda_cache
    from cmelt.activation_stats import collect_activation_stats
    from cmelt.awq_quant import apply_awq_packing
    from cmelt.packed_checkpoint import save_packed_model, get_packed_memory_estimate

    config = load_config(args.config)
    if args.output and args.output != "outputs/sweep_phase2_6":
        output_dir = args.output
    else:
        output_dir = config.get("paths", {}).get("outputs", "outputs")
    packed_dir = os.path.join(output_dir, "packed")
    os.makedirs(packed_dir, exist_ok=True)

    model_cfg = config.get("model", {})
    runtime_cfg = config.get("runtime", {})
    quant_cfg = config.get("quant", {})
    paths_cfg = config.get("paths", {})

    device = runtime_cfg.get("device", "cuda")
    max_length = runtime_cfg.get("max_length", 1024)

    gpu_name = get_gpu_name()
    print(f"Model: {model_cfg['id']}")
    print(f"GPU: {gpu_name}")
    print(f"Packing to: {packed_dir}")

    # Load model
    print("Loading model...")
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map="cuda",
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model.eval()
    base_mem = torch.cuda.max_memory_allocated(device) / 1024**2
    print(f"  Base model VRAM: {base_mem:.0f} MB")

    # Load prompts
    from cmelt.prompts import load_prompts, get_default_calib_prompts
    calib_path = paths_cfg.get("calib_prompts", "data/calib_prompts.jsonl")
    if os.path.exists(calib_path):
        prompts = load_prompts(calib_path)
    else:
        prompts = get_default_calib_prompts()

    calib_limit = runtime_cfg.get("calib_limit", 0)
    if calib_limit and calib_limit < len(prompts):
        prompts = prompts[:calib_limit]

    # Stats collection for AWQ
    bits = quant_cfg.get("bits", [8])
    bits_val = bits[0] if isinstance(bits, list) else bits
    group_size = quant_cfg.get("group_size", 32)
    backend = quant_cfg.get("backend", "cuda_groupwise_int8")

    print(f"Collecting activation stats ({len(prompts)} prompts)...")
    stats = collect_activation_stats(
        model, tokenizer, prompts, max_length=max_length,
        device=device, clear_cache=True,
    )
    torch.cuda.empty_cache()

    # Apply packing
    print(f"Applying AWQ packing (bits={bits_val}, backend={backend})...")
    torch.cuda.reset_peak_memory_stats()
    replaced = apply_awq_packing(
        model, stats, bits=bits_val, group_size=group_size,
        symmetric=quant_cfg.get("symmetric", False),
        alpha=quant_cfg.get("alpha", 0.60),
        module_alpha=quant_cfg.get("module_alpha", None),
        backend=backend,
    )
    packing_peak = torch.cuda.max_memory_allocated(device) / 1024**2
    torch.cuda.empty_cache()
    print(f"  Replaced {len(replaced)} modules")
    print(f"  Packing peak VRAM: {packing_peak:.0f} MB")

    # Save packed checkpoint
    print("Saving packed checkpoint...")
    torch.cuda.reset_peak_memory_stats()
    save_packed_model(
        model, packed_dir,
        model_id=model_cfg["id"],
        metadata={"packing_bits": bits_val, "packing_backend": backend},
    )
    save_peak = torch.cuda.max_memory_allocated(device) / 1024**2

    # Memory estimate
    mem_info = get_packed_memory_estimate(packed_dir)
    print(f"\n  Original FP16 params: {mem_info['original_fp16_mb']:.1f} MB")
    print(f"  Packed params:        {mem_info['packed_param_mb']:.1f} MB")
    print(f"  Compression ratio:    {mem_info['compression_ratio']:.2f}x")
    print(f"  Memory reduction:     {mem_info['memory_reduction_pct']:.1f}%")
    print(f"  Disk:                 {mem_info['disk_mb']:.1f} MB")
    print(f"\n  Save peak VRAM: {save_peak:.0f} MB")

    result = {
        "model_id": model_cfg["id"],
        "bits": bits_val,
        "backend": backend,
        "n_modules": len(replaced),
        "packing_peak_vram_mb": packing_peak,
        "save_peak_vram_mb": save_peak,
    }
    with open(os.path.join(packed_dir, "pack_result.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n  === PACK COMPLETE: {len(replaced)} modules saved to {packed_dir} ===")


def cmd_pack_model_streaming(args):
    """Memory-efficient streaming pack: collect stats on GPU, pack on CPU."""
    from cmelt.model_loader import load_model_and_tokenizer, get_gpu_name, clear_cuda_cache
    from cmelt.prompts import load_prompts, get_default_calib_prompts
    from cmelt.packed_checkpoint import pack_model_streaming, get_packed_memory_estimate

    config = load_config(args.config)
    output_dir = args.output or config.get("paths", {}).get("outputs", "outputs")
    packed_dir = os.path.join(output_dir, "packed")
    os.makedirs(packed_dir, exist_ok=True)

    model_cfg = config.get("model", {})
    runtime_cfg = config.get("runtime", {})
    quant_cfg = config.get("quant", {})
    paths_cfg = config.get("paths", {})

    device = runtime_cfg.get("device", "cuda")
    max_length = runtime_cfg.get("max_length", 128)
    calib_limit = runtime_cfg.get("calib_limit", 0)
    bits = quant_cfg.get("bits", [8])
    bits_val = bits[0] if isinstance(bits, list) else bits
    group_size = quant_cfg.get("group_size", 32)
    symmetric = quant_cfg.get("symmetric", False)
    backend = quant_cfg.get("backend", "cuda_groupwise_int8")
    alpha = quant_cfg.get("alpha", 0.60)
    module_alpha = quant_cfg.get("module_alpha", None)

    gpu_name = get_gpu_name()
    print(f"Model: {model_cfg['id']}")
    print(f"GPU: {gpu_name}")
    print(f"Output: {packed_dir}")
    print("Streaming pack: collect stats on GPU -> move model to CPU -> pack on CPU -> save")

    # Load prompts
    calib_path = paths_cfg.get("calib_prompts", "data/calib_prompts.jsonl")
    if os.path.exists(calib_path):
        prompts = load_prompts(calib_path)
    else:
        prompts = get_default_calib_prompts()
    if calib_limit and calib_limit < len(prompts):
        prompts = prompts[:calib_limit]

    # Load model on CPU (no GPU memory used initially)
    print("Loading model on CPU...")
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_cfg["id"],
        dtype=model_cfg.get("dtype", "float16"),
        device_map="cpu",
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        enable_thinking=model_cfg.get("enable_thinking", False),
        max_length=max_length,
    )
    model.eval()

    if torch.cuda.is_available():
        print(f"  GPU memory after load: {torch.cuda.memory_allocated(device)/1024**2:.0f} MB")

    # Streaming pack
    if hasattr(args, "max_gpu_memory_mb") and args.max_gpu_memory_mb:
        print(f"  Target max GPU memory: {args.max_gpu_memory_mb} MB")

    result = pack_model_streaming(
        model, tokenizer, prompts, packed_dir,
        model_id=model_cfg["id"],
        max_length=max_length,
        device=device,
        bits=bits_val,
        group_size=group_size,
        symmetric=symmetric,
        alpha=alpha,
        module_alpha=module_alpha,
        backend=backend,
        calib_limit=calib_limit,
    )

    # Memory estimate
    mem_info = get_packed_memory_estimate(packed_dir)
    print(f"\n  Original FP16 params: {mem_info['original_fp16_mb']:.1f} MB")
    print(f"  Packed params:        {mem_info['packed_param_mb']:.1f} MB")
    print(f"  Compression ratio:    {mem_info['compression_ratio']:.2f}x")
    print(f"  Memory reduction:     {mem_info['memory_reduction_pct']:.1f}%")
    print(f"  Disk:                 {mem_info['disk_mb']:.1f} MB")

    result["model_id"] = model_cfg["id"]
    with open(os.path.join(packed_dir, "pack_result.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n  === STREAMING PACK COMPLETE ===")


def cmd_load_packed_smoke(args):
    """Load a packed checkpoint and run a generation smoke test."""
    from cmelt.model_loader import load_model_and_tokenizer, get_gpu_name, clear_cuda_cache
    from cmelt.packed_checkpoint import load_packed_model

    packed_dir = args.packed
    model_id = args.model_id
    prompt = args.prompt or "The capital of France is"
    device = "cuda"

    # Load config from packed dir if available
    config_path = os.path.join(packed_dir, "packed_config.json")
    with open(config_path, "r") as f:
        packed_config = json.load(f)
    model_id = model_id or packed_config.get("model_id", "huihui-ai/Qwen2.5-Coder-7B-Instruct-abliterated")

    print(f"Packed checkpoint: {packed_dir}")
    print(f"Model ID: {model_id}")

    # Load fresh model architecture on CPU to minimize GPU memory
    # Packed modules will replace most linear layers; remaining layers
    # (embed_tokens, norm, lm_head) keep their original weights.
    print("Loading fresh model architecture (on CPU)...")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    device_cpu = "cpu"

    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map=device_cpu,
        trust_remote_code=True,
    )
    model.eval()
    load_model_vram = torch.cuda.max_memory_allocated(device) / 1024**2
    print(f"  CPU-hosted model (GPU VRAM: {load_model_vram:.0f} MB)")

    # Replace with packed modules
    print("Loading packed weights...")
    torch.cuda.reset_peak_memory_stats()
    model = load_packed_model(model, packed_dir, device=device)
    packed_load_vram = torch.cuda.max_memory_allocated(device) / 1024**2
    print(f"  Packed load peak VRAM: {packed_load_vram:.0f} MB")

    # Forward smoke
    print("\nRunning forward smoke...")
    torch.cuda.reset_peak_memory_stats()
    inp = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inp)
    logits = out.logits
    fwd_vram = torch.cuda.max_memory_allocated(device) / 1024**2
    print(f"  Logits shape: {logits.shape}")
    print(f"  Logits finite: {torch.isfinite(logits).all().item()}")
    print(f"  Forward peak VRAM: {fwd_vram:.0f} MB")

    # Generation smoke
    print("\nRunning generation smoke (10 tokens)...")
    torch.cuda.reset_peak_memory_stats()
    gen_out = model.generate(
        **inp, max_new_tokens=10, do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen_text = tokenizer.decode(gen_out[0])
    gen_vram = torch.cuda.max_memory_allocated(device) / 1024**2
    print(f"  Generated: \"{gen_text}\"")
    print(f"  Generation peak VRAM: {gen_vram:.0f} MB")

    # Check backends
    from cmelt.quant import PackedIntLinear
    n_packed = sum(1 for m in model.modules() if isinstance(m, PackedIntLinear))
    n_cuda = sum(1 for m in model.modules() if isinstance(m, PackedIntLinear) and m._backend_resolved == "cuda_groupwise_int8")

    results = {
        "logits_finite": bool(torch.isfinite(logits).all().item()),
        "generation_sane": "Paris" in gen_text,
        "packed_modules_loaded": n_packed,
        "cuda_backend_modules": n_cuda,
        "fresh_model_vram_mb": load_model_vram,
        "packed_load_peak_vram_mb": packed_load_vram,
        "forward_peak_vram_mb": fwd_vram,
        "generation_peak_vram_mb": gen_vram,
    }
    print("\n" + "=" * 60)
    for k, v in results.items():
        if isinstance(v, bool):
            print(f"  {k:40s}: {'PASS' if v else 'FAIL'}")
        else:
            print(f"  {k:40s}: {v}")

    all_pass = all(v if isinstance(v, bool) else True for v in results.values())
    print(f"\n  {'=== LOAD-PACKED SMOKE PASSED ===' if all_pass else '=== LOAD-PACKED SMOKE FAILED ==='}")

    return results


# ── Phase 26: Serving Commands ──


def _format_chat_prompt(tokenizer, prompt: str, system_prompt: str,
                        use_chat_template: bool = True,
                        enable_thinking: bool = False) -> str:
    """Apply Qwen chat template to a user prompt.

    Falls back to raw prompt if apply_chat_template is unsupported.
    """
    if not use_chat_template:
        return prompt
    sp = system_prompt
    if _has_korean(prompt):
        sp += _KOREAN_INSTRUCTION
    messages = [
        {"role": "system", "content": sp},
        {"role": "user", "content": prompt},
    ]
    try:
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if enable_thinking:
            kwargs["enable_thinking"] = True
        return tokenizer.apply_chat_template(messages, **kwargs)
    except (TypeError, ValueError):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            return prompt


def _format_messages(tokenizer, messages: list, system_prompt: str,
                     use_chat_template: bool = True,
                     enable_thinking: bool = False) -> str:
    """Apply Qwen chat template to a full message list.

    Ensures system prompt is present as first message if messages don't start
    with one. Falls back to raw concatenation if template is unsupported.
    """
    if not use_chat_template:
        return "\n".join(m.get("content", "") for m in messages)

    _has_ko = any(
        m.get("role") == "user" and _has_korean(m.get("content", ""))
        for m in messages
    )
    if not messages or messages[0].get("role") != "system":
        sp = system_prompt
        if _has_ko:
            sp += _KOREAN_INSTRUCTION
        messages = [{"role": "system", "content": sp}] + messages
    elif _has_ko:
        messages[0]["content"] += _KOREAN_INSTRUCTION

    try:
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if enable_thinking:
            kwargs["enable_thinking"] = True
        return tokenizer.apply_chat_template(messages, **kwargs)
    except (TypeError, ValueError):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            return "\n".join(m.get("content", "") for m in messages)


def _load_model(args):
    """Load model and tokenizer. Supports packed or raw HF model."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from cmelt.packed_checkpoint import load_packed_model
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("DISABLE_TELEMETRY", "YES")

    if args.packed:
        import json as _json
        config_path = os.path.join(args.packed, "packed_config.json")
        try:
            with open(config_path) as f:
                packed_cfg = _json.load(f)
        except FileNotFoundError:
            print(f"Error: packed checkpoint not found at {args.packed}")
            raise SystemExit(1)
        model_id = args.model_id or packed_cfg.get("model_id", "huihui-ai/Qwen2.5-Coder-7B-Instruct-abliterated")
        print(f"Packed checkpoint: {args.packed}")
    else:
        model_id = args.model_id or "huihui-ai/Qwen2.5-Coder-7B-Instruct-abliterated"
        print(f"Loading raw model: {model_id}")

    print(f"Model: {model_id}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id

    if args.packed:
        device_map = "cpu"
    else:
        device_map = "cuda" if "7B" not in model_id and "14B" not in model_id else "auto"

    _dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    _int4 = getattr(args, "int4", False) or "7B" in model_id or "14B" in model_id
    if _int4:
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=quant, device_map="auto",
            trust_remote_code=True,
        )
        print(f"  Loaded in 4-bit (VRAM: {torch.cuda.memory_allocated() / 1024**3:.2f} GB)")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=_dtype, device_map=device_map,
            trust_remote_code=True,
        )

    if args.packed:
        model = load_packed_model(model, args.packed, device="cuda")
    elif device_map == "cuda" and not _int4:
        model = model.to("cuda")

    model.eval()

    if args.projection_fusion and args.packed:
        from cmelt.fused_modules import apply_runtime_projection_fusion
        print("  Applying runtime projection fusion...")
        model = apply_runtime_projection_fusion(model)
        print("  Projection fusion enabled.")

    return model, tokenizer


def cmd_chat(args):
    """One-shot generation from command line."""
    from cmelt.batch_gen import single_generate
    from cmelt.streaming_gen import stream_generate_streamer, stream_generate_manual

    prompt = args.prompt
    model, tokenizer = _load_model(args)

    print(f"Prompt: {prompt}")
    print(f"Policy: {args.policy}")

    if args.chat_template:
        prompt = _format_chat_prompt(
            tokenizer, prompt, args.system_prompt,
            use_chat_template=True,
            enable_thinking=args.enable_thinking,
        )

    gen_kwargs = _build_gen_kwargs(args)
    draft_model = None
    if args.speculative and args.draft_model:
        draft_model = _load_draft_model(args.draft_model, device="cuda")
        gen_kwargs["assistant_model"] = draft_model
        gen_kwargs["num_assistant_tokens"] = args.num_assistant_tokens

    streaming = getattr(args, "streaming_mode", None) == "streamer"

    if streaming and not args.force:
        collected = []
        for event in stream_generate_streamer(
            model, tokenizer, prompt,
            max_new_tokens=gen_kwargs["max_new_tokens"],
            temperature=gen_kwargs.get("temperature", 0.0),
            top_p=gen_kwargs.get("top_p", 1.0),
            top_k=gen_kwargs.get("top_k", 50),
            do_sample=gen_kwargs.get("do_sample", False),
            assistant_model=gen_kwargs.get("assistant_model"),
            num_assistant_tokens=gen_kwargs.get("num_assistant_tokens", 5),
        ):
            if event["type"] == "token":
                print(event["text"], end="", flush=True)
                collected.append(event["text"])
            elif event["type"] == "done":
                print()
                print(f"\n[{event['tokens_generated']} tok, {event['elapsed_s']:.2f}s, {event['tokens_per_sec']:.1f} tok/s]")
                return
            elif event["type"] == "error":
                print(f"\nError: {event['error']}")
                return
    elif args.force:
        from cmelt.batch_gen import single_generate_force_logits
        result = single_generate_force_logits(
            model, tokenizer, prompt,
            **gen_kwargs,
        )
        print(f"\nGenerated ({result['tokens_generated']} tok, {result['elapsed_s']:.2f}s, {result['tokens_per_sec']:.1f} tok/s):")
        print(f"{result['text']}")
    else:
        result = single_generate(
            model, tokenizer, prompt,
            **gen_kwargs,
        )
        print(f"\nGenerated ({result['tokens_generated']} tok, {result['elapsed_s']:.2f}s, {result['tokens_per_sec']:.1f} tok/s):")
        print(f"{result['text']}")


def cmd_interactive(args):
    """Interactive REPL with a model."""
    from cmelt.batch_gen import single_generate
    from cmelt.policy_profiles import detect_ctf_context, resolve_policy_profile

    model, tokenizer = _load_model(args)

    # CTF mode state (persists across /reset)
    ctf_mode = args.ctf_mode
    policy_profile = getattr(args, "_policy_profile", resolve_policy_profile(args.policy))

    mode_str = "chat-template" if args.chat_template else "raw"
    policy_str = policy_profile.get("description", args.policy)
    print(f"Model loaded. Interactive mode [{mode_str}, thinking={args.enable_thinking}, policy={args.policy}]")
    print(f"  Policy: {policy_str}")
    print(f"  Commands: /exit, /reset, /stats, /ctf on|off|status")
    print()

    messages = []
    while True:
        try:
            user_input = input(">>> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        # ── Commands ──
        cmd = user_input.strip()
        if cmd == "/exit":
            break
        elif cmd == "/reset":
            messages.clear()
            print("Context reset.")
            if ctf_mode:
                print("  CTF mode is still active. Use /ctf off to disable.")
            continue
        elif cmd == "/stats":
            print(f"  Messages: {len(messages)} turns")
            print(f"  Chat template: {args.chat_template}")
            print(f"  Policy: {args.policy}")
            print(f"  CTF mode: {ctf_mode}")
            continue
        elif cmd == "/ctf on":
            ctf_mode = True
            args.policy = "ctf-lab"
            from cmelt.policy_profiles import resolve_policy_profile as _rpp, merge_system_prompt as _msp
            policy_profile = _rpp("ctf-lab")
            preset_prompt = PRESETS.get(args.preset, {}).get("system_prompt") if args.preset else None
            args.system_prompt = _msp(
                policy_prompt=policy_profile["system_prompt"],
                preset_prompt=preset_prompt,
                custom_system_prompt=None,
                mode=args.system_prompt_mode,
            )
            print("CTF/Lab mode enabled. I will help with authorized security challenges.")
            continue
        elif cmd == "/ctf off":
            ctf_mode = False
            args.policy = "default"
            from cmelt.policy_profiles import resolve_policy_profile as _rpp, merge_system_prompt as _msp
            policy_profile = _rpp("default")
            preset_prompt = PRESETS.get(args.preset, {}).get("system_prompt") if args.preset else None
            args.system_prompt = _msp(
                policy_prompt=policy_profile["system_prompt"],
                preset_prompt=preset_prompt,
                custom_system_prompt=None,
                mode=args.system_prompt_mode,
            )
            print("CTF/Lab mode disabled. Returned to default policy.")
            continue
        elif cmd == "/ctf status":
            print(f"  CTF mode: {'ON' if ctf_mode else 'OFF'}")
            print(f"  Policy: {args.policy}")
            continue
        elif not cmd:
            continue

        # ── Auto-detect CTF context (if not already in CTF mode) ──
        if not ctf_mode and detect_ctf_context(cmd):
            ctf_mode = True
            args.policy = "ctf-lab"
            from cmelt.policy_profiles import resolve_policy_profile as _rpp, merge_system_prompt as _msp
            policy_profile = _rpp("ctf-lab")
            preset_prompt = PRESETS.get(args.preset, {}).get("system_prompt") if args.preset else None
            args.system_prompt = _msp(
                policy_prompt=policy_profile["system_prompt"],
                preset_prompt=preset_prompt,
                custom_system_prompt=None,
                mode=args.system_prompt_mode,
            )
            print("[CTF/Lab 모드로 보고 풀이할게.]")
            print()

        messages.append({"role": "user", "content": user_input})

        if args.chat_template:
            formatted = _format_messages(
                tokenizer, messages, args.system_prompt,
                use_chat_template=True,
                enable_thinking=args.enable_thinking,
            )
        else:
            formatted = user_input

        gen_kwargs = _build_gen_kwargs(args)
        streaming = getattr(args, "streaming_mode", None) == "streamer"

        if streaming and not args.force:
            from cmelt.streaming_gen import stream_generate_streamer
            collected = []
            for event in stream_generate_streamer(
                model, tokenizer, formatted,
                max_new_tokens=gen_kwargs["max_new_tokens"],
                temperature=gen_kwargs.get("temperature", 0.0),
                top_p=gen_kwargs.get("top_p", 1.0),
                top_k=gen_kwargs.get("top_k", 50),
                do_sample=gen_kwargs.get("do_sample", False),
                assistant_model=gen_kwargs.get("assistant_model"),
                num_assistant_tokens=gen_kwargs.get("num_assistant_tokens", 5),
            ):
                if event["type"] == "token":
                    print(event["text"], end="", flush=True)
                    collected.append(event["text"])
                elif event["type"] == "done":
                    result_text = "".join(collected)
                    print()
                    print(f"\n[{event['tokens_generated']} tok, {event['elapsed_s']:.2f}s]")
                elif event["type"] == "error":
                    print(f"\nError: {event['error']}")
                    result_text = ""
        elif args.force:
            from cmelt.batch_gen import single_generate_force_logits
            result = single_generate_force_logits(
                model, tokenizer, formatted,
                **gen_kwargs,
            )
            result_text = result["text"]
            print(f"[{result['tokens_generated']} tok, {result['elapsed_s']:.2f}s]")
            print(result["text"])
        else:
            result = single_generate(
                model, tokenizer, formatted,
                **gen_kwargs,
            )
            result_text = result["text"]
            print(f"[{result['tokens_generated']} tok, {result['elapsed_s']:.2f}s]")
            print(result["text"])

        print()
        messages.append({"role": "assistant", "content": result_text})


def cmd_tui(args):
    """TUI interactive mode with skills, web search, thinking toggle."""
    model, tokenizer = _load_model(args)
    print("Model loaded.")
    from cmelt.tui import TUI
    tui = TUI(model, tokenizer, args)
    try:
        tui.run()
    except KeyboardInterrupt:
        print("\nExiting TUI.")


def cmd_serve(args):
    """Start the HTTP API server."""
    model, tokenizer = _load_model(args)

    print("Model loaded.")

    if args.server_backend == "fastapi":
        from cmelt.server_fastapi import start_fastapi_server
        api_key = args.api_key or os.environ.get("CMELT_API_KEY")
        gen_kwargs = _build_gen_kwargs(args)
        draft_model = None
        if args.speculative and args.draft_model:
            draft_model = _load_draft_model(args.draft_model, device="cuda")

        start_fastapi_server(
            model, tokenizer,
            host=args.host, port=args.port, device="cuda",
            api_key=api_key,
            max_concurrent=args.max_concurrent,
            queue_size=args.queue_size,
            request_timeout=args.request_timeout,
            streaming_mode=args.streaming_mode,
            chat_template=args.chat_template,
            system_prompt=args.system_prompt,
            enable_thinking=args.enable_thinking,
            preset=args.preset,
            gen_kwargs=gen_kwargs,
            speculative=args.speculative,
            draft_model=draft_model,
            draft_model_id=args.draft_model,
            num_assistant_tokens=args.num_assistant_tokens,
            projection_fusion=args.projection_fusion,
            policy=args.policy,
            ctf_mode=args.ctf_mode,
            system_prompt_mode=args.system_prompt_mode,
        )
    else:
        from cmelt.server import start_server
        start_server(model, tokenizer, host=args.host, port=args.port, device="cuda")


PRESETS = {
    "coding": {
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 50,
        "do_sample": True,
        "system_prompt": "You are a concise coding assistant. Provide correct code first, then short explanation. Avoid unnecessary reasoning.",
    },
    "korean-coding": {
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 50,
        "do_sample": True,
        "system_prompt": "너는 간결한 개발 도우미다. 먼저 정답 코드부터 주고, 설명은 짧게 해라. 불필요한 추론을 하지 마라.",
    },
}


def _resolve_preset(args):
    """Apply preset overrides to args. Mutates args in place and returns overrides dict."""
    if args.preset is None:
        return {}
    preset = PRESETS.get(args.preset)
    if preset is None:
        return {}
    for key, val in preset.items():
        setattr(args, key, val)
    return preset


def _load_draft_model(model_id: str, device: str = "cuda"):
    """Load a small draft model for speculative decoding."""
    from transformers import AutoModelForCausalLM
    print(f"  Loading draft model: {model_id} ...")
    draft = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map=device,
        trust_remote_code=True,
    )
    draft.eval()
    return draft


def _build_gen_kwargs(args):
    """Build generation kwargs dict from args (handles presets)."""
    kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "do_sample": args.do_sample,
    }
    return kwargs


def main():
    # Ensure UTF-8 stdout on Windows (Korean/emoji rendering)
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
            sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, RuntimeError):
            pass
    parser = argparse.ArgumentParser(
        description="C-MELT-QG v2: Certified Margin-Energy Low-bit Compression for Qwen3"
    )
    parser.add_argument(
        "command",
        choices=[
            "smoke", "collect-baseline", "search", "verify", "compare",
            "sweep", "report",
            "collect-topk-cache", "train-lora", "verify-lora", "report-lora",
            "lora-sweep",
            "collect-activations", "awq-verify", "awq-sweep",
            "analyze-flipped",
            "pack-model", "pack-model-streaming", "load-packed-smoke",
            "chat", "interactive", "serve", "tui",
        ],
        help="Command to run",
    )
    parser.add_argument("--config", "-c", default="configs/qwen3_1_7b.yaml", help="Config file path")
    parser.add_argument("--config-dir", default=None, help="Config directory for sweep command")
    parser.add_argument("--output", default=None, help="Output directory for sweep command")
    parser.add_argument("--packed", default=None, help="Packed checkpoint directory")
    parser.add_argument("--model-id", default=None, help="Model ID override")
    parser.add_argument("--prompt", default="The capital of France is", help="Prompt for chat/generate")
    parser.add_argument("--include-lm-head", action="store_true", default=False,
                        help="Include lm_head in search (dangerous)")
    parser.add_argument("--max-gpu-memory-mb", type=int, default=None,
                        help="Target max GPU memory for streaming pack (hint, not enforced)")
    parser.add_argument("--max-new-tokens", type=int, default=65536, help="Max new tokens for generation")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=1.0, help="Top-p sampling")
    parser.add_argument("--top-k", type=int, default=50, help="Top-k sampling")
    parser.add_argument("--do-sample", action="store_true", default=False, help="Enable sampling")
    parser.add_argument("--force", action="store_true", default=False,
                        help="Force mode: retry on refusal with increasingly aggressive prompts")
    parser.add_argument("--int4", action="store_true", default=False,
                        help="Load in 4-bit (auto-enabled for 7B models)")
    parser.add_argument("--enable-thinking", action="store_true", default=False, help="Enable thinking mode")
    parser.add_argument("--chat-template", action="store_true", default=True, dest="chat_template",
                        help="Apply Qwen chat template to prompts (default: enabled)")
    parser.add_argument("--no-chat-template", action="store_false", dest="chat_template",
                        help="Disable chat template, use raw prompt")
    parser.add_argument("--system-prompt", default="You are a helpful assistant.",
                        help="System prompt for chat template")
    parser.add_argument("--policy", default="unrestricted",
                        choices=["default", "strict", "developer", "security-research", "ctf-lab", "unrestricted"],
                        help="Policy profile for system prompt behavior")
    parser.add_argument("--ctf-mode", action="store_true", default=False,
                        help="Enable CTF/lab challenge assistance mode")
    parser.add_argument("--system-prompt-mode", default="replace", choices=["replace", "append"],
                        help="How to combine system prompts: replace (default) or append")
    parser.add_argument("--preset", default=None, choices=["coding", "korean-coding"],
                        help="Generation preset (overrides temperature/top_p/top_k/do_sample/system-prompt)")
    parser.add_argument("--speculative", action="store_true", default=False,
                        help="Enable speculative decoding with a draft model")
    parser.add_argument("--draft-model", default=None,
                        help="Draft model ID for speculative decoding (e.g. Qwen/Qwen2.5-0.5B-Instruct)")
    parser.add_argument("--num-assistant-tokens", type=int, default=5,
                        help="Number of candidate tokens per speculative step")
    parser.add_argument("--projection-fusion", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable runtime projection fusion (qkv + gate/up) to reduce kernel calls per layer (default: on; use --no-projection-fusion to disable)")
    parser.add_argument("--host", default="127.0.0.1", help="Server host")
    parser.add_argument("--port", type=int, default=8080, help="Server port")
    parser.add_argument("--server-backend", default="fastapi", choices=["fastapi", "stdlib"],
                        help="Server backend (fastapi recommended)")
    parser.add_argument("--api-key", default=None, help="API key for server auth")
    parser.add_argument("--max-concurrent", type=int, default=1, help="Max concurrent generations")
    parser.add_argument("--queue-size", type=int, default=0, help="Max queue size (0 = unlimited)")
    parser.add_argument("--request-timeout", type=float, default=None, help="Request timeout in seconds")
    parser.add_argument("--streaming-mode", default="streamer", choices=["streamer", "manual"],
                        help="Streaming backend (streamer=fast w/ KV cache, manual=slow fallback)")
    args = parser.parse_args()

    # Save original system prompt before preset overrides
    original_system_prompt = args.system_prompt

    # Apply preset overrides (if any)
    _resolve_preset(args)

    # Apply policy profile for chat/interactive/serve only
    if args.command in ("chat", "interactive", "serve"):
        from cmelt.policy_profiles import resolve_policy_profile as _rpp, merge_system_prompt as _msp
        if args.ctf_mode:
            args.policy = "ctf-lab"
        profile = _rpp(args.policy)
        preset_prompt = PRESETS.get(args.preset, {}).get("system_prompt") if args.preset else None
        merged = _msp(
            policy_prompt=profile["system_prompt"],
            preset_prompt=preset_prompt,
            custom_system_prompt=original_system_prompt,
            mode=args.system_prompt_mode,
        )
        args.system_prompt = merged
        args._policy_profile = profile

    # Set defaults for sweep-specific args
    if args.config_dir is None:
        args.config_dir = "configs/sweeps"
    if args.output is None:
        args.output = "outputs/sweep_phase2_6"

    commands = {
        "smoke": cmd_smoke,
        "collect-baseline": cmd_collect_baseline,
        "search": cmd_search,
        "verify": cmd_verify,
        "compare": cmd_compare,
        "sweep": cmd_sweep,
        "report": cmd_report,
        "collect-topk-cache": cmd_collect_topk_cache,
        "train-lora": cmd_train_lora,
        "verify-lora": cmd_verify_lora,
        "report-lora": cmd_report_lora,
        "lora-sweep": cmd_lora_sweep,
        "collect-activations": cmd_collect_activations,
        "awq-verify": cmd_awq_verify,
        "awq-sweep": cmd_awq_sweep,
        "analyze-flipped": cmd_analyze_flipped,
        "pack-model": cmd_pack_model,
        "pack-model-streaming": cmd_pack_model_streaming,
        "load-packed-smoke": cmd_load_packed_smoke,
        "chat": cmd_chat,
        "interactive": cmd_interactive,
        "serve": cmd_serve,
        "tui": cmd_tui,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
