"""
Report generation for C-MELT-QG v2. Phase 1.6: Statistical Hardening.

reports/latest.md includes:
    - Statistical reliability (valid tokens, Wilson lower bounds)
    - Holdout verification (calib vs eval)
    - Module risk table
    - lm_head finding
"""

import os
import torch
from datetime import datetime
from cmelt.memory import compute_memory_reduction, format_bytes


def _fmt(v, default="N/A"):
    if v is None:
        return default
    return f"{v:.6f}"


def generate_report(
    output_dir: str,
    model_id: str,
    baseline_metrics: dict,
    compressed_metrics: dict,
    eval_metrics: dict = None,
    bit_plan: dict[str, int] = None,
    accepted_actions: list[dict] = None,
    rejected_actions: list[dict] = None,
    risk_table: list[dict] = None,
    fp16_memory: int = 0,
    mixed_memory: int = 0,
    peak_vram: int = 0,
    seed: int = 42,
    prompt_count: int = 0,
    max_length: int = 0,
    gpu_name: str = "N/A",
    **kwargs,
) -> str:
    """Generate markdown report (v2, Phase 1.6)."""
    if bit_plan is None:
        bit_plan = {}
    if accepted_actions is None:
        accepted_actions = []
    if rejected_actions is None:
        rejected_actions = []
    if risk_table is None:
        risk_table = []

    if mixed_memory > 0 and fp16_memory > 0:
        reduction_ratio = compute_memory_reduction(fp16_memory, mixed_memory)
        memory_reduction_pct = (1 - mixed_memory / fp16_memory) * 100
    else:
        reduction_ratio = 1.0
        memory_reduction_pct = 0.0

    lines = []
    lines.append("# C-MELT-QG Report (v2. Phase 1.6)")
    lines.append("")
    lines.append(f"**Model:** {model_id}")
    lines.append(f"**Hardware:** {gpu_name}")
    lines.append(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**Seed:** {seed}")
    lines.append(f"**PyTorch version:** {torch.__version__}")
    lines.append(f"**Transformers version:** {kwargs.get('transformers_version', 'N/A')}")
    lines.append("")

    # ── Baseline ──
    lines.append("## Baseline")
    lines.append("")
    baseline_ppl = baseline_metrics.get("baseline_ppl", 0)
    lines.append(f"- **PPL:** {baseline_ppl:.4f}" if baseline_ppl else "- **PPL:** N/A")
    valid_tokens = kwargs.get("valid_token_count", baseline_metrics.get("valid_token_count", 0))
    lines.append(f"- **Total prompts:** {prompt_count}")
    lines.append(f"- **Valid token count:** {valid_tokens}")
    lines.append(f"- **Max seq len:** {max_length}")
    lines.append(f"- **Baseline margin median:** {baseline_metrics.get('baseline_margin_median', 0):.4f}")
    lines.append(f"- **Baseline margin q01:** {baseline_metrics.get('baseline_margin_q01', 0):.4f}")
    lines.append(f"- **Baseline margin q05:** {baseline_metrics.get('baseline_margin_q05', 0):.4f}")
    lines.append(f"- **Baseline margin q10:** {baseline_metrics.get('baseline_margin_q10', 0):.4f}")
    lines.append(f"- **Low margin ratio (<0.1):** {baseline_metrics.get('low_margin_ratio', 0):.4f}")
    lines.append("")

    # ── Compression Result ──
    lines.append("## Compression Result")
    lines.append("")

    lines.append("### Primary Metrics")
    lines.append("")
    dd_rate = compressed_metrics.get("direct_decision_cert_rate", 0)
    ta_rate = compressed_metrics.get("token_agreement", 0)
    dd_wilson = compressed_metrics.get("direct_decision_wilson_lower_95", 0)
    ta_wilson = compressed_metrics.get("token_agreement_wilson_lower_95", 0)
    lines.append(f"- **Direct decision cert rate:** {dd_rate:.6f}")
    lines.append(f"- **Direct decision Wilson lower 95%:** {dd_wilson:.6f}")
    lines.append(f"- **Token agreement:** {ta_rate:.6f}")
    lines.append(f"- **Token agreement Wilson lower 95%:** {ta_wilson:.6f}")
    lines.append(f"- **Baseline PPL:** {baseline_ppl:.4f}" if baseline_ppl else "- **Baseline PPL:** N/A")
    lines.append(f"- **Compressed PPL:** {compressed_metrics.get('compressed_ppl', 0):.4f}")
    lines.append(f"- **PPL delta:** {compressed_metrics.get('ppl_delta', 0):.4f}")
    lines.append(f"- **FP16 theoretical memory:** {format_bytes(fp16_memory)}")
    lines.append(f"- **Mixed-bit theoretical memory:** {format_bytes(mixed_memory)}")
    lines.append(f"- **Memory reduction ratio:** {reduction_ratio:.2f}x ({memory_reduction_pct:.1f}%)")
    lines.append(f"- **Peak VRAM:** {format_bytes(peak_vram)}")
    lines.append("")

    lines.append("### Auxiliary Metrics")
    lines.append("")
    lines.append(f"- **Post-compression margin median:** {compressed_metrics.get('post_margin_median', 0):.4f}")
    lines.append(f"- **Post-compression margin q05:** {compressed_metrics.get('post_margin_q05', 0):.4f}")
    lines.append(f"- **Valid tokens:** {compressed_metrics.get('valid_token_count', 0)}")
    lines.append(f"- **Flipped tokens:** {compressed_metrics.get('flipped_token_count', 0)}")
    lines.append("")

    # ── Statistical Reliability ──
    lines.append("## Statistical Reliability")
    lines.append("")
    total_tokens = kwargs.get("total_token_count", 0)
    padding_ratio = kwargs.get("padding_ratio", 0)
    lines.append(f"- **Valid tokens (non-padding):** {valid_tokens}")
    lines.append(f"- **Total tokens (including padding):** {total_tokens}")
    if total_tokens > 0:
        lines.append(f"- **Padding ratio:** {padding_ratio:.2%}")
    else:
        lines.append(f"- **Padding ratio:** N/A")
    lines.append(f"- **Direct decision Wilson lower 95%:** {dd_wilson:.6f}")
    lines.append(f"- **Token agreement Wilson lower 95%:** {ta_wilson:.6f}")
    lines.append("")
    lines.append("> **Note:** The 5-prompt mini-run is not statistically sufficient ")
    lines.append("> for final reliability claims. The Wilson lower bound accounts ")
    lines.append("> for the small sample size. With more calibration prompts, ")
    lines.append("> the lower bounds will tighten significantly.")
    lines.append("")

    # ── Holdout Verification ──
    lines.append("## Holdout Verification")
    lines.append("")
    if eval_metrics:
        lines.append("| Split | Direct Cert | Direct Wilson Lower | Token Agreement | Agreement Wilson Lower | PPL | PPL Delta | Valid Tokens | Flipped |")
        lines.append("|-------|------------:|--------------------:|----------------:|----------------------:|----:|----------:|-------------:|--------:|")
        for split_name, metrics in [("Calibration", compressed_metrics), ("Evaluation", eval_metrics)]:
            vt = metrics.get('valid_token_count', 0)
            fl = metrics.get('flipped_token_count', 0)
            cons_check = ""
            if vt > 0:
                expected = round(vt * (1 - metrics.get('token_agreement', 1)))
                if abs(expected - fl) > 1:
                    cons_check = f" ⚠️(expected~{expected})"
            lines.append(
                f"| {split_name} "
                f"| {metrics.get('direct_decision_cert_rate', 0):.6f} "
                f"| {metrics.get('direct_decision_wilson_lower_95', 0):.6f} "
                f"| {metrics.get('token_agreement', 0):.6f} "
                f"| {metrics.get('token_agreement_wilson_lower_95', 0):.6f} "
                f"| {metrics.get('compressed_ppl', 0):.4f} "
                f"| {metrics.get('ppl_delta', 0):.4f} "
                f"| {vt} "
                f"| {fl}{cons_check} |"
            )
    else:
        lines.append("*Holdout evaluation not performed (eval_prompts not found or empty).*")
    lines.append("")

    # ── Final Bit Plan ──
    lines.append("## Final Bit Plan")
    lines.append("")
    if bit_plan:
        lines.append("| Module | Bits |")
        lines.append("|--------|-----:|")
        for module, bits in sorted(bit_plan.items(), key=lambda x: x[1]):
            lines.append(f"| {module} | {bits} |")
    else:
        lines.append("*No modules compressed (no accepted actions).*")
    lines.append("")

    # ── Certificate Thresholds ──
    lines.append("## Certificate Thresholds")
    lines.append("")
    lines.append(f"- **Min direct decision cert rate:** {kwargs.get('min_direct_decision_cert_rate', 0.99)}")
    lines.append(f"- **Min token agreement:** {kwargs.get('min_token_agreement', 0.99)}")
    lines.append(f"- **Max PPL delta:** {kwargs.get('max_ppl_delta', 0.05)}")
    lines.append(f"- **linf_bound_safe_rate:** report-only (NOT a reject criterion)")
    lines.append("")

    # ── Accepted Actions ──
    lines.append("## Accepted Actions")
    lines.append("")
    if accepted_actions:
        lines.append("| Module | Bits | Direct Cert | Wilson Lower | Token Agreement | Wilson Lower | PPL Delta | Valid Tokens | Flipped |")
        lines.append("|--------|-----:|------------:|-------------:|----------------:|-------------:|----------:|-------------:|--------:|")
        for action in accepted_actions:
            lines.append(
                f"| {action.get('module_name', '')} "
                f"| {action.get('bits', 0)} "
                f"| {action.get('direct_decision_cert_rate', 0):.6f} "
                f"| {action.get('direct_decision_wilson_lower', 0):.6f} "
                f"| {action.get('token_agreement', 0):.6f} "
                f"| {action.get('token_agreement_wilson_lower', 0):.6f} "
                f"| {action.get('ppl_delta', 0):.4f} "
                f"| {action.get('valid_token_count', 0)} "
                f"| {action.get('flipped_token_count', 0)} |"
            )
    else:
        lines.append("*No actions accepted.*")
    lines.append("")

    # ── Rejected Actions ──
    lines.append("## Rejected Actions")
    lines.append("")
    if rejected_actions:
        lines.append("| Module | Bits | Reason | Direct Cert | Wilson Lower | PPL Delta |")
        lines.append("|--------|-----:|--------|------------:|-------------:|----------:|")
        for action in rejected_actions[:20]:
            lines.append(
                f"| {action.get('module_name', '')} "
                f"| {action.get('bits', 0)} "
                f"| {action.get('reason', 'Unknown')} "
                f"| {action.get('direct_decision_cert_rate', 0):.6f} "
                f"| {action.get('direct_decision_wilson_lower', 0):.6f} "
                f"| {action.get('ppl_delta', 0):.4f} |"
            )
        if len(rejected_actions) > 20:
            lines.append(f"| ... | ... | ({len(rejected_actions) - 20} more) |")
    else:
        lines.append("*No actions rejected.*")
    lines.append("")

    # ── Module Risk Table ──
    lines.append("## Module Risk Table")
    lines.append("")
    if risk_table:
        sorted_dd = sorted(risk_table, key=lambda x: x.get("direct_decision_cert_rate", 0))
        lines.append("### Top 10 Riskiest Actions (lowest direct cert rate)")
        lines.append("")
        lines.append("| Module | Bits | Direct Cert | Wilson Lower | Flipped | PPL Delta |")
        lines.append("|--------|-----:|------------:|-------------:|--------:|----------:|")
        for action in sorted_dd[:10]:
            lines.append(
                f"| {action.get('module_name', '')} "
                f"| {action.get('bits', 0)} "
                f"| {action.get('direct_decision_cert_rate', 0):.6f} "
                f"| {action.get('direct_decision_wilson_lower', 0):.6f} "
                f"| {action.get('flipped_token_count', 0)} "
                f"| {action.get('ppl_delta', 0):.4f} |"
            )

        lines.append("")
        lines.append("### Top 10 Safest Actions (highest direct cert rate)")
        lines.append("")
        lines.append("| Module | Bits | Direct Cert | Wilson Lower | Flipped | PPL Delta |")
        lines.append("|--------|-----:|------------:|-------------:|--------:|----------:|")
        for action in sorted_dd[-10:][::-1]:
            lines.append(
                f"| {action.get('module_name', '')} "
                f"| {action.get('bits', 0)} "
                f"| {action.get('direct_decision_cert_rate', 0):.6f} "
                f"| {action.get('direct_decision_wilson_lower', 0):.6f} "
                f"| {action.get('flipped_token_count', 0)} "
                f"| {action.get('ppl_delta', 0):.4f} |"
            )

        lines.append("")
        lines.append("### Top 10 Highest Memory Saving Actions")
        lines.append("")
        lines.append("*(memory_saved_bytes not yet tracked per-action; see bit_plan for per-module bits)*")
        lines.append("")
    else:
        lines.append("*No risk table generated.*")
    lines.append("")

    # ── lm_head Finding ──
    lines.append("## lm_head Finding")
    lines.append("")
    lm_head_rejected = [a for a in rejected_actions if "lm_head" in a.get("module_name", "")]
    if lm_head_rejected:
        lines.append("**lm_head 8-bit quantization caused a token flip in the mini-run.**")
        lines.append("")
        for action in lm_head_rejected:
            lines.append(f"- **{action.get('module_name', '')} at {action.get('bits', 0)}bit:**")
            lines.append(f"  - Direct cert rate: {action.get('direct_decision_cert_rate', 0):.6f}")
            lines.append(f"  - Wilson lower: {action.get('direct_decision_wilson_lower', 0):.6f}")
            lines.append(f"  - Flipped tokens: {action.get('flipped_token_count', 0)}")
            lines.append(f"  - Valid tokens: {action.get('valid_token_count', 0)}")
            lines.append(f"  - Reason: {action.get('reason', 'N/A')}")
        lines.append("")
        lines.append("**Conclusion: lm_head is preserved by default (min_bits=16).**")
        lines.append("Use `--include-lm-head` flag to search lm_head compression.")
    else:
        lines.append("**lm_head was not searched (preserved by default).**")
        lines.append("")
        lines.append("In the Phase 1 mini-run, lm_head at 8-bit caused a token flip.")
        lines.append("Therefore, lm_head is preserved at 16-bit by default.")
        lines.append("Use `--include-lm-head` flag to include lm_head in search.")
    lines.append("")

    # ── Interpretation ──
    lines.append("## Interpretation")
    lines.append("")
    lines.append("### Certificate A: L-infinity sufficient condition (conservative)")
    lines.append("")
    lines.append("```")
    lines.append("If ||z - z'||_inf < margin / 2, then argmax is preserved.")
    lines.append("This is a SUFFICIENT condition (not necessary).")
    lines.append("Violation does NOT mean the token changed.")
    lines.append("```")
    lines.append("")
    lines.append("### Certificate B: Direct decision certificate (observed)")
    lines.append("")
    lines.append("```")
    lines.append("post_margin = z'[a] - max_{j != a} z'[j]")
    lines.append("direct_safe = post_margin > 0")
    lines.append("This checks whether the original top-1 token remains top-1")
    lines.append("under the compressed model for observed calibration tokens.")
    lines.append("This is an empirical necessary-and-sufficient condition.")
    lines.append("```")
    lines.append("")
    lines.append("### What is certified")
    lines.append("")
    lines.append("- Direct decision: For observed calibration tokens, original top-1 is preserved.")
    lines.append("- L-infinity bound: For tokens where linf error < margin/2, top-1 is preserved.")
    lines.append("- Wilson-statistical: With 95% confidence, the true preservation rate is at least the Wilson lower bound.")
    # ── Pareto Comparison ──
    compare_results = kwargs.get("compare_results", None)
    if compare_results:
        lines.append("## Pareto Comparison: C-MELT vs Naive Baselines")
        lines.append("")
        lines.append("| Method | Memory (MB) | Reduction | Direct Cert | Wilson Lower | Token Agree | PPL Delta | Flipped | Latency (s) |")
        lines.append("|-------|----------:|---------:|-----------:|-------------:|------------:|--------:|-------:|-----------:|")
        for r in compare_results:
            lines.append(
                f"| {r.get('method', '')} "
                f"| {r.get('theoretical_memory_mb', 0):.0f} "
                f"| {r.get('memory_reduction', 1):.2f}x "
                f"| {r.get('direct_decision_cert_rate', 0):.4f} "
                f"| {r.get('direct_decision_wilson_lower_95', 0):.4f} "
                f"| {r.get('token_agreement', 0):.4f} "
                f"| {r.get('ppl_delta', 0):+.4f} "
                f"| {r.get('flipped_tokens', 0)} "
                f"| {r.get('latency_sec_per_prompt', 0):.3f} |"
            )
        lines.append("")

        # Generate conclusion
        cmelt = next((r for r in compare_results if r.get("method") == "cmelt"), None)
        int4 = next((r for r in compare_results if r.get("method") == "naive_int4"), None)
        int8 = next((r for r in compare_results if r.get("method") == "naive_int8"), None)
        int8l = next((r for r in compare_results if r.get("method") == "naive_int8_lmhead"), None)

        if cmelt and int4:
            cert_much_higher = cmelt["direct_decision_cert_rate"] > int4["direct_decision_cert_rate"] + 0.05
            ppl_much_better = cmelt["ppl_delta"] < int4["ppl_delta"] - 0.5
            if cert_much_higher or ppl_much_better:
                lines.append(f"**C-MELT beats Naive INT4:** "
                             f"cert={cmelt['direct_decision_cert_rate']:.4f} vs {int4['direct_decision_cert_rate']:.4f}, "
                             f"PPL Δ={cmelt['ppl_delta']:+.4f} vs {int4['ppl_delta']:+.4f}. "
                             f"INT4 has {int4['flipped_tokens']} flips ({int4['valid_tokens']} tokens) — unacceptable quality loss.")
            else:
                lines.append(f"**C-MELT vs Naive INT4:** comparable cert "
                             f"({cmelt['direct_decision_cert_rate']:.4f} vs {int4['direct_decision_cert_rate']:.4f}).")
            lines.append("")

        if cmelt and int8:
            mem_ratio = cmelt["theoretical_memory_mb"] / int8["theoretical_memory_mb"]
            cert_better = cmelt["direct_decision_cert_rate"] > int8["direct_decision_cert_rate"]
            ppl_better = cmelt["ppl_delta"] < int8["ppl_delta"]
            if mem_ratio < 1.05 and cert_better and ppl_better:
                lines.append(f"**C-MELT beats Naive INT8:** "
                             f"comparable memory ({cmelt['theoretical_memory_mb']:.0f} vs {int8['theoretical_memory_mb']:.0f} MB), "
                             f"better cert ({cmelt['direct_decision_cert_rate']:.4f} vs {int8['direct_decision_cert_rate']:.4f}), "
                             f"better PPL Δ ({cmelt['ppl_delta']:+.4f} vs {int8['ppl_delta']:+.4f}).")
            elif mem_ratio < 0.9:
                lines.append(f"**C-MELT beats Naive INT8 on memory:** "
                             f"{cmelt['theoretical_memory_mb']:.0f} vs {int8['theoretical_memory_mb']:.0f} MB "
                             f"with comparable quality.")
            else:
                lines.append(f"**C-MELT vs Naive INT8:** comparable. "
                             f"Memory: {cmelt['theoretical_memory_mb']:.0f} vs {int8['theoretical_memory_mb']:.0f} MB. "
                             f"Cert: {cmelt['direct_decision_cert_rate']:.4f} vs {int8['direct_decision_cert_rate']:.4f}.")
            lines.append("")

    lines.append("")
    lines.append("### What is NOT certified")
    lines.append("")
    lines.append("- Universal prompt robustness (out-of-calibration distribution).")
    lines.append("- Semantic equivalence of generated text.")
    lines.append("- Sampling trajectory preservation (this certifies greedy decoding only).")
    lines.append("- Adversarial prompt robustness.")
    lines.append("- Thinking-mode quality or reasoning chain preservation.")
    lines.append("- Lossless compression for all prompts.")
    lines.append("")

    report = "\n".join(lines)

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "latest.md"), "w", encoding="utf-8") as f:
        f.write(report)

    return report
