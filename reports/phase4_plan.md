# Phase 4 Plan: Activation-Aware Quantization

## Goal
Improve certificate metrics and PPL beyond asymmetric gs=32 baseline by incorporating activation statistics into quantization.

## Implementation Order

1. `src/cmelt/activation_stats.py` — Collect per-channel activation stats from calibration prompts
2. Modify `PackedIntLinear` in `quant.py` — Add optional AWQ scale support
3. `src/cmelt/awq_quant.py` — Three methods:
   - A: Channel protection (top-p% channels preserved)
   - B: Activation-scaled quant (AWQ-style per-channel scaling)
   - C: Mixed group sensitivity (adaptive group size per group)
4. CLI additions — `collect-activations`, `awq-verify`, `awq-sweep`
5. Configs — 5 config files under `configs/phase4/`
6. Tests — `test_activation_stats.py`, `test_awq_quant.py`
7. Experiments — Run on Qwen3-1.7B, compare against baselines
8. Report — `reports/phase4_awq.md`

## Key Design Decisions

- AWQ scaling: Store per-channel float32 scale in PackedIntLinear. Forward divides input by scale before matmul.
- Channel protection: Split weight matrix — protected rows stay FP16, rest get PackedIntLinear gs=32.
- Mixed group: Apply per-group bit width selection, pack into single PackedIntLinear with uniform storage but per-group dequant precision.
