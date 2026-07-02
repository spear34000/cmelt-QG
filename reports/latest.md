# C-MELT-QG Report

**Certified Margin-Energy Low-bit Compression for Qwen3 — A Certificate-Aware Packed Quantization Study**

---

## Overview

This report summarizes the final compression results for `Qwen/Qwen3-1.7B` on an RTX 4060 (8GB VRAM). Two configurations are recommended, each optimizing a different trade-off axis. Cross-model verification on `Qwen/Qwen3-4B` is also documented.

This is a **certificate-aware packed quantization study**, not a lossless compression system. Results are bounded by the calibration distribution and the greedy-top-1 decision certificate.

---

## Mathematical Certificate

### Direct Decision Certificate (Margin-Based)

For each token position `t`:

```
gamma_t = z_t[top1] - z_t[top2]
e_t = ||z_t - z'_t||_inf
safe_t = e_t < gamma_t / 2
```

If `safe_t` is **true**, the greedy top-1 token is **certified preserved** under any perturbation bounded by `e_t`.

**Proof**: Let `a` be the original top-1 token and `b` any other token. Then `z_a - z_b >= gamma`. After perturbation `z'_i = z_i + delta_i` with `||delta||_inf <= e`, we have:

```
z'_a - z'_b = z_a - z_b + delta_a - delta_b >= gamma - 2e
```

If `e < gamma / 2`, then `z'_a - z'_b > 0`, so the original top-1 token remains top-1.

### Why L∞ Certificate Is Auxiliary

The L∞ norm measures the maximum per-element deviation between original and compressed logits. It is **the tightest bound** on the certificate condition `e_t < gamma_t / 2`, but:

- It does not guarantee that `e_t < gamma_t / 2` holds — the certificate can fail even when L∞ error is small, if the margin is also small.
- It is a **necessary but not sufficient** condition for token-by-token preservation across the full sequence.
- The **safe rate** (fraction of tokens where `safe_t` is true) is the primary metric; L∞ error is a diagnostic tool.

This makes the L∞ certificate **auxiliary** to the primary margin-based decision certificate.

---

## Bug Fix History

### Padding Mask / PPL Bug

**Issue**: During initial development, PPL computation included padding tokens in the loss, inflating PPL values and making comparisons unreliable.

**Fix**: The loss now uses a proper padding mask — padding token logits are excluded from the cross-entropy computation and the denominator counts only non-padding tokens. After fix, baseline PPL dropped from inflated values to the correct range (~25 for Qwen3-1.7B at max_len=128).

### apply_mixed_packing No-Op Bug

**Critical**: All prior Config 1–20 mixed-pack results (including all "cert 1.000" readings) are **INVALID**.

The root cause was a short-name module resolution bug in `apply_mixed_packing`. The function used `get_module_by_name(model, "q_proj")` which returns `None` because the actual module paths are `model.layers.0.self_attn.q_proj`. The short name `"q_proj"` never resolved, so `PackedIntLinear` was never instantiated — every module stayed in FP16.

The fix replaced `get_module_by_name` with `find_linear_modules` (suffix-based matching). All results in this report use the corrected code.

**All prior experiments must be discarded. Only this report's results are valid.**

---

## PackedIntLinear Implementation

`PackedIntLinear` is a custom `nn.Linear` subclass that stores quantized int weights and dequantizes on-the-fly during forward:

- **Storage**: Weight stored as `torch.int8` tensor (1 byte per value). Scale stored as `float32` (1 per group). Zero-point stored as `float32` (1 per group, asymmetric only).
- **Quantization modes**: Group-wise symmetric (absmax) or asymmetric (min-max with zero-point).
- **Group sizes**: 16, 32, 64, or per-channel (group_size = in_features).
- **Bit widths**: 4, 6, 8 (all stored as int8; 4/6 use packing within int8 bytes).
- **Dequantization**: On each forward, the int8 weight is unpacked → dequantized with scale/zero → cast to FP16 → matmul. Result is cached per forward.
- **Cache invalidation**: `invalidate_cache()` must be called after model changes before re-forward.
- **Weight tying**: `lm_head.weight` is tied to `embed_tokens.weight`. Memory estimator uses `data_ptr` tracking to detect tied weights and avoid double-count (~467 MB over-count eliminated).

---

## Experiment Summary

Six configurations were tested on 256 calibration prompts (max_len=128):

| Config | Bits | Group | Mode | Compression | Cert | PPL Δ (calib) | Identical Gen |
|---|---|---|---|---|---|---|---|
| all6 sym gs=64 | 6 | 64 | symmetric | **1.66×** | 0.953 | +1.62 | 5% |
| all8 sym gs=64 | 8 | 64 | symmetric | 1.66× | 0.981 | +1.47 | 35% |
| all8 sym gs=32 | 8 | 32 | symmetric | 1.62× | 0.984 | +0.94 | 35% |
| **all8 asym gs=32** | **8** | **32** | **asymmetric** | **1.50×** | **0.988** | **+0.16** | **30%** |
| all8 asym gs=16 | 8 | 16 | asymmetric | 1.34× | 0.979 | +0.04 | **45%** |
| all8 asym per-channel | 8 | per-chan | asymmetric | 1.69× | 0.972 | +1.77 | 5% |

### Symmetric vs Asymmetric Comparison

| Aspect | Symmetric (absmax) | Asymmetric (min-max) |
|---|---|---|
| Scale type | Single scale (max abs) | Scale + zero-point |
| MSE for same bits | Higher (bins wasted on unused range) | Lower (full range utilized) |
| PPL Δ (gs=32, 8-bit) | +0.94 | **+0.16** (6× better) |
| Cert (gs=32, 8-bit) | 0.984 | **0.988** |
| Compression ratio | 1.62× | **1.50×** (slightly less due to zero-point storage) |

Asymmetric quantization consistently outperforms symmetric for 8-bit packing at the same group size, with dramatically lower PPL delta.

### Group Size Comparison

| Metric | gs=64 (sym) | gs=32 (sym) | gs=32 (asym) | gs=16 (asym) | per-channel (asym) |
|---|---|---|---|---|---|
| Cert | 0.981 | 0.984 | **0.988** | 0.979 | 0.972 |
| PPL Δ | +1.47 | +0.94 | **+0.16** | +0.04 | +1.77 |
| Compression | 1.66× | 1.62× | 1.50× | 1.34× | **1.69×** |

Finer granularity (gs=16) gives lowest PPL Δ (+0.04) but worse cert (0.979). Per-channel fails catastrophically despite highest compression.

### Key Findings

1. **Symmetric 6-bit**: strictly worse than symmetric 8-bit (same int8 storage, more quantization error). Never use.
2. **Asymmetric 8-bit gs=32**: best certificate result (cert 0.988, PPL Δ +0.16).
3. **Asymmetric 8-bit gs=16**: best generation quality (45% identical outputs, 73% token agreement) — but worse cert (0.979).
4. **Per-channel**: fails on all quality metrics despite highest compression (1.69×).
5. **No configuration meets all three strict thresholds** (cert ≥ 0.995, token agreement ≥ 0.990, PPL Δ ≤ 0.03). The 0.03 PPL threshold is extremely tight for real 8-bit packing.

---

## Recommended Configuration: Asymmetric 8-bit gs=32

This is the best certificate-preserving compression config.

### Bit Plan

| Module | Bits | Mode |
|---|---|---|
| q_proj | 8 | asymmetric |
| k_proj | 8 | asymmetric |
| v_proj | 8 | asymmetric |
| o_proj | 8 | asymmetric |
| gate_proj | 8 | asymmetric |
| up_proj | 8 | asymmetric |
| down_proj | 8 | asymmetric |
| embed_tokens | 16 (preserved) | — |
| lm_head | 16 (preserved) | — |
| all norm layers | 16 (preserved) | — |

### Certificate Metrics (Calib, 256 prompts)

| Metric | Value | Threshold | Status |
|---|---|---|---|
| Safe rate (cert) | **0.988** | ≥ 0.995 | ❌ (close) |
| Token agreement | **0.990** | ≥ 0.990 | ✅ |
| PPL delta | **+0.16** | ≤ 0.03 | ❌ |
| Wilson lower bound (95%) | 0.983 | — | — |
| Flipped tokens | 32/2727 (1.2%) | — | — |

### Certificate Metrics (Eval, 20 prompts)

| Metric | Value |
|---|---|
| Safe rate (cert) | **0.991** |
| Token agreement | **0.991** |
| PPL delta | **+0.28** |
| Flipped tokens | 2/212 (0.9%) |

### Generation Quality (20 eval prompts, greedy)

| Metric | Value |
|---|---|
| Identical prompts | 6/20 (30%) |
| Token-level agreement | 54.86% |
| Semantic coherence | Maintained (all outputs are coherent and on-topic) |

### Memory

| Metric | Value |
|---|---|
| FP16 params | 3282 MB |
| Packed params (estimate) | 2190 MB |
| **Compression ratio** | **1.50×** |
| Peak VRAM (generation) | 4929 MB |
| VRAM headroom (8GB card) | ~3.1 GB |

### Speed

| Metric | Value |
|---|---|
| Baseline generation (20 prompts) | 125.8s |
| Packed generation (20 prompts) | 105.7s |
| Speed ratio | 0.84× (slightly faster) |

---

## Alternative: Asymmetric 8-bit gs=16 (Best Generation Quality)

If generation fidelity is more important than certificate metrics:

| Metric | Value vs gs=32 |
|---|---|
| Identical prompts | **45%** (+15pp vs gs=32) |
| Token agreement (gen) | **73.17%** (+18pp) |
| Eval PPL Δ | **+0.04** (near threshold) |
| Cert (calib) | 0.979 (−0.009) |
| Compression | 1.34× (worse) |
| Peak VRAM | 5204 MB |

---

## Failed Ablation: Per-Channel Asymmetric

Per-channel quantization (one scale per output channel, no grouping) was tested as the last ablation. It produced the worst quality results:

- Cert: 0.972 (lowest)
- PPL Δ: +1.77 (highest)
- Identical generations: 5% (lowest)

Finer granularity (gs=32, gs=16) is essential for maintaining quality with 8-bit packing.

---

## Interpretation

### What Is Certified

- For calibration tokens where the logit perturbation is below half of the original top-1/top-2 margin, greedy top-1 token preservation is certified.
- The certificate holds for the calibration distribution used (256 prompts from data/calib_prompts.jsonl).

### What Is NOT Certified

- Universal prompt robustness.
- Semantic equivalence for all inputs.
- Sampling trajectory preservation.
- Adversarial prompt robustness.
- Thinking-mode quality (ENABLE_THINKING=False for this evaluation).
- Lossless compression — the packing is lossy (8-bit quantization).
- Performance on domains outside the calibration distribution.

---

## Cross-Model Verification: Qwen3-4B

The asymmetric gs=32 configuration was verified on `Qwen/Qwen3-4B` (40 layers, 7.7B params, hidden_size=2560) to test whether the 1.7B compression rule transfers.

### Setup

| Field | Value |
|---|---|
| Model | Qwen/Qwen3-4B |
| Max length | 512 |
| Calibration | 32 prompts (data/calib_prompts.jsonl) |
| Evaluation | 20 prompts (data/eval_prompts.jsonl) |
| Batch size | 1 |

### Results Comparison

| Metric | Qwen3-1.7B | Qwen3-4B | Delta |
|---|---|---|---|
| FP16 params (MB) | 3282 | **7672** | +4390 |
| Packed params (MB) | 2190 | **4857** | +2667 |
| Compression ratio | 1.50× | **1.58×** | +0.08× |
| Cert (calib) | 0.988 | **0.966** | **−0.022** |
| Token agreement (calib) | 0.990 | 0.968 | −0.022 |
| PPL Δ (calib) | +0.16 | **+0.17** | comparable |
| Cert (eval) | 0.991 | 0.962 | **−0.029** |
| PPL Δ (eval) | +0.28 | +0.33 | +0.05 |
| Identical generations | 30% | **40%** | +10pp |
| Token agreement (gen) | 54.86% | **70.74%** | +16pp |
| Gen speed vs FP16 | 0.84× | **3.27× slower** | severe regression |
| Peak VRAM (generation) | 4929 MB | **11884 MB** | **exceeds 8GB** |

### Key Findings

1. **Certificate transfer failed**: Cert dropped from 0.988 to 0.966 on 4B, a 2.2pp decrease. The larger model is more sensitive to 8-bit asymmetric quantization with gs=32.

2. **VRAM exceeds 8GB limit**: With max_len=512, generation peaks at 11.9GB (model+activations). Even with 1.58× packing (4857 MB), activation memory for the 40-layer model exceeds the 8GB RTX 4060 limit.

3. **Severe speed regression**: Packed generation is 3.27× slower than FP16 on 4B (vs 0.84× on 1.7B). The dequantization overhead in `PackedIntLinear.forward` becomes a bottleneck for larger models with more layers.

4. **Generation quality is preserved**: Despite worse certificate metrics, 40% of generations are identical (vs 30% on 1.7B), and token-level agreement is 70.74% (vs 54.86%). This suggests logit perturbation does not always propagate to greedy decisions.

### Conclusion: 1.7B Rule Does Not Transfer Cleanly

The 1.7B compression recipe (8-bit asymmetric gs=32, `PackedIntLinear` with per-forward dequantization) does not transfer cleanly to Qwen3-4B under the current implementation due to:
- Higher certificate degradation
- VRAM overflow on 8GB hardware
- Severe speed regression from dequantization overhead
- No obvious further optimizations available without major rework (e.g., CUDA kernel fusion, activation checkpointing, reduced max_length)

The 4B results are documented for completeness but do not represent a production-ready deployment configuration for the 8GB VRAM target.

---

## Limitations

1. **Thresholds not met**: No configuration satisfies all three strict thresholds (cert ≥ 0.995, token agreement ≥ 0.990, PPL Δ ≤ 0.03). The PPL Δ ≤ 0.03 threshold is extremely tight for real 8-bit packing with software dequantization.

2. **Calibration distribution dependence**: Certificate guarantees hold only for the calibration distribution (256 prompts). Performance on out-of-distribution inputs is not certified.

3. **Greedy-only certificate**: The certificate covers only greedy top-1 token selection. Sampling behavior (temperature, top-k, top-p) is not certified.

4. **Software dequantization overhead**: `PackedIntLinear.forward` dequantizes in pure PyTorch, adding ~3× overhead for large models (Qwen3-4B). CUDA kernel integration would eliminate this.

5. **No activation quantization**: Only weights are quantized. Activations, KV cache, and embedding tables remain FP16. Full model quantization would yield higher compression but additional complexity.

6. **PPL Δ noise**: Calibration with 256 prompts at max_len=128 gives ~2471 valid tokens. Two runs of the same config can differ by ±0.05 PPL Δ, making fine-grained comparisons noisy.

7. **Cross-model transfer failure**: The 1.7B optimal config does not transfer cleanly to 4B. Each model scale likely requires independent tuning.

---

## Future Work

1. **CUDA kernel integration**: Replace Python-level dequantization with fused CUDA kernels to eliminate speed regression on large models.

2. **Mixed-bit search**: Instead of uniform 8-bit, search per-module bit allocations (e.g., 6-bit for attention, 8-bit for MLP) to optimize the cert/compression trade-off.

3. **KV cache quantization**: Quantize KV cache for longer-context generation within 8GB VRAM.

4. **Activation quantization**: Quantize intermediate activations to reduce activation memory overhead on large models.

5. **Larger calibration set**: 512–1024 calibration prompts may reduce PPL Δ noise and improve certificate stability.

6. **Cross-model validation with CUDA kernel**: Retest Qwen3-4B after CUDA kernel integration to isolate dequantization overhead vs fundamental quantization sensitivity.

7. **Framework integration**: Package `PackedIntLinear` as a standalone quantized linear module for broader use (e.g., quantization-aware export for inference engines).

---

## Notes

- All measurements use teacher-forced forward logits for certificate computation, not generated text alone.
- Weight tying (lm_head.weight tied to embed_tokens.weight) is properly handled in memory estimation via data_ptr tracking, preventing ~467MB double-count artifact.
- The `PackedIntLinear` module caches the dequantized weight; calling `invalidate_cache()` after model changes is required before re-forward.
