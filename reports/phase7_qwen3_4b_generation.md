# C-MELT-QG Phase 7: Qwen3-4B AWQ E Generation and Robustness Evaluation

**Model:** Qwen/Qwen3-4B
**GPU:** NVIDIA GeForce RTX 4060
**Date:** 2026-07-02
**Config:** E_o_down_high_alpha (o_proj α=0.70, down_proj α=0.70, others α=0.60)
**Method:** AWQ asymmetric 8-bit, group_size=32, global alpha=0.60
**Device mapping:** cuda (full GPU)

---

## 1. Generation Evaluation

### Setup

| Field | Value |
|---|---|
| Eval prompts | `eval_prompts_long.jsonl` (20 prompts) |
| Languages | Korean (10) / English (10) |
| Categories | Math, code, NLP, security, SQL, systems |
| Max new tokens | 128 (greedy, temperature=0.0) |
| Baseline | FP16 Qwen3-4B, device_map="cuda" |
| Compressed | AWQ E_o_down_high_alpha, 252 modules replaced |

### Results

| Metric | Exact Value | Analysis |
|--------|------------:|----------|
| **Identical generation** | **14 / 20 = 70.00%** | Strong — majority of outputs byte-identical |
| **First 20 token agreement** | **92.50%** | Very strong — outputs diverge only later |
| **Full token agreement** | **81.73%** | Good — most tokens match across all 20 outputs |
| FP16 generation time | 579.2 s (9.65 min) | ~29 s per prompt |
| AWQ generation time | 899.4 s (14.99 min) | ~45 s per prompt |
| **Speed ratio (AWQ/FP16)** | **1.55× slower** | Significant regression |
| FP16 peak VRAM | 7750.3 MB | Fits in 8GB (limiting but works) |
| AWQ peak VRAM | 12044.9 MB | **Exceeds 8GB by 47%** |

### Generation Quality Analysis

**Identical outputs (14/20):**
- All English code prompts (Python, Go, Rust, C++) produced identical output
- All math/science prompts produced identical output
- Mixed Korean/English prompts: most produced identical output
- The model's greedy output is deterministic and the AWQ perturbation does not change the top-1 token in most cases

**Different outputs (6/20):**
- Prompt 3 (Korean attention explanation): AWQ output restructured the explanation order compared to baseline
- Prompt 5 (Korean catastrophic forgetting): AWQ output had minor wording differences
- Prompt 14 (speculative decoding): AWQ output rearranged content structure but preserved key information
- Prompt 15 (Korean security scenario): AWQ output used different response framing
- Prompt 17 (multi-modal models): AWQ output had phrasing differences
- Prompt 20 (SQL pipeline): AWQ output had structural differences

**Semantic assessment:** All 6 differing outputs are semantically coherent and on-topic. No catastrophic failures, hallucinations, or format corruption observed. The differences are predominantly in phrasing and information ordering, not factual content.

---

## 2. Larger Certificate Evaluation

### Setup

| Field | Value |
|---|---|
| Eval prompts | `calib_prompts_long.jsonl` (60 prompts) |
| Calibration | 40 prompts (5820 tokens) |
| Heldout | 20 prompts (3379 tokens) |
| Total valid tokens | **9199** |
| Max length | 256 |

### Certificate Metrics

| Metric | Exact Value | Threshold | Status |
|--------|------------:|----------:|:------:|
| **Cert rate** | **0.991412** | ≥ 0.995 | ❌ (−0.0036) |
| Wilson lower 95% | 0.989311 | — | — |
| **Token agreement** | **0.993586** | ≥ 0.990 | ✅ |
| **PPL delta** | **+0.350862** | ≤ 0.03 | ❌ (11.7× over) |
| Baseline PPL | 9.0203 | — | — |
| Compressed PPL | 9.3712 | — | — |
| **Flipped tokens** | **79 / 9199** | — | 0.86% |

### Flipped Token Analysis

| Category | Count | % of Flipped |
|----------|------:|:------------:|
| space_prefix_English | 48 | 60.8% |
| English | 6 | 7.6% |
| numeric | 6 | 7.6% |
| Korean | 4 | 5.1% |
| Korean_phrase | 3 | 3.8% |
| space_prefix_single_letter | 3 | 3.8% |
| space_prefix_punctuation | 2 | 2.5% |
| punctuation | 2 | 2.5% |
| number | 2 | 2.5% |
| other / space / single_letter | 3 | 3.8% |

**Key finding:** 60.8% of flipped tokens are English words preceded by a space (space_prefix_English). These are typically the first token of each new English word in the generation. This suggests the AWQ perturbation is most impactful on subword token boundaries where the model has lower margins.

**Calib vs heldout:** 48/79 flipped on calibration prompts, 31/79 flipped on heldout prompts. The heldout flip rate (31/3379 = 0.92%) is slightly higher than calib (48/5820 = 0.82%), suggesting mild generalization degradation but no catastrophic cert collapse.

### Certificate Comparison: Phase 6 vs Phase 7

| Metric | Phase 6 (32 calib prompts, max_len=256) | Phase 7 (60 prompts, 9199 tokens) | Delta |
|--------|:-:|:-:|:-:|
| Cert rate | 1.000 | **0.9914** | **−0.0086** |
| PPL delta | +0.011 | **+0.351** | **+0.340** |
| Flipped tokens | 0/380 | **79/9199** | +79 |
| Valid tokens | 380 | 9199 | +8819 |
| Wilson lower | 0.9900 | 0.9893 | −0.0007 |

**Interpretation:** The Phase 6 result (cert 1.000, 0 flipped) was specific to the 32-prompt calibration set. On a broader heldout set of 60 prompts with 9199 valid tokens, the certificate rate drops to 0.9914 and PPL delta rises to +0.35. This is consistent with:
1. The 1.7B finding that 8-bit gs=32 has an irreducible noise floor
2. The 4B model has a wider margin distribution but still has low-margin tokens (~0.86%)
3. AWQ scaling tuned for 32 specific prompts does not generalize perfectly

---

## 3. VRAM Analysis

### Measured Peak VRAM

| Configuration | Peak VRAM (MB) | vs 8GB Limit |
|--------------|---------------:|:-------------|
| FP16 model (theoretical) | 7672 | 93.6% |
| FP16 generation | 7750 | 94.6% ✅ |
| **AWQ generation** | **12045** | **147.0%** ❌ |
| **AWQ cert eval** | **12603** | **153.8%** ❌ |

### VRAM Breakdown (AWQ Compressed)

| Component | Size (MB) | Notes |
|-----------|----------:|-------|
| Packed int8 weights | ~3836 | 0.5× fp16 (8-bit) |
| Scale + zero-point | ~1074 | float32 per group (gs=32) |
| AWQ scale | ~10 | float32 per channel |
| **Dequantized weight cache** | **~7672** | Cached on first forward |
| KV cache (max) | ~150 | 40 layers × 2560 hidden |
| Forward intermediates | ~100 | Per-layer, freed sequentially |
| **Peak measured** | **12045–12603** | Dequant cache dominates |

### Why AWQ Exceeds 8GB

The `PackedIntLinear._dequantize()` method caches the full-precision weight after the first forward call. For Qwen3-4B with 7672 MB of FP16 weights, this cache adds 7672 MB on top of the packed model storage (~3836 + ~1074 + ~10 = ~4920 MB). The combined peak (~12592 MB) matches the measured range (12045–12603 MB).

### Mitigation Options for 8GB

| Approach | Feasibility | Impact |
|----------|:-----------:|--------|
| CPU offload of dequant cache | High | ~60% slower but fits in 8GB |
| Fused CUDA kernel (no cache) | Low (requires CUDA dev) | Ideal — no cache needed |
| `invalidate_cache()` per decode step | Low | Impractical (1000× slowdown) |
| Smaller max_length (128) | High | Reduces KV cache by 50% but not the main issue |
| batch_size=1 (already) | — | Already optimal |
| **Recommended: fused kernel** | Long-term | Eliminates the 7672 MB cache entirely |

---

## 4. Final Judgment: PARTIAL SUCCESS

### Criteria Assessment

| Criterion | Verdict | Evidence |
|-----------|:-------:|----------|
| Generation quality comparable | ✅ | 70% identical, 92.5% first-20 agreement, no catastrophic failures |
| Cert ≥ 0.995 on larger eval | ❌ | 0.9914 on 9199 tokens (misses by 0.0036) |
| PPL delta ≤ 0.03 | ❌ | +0.351 (11.7× over threshold) |
| VRAM within 8GB (generation) | ❌ | 12045 MB AWQ generation peak (stable-state FP16: 7750 MB ✅) |
| Speed within 2× of FP16 | ❌ | 1.55× slower |
| Token agreement ≥ 0.990 | ✅ | 0.9936 on 9199 tokens |
| Semantic coherence | ✅ | All outputs coherent and on-topic |

### Strengths

1. **Generation quality is strong**: 70% identical outputs with greedy decoding. All differing outputs are semantically correct. No hallucination or format corruption.
2. **First-20-token agreement at 92.5%**: The model's initial generation direction is nearly always preserved.
3. **Certificate rate (0.9914) is close to target**: On 9199 tokens, only 79 are flipped (0.86%). This is comparable to the 1.7B ceiling (0.9944).
4. **Cross-model transfer confirmed**: The AWQ E config developed on 1.7B works on 4B — both generation and certificate metrics are reasonable.

### Weaknesses

1. **VRAM exceeds 8GB by 47–54%**: The dequantized weight cache makes AWQ-compressed 4B generation impractical on RTX 4060 8GB without further optimization.
2. **PPL delta on larger eval is high**: +0.35 indicates that the AWQ scaling tuned for 32 calibration prompts does not generalize well to 60 prompts. The PPL delta on the original 32-prompt set was only +0.011.
3. **Speed regression (1.55×)**: Python-level dequantization overhead is significant for a 40-layer model.
4. **Cert below 0.995 target**: While close (0.9914), the strict threshold is not met on the larger evaluation set.

### Verdict

**Partial Transfer Success.** The AWQ E_o_down_high_alpha config delivers strong generation quality (70% identical, 92.5% first-20 agreement) and reasonable certificate metrics (0.9914 cert, 0.86% flips) on Qwen3-4B with a 60-prompt evaluation (9199 tokens). However, three issues prevent full production readiness:

1. **VRAM**: AWQ generation requires ~12 GB, exceeding the 8GB target by 47%. A fused CUDA kernel (eliminating the dequantization cache) would resolve this.
2. **PPL generalization**: The +0.35 PPL delta on the larger eval set suggests the AWQ scaling is slightly overfit to the 32-prompt calibration set.
3. **Speed**: 1.55× slower than FP16 due to Python-level dequantization.

### 8GB Feasibility Recommendation

The AWQ E config on Qwen3-4B is **not directly deployable on 8GB** without CUDA kernel integration. The dequantization cache (7672 MB) is the primary barrier. Recommended path:

1. **Short term**: Use FP16 4B (fits in 8GB at 7750 MB peak) or switch to 1.7B with AWQ (fits with margin).
2. **Medium term**: Implement fused dequantization CUDA kernel to eliminate the cache, reducing AWQ VRAM to ~4920 MB (well within 8GB).
3. **Long term**: Calibrate AWQ on a larger set (200+ prompts) to improve PPL generalization, then re-evaluate.

---

## 5. Reproducibility

```bash
python scripts/phase7_qwen3_4b_eval.py
```

Results saved to `outputs/phase7/`:
- `generation_results.json`: generation comparison metrics
- `certificate_results.json`: 60-prompt certificate evaluation
- `flipped_token_details.json`: per-flipped-token analysis
- `baseline_outputs.txt`: FP16 baseline outputs (20 prompts × 128 tokens)
- `compressed_outputs.txt`: AWQ compressed outputs
- `phase7_combined_results.json`: combined results
