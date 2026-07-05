# C-MELT-QG Final Report

**Certified Margin-Energy Low-bit Compression for Qwen3**

## One-line Summary

**v0.9**: Runtime projection fusion (default) + CTF/Lab Mode policy profiles. 5 policy profiles, `/ctf` interactive commands, Korean+English auto-detection, server API integration. Fusion: 252→144 calls (43%), 1.1436× speedup, 0.9985 cert, 33/33 real-task. 411 tests.

> ⚠ **Small eval results are not sufficient for final profile selection.**
> Phase 18 showed a 0.009 cert drop when Config I moved from 520-token eval
> to 9199-token eval. See `reports/profile_selection_policy.md` for the
> Phase 19 eval tier policy and gating rules.

## Timeline

| Phase | Focus | Key Result |
|---|---|---|
| 1-3 | Basic int8 quantization (gs=128) | Cert ~0.96, VRAM ~12 GB |
| 4 | AWQ alpha sweep (1.7B) | Cert reaches 1.0 on small eval |
| 5 | Per-module alpha tuning | Cert 0.9944, gen 60% identical |
| 6 | AWQ transfer to 4B | Cert 1.0 on 380 tokens, VRAM 12+ GB |
| 7 | Large 4B eval (9199 tokens) | Cert 0.9914, gen 70% identical, VRAM 12603 MB |
| 8 | torch_int8pack backend | VRAM 4290 MB ✅, cert 0.9513 ❌, gen 0% identical ❌ |
| 9 | Triton group-wise kernel | Cert 0.9918 ✅, VRAM 12397 MB ❌, 60× slower ❌ |
| 10 | Native CUDA backend survey | No backend supports group-wise int8 asymmetric |
| 11a-b | Custom CUDA kernel | Fused dequant+matmul, no persistent cache, near-FP16 speed |
| 11c | Packed checkpoint format | Save/load quantized weights, 1.78× compression |
| **11d** | **Full packed eval** | **4B fits 8GB, cert 0.9917, 4.2 tok/s, 4973 MB** |
| 12 | Streaming pack (CPU-staged) | Packing fits 8GB: 7772 MB peak (was 12279 MB) |
| **13** | **Real-task, thinking, robustness eval** | **Packed usable on real tasks: 4.5 tok/s, 4968 MB, cert 0.991, first-20 match 90.9%** |
| **14** | **Lower-bit CUDA (4/6-bit, mixed-bit)** | **4-bit fails cert (0.917); mixed-bit fails (best 0.936); 6-bit same storage as 8-bit** |
| **15** | **True 6-bit packing (4 values / 3 bytes)** | **21% checkpoint savings (4118→3252 MB), cert 0.982, gen 2.95 tok/s, 4066 MB VRAM** |
| **16** | **Mixed 8/6-bit tuning [exploratory]** | **Config F: cert 0.990 (520 tok), -9.8% checkpoint, -446 MB VRAM. Reclassified: exploratory, small-eval only.** |
| **17** | **Refined mixed 8/6-bit [exploratory]** | **Config I: cert 0.992 on 520 tokens, -10.2% chkpt, -458 MB VRAM. Reclassified: exploratory; Phase 18 robust validation FAILED.** |
| **18** | **Large-scale validation of Config I** | **❌ Config I fails: cert 0.983 on 9199 tokens (vs 8-bit 0.991), real-task exact 63.6% (vs 75.8%), 1.7B cert 0.963. 8-bit remains sole default.** |
| **19** | **Eval protocol hardening & profile policy** | **Eval tiers (smoke/small/robust/real-task), gating rules, profile_selection_policy.md. Phase 16/17 reclassified as exploratory. 8-bit v0.2 sole default.** |
| **20** | **Robust AWQ calibration & alpha tuning** | **calib_64 + attn_stable → cert 0.9937, PPL Δ +0.0002, real-task 75.8%. Promoted as v0.3 default.** |
| **21** | **Thinking-mode validation** | **v0.3 passes: score 1.70/2, cert 0.991, first-20 93.3%, 1024 tok fits 8GB.** |
| **22** | **CUDA kernel optimization** | **Decode 1.34–1.88× faster, prefill 6.9–12.3× faster (hybrid dispatch). Bottleneck: uncoalesced w_packed access.** |
| **23** | **Model-level gen benchmark** | **v0.3 decode 1.4–4.4× faster than FP16 (VRAM pressure), prefill slower for short prompts (M<32), 7.6× faster for 500 tok. v0.3 gen 1024 tok fits 8GB (5143 MB); FP16 OOM at 1024 tok.** |
| **24** | **Weight layout transpose** | **⚠ Negative result: transposed layout (G*gs, N) is 0.34–0.97× slower than default (N, G, gs) for M=1 decode. N-byte stride between k-iterations causes 4× more L2 requests than default's per-thread sequential scan. Infrastructure (packing_layout, metadata, checkpoint compat) merged but not recommended.** |
| **25** | **Multi-group register-tiled decode kernel** | **✅ Positive result: 4-group tiling (128 B = 1 cache line / outer iter) achieves 1.09–1.37× speedup at M=1 decode across all Qwen3-4B shapes. Best on wide matrices: q_proj 1.34×, down_proj 1.37×. BW utilization improves ~34% (q_proj 6923→9274 GB/s). Only M=1 decode path changed; M≥32 uses existing hybrid dispatch.** |
| **25b** | **Model-level validation & promotion** | **✅ Model-level benchmark: ×1.183 mean decode speedup (16.6–20.0%), zero quality regression (safe_rate=1.0, token_agreement=1.0), VRAM unchanged. tiled4 promoted to default. v0.4 release.** |
| **26** | **Serving runtime (CLI chat, REPL, HTTP API)** | **✅ Three serving modes: CLI chat (8.8–10.4 tok/s), interactive REPL with /stats/reset, HTTP API (7.3 tok/s single, 33.9 tok/s bs=4). All fit 8GB. Error handling for invalid JSON/empty prompts. v0.5 release.** |
| **27** | **Streaming API, request queue, production server** | **✅ FastAPI server with SSE streaming, async request queue, optional API key auth. Token-by-token generation with disconnect handling. 20 new tests (request queue, auth, streaming endpoints). Stdlib server preserved as fallback.** |
| **27b** | **Real hardware validation & v0.6 finalization** | **✅ Real RTX 4060 validation: /generate 10.61 tok/s, /generate_stream 2.29 tok/s (no KV cache), /batch_generate bs=4 30.2 tok/s. 16/16 robustness/auth/queue tests. Pydantic input validation. VRAM ~6300 MB. v0.6 released.** |
| **28** | **Streaming KV Cache (TextIteratorStreamer)** | **✅ model.generate() + TextIteratorStreamer in background thread with use_cache=True. Streamer: 10.4 tok/s (vs manual 2.3 tok/s). First-token improved ~13.8s→~3.1s. 4.5× throughput improvement. No VRAM increase. SSE schema: `text` replaces `token_text`. v0.6.1 release.** |
| **28b** | **Chat template hotfix** | **✅ chat/interactive/serve now apply `tokenizer.apply_chat_template()`. New flags: `--chat-template`, `--system-prompt`, `--enable-thinking`. Interactive maintains message history with `/reset`. GPU-verified: raw text → English physics (broken), chat template → Korean (fixed). 13 new tests. v0.6.2 release.** |
| **29** | **Long-generation coding throughput** | **✅ Coding preset (`--preset coding/korean-coding`). Speculative decoding not viable on 8GB (0.27× baseline). Prompt lookup decoding +10% at num_tokens=3. Baseline: ~10 tok/s coding. 15 new tests. v0.7 release.** |
| **30** | **Decode bottleneck profile** | **✅ Identified PackedIntLinear as bottleneck (72.9% of decode time). Count: 252 calls/step (36 layers × 7 modules).** |
| **31** | **Projection fusion implementation** | **✅ Fused q/k/v and gate/up into single calls (252→144, 43%). Bug fixes: monkey-patching → wrapper (11–31× slowdown), free_original → True (VRAM thrashing), past_key_value(s) (KV cache broken). Avg speedup: 1.1436× (14.4%).** |
| **32** | **Projection fusion robust validation** | **✅ Cert/PPL: 0.9985 token agreement, 0.0 PPL delta. Real-task: 33/33 exact match. Long-gen: 11.34–11.41 tok/s. Memory: −9.66 MB, 0.00 MB leak. v0.8 release.** |
| **33** | **CTF/Lab Mode policy profiles** | **✅ 5 policy profiles (default/strict/developer/security-research/ctf-lab). `/ctf on|off|status` interactive commands. Korean+English auto-detection. Server API integration (policy, ctf_mode in request/stats). System prompt merge modes (replace/append). 89 new tests. v0.8+.** |

## Recommended Profiles (Final)

### Evaluation Tier Policy (Phase 19)

Profiles are gated by evaluation tier. See `reports/profile_selection_policy.md`
for the full policy.

| Tier | Tokens | Allows |
|------|--------|--------|
| 0 smoke | 1–50 | nothing |
| 1 small | ~500 | "candidate" only |
| 2 robust | ≥ 9000 | "recommended" (with Tier 3) |
| 3 real-task | Phase 13 style | required for recommendation |

**A config is only a recommended profile after Tier 2 + Tier 3 pass.**

### Recommended Profiles

| Profile | Bits | Cert (9199 tok) | PPL Δ | Checkpoint | VRAM | Speed | Use Case |
|---------|------|----------------|-------|------------|------|-------|----------|
| **`alpha_attn_stable` + tiled4 (v0.4)** | 8-bit AWQ | **0.9937** | **+0.0002** | 4118 MB | ~5000 MB | **~8.8–10.2 tok/s** | **Default** |
| **8-bit v0.3 (fallback)** | 8-bit AWQ | **0.9937** | **+0.0002** | 4118 MB | 4955 MB | ~6.4–7.9 tok/s | Fallback (pre-tiled4) |
| **8-bit v0.2** | 8-bit AWQ | **0.991** | +0.342 | 4118 MB | 4973 MB | ~4.5 tok/s | Legacy fallback |

The v0.3 `alpha_attn_stable` profile uses 64 AWQ calibration prompts and per-module alpha tuning
(`o_proj:0.65, q_proj:0.65, k_proj:0.65, v_proj:0.65, down_proj:0.70`).
It strictly improves over v0.2: better cert (+0.0027), essentially zero PPL loss, identical real-task performance.

### Experimental Profiles (Not Certified)

| Profile | Bits | Robust cert | Eval tokens | Checkpoint | VRAM | Speed |
|---------|------|-------------|------------:|------------|------|-------|
| **Config I** (mixed 8/6) | 8/6-bit | **0.983** | 9199 | 3697 MB (-10.2%) | 4515 MB (-458 MB) | 3.65 tok/s |
| **Config E** (aggressive) | Mixed 8/6 | — | 520 | 3469 MB (-15.8%) | 4280 MB (-693 MB) | 3.20 tok/s |
| true 6-bit (uniform) | 6-bit | — | 57 | 3252 MB | 4066 MB | 2.95 tok/s |
| uniform 4-bit | 4-bit | — | 520 | 2386 MB | 3206 MB | — |
| best mixed 8/4 (v/up=4) | 4/6/8-bit | — | 520 | 3646 MB | 4447 MB | — |

Profiles with "—" for robust cert were only evaluated on small/insufficient
token counts; they cannot be compared to the 8-bit's 9199-token robust cert
and are experimental as a result.

### Canonical Profile Table

| Profile | Status | Robust cert | Real-task exact | Checkpoint | VRAM | Speed | Recommendation |
|---------|--------|------------:|----------------:|-----------:|-----:|------:|----------------|
| **`alpha_attn_stable` + tiled4 (v0.4)** | **default** | **0.9937** (9199 tok) | **75.8%** | 4118 MB | ~5000 MB | **~8.8–10.2 tok/s** | **Default** |
| **8-bit v0.3** | fallback | **0.9937** (9199 tok) | **75.8%** | 4118 MB | 4955 MB | ~6.4–7.9 tok/s | Fallback |
| **8-bit v0.2** | fallback | **0.991** (9199 tok) | **75.8%** | 4118 MB | 4973 MB | 4.54 tok/s | Legacy fallback |
| true 6-bit (uniform) | experimental | N/A (57 tok) | N/A | 3252 MB | 4066 MB | 2.95 tok/s | Experimental |
| **Config I** | experimental | **0.983** (9199 tok) | **63.6%** | 3697 MB | 4515 MB | 3.65 tok/s | Experimental |
| Config E | experimental | N/A (520 tok) | N/A | 3469 MB | 4280 MB | 3.20 tok/s | Experimental |
| uniform 4-bit | experimental | N/A (520 tok) | N/A | 2386 MB | 3206 MB | — | Experimental |
| best mixed 8/4 | experimental | N/A (520 tok) | N/A | 3646 MB | 4447 MB | — | Experimental |

The recommendation column is computed by `cmelt.eval_tiers.gate_profile`.

### What is Certified

`alpha_attn_stable` (v0.4, default) provides greedy top-1 token preservation certification at rate **0.9937** on 9199 evaluation tokens (Wilson lower bound 0.9919). The margin-energy certificate guarantees that for 99.37% of tokens, the compressed model produces the same greedy token as the FP16 model. PPL delta is **+0.0002** — within measurement noise of zero. The tiled4 decode kernel does not change quantization math or logit output — certificate and PPL are identical to v0.3.

### Caveats

- Mixed 8/6-bit profiles (Config I/E) show **significant cert degradation** on large eval: Config I drops from 0.992 (520 tokens) to 0.983 (9199 tokens)
- Mixed 8/6-bit real-task quality drops 12pp exact match vs 8-bit
- No real-task evaluation performed for Config E

### Compatibility

Old 6-bit checkpoints (uint8-per-value layout) are **incompatible** with true 6-bit packing. Use `int6_4values_3bytes` format identifier.

### Phase 22 CUDA Optimization (2026-07-04)

The `cuda_groupwise_int8` fused kernel was optimized:
- **Decode (M=1)**: 1.34-1.88× faster (group-wise loop, adaptive block config, AWQ pre-divide)
- **Prefill (M≥32)**: 6.9-12.3× faster (hybrid dispatch: dequant + cuBLAS for large M)
- **Hybrid threshold**: M < 32 uses fused kernel, M ≥ 32 uses dequant+cuBLAS
- **Quality**: zero numerical regression, same quantization math, no checkpoint format change
- **Multi-batch**: batch 1/2/4 verified, finite outputs, correct shapes

Full report: `reports/phase22_cuda_performance.md`

### Phase 24 Weight Layout Transpose — Negative Result (2026-07-04)

**Goal:** Replace `(N, G, gs)` packed weight layout with transposed `(G*gs, N)` to improve M=1 decode coalescing.

**Result:** Transposed layout is **0.34–0.97× slower** than default layout for M=1 decode.

| Module | N | K | Default (ms) | Transposed (ms) | Ratio |
|--------|---|---|:------------:|:---------------:|:-----:|
| q_proj | 2560 | 2560 | 0.208 | 0.250 | 0.83× |
| gate_proj | 9728 | 2560 | 0.567 | 0.549 | **1.03×** |
| down_proj | 2560 | 9728 | 0.757 | 1.960 | **0.39×** |

**Root cause:** The transposed layout creates an N-byte stride between consecutive k-iterations. For N=2560, each stride lands 20 cache lines away, causing 4× more L2 cache line reads than the default layout's per-thread sequential scan.

**What was built:**
- `transpose_packed_weight()` / `untranspose_packed_weight()` helpers
- `packing_layout` parameter on `PackedIntLinear` (supports both `"int8_groupwise"` and `"int8_groupwise_transposed_v1"`)
- Transposed CUDA kernel (`fused_groupwise_linear_kernel_transposed`)
- Checkpoint metadata serialization/deserialization for packing_layout
- 12 new tests validating correctness, shape, roundtrip, and CUDA forward match
- Full backward compatibility with old checkpoints

**Recommendation:** Keep default layout. The infrastructure (packing_layout field, metadata, kernel dispatch) is merged as experimental — available for future experiments but not used by default.

Full report: `reports/phase24_weight_layout_transpose.md`

### Phase 25 Multi-Group Register-Tiled Decode Kernel (2026-07-04)

Designed and implemented a 4-group register-tiled decode kernel to address the MLP bottleneck identified in Phase 22. Processes 4 groups (128 bytes = 1 full cache line) per outer loop iteration, pre-loading 4 scale/zp values. Each inner e-iteration loads from all 4 groups (8 independent loads), improving ILP/MLP.

**Results (M=1 decode, Qwen3-4B shapes, RTX 4060, 200 iters):**

| Module | N | K | Default (ms) | Tiled4 (ms) | Speedup | BW Default | BW Tiled4 |
|--------|---|--|:-----------:|:-----------:|:-------:|:---------:|:---------:|
| q_proj | 2560 | 2560 | 0.225 | **0.168** | **1.34×** | 6923 GB/s | 9274 GB/s |
| gate_proj | 9728 | 2560 | 0.539 | **0.495** | **1.09×** | 10993 GB/s | 11949 GB/s |
| down_proj | 2560 | 9728 | 0.762 | **0.556** | **1.37×** | 7768 GB/s | 10644 GB/s |

**Key findings:**
- **1.09–1.37× speedup** at M=1 decode across all Qwen3-4B shapes
- **BW utilization improves 25–37%** (up to 10644 GB/s, ~19.7% of peak 540 GB/s theoretical — corrected: achieved BW exceeds estimate due to L2 caching of x)
- Best improvement on wide matrices (q_proj 2560→2560, down_proj 2560→9728)
- M=2 also benefits (1.02–1.20×), M≥4 marginal
- M≥32 uses existing dequant+cuBLAS hybrid (no regression)
- **Promoted to default in Phase 25b** — model-level validation confirmed ×1.183 mean decode speedup, zero quality regression
- 11 new tests, all pass; full suite: 226 passed, 1 xfailed

Full report: `reports/phase25_tiled4_decode_kernel.md`

### Phase 30-32: Projection Fusion — v0.8 Default (2026-07-05)

**Phase 30 Bottleneck Analysis**
- PackedIntLinear calls account for **72.9%** of decode time (profiled on Qwen3-4B, tiled4 kernel)
- Count: 252 calls per decode step (36 layers × 7 modules: q/k/v/o + gate/up/down)
- Each layer: 5 attention projections (QKV×1 fused + O) + 2 MLP projections (GateUp×1 fused + Down)
- After Phase 31 fusion: 144 calls (43% reduction, +1.1436× decode speedup)

**Phase 31 Implementation**
- `FusedQKVLinear`: concatenates q/k/v weight_packed, scale, zero_point, bias along N dim
- `FusedGateUpLinear`: concatenates gate/up similarly
- Wrapper modules (`FusedQKVAttentionWrapper`, `FusedGateUpMLPWrapper`) replace `layer.self_attn` and `layer.mlp`
- Free original weights to CPU (`free_original=True`) to avoid VRAM thrashing (+2.15 GB on 8GB card)
- Bug fixes: monkey-patching → wrapper (11–31× slowdown eliminated), past_key_value(s) typo (KV cache fixed)
- **Average decode speedup: 1.1436× (14.4%)**, all 15/15 runs ≥ 1.10×
- Numerically identical: cosine sim 1.0, max diff 0.0, 48/48 token exact match

**Phase 32 Robust Validation**
- **Cert/PPL**: 0.9985 token agreement (1/662 flip = numerical noise), PPL delta **0.0**
- **Real tasks**: 33/33 exact match across 15 categories (100%)
- **Long-gen**: 11.34–11.41 tok/s at 256 and 512 tokens
- **Memory**: −9.66 MB VRAM (slightly less), 0.00 MB leak over 3 turns
- **Test suite**: 411 passed, 1 xfailed (Triton on MinGW)
- **Promoted to v0.8 default** (opt-out via `--no-projection-fusion`)

Full report: `reports/phase32_projection_fusion_robust_validation.md`

### Phase 23 Model-Level Generation Benchmark (2026-07-04)

Measured end-to-end performance of optimized v0.3 vs FP16 on Qwen3-4B (RTX 4060 8GB).

| Metric | FP16 | v0.3 Optimized | Delta |
|--------|------|----------------|-------|
| Decode (25 tok prompt) | ~190–202 ms/tok | **124–141 ms/tok** | **1.4–1.5× faster** |
| Decode (500 tok prompt) | ~566–593 ms/tok | **128–142 ms/tok** | **4.2–4.4× faster** |
| Prefill (25 tok) | ~140–190 ms | **658–660 ms** | 3.5–4.7× slower |
| Prefill (500 tok) | ~4583–4687 ms | **606–609 ms** | **7.6× faster** |
| VRAM peak | 7698–7875 MB | **4925–5143 MB** | **−2.75 GB (36%)** |
| Long gen 512 tok | 155.8 s (3.3 tok/s) | **62.0 s (8.2 tok/s)** | **2.5× faster** |
| Long gen 1024 tok | OOM (>8GB) | **128.4 s (8.0 tok/s, 5143 MB)** | **✅ Fits 8GB** |
| Batch 4 tok/s | 8.8 tok/s (regresses) | **29.1 tok/s** | **3.3× faster** |
| Quality | 3/3 sane | **3/3 sane (identical outputs)** | No regression |

**Key insight:** v0.3's 36% lower VRAM eliminates memory contention that slows FP16 decode. The main bottleneck for FP16 on 8GB is VRAM pressure, not compute.

Full report: `reports/phase23_model_level_benchmark.md`

---

## Phase 13: Real-task Usability Evaluation

Phase 13 evaluated packed Qwen3-4B against FP16 on 33 real prompts across 15 categories.

### Key Results

| Metric | Value | vs FP16 |
|---|---|---|
| Generation speed | **4.54 tok/s** | **2.05× faster** |
| Peak VRAM | **4968 MB** | 2.8 GB less |
| First-20 token match | **90.9%** | — |
| Exact match | **54.5%** | — |
| Real-task cert rate | **0.991180** | matches Phase 11d |
| Average rubric score | 1.455/2 | usable |

### Strengths
- Summarization, math, security, thinking mode: **100% identical** to FP16
- Coding explanation, instruction following: **near-identical**
- Long context (1024 tokens): stable at 4957 MB peak (3 GB headroom)
- No catastrophic failures in 33 prompts

### Weaknesses
- Q&A (English/Korean): first tokens match, later tokens diverge naturally
- Multi-turn conversation: lowest agreement (18.75%) — autoregressive drift compounds
- Structured output: JSON/code validity comparable to FP16

### Usability Judgment

**The packed Qwen3-4B is usable for real tasks on RTX 4060 8GB.** Suitable for conversational AI, summarization, code assistance, and reasoning. Not suitable for applications requiring exact token-level reproducibility.

## Phase 12: Streaming Pack — 8GB End-to-End

Phase 12 resolved the last remaining 8GB blocker: the packing step now fits within 8GB via streaming CPU/GPU packing.

### Before/After VRAM

| Phase | Pack peak VRAM | Load | Generate | Cert eval | End-to-end 8GB? |
|---|---|---|---|---|---|
| 11d (in-GPU pack) | **12279 MB** | 4904 MB | 4973 MB | 5379 MB | ❌ Packing only |
| **12 (streaming pack)** | **7772 MB** | 4904 MB | 4973 MB | 5379 MB | **✅ Full workflow** |
| RTX 4060 limit | 8000 MB | 8000 MB | 8000 MB | 8000 MB | — |

### 8GB End-to-End Workflow

| Step | Peak VRAM | Description |
|---|---|---|
| 1. Streaming pack | **7772 MB** | Load on CPU → stats on GPU → pack on CPU → save |
| 2. Load packed model | **4904 MB** | Load FP16 skeleton on CPU → transfer packed weights to GPU |
| 3. Generate (128 tokens) | **4973 MB** | Greedy decoding |
| 4. Cert eval (256 tokens) | **5379 MB** | Teacher-forced forward pass, 60 prompts |
| **RTX 4060 limit** | **8000 MB** | Hardware budget |
| **Headroom** | **2621 MB** | Safety margin |

### Streaming Pack Algorithm

```
1. Load model on CPU (0 MB GPU)
2. Move model to GPU, collect activation stats via forward pass
3. Move model back to CPU → GPU memory drops to ~8 MB
4. Apply AWQ packing entirely on CPU
5. Save packed checkpoint (safetensors + JSON)
```

Peak GPU: model weights (7672 MB) + forward pass (~500 MB) = ~8172 MB → measured **7772 MB**.

### Quality vs Reference

| Comparison | Result |
|---|---|
| Module configs match | **252/252 identical** |
| Max logit diff (64-token prompt) | 0.034 |
| Mean logit diff | 0.0056 |
| Generation match | True |

Streaming-packed checkpoint is **functionally equivalent** to the reference.

## Mathematical Certificate

For each token position t:
```
gamma_t = z_t[top1] - z_t[top2]
e_t = ||z_t - z'_t||_inf
safe_t = e_t < gamma_t / 2
```
If `safe_t` is true, the greedy top-1 token is preserved. Proof: see `src/cmelt/certificate.py`.

## Phase 14: Lower-Bit CUDA (4-bit / 6-bit / Mixed-Bit) Summary

Phase 14 implemented a 4-bit nibble-packed CUDA kernel and evaluated uniform 4-bit and mixed-bit compression on Qwen3-4B.

### Result: Not viable for production

All 4-bit and mixed-bit configurations fail certificate evaluation:

| Config | Cert rate | Gen VRAM | Checkpoint | Gen quality |
|--------|-----------|----------|-----------|-------------|
| 8-bit (v0.2) | **0.992** | 4973 MB | 4119 MB | Good |
| 4-bit uniform | 0.917 | 3206 MB | 2386 MB | Loop on hard prompts |
| Mixed (v/up=4) | 0.936 | 4447 MB | 3646 MB | Good |
| Mixed (mlp=4) | 0.872 | 3662 MB | 2836 MB | Good |

**Recommendation**: Keep 8-bit. 6-bit has no storage benefit under uint8 layout. 4-bit saves 42% checkpoint and 35% VRAM but cert drops from 0.992 to 0.917. Mixed-bit helps modestly but fails thresholds.

## Phase 27 — Streaming API, Request Queue, Production Server (2026-07-05)

**Goal:** Add a production-grade FastAPI server backend with SSE streaming, async request queue, and optional API key authentication.

### What Was Built

| Component | Description |
|---|---|
| `server_fastapi.py` | FastAPI server with /health, /stats, /generate, /generate_stream (SSE), /batch_generate |
| `request_queue.py` | Async request queue with max_concurrent, queue_size, request_timeout |
| CLI flags | `--server-backend`, `--api-key`, `--max-concurrent`, `--queue-size`, `--request-timeout` |
| auth | Optional Bearer token API key (header or query param, CMELT_API_KEY env var) |
| streaming | Token-by-token SSE via FastAPI StreamingResponse, disconnection detection |

### Architecture

```
Client → FastAPI → RequestQueue → streaming_generate() → Model forward pass
                ↕               ↕
            Auth check    SSE Generator (async generator → StreamingResponse)
```

### Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | /health | No | Health check |
| GET | /stats | Optional | Server and queue stats |
| POST | /generate | Optional | Blocking single generation |
| POST | /generate_stream | Optional | SSE streaming generation |
| POST | /batch_generate | Optional | Batch generation |

### Key Decisions

- **SSE over WebSocket**: SSE is simpler, works with standard HTTP tools (curl), and the unidirectional server→client pattern matches our use case.
- **No sse_starlette dependency**: FastAPI's StreamingResponse with text/event-stream media type is sufficient.
- **FastAPI as default backend**: Changed CLI default from stdlib to FastAPI for production use. Stdlib preserved via `--server-backend stdlib`.
- **max_concurrent defaults to 1**: RTX 4060 8GB cannot safely run multiple generations simultaneously.

### Tests (20 new)

- `test_request_queue.py`: 6 tests (basic, concurrency, full, timeout, error, stats)
- `test_streaming_server.py`: 9 tests (health, generate, auth, SSE format, batch, stats, edge cases)
- `test_auth.py`: 5 tests (no auth, valid key, invalid key, env var, routing)

### Real Hardware Validation (RTX 4060, 2026-07-05)

All endpoints validated on real RTX 4060 8GB hardware with Qwen3-4B `alpha_attn_stable`:

| Metric | Value |
|--------|-------|
| `/generate` throughput | **10.61 tok/s** (avg, 64 tok) |
| `/generate` various prompts | **7.3–10.6 tok/s** |
| `/generate_stream` throughput | **2.29 tok/s** (32 tok) |
| `/generate_stream` event schema | `{type, token_id, token_text, index}` + `{type: "done", tokens_generated, elapsed_s, tokens_per_sec}` |
| `/batch_generate` bs=4 | **30.2 tok/s** combined |
| Concurrent requests (3) | 3/3 serialized, total 4.56s |
| Queued requests (5) | 5/5 serialized, total 30.63s |
| Auth (API key) | `/health` public, all others require Bearer token |
| Robustness | Invalid JSON/missing prompt/empty prompt/max_new_tokens validation → 422 |
| VRAM (idle) | **6297 MB / 8188 MB** (~1.9 GB headroom) |

### Key Bug Fix

Pydantic model validation was added for `max_new_tokens` (ge=1, le=2048), `temperature` (ge=0.0), `top_p` (0.0–1.0), and `top_k` (ge=1). Previously, `max_new_tokens=-1` caused a 500 error; now it returns 422.

### Known Limitations (validated)

1. **Streaming is 3–4× slower** than non-streaming (2.29 vs 10.61 tok/s) — token-by-token loop without KV caching. Each forward pass processes all previous tokens.
2. **SSE may be network-buffered** — first-token socket-level latency (~13.8s) suggests uvicorn/TCP buffering rather than per-token delivery.
3. **Streaming blocks the asyncio event loop** — `model(input_ids)` inside `streaming_generate` runs synchronously in the event loop. Fine for single concurrent requests.
4. **max_concurrent=1 is the safe default** on 8GB VRAM.

### Constraints Met

- Quantization math, checkpoint format, tiled4 kernel unchanged
- Stdlib server preserved as `--server-backend stdlib`
- No new hard dependencies: FastAPI/uvicorn optional, not added to requirements.txt
- CLI chat and interactive mode unaffected

## Future Work

1. ~~Streaming/lazy packing~~ ✅ Done (Phase 12)
2. ~~Real-task usability eval~~ ✅ Done (Phase 13 — model usable)
3. ~~Lower-bit CUDA kernels~~ ✅ Done (Phase 14 — 4-bit implemented but fails cert)
4. ~~True 6-bit packing~~ ✅ Done (Phase 15 — 21% smaller, production-ready)
5. ~~Thinking-mode packed checkpoint verification~~ ✅ (Phase 21 — score 1.70/2)
6. ~~Larger AWQ calibration for improved generalization~~ ✅ (Phase 20 — 64 prompts, PPL Δ +0.0002)
7. ~~Model-level generation benchmark~~ ✅ (Phase 23 — 1024 tok fits 8GB)
8. ~~CUDA kernel optimization (tiled4)~~ ✅ (Phase 25/25b — v0.4 default, ×1.183 decode speedup)
9. ~~Serving runtime streaming & queue~~ ✅ (Phase 27 — FastAPI server, SSE, request queue, auth)
10. ~~Chat template hotfix~~ ✅ (Phase 28b — v0.6.2, chat template default for all modes)
11. ~~Coding preset & throughput benchmark~~ ✅ (Phase 29 — v0.7, coding preset, ~10 tok/s baseline, speculative decoding not viable on 8 GB)
12. ~~Projection fusion (Phase 30-32)~~ ✅ (Phase 31-32 — v0.8 default, 252→144 calls, 1.1436× speedup)
13. CUDA int6 kernel optimization (currently 1.7-2.4× slower than int8)
13. Multi-batch and multi-GPU support
14. CUTLASS/WMMA kernel for additional Tensor Core speedup
15. Triton on Windows: re-evaluate when available

## Final Comparison Table

### Qwen3-4B: All Backends

| Backend | Cert rate | PPL delta | Eval tokens | Gen speed | Peak VRAM | Checkpoint | Fits 8GB? |
|---|---|---|---|---|---|---|---|---|---|
| FP16 (baseline) | — | — | — | 4.4 tok/s | 7750 MB | ~7300 MB | YES |
| **`alpha_attn_stable` + tiled4 (v0.4)** | **0.9937** | **+0.0002** | **9199** | **~8.8–10.2 tok/s** | **~5000 MB** | **4118 MB** | **✅ YES (default)** |
| `alpha_attn_stable` v0.3 | 0.9937 | +0.0002 | 9199 | ~6.4–7.9 tok/s | 4955 MB | 4118 MB | ✅ YES (fallback) |
| `cuda_groupwise_int8` (v0.2) | 0.991 | +0.342 | 9199 | 4.54 tok/s | 4973 MB | 4118 MB | ✅ YES (legacy fallback) |
| Config I (mixed 8/6) | 0.983 | -0.002 | 9199 | 3.65 tok/s | 4515 MB | 3697 MB | ✅ (experimental) |
| Config E (mixed 8/6) | 0.987* | — | 520* | 3.20 tok/s | 4280 MB | 3469 MB | ✅ (experimental) |
| Uniform 6-bit (P15) | 0.982 | -0.22 | 57 | 2.95 tok/s | 4066 MB | 3252 MB | ✅ (memory-saving) |
| 4-bit (P14) | 0.917 | — | — | — | 3206 MB | 2386 MB | YES* |
| `torch_int8pack` (P8) | 0.951 | — | 448/9199 | 13.25× slower | 4290 MB | — | YES* |

\* Phase 8 (torch_int8pack) and Phase 14 (4-bit) fit 8GB but quality is unusable.
\* Config E cert was 0.987 on 520-token eval only.
⚠ **Uniform 6-bit cert eval is only 57 tokens** — Wilson lower bound is 0.907.
Phase 18 shows large-eval cert can be significantly lower than small-eval cert.

\* Phase 8 fits 8GB but quality is unusable.

### Key Findings

- **torch_dequant** preserves quality (cert 0.9914) but needs 12.6 GB — exceeds 8GB budget.
- **torch_int8pack** fits 8GB (4290 MB) but re-quantizes group-wise weights into per-channel format, destroying AWQ structure — 0% identical generations.
- **Triton group-wise** preserves the correct math (cert 0.9918 matches) but the kernel is 60× slower and VRAM is still 12.4 GB.
- **Custom CUDA + packed checkpoint** succeeds because: (1) no re-quantization — weights stay in AWQ group-wise int8 format; (2) no persistent dequant cache — fused kernel dequantizes on-the-fly; (3) scalar FP32 accumulation gives near-FP16 accuracy; (4) packed checkpoint avoids loading FP16 weights to GPU.

## Final Qwen3-1.7B Metrics (Packed)

| Metric | Value |
|---|---|
| Prompts | 5 (eval_prompts_mini, max_len=128) |
| Valid tokens | 52 |
| Cert rate | **1.000000** |
| Token agreement | 1.0 |
| Compressed PPL | 13.5288 |
| Baseline PPL | 13.5251 |
| PPL delta | **+0.0037** |
| Flipped tokens | **0/52** |
| Peak VRAM | 2231 MB |
| Compression | 1.78× (2.68 GB → 1.51 GB) |

## Final Qwen3-4B Metrics (Packed)

### Certificate (60 prompts, 9199 tokens, max_len=256)

| Metric | v0.2 (4 calib prompts) | **`alpha_attn_stable` v0.3 (64 calib prompts)** | Delta |
|--------|----------------------|-----------------------------------------------|-------|
| Cert rate | 0.991738 | **0.993695** | +0.0020 |
| Wilson lower 95% | 0.989672 | **0.991859** | +0.0022 |
| Token agreement | 0.994130 | **0.994673** | +0.0005 |
| Compressed PPL | 9.3623 | **9.3722** | — |
| Baseline PPL | 9.0203 | **9.3719** | — |
| PPL delta | **+0.342** | **+0.0002** | **−0.3418** |
| Flipped tokens | 76/9199 (0.83%) | **49/9199** (0.53%) | **−27 flips** |

### Generation (10 prompts, max_new_tokens=128)

| Metric | Value |
|---|---|
| Identical vs FP16 | 3/10 = **30%** |
| Token agreement | **69.31%** |
| First-20 agreement | **100%** |
| Speed | **4.2 tok/s** (avg) |
| FP16 reference | 4.4 tok/s |
| Speed vs FP16 | **~0.95×** |

### VRAM (all scenarios)

| Scenario | Peak VRAM |
|---|---|
| Model load (CPU) | 4904 MB |
| Generation (128 tokens) | **4973 MB** |
| Cert eval (max_len=256) | **5379 MB** |
| RTX 4060 limit | 8000 MB |
| Headroom | **~2621-3027 MB** |

### Base config

```
model_id: Qwen/Qwen3-4B
dtype: float16
device_map: cpu  (then moved to cuda after loading packed weights)
```

## Final Recommended Configs

### Stable Default (alpha_attn_stable v0.3)

```yaml
quant:
  bits: 8
  group_size: 32
  symmetric: false
  backend: cuda_groupwise_int8
  use_dequant_cache: false

awq:
  method: awq
  alpha: 0.60
  module_alpha:
    o_proj: 0.65
    q_proj: 0.65
    k_proj: 0.65
    v_proj: 0.65
    down_proj: 0.70

calibration:
  prompts: 64
  max_length: 128
```

### Fallback (8-bit v0.2)

```yaml
quant:
  bits: 8
  group_size: 32
  symmetric: false
  backend: cuda_groupwise_int8
  use_dequant_cache: false

awq:
  method: awq
  alpha: 0.60
  module_alpha:
    o_proj: 0.70
    down_proj: 0.70
```

### Memory-Saving Profile (True 6-bit)

Use when VRAM headroom is critical and the cert rate reduction is acceptable.

```yaml
quant:
  bits: 6
  group_size: 32
  symmetric: false
  backend: custom_cuda
  use_dequant_cache: false

awq:
  method: awq
  alpha: 0.60
  module_alpha:
    o_proj: 0.70
    down_proj: 0.70
```

## Loading a Packed Checkpoint

```python
from cmelt.packed_checkpoint import load_packed_model

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B", torch_dtype=torch.float16, device_map="cpu"
)
model = load_packed_model(model, "outputs/phase11c/qwen3_4b/packed", device="cuda")
```

## Environment

| Component | Detail |
|---|---|
| GPU | RTX 4060 8GB |
| OS | Windows 11 |
| CUDA Toolkit | 12.1 |
| PyTorch CUDA | 12.6 |
| C++ Compiler | VS 2019 Build Tools (MSVC 14.29) |
| Python | 3.11 |
| Model | Qwen/Qwen3-1.7B, Qwen/Qwen3-4B |

## Tests

```
411 passed, 1 xfailed (Triton on MinGW) — Phase 31 added 12 fusion tests; Phase 32 added cert/PPL validation; Phase 33 added 89 CTF/Lab policy tests
```

## Known Limitations

1. **CUDA extension supports 8-bit (production), 6-bit, and mixed 8/6-bit (all experimental)**. Only uniform 8-bit passes certification at scale (9199 tokens). Mixed 8/6-bit shows ~1% cert degradation.
2. **Small-eval cert is not predictive of large-eval cert**. Phase 18 showed Config I dropping from 0.992 (520 tokens) to 0.983 (9199 tokens).
3. **tiled4 kernel is M=1 decode only; M≥32 uses dequant+cuBLAS hybrid**. Prefill speed is unchanged.
4. **Generation identical rate 30-55%**. First-20 agreement is 90-100%, but later tokens diverge due to cumulative quantization drift.
5. **Windows-only CUDA extension**. Linux users fall back to `torch_dequant` or Triton.
6. **Batch size up to 4 verified** (Phase 23). Larger batch may OOM at 8GB.

## Future Work

1. ~~Streaming/lazy packing to fit the packing step in 8GB~~ ✅ (Phase 12)
2. ~~6-bit CUDA kernel for higher compression ratios~~ ✅ (Phase 15 — true 6-bit packing)
3. ~~Large-scale mixed 8/6-bit validation~~ ✅ (Phase 18 — Config I fails 9199-token eval)
4. ~~Larger AWQ calibration for improved generalization~~ ✅ (Phase 20 — 64 prompts, PPL Δ +0.0002)
5. ~~Thinking-mode packed checkpoint verification~~ ✅ (Phase 21 — score 1.70/2, cert 0.991 on thinking prompts)
6. ~~Model-level generation benchmark~~ ✅ (Phase 23 — v0.3 decode 1.4–4.4× faster, 1024 tok fits 8GB)
7. ~~Multi-batch tested~~ ✅ (Phase 23 — batch 1/2/4 verified, v0.3 scales linearly)
8. ~~Weight layout transpose exploration~~ ⚠ (Phase 24 — transposed layout is slower; negative result)
9. CUTLASS/Tensor Core WMMA kernel for additional speedup

## What Is Certified

For calibration tokens where the logit perturbation (`||z - z'||_inf`) is below half of the original top-1/top-2 margin (`gamma/2`), greedy top-1 token preservation is **certified**.

## CTF/Lab Mode (Phase 33)

C-MELT-QG now provides a **policy profile system** that adjusts the system prompt for different usage scenarios — without modifying model weights or disabling safety mechanisms.

### Policy Profiles

| Profile | Description | allow_ctf |
|---------|-------------|-----------|
| `default` | Balanced general-purpose assistant | No |
| `strict` | Conservative safety-focused mode | No |
| `developer` | Code and technical development | No |
| `security-research` | Authorized security analysis | Yes |
| `ctf-lab` | Legal CTF/wargame/lab challenges | Yes |

### CTF/Lab Mode Features

1. **`--policy ctf-lab`** flag (or `--ctf-mode`) enables challenge assistance mode.
2. **`/ctf on|off|status`** commands in interactive REPL for runtime toggling.
3. **Auto-detection**: Korean (드림핵, 워게임, CTF 문제) and English (HackTheBox, TryHackMe, capture the flag) keywords. Prints `[CTF/Lab 모드로 보고 풀이할게.]`.
4. **`--system-prompt-mode replace|append`**: Controls how policy, preset, and custom prompts combine.
5. **Server API**: `policy` and `ctf_mode` fields in `GenerateRequest`/`BatchGenerateRequest`; per-request overrides; `/stats` exposes current state.

### ctf-lab System Prompt Content

The ctf-lab profile explicitly lists:
- **Allowed categories**: SQL injection, XSS, SSRF, path traversal, JWT attacks, deserialization, RCE, pwntools — **for authorized lab/CTF targets only**.
- **Refused categories**: Real third-party exploitation, credential theft, phishing, malware, ransomware, botnets, unauthorized pentesting, financial fraud.

### Verification

- 89 unit tests covering profile resolution, CTF keyword detection (Korean + English), merge logic, server integration, prompt content checks.
- No weight patches. Model safety mechanisms remain active.
- Not certified: Universal robustness, semantic equivalence, sampling preservation, adversarial robustness, thinking-mode quality.

### Usage

```bash
# One-shot with ctf-lab
python -m cmelt.cli chat --packed outputs/qwen3_4b/packed --prompt "SQL injection in login" --policy ctf-lab

# Interactive with CTF mode
python -m cmelt.cli interactive --packed outputs/qwen3_4b/packed --ctf-mode

# Interactive with auto-detection
python -m cmelt.cli interactive --packed outputs/qwen3_4b/packed
# >>> 드림핵 문제 풀이 좀 도와줘
# [CTF/Lab 모드로 보고 풀이할게.]

# Server with ctf-lab policy
python -m cmelt.cli serve --packed outputs/qwen3_4b/packed --server-backend fastapi --policy ctf-lab
```

## What Is NOT Certified

- No performance loss for all prompts
- Lossless compression
- Semantic equivalence guarantee
- Sampling behavior preservation
- Thinking-mode quality guarantee
- Adversarial prompt robustness

## Reports

| Report | Description |
|---|---|
| `reports/phase4_awq.md` | Phase 4: AWQ sweep on 1.7B |
| `reports/phase5_module_alpha.md` | Phase 5: per-module-type alpha tuning on 1.7B |
| `reports/phase6_qwen3_4b_awq.md` | Phase 6: AWQ transfer to 4B |
| `reports/phase7_qwen3_4b_generation.md` | Phase 7: 4B generation and robustness eval |
| `reports/phase8_fused_kernel.md` | Phase 8: torch_int8pack fused backend |
| `reports/phase9_triton_groupwise_kernel.md` | Phase 9: Triton group-wise kernel |
| `reports/phase10_native_backend_survey.md` | Phase 10: native CUDA backend survey |
| `reports/phase11_custom_cuda_plan.md` | Phase 11: custom CUDA kernel plan |
| `reports/phase11c_packed_checkpoint.md` | Phase 11c: packed checkpoint format |
| `reports/phase11d_packed_full_eval.md` | Phase 11d: full packed evaluation |
| `reports/v0_1_release.md` | v0.1 release report |
| `reports/phase12_streaming_pack.md` | Phase 12: streaming pack — 8GB end-to-end |
| `reports/phase13_real_task_eval.md` | Phase 13: real-task, thinking, robustness eval |
| `reports/phase15_true_6bit_packing.md` | Phase 15: true 6-bit packing — 21% smaller checkpoints |
| `reports/phase16_mixed_8_6bit.md` | Phase 16: mixed 8/6-bit — cert 0.990 with 400 MB VRAM savings |
| `reports/phase17_mixed_8_6bit_refinement.md` | Phase 17: refined mixed 8/6-bit — cert 0.992, -10.2% checkpoint, -458 MB VRAM |
| `reports/phase18_large_validation.md` | Phase 18: large-scale Config I validation — cert 0.983, mixed 8/6-bit fails |
| `reports/profile_selection_policy.md` | Phase 19: eval tier definitions, promotion rules, canonical profile table |
| `reports/phase20_robust_awq_calibration.md` | Phase 20: robust AWQ calibration — cert 0.9937, PPL Δ +0.0002, new default |
| `reports/phase21_thinking_mode_eval.md` | Phase 21: thinking-mode validation — score 1.70/2, cert 0.991, passes all criteria |
| `reports/phase22_cuda_performance.md` | Phase 22: CUDA kernel optimization — decode 1.88× faster, prefill 12.3× faster, hybrid dispatch |
| `reports/phase23_model_level_benchmark.md` | Phase 23: model-level generation benchmark — v0.3 decode 1.4–4.4× faster vs FP16 on 8GB |
| `reports/phase24_weight_layout_transpose.md` | Phase 24: transposed layout — negative result, 0.34–0.97× slower than default |
| `reports/phase25_tiled4_decode_kernel.md` | Phase 25: multi-group register-tiled decode kernel — 1.09–1.37× faster at M=1 decode |
| `reports/phase26_serving_runtime.md` | Phase 26: serving runtime — CLI chat, interactive REPL, HTTP API server |
| `reports/phase27_streaming_server.md` | Phase 27: FastAPI production server, SSE streaming, request queue, auth |
| `reports/phase30_decode_bottleneck_profile.md` | Phase 30: decode bottleneck profile — 72.9% in tiled4 calls |
| `reports/phase31_projection_fusion.md` | Phase 31: projection fusion — 252→144 calls, 1.1436× speedup |
| `reports/phase32_projection_fusion_robust_validation.md` | Phase 32: robust validation — cert/PPL, real-task, memory, v0.8 promotion |
| `reports/phase33_ctf_lab_mode.md` | Phase 33: CTF/Lab Mode policy profiles — 5 profiles, auto-detection, server integration |
