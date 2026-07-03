# C-MELT-QG Phase 8: Fused Kernel Backends — torch_int8pack

## Objective

Eliminate the 7.7 GB persistent dequant cache from `torch_dequant` backend by implementing fused/int8pack matmul backends. Target: fit Qwen3-4B AWQ within 8 GB VRAM.

## Backend Architecture

Three backends implemented in `PackedIntLinear`:

### `torch_dequant` (default)
- Dequantizes group-wise int8 weights to FP16 on first forward.
- Caches the FP16 weight if `use_dequant_cache=True`.
- Forward: `F.linear(x, dequantized_weight, bias)`.
- **VRAM**: FP16 model (7.67 GB) + dequant cache (7.67 GB) = 12.6 GB peak.
- **Speed**: Fastest overall — FP16 matmul is well optimized.

### `torch_int8pack` (new)
- Converts AWQ-scaled FP16 weight directly to per-channel int8.
- Stores: `_weight_int8pack` (int8, `out_features x in_features`) + `_scale_int8pack` (fp16, `out_features`).
- Original group-wise packed weights freed after conversion.
- Forward: `torch._weight_int8pack_mm(x, w_int8, scale) + bias`.
- **VRAM**: int8 weight (~3.84 GB) + scales/overhead (~0.4 GB) = **4.2 GB allocated, 4.3 GB peak during generation**.
- **Speed**: 2-18x slower than `F.linear` for individual matmuls; **13.25× slower end-to-end generation** due to 280 calls per step (7 modules × 40 layers × 0.86s/token).

### `triton_int8` (Linux only)
- Triton kernel implementing fused dequant + matmul.
- No dequant cache, no intermediate FP16 materialization.
- **Blocked on Windows**: MinGW gcc `\\?\` long-path issue.

## Benchmark Results (micro-benchmarks)

| Shape | BS | FP16 (ms) | Cache (ms) | NoCache (ms) | Int8PackedMM (ms) |
|---|---|---|---|---|---|
| 9728x2560 | 1 | 0.207 | 0.482 | 2.98 | 0.468 |
| 9728x2560 | 4 | 0.215 | — | — | — |
| 9728x2560 | 150 | — | 15.10 | 27.56 | 1.984 |
| 2560x2560 | 1 | 0.039 | 0.092 | 1.07 | 0.256 |
| 2560x2560 | 150 | — | — | — | 1.108 |
| 2560x9728 | 1 | 0.202 | 0.383 | 1.47 | 0.833 |

## Qwen3-4B AWQ E Certificate/PPL Results

| Metric | Phase 7 (torch_dequant) | Phase 8 (torch_int8pack) | Change |
|---|---|---|---|
| Cert rate | 0.991412 | 0.951299 | -4.0% |
| Wilson lower 95% | — | 0.946709 | — |
| Token agreement | 0.993586 | 0.951951 | -4.2% |
| Baseline PPL | 9.0203 | 11.8412* | — |
| Compressed PPL | 9.3712 | 9.5044 | — |
| PPL delta | +0.350862 | -2.336825 | artifact |
| Flipped tokens | 79/9199 (0.86%) | 448/9199 (4.87%) | 5.7× more |
| Valid tokens | 9199 | 9199 | — |
| Peak VRAM (forward) | 12603 MB | **4246 MB** | -66% |
| Memory ratio vs FP16 | 0.42× | **0.55×** | +31% |
| Modules replaced | 252 | 252 | — |

*Baseline PPL differs due to different calibration prompt selection. Phase 7 baseline was 9.02 (no short prompts in first 40). Phase 8 baseline includes short prompts that inflate PPL.

### Generation Comparison (10 Prompts, 64 Tokens, Greedy Decode)

| Metric | FP16 (baseline) | torch_dequant (Phase 7) | torch_int8pack (Phase 8) |
|---|---|---|---|
| Identical rate (vs FP16) | — | 70.0% | **0.0%** |
| Token agreement | — | 81.73% | **22.75%** |
| First-20 agreement | — | 92.50% | **41.50%** |
| Speed ratio vs FP16 | 1.0× | 1.55× | **13.25×** |
| Peak VRAM | 7738 MB | 12045 MB | **4290 MB** |
| Average output length | 64 | 64 | 64 |

**Generation quality collapse**: 0% identical outputs and 22.75% token agreement represent catastrophic quality loss. The per-channel re-quantization error (4.87% of tokens flipped during forward) compounds autoregressively — each flipped token alters the context for subsequent tokens, causing increasingly divergent generation paths.

**Root cause**: AWQ group-wise int8 has 80 scales per output channel (gs=32 for 2560 features). Per-channel int8 has 1 scale per output channel. The 80× precision reduction destroys the AWQ scaling benefit, and the error accumulates during autoregressive decoding.

## VRAM Analysis

| Component | Phase 7 (dequant cache) | Phase 8 (torch_int8pack) |
|---|---|---|
| FP16 model (loaded) | 7678 MB | 7678 MB |
| Group-wise packed weights | 3840 MB | 0 MB (freed) |
| Dequant cache (FP16) | 7680 MB | 0 MB (not created) |
| Per-channel int8 weight | — | 3840 MB |
| Scales + overhead | ~200 MB | ~400 MB |
| **Total (during forward)** | **12603 MB** | **4246 MB** |
| **8 GB target** | **EXCEEDED** | **MET (3.7 GB headroom)** |

## Quality Regression Analysis

The per-channel int8 quantization introduces systematic error because:
- Group-wise int8 (128 levels × 80 groups/output channel) captures fine-grained weight variation.
- Per-channel int8 (127 levels × 1 scale/output channel) collapses all groups into a single scale.
- AWQ scaling creates large inter-group variation that per-channel cannot represent.

The 4.87% flipped token rate (1 in 20) means generation quality is degraded but not destroyed. The 70% generation identical rate from Phase 7 serves as an upper bound — Phase 8 would likely achieve 50-60%.

## Execution Notes

- `PYTORCH_NO_CUDA_MEMORY_CACHING=1` is required for reasonable forward pass speed. Without it, CUDA allocator thrashing increases per-prompt forward from ~11s to ~42s.
- Apply `torch.cuda.empty_cache()` after AWQ packing to release fragmented memory.

## Recommended Backend

| Scenario | Backend |
|---|---|
| 8 GB VRAM deployment | `torch_int8pack` (only option) |
| Quality-critical with VRAM headroom | `torch_dequant` with cache |
| Linux, Triton available | Test `triton_int8` once ported |
| Hybrid prefill/decode | Future work |

## Success Criteria Evaluation

| Criterion | Target | Phase 7 (dequant) | Phase 8 (int8pack) | Status |
|---|---|---|---|---|
| Peak VRAM ≤ 8000 MB | ≤8000 MB | 12603 MB | **4290 MB** | ✅ |
| Cert rate ≥ 0.990 | ≥99.0% | 99.14% | 95.13% | ❌ |
| Flipped tokens ≤ 1% | ≤91.99 | 79 (0.86%) | 448 (4.87%) | ❌ |
| Speed ≤ 1.3× FP16 | ≤1.3× | 1.55× | 13.25× | ❌ |
| Gen identical ≥ 60% | ≥60% | 70.0% | **0.0%** | ❌ |

**Judgment**: **Partial success (VRAM) / Failure (quality + speed)**. VRAM target met decisively (4290 MB, fits 8 GB with 3.7 GB headroom, 55% of FP16). However, quality collapses catastrophically (0% identical generation, 22.75% token agreement) and speed regresses 13.25×. The per-channel re-quantization fundamentally destroys AWQ's group-wise precision. **`torch_int8pack` is NOT recommended for deployment.** Use `torch_dequant` with cache when VRAM allows, or wait for a group-wise fused kernel.

## Next Steps

1. **Group-wise fused kernel**: The fundamental issue is that `torch._weight_int8pack_mm` requires per-channel int8 weights. A group-wise int8 matmul (similar to `torch._weight_int4pack_mm` for int4) would preserve AWQ precision without re-quantization. Check PyTorch 2.12+ for `torch._weight_int8pack_mm` supporting group-wise weights.

2. **Triton on Linux**: Test and benchmark `triton_int8` on a Linux machine. The Triton backend doesn't re-quantize to per-channel and can use group-wise weights directly. This is the most promising path.

3. **Hybrid strategy for 8GB**: Use `torch_dequant` (with cache) for prefill (high quality) and `torch_int8pack` for decode (VRAM efficient). The 0% identical rate makes this unattractive, but the decode quality degradation may be less noticeable in practice.

4. **PyTorch upgrade**: Monitor PyTorch ≥ 2.12 for improved `_weight_int8pack_mm` performance. The 13.25× speed regression on 2.10 may improve significantly with kernel optimizations.

5. **Concatenated matmul**: Combine all QKV projections and all MLP projections into single large matmuls to reduce the number of `_weight_int8pack_mm` calls from 280 to ~80 per step.

6. **FP16 fallback for sensitive modules**: Keep lm_head, embed_tokens, and the first ∼4 layers in FP16/torch_dequant, only using torch_int8pack for the remaining 36 layers.
