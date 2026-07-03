# C-MELT-QG Phase 10: Native CUDA Backend Survey

## Motivation

Phase 9 proved a group-wise fused INT8 Triton kernel is **functionally correct but
impractically slow** (5-100× vs torch_dequant, 60× vs FP16 during generation).
Phase 8 (`torch._weight_int8pack_mm`) is fast and fits 8GB but **destroys quality**
due to per-channel re-quantization (0% gen identical, cert 0.951).

Phase 10 surveys **production-grade native CUDA backends** (AutoAWQ, vLLM, Marlin,
TurboMind, ExLlamaV2, FBGEMM) that could replace PackedIntLinear's dequant loop
with a fused dequant+matmul, matching our group-wise asymmetric INT8 format.

---

## PackedIntLinear Weight Format (Reference)

```
weight_packed:  torch.uint8  shape=(out_features, num_groups, group_size)
scale:          torch.float16 shape=(out_features, num_groups)
zero_point:     torch.float32 shape=(out_features, num_groups)

num_groups = ceil(in_features / group_size)
group_size = 32 (default)

Forward math (per-group g, per-output n):
  w_fp16[n, g*gs:(g+1)*gs] = (w_packed[n, g, :].float() - zp[n, g]) * scale[n, g]
  y = x @ w_fp16.T + bias

awq_scale: torch.float16 shape=(in_features,) — applied element-wise to input x
```

Key properties:
- **Asymmetric** (scale + zero_point per group), not symmetric.
- **Group-wise** (group_size=32), not per-channel.
- **INT8** (uint8 storage, 1 byte/value), not INT4.
- **Custom format**: not compatible with any existing backend without re-packing or
  re-quantization.

---

## Candidate Backend Survey

### 1. AutoAWQ (automl/AutoAWQ)

| Field | Value |
|---|---|
| Status | **Deprecated** (archived May 2025) |
| Quant format | INT4 only — `qweight (int32 packed)`, `qzeros`, `scales` |
| INT8 support | **No** — no INT8 path at all |
| Group-size | 128 only |
| Kernel | Custom CUDA (`gemm_awq` kernel) |
| Weight layout | `(out_features, in_features/8)` int32 packed (4-bit) |
| Integration | Full inference engine, not swappable linear module |

**Verdict**: ❌ Not suitable. INT4 only, deprecated, no INT8 path.
Archived repository — no future development.
Issue: https://github.com/casper-hansen/AutoAWQ/issues/690 ("This repo is now deprecated")

---

### 2. vLLM AWQ (via llm-compressor)

| Field | Value |
|---|---|
| Status | **Active** (vLLM mainline) |
| Quant format | INT4 AWQ — `qweight`, `qzeros`, `scales` |
| INT8 support | **No** (AWQ path is INT4 only) |
| Group-size | 128 |
| Kernel | Marlin (INT4) |
| Weight layout | Standard AWQ packed 4-bit |
| Integration | Full inference engine (model-level, not module-level) |

**Verdict**: ❌ Not suitable. INT4 only. No group-wise INT8 path.
vLLM's quantized linear layer stack supports AQLM/AWQ/GPTQ/Marlin/FBGEMM but all
are INT4 or per-channel INT8 formats. The `QuantizedLinear` abstraction does not
accept custom group-wise INT8.

---

### 3. vLLM INT8 (W8A8)

| Field | Value |
|---|---|
| Status | Active |
| Quant format | **Per-tensor or per-channel** symmetric INT8 |
| Group-size | N/A (no grouping) |
| Kernel | FBGEMM / cuBLAS |
| Zero-point | **None** (symmetric only) |
| Integration | Full engine |

**Verdict**: ❌ Not suitable. Weight+activation quantization, not weight-only.
Per-channel symmetric only — incompatible with asymmetric group-wise INT8.
Requires activation quantization (different code path).

---

### 4. Marlin (GPTQ/AWQ INT4 Kernel)

| Field | Value |
|---|---|
| Status | Active (integrated in vLLM, ExLlamaV2) |
| Quant format | INT4 GPTQ/AWQ |
| INT8 support | **No** |
| Group-size | 128 (GPTQ), 128 (AWQ) |
| Shape constraints | `k % 128 == 0` |
| Kernel | Custom CUDA with INT4 Tensor Core via `wmma` |
| Performance | ~1.0× FP16 (INT4, not INT8) |

**Verdict**: ❌ Not suitable. INT4 only. Shape constraints (k%128==0) incompatible
with our `group_size=32`. No INT8 path.

---

### 5. LMDeploy TurboMind

| Field | Value |
|---|---|
| Status | Active |
| Quant format | INT4 AWQ |
| INT8 support | **No** |
| Group-size | 128 |
| Kernel | Custom CUDA (fused dequant+GEMM) |
| Integration | Full inference engine (`TurbomindEngine`) |
| Weight layout | Standard AWQ packed 4-bit |

**Verdict**: ❌ Not suitable. INT4 only. Full inference engine — replacing 28
per-target Linear modules would require deep surgery into a 100k+ line C++/Python
codebase. No INT8 group-wise kernel.

---

### 6. ExLlamaV2

| Field | Value |
|---|---|
| Status | Active |
| Quant format | **EXL2** (variable-bit GPTQ-style, 2-8 bits per group) |
| INT8 support | **No** (INT8 is not a supported quantization target; max is INT6 for EXL2) |
| Group-size | 128 (GPTQ configurable) |
| Kernel | Custom CUDA |
| Weight layout | GPTQ-style packed (qweight, g_idx, scales, qzeros) |
| Integration | Full inference engine |

**Verdict**: ❌ Not suitable. EXL2 format requires GPTQ-style quantization (not
min-max asymmetric). Full inference engine. No drop-in linear module for AWQ-style
asymmetric INT8 with per-group zero_point.

---

### 7. torch._weight_int8pack_mm (PyTorch Native)

| Field | Value |
|---|---|
| Status | Available (PyTorch ≥ 2.10) |
| Quant format | **Per-channel** symmetric INT8 |
| INT8 support | ✅ Yes |
| Group-size | N/A (per-channel = group_size = in_features) |
| Zero-point | **None** (symmetric, not asymmetric) |
| Integration | Drop-in: `y = torch._weight_int8pack_mm(x, w_i8, scale)` |
| Phase 8 result | ❌ Cert collapse: 0.9914→0.9513, gen identical: 70%→0% |

**Verdict**: ❌ Already tested in Phase 8. Per-channel format destroys the
group-wise precision that AWQ provides. 80× fewer scales (1 per channel vs 80
per channel for gs=32) cause catastrophic quality loss.

---

### 8. FBGEMM (Meta)

| Field | Value |
|---|---|
| Status | Active |
| INT8 support | ✅ Yes (CPU only) |
| Group-size | **CPU**: supports group-wise INT8 (`EmbeddingBag` INT8, `BlockedScale`). **No CUDA** |
| Platform | CPU (x86 with AVX2/AVX512) |
| Kernel | JIT-generated assembly |

**Verdict**: ❌ Not suitable. CPU-only. No CUDA kernels for INT8 group-wise GEMM.

---

### 9. CUTLASS (NVIDIA)

| Field | Value |
|---|---|
| Status | Active (template library) |
| INT8 support | ✅ Yes (per-tensor, per-column) |
| Group-wise INT8 | **Not built-in** — would require custom epilogue |
| Effort | **Very high** — write custom CUDA C++ kernel from CUTLASS components |
| Integration | Custom CUDA extension, compiled via `setup.py` |

**Verdict**: ⚠️ **Possible but high effort**. CUTLASS provides INT8 GEMM
(`cutlass::gemm::device::Gemm`) with per-tensor or per-column quantization.
Building a group-wise asymmetric INT8 kernel with per-group zero_point requires:
- Custom epilogue to load scale/zp per group
- Custom weight prefetch (group-interleaved layout in shared memory)
- Handling of group boundary alignment
- Integration as a custom `torch.autograd.Function`

Estimated effort: **4-8 weeks** for a single developer familiar with CUDA/CUTLASS.

---

### 10. TensorRT-LLM

| Field | Value |
|---|---|
| Status | Active |
| Quant format | INT8 weight-only (**per-channel**) |
| INT8 group-wise | **No** — group-wise only for INT4 (AWQ) |
| Group-size | 128 (for INT4 AWQ path) |
| Integration | Full inference engine / TensorRT plugin |

**Verdict**: ❌ Not suitable. Per-channel INT8 weight-only, not group-wise.
Group-wise only for INT4 AWQ (gs=128). Full engine integration required.

---

## Comparison Summary

| Backend | Format Match | INT8 | Group-wise | Asymmetric | Drop-in Module | Effort |
|---|---|---|---|---|---|---|
| AutoAWQ | ❌ | ❌ INT4 only | ✅ (gs=128) | ✅ | ❌ (engine) | 💀 Deprecated |
| vLLM AWQ (Marlin) | ❌ | ❌ INT4 only | ✅ (gs=128) | ✅ | ❌ (engine) | 🔴 High |
| vLLM W8A8 | ❌ | ✅ | ❌ per-chan | ❌ symmetric | ❌ (engine) | 🔴 High |
| LMDeploy TurboMind | ❌ | ❌ INT4 only | ✅ (gs=128) | ✅ | ❌ (engine) | 🔴🔴 Very high |
| ExLlamaV2 | ❌ | ❌ INT2-6 | ✅ (gs=128) | ❌ GPTQ-style | ❌ (engine) | 🔴🔴 Very high |
| **torch._weight_int8pack_mm** | ❌ | ✅ | ❌ per-chan | ❌ symmetric | ✅ (1 line) | 🟢 Already tested — **failed quality** |
| FBGEMM | ❌ | ✅ CPU-only | ✅ CPU | ✅ CPU | ❌ (CPU only) | ❌ No CUDA |
| **CUTLASS** | ⚠️ Custom | ✅ | ✅ Would need custom build | ✅ Would need custom build | ⚠️ Would need custom ext | 🟡 4-8 weeks |
| TensorRT-LLM | ❌ | ✅ | ❌ per-chan | ❌ symmetric | ❌ (engine) | 🔴🔴 Very high |

**No existing backend supports PackedIntLinear's format out of the box.**

---

## Conclusion

### Why No Backend Fits

PackedIntLinear uses an **uncommon** format: **group-wise asymmetric INT8 with
per-group float32 zero_point**. The industry convention is:

- **INT4 group-wise** (AWQ/GPTQ/EXL2) — for aggressive compression (4-5×).
  PackedIntLinear compression at 8-bit is only 1.5× — not worth the inference
  engine integration cost.
- **INT8 per-channel** (W8A8 weight+activation quantization) — for inference
  acceleration with negligible quality loss. Requires activation quantization,
  which we do not do.
- **INT8 per-channel weight-only** (`torch._weight_int8pack_mm`) — minimal quality
  preservation (Phase 8 failure proof).

8-bit group-wise asymmetric with per-group zp is **niche**: it provides better
quality than per-channel (Phase 3 vs Phase 8) but only ~1.5× compression, which
is not enough to justify dedicated kernel development in most production systems.

### Options Going Forward

| Option | Approach | Effort | Risk |
|---|---|---|---|
| **A** | Accept `torch_dequant` as default. Manage dequant cache via `invalidate_cache()`. Accept that 4B exceeds 8GB VRAM. | 🟢 None | 🔴 4B VRAM > 8GB |
| **B** | Write custom CUTLASS-based CUDA extension for group-wise INT8 dequant+matmul. | 🟡 4-8 weeks | 🟡 CUDA expertise needed, Windows compilation |
| **C** | Redesign weight format to match an existing backend (e.g., INT4 AWQ for Marlin). Accept lower precision. | 🟡 2-4 weeks | 🔴 Phase 8-style quality collapse risk (1.5×→~3× compression but lower bits) |
| **D** | Outsource the fused kernel to NVIDIA TensorRT Model Optimizer (formerly `pytorch-quantization`) for INT8 weight-only. | 🟡 1-2 weeks | 🟡 Vendor lock-in, unknown format compatibility |

### Recommendation

**Option A** (`torch_dequant` with cache management) is the practical default.
The dequant cache overhead (~7.7 GB for 4B) can be mitigated by:
1. Using `torch_dequant_nocache` for batch cert evaluation (no cache, same speed
   per-call but no persistent allocation).
2. Calling `invalidate_cache()` between generation steps — the cache rebuilds on
   the next forward, but only one layer's weights are in memory at a time.

For **8GB deployment**, 1.7B AWQ with `torch_dequant` fits (peak ~4.9 GB, ~3.1 GB
headroom). 4B deployment on 8GB is not feasible with any known backend unless we
accept per-channel re-quantization quality loss.

**Option C** (INT4 Marlin) is a possible future direction if ~3× compression is
needed, but requires re-evaluating the quality loss at INT4 (cert likely drops
below 0.95 based on Phase 1 all6-bit results).

---

## Files Referenced

| File | Purpose |
|---|---|
| `src/cmelt/quant.py` | PackedIntLinear format definition (line 271-454) |
| `src/cmelt/triton_kernels.py` | Phase 9 Triton kernel (deprecated for production) |
| `src/cmelt/awq_quant.py` | Module replacement entry point |
| `reports/phase9_triton_groupwise_kernel.md` | Triton kernel analysis |
| `reports/phase8_fused_kernel.md` | torch_int8pack quality collapse |
| `reports/latest.md` | Cumulative project report |
