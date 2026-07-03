# C-MELT-QG Phase 11: Custom CUTLASS/CUDA Kernel Feasibility Plan

## Motivation

Phase 10 surveyed 10 production backends. **None supports PackedIntLinear's format.**
Phase 9 proved group-wise correctness is achievable (Triton kernel matches `torch_dequant`
exactly) but performance is unusable (60× slower than FP16). Phase 8 proved per-channel
re-quantization destroys quality (cert 0.9914→0.9513, gen identical 70%→0%).

The only remaining path to 8GB VRAM feasibility with group-wise quality preservation
is a **custom CUDA/CUTLASS extension** that fuses dequant + matmul without per-channel
conversion and without a persistent FP16 dequant cache.

---

## 1. PackedIntLinear Format (Exact Specification)

### Buffers

| Buffer | Dtype | Shape | Stride | Size (4B example) |
|--------|-------|-------|--------|--------------------|
| `weight_packed` | `uint8_t` | `(N, G, gs)` | `(G*gs, gs, 1)` | 9728×80×32 = 24.9 MB |
| `scale` | `half` | `(N, G)` | `(G, 1)` | 9728×80×2 = 1.6 MB |
| `zero_point` | `float` | `(N, G)` | `(G, 1)` | 9728×80×4 = 3.1 MB |

Where:
- `N = out_features` (e.g., 9728 for gate_proj)
- `G = ceil(K / gs)` = number of groups per output channel (e.g., 80 for K=2560, gs=32)
- `gs = group_size = 32` (fixed for target config)
- `K = in_features` (e.g., 2560 for gate_proj)
- `bits = 8` only (first prototype)

### Quantization Formula

For each weight element at position `(n, k)`:
```
g      = k // gs                 (group index)
e      = k % gs                  (element index within group)
q      = weight_packed[n, g, e]  (uint8, 0-255)
s      = scale[n, g]            (float16, per-group)
zp     = zero_point[n, g]       (float32, per-group)
w_fp16 = (float(q) - zp) * s    (dequantized weight)
```

### Forward Path

```
Input:  x      [M, K]       (float16)
Output: y      [M, N]       (float16)

For each m, n:
  y[m, n] = sum_{k=0}^{K-1} x[m, k] * ((float(weight_packed[n, k//gs, k%gs]) - zp[n, k//gs]) * scale[n, k//gs])

Optional:
  x = x / awq_scale               (element-wise, before matmul)
  y = y + bias                    (after matmul)
```

### Qwen3-4B Linear Shapes

| Module | N (out) | K (in) | Groups (G) | Weight size (MB) |
|--------|--------:|-------:|-----------:|------------------:|
| q_proj | 2560 | 2560 | 80 | 6.6 |
| k_proj | 2560 | 2560 | 80 | 6.6 |
| v_proj | 2560 | 2560 | 80 | 6.6 |
| o_proj | 2560 | 2560 | 80 | 6.6 |
| gate_proj | 9728 | 2560 | 80 | 24.9 |
| up_proj | 9728 | 2560 | 80 | 24.9 |
| down_proj | 2560 | 9728 | 304 | 24.9 |
| lm_head | 151936 | 2560 | 80 | 388.9 |

Total packed weight: ~490 MB (down from 3836 MB FP16).
Total packed params (incl scale+zp): ~490 + 64 + 128 = ~682 MB.

Without fused kernel: each forward creates a 7.7 GB FP16 dequant temp then frees it.
With fused kernel: only the packed 682 MB stays in GPU memory.

### Batch Sizes (M)

| Mode | M | Notes |
|------|---|-------|
| Generation (1 token) | 1 | Autoregressive, single token |
| Generation (batch) | 8, 32 | Potential future batching |
| Cert eval (full seq) | up to 1024 | Teacher-forced, not dequant-bound |
| Prefill (KV cache) | up to 1024 | First forward of each prompt |

Target first: **M ∈ {1, 8, 32}** (generation common case).
M > 32 is deferred (cert eval can use torch_dequant).

---

## 2. Target Kernel Scope (v1)

| Property | Value |
|----------|-------|
| Bits | 8 only |
| Group size | 32 only |
| Input dtype | float16 |
| Output dtype | float16 |
| Weight storage | uint8 (N, G, gs) |
| Scale dtype | float16 (N, G) |
| Zero-point dtype | float32 (N, G) |
| Asymmetric | Yes (zero_point != None) |
| Symmetric | Deferred |
| AWQ scaling | Deferred (can split into separate kernel) |
| Bias | Deferred (can use separate add kernel) |
| M (batch tokens) | 1, 8, 32, 128 |
| Training support | No (inference only) |
| CUDA arch | sm_75+ (Turing/RTX 2060+) |
| Platform | CUDA 11.8+ (Windows + Linux) |
| Fallback | PyTorch `unpack_weight` + `F.linear` |

### Supported Shapes (Qwen3-4B)

| Shape | Kernel call count (per forward) |
|-------|---------------------------------|
| 2560×2560 (q/k/v/o_proj) | 4 × 40 layers = 160 |
| 9728×2560 (gate/up_proj) | 2 × 40 layers = 80 |
| 2560×9728 (down_proj) | 1 × 40 layers = 40 |
| 151936×2560 (lm_head) | 1 (final) |

**Primary optimization target**: 2560×2560 (most frequent) and 9728×2560 (largest weight).

---

## 3. Implementation Path Comparison

| Criterion | A. Raw CUDA | B. CUTLASS Epilogue | C. cpp_extension | D. External engine |
|-----------|-------------|---------------------|------------------|--------------------|
| **Dependencies** | CUDA toolkit only | CUTLASS headers | CUDA toolkit only | Full engine |
| **Tensor Core access** | Manual via `wmma` | Built-in | Manual via `wmma` | Built-in |
| **Group-wise dequant** | Custom loop | Custom `EpilogueFunctor` | Custom loop | N/A (format mismatch) |
| **Alignment reqs** | None | 16-byte weight alignment | None | None |
| **Compile time** | Fast | Slow (CUTLASS templates) | Fast | Long |
| **Windows support** | ✅ via MSVC | ⚠️ CUTLASS works with MSVC | ✅ via MSVC | Varies |
| **PyTorch integration** | `torch.autograd.Function` | Same | `torch.utils.cpp_extension` | N/A |
| **Maintenance** | Moderate | Heavy (template-heavy) | Moderate | N/A |
| **Time to first correct** | **1-2 days** | 1-2 weeks | **1-2 days** | N/A |
| **Time to optimized** | 2-4 weeks | 2-3 weeks | 2-4 weeks | N/A |

### Recommendation: Path C (torch cpp_extension)

**Chosen**: `torch.utils.cpp_extension.CUDAExtension`.

Rationale:
1. **Minimal dependencies**: just CUDA toolkit + PyTorch (already required by the project).
2. **Fastest path to correct**: we can write a simple non-fused reference kernel first
   (dequant to temp fp16 + cublas matmul), then iterate to fused.
3. **Windows compatible**: `nvcc` + MSVC work on Windows (Phase 8/9 tested).
4. **No format conversion**: the kernel directly reads `weight_packed` in its native layout.
5. **Incremental optimization path**: simple kernel → tiled shared memory → Tensor Cores.

Why NOT CUTLASS:
- CUTLASS expects weights in column-major int8 format with 16-byte alignment.
  PackedIntLinear's (N, G, gs) layout doesn't meet CUTLASS alignment assumptions.
- A custom `EpilogueFunctor` for per-group zp + scale is non-trivial and hard to debug.
- 4-8 week estimate for CUTLASS vs 2-4 weeks for raw CUDA.

---

## 4. CUDA Kernel Design

### v0.1: Split Dequant + cuBLAS (Baseline for Correctness)

```
__global__ void dequantize_groupwise_kernel(
    uint8_t* w_packed,  // (N, G, gs)
    half* scale,        // (N, G)
    float* zero_point,  // (N, G)
    half* w_fp16,       // (N, K) — output
    int N, int K, int gs
) {
    // Each thread dequantizes one weight element
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y * blockDim.y + threadIdx.y;
    if (n >= N || k >= K) return;

    int g = k / gs;
    int e = k % gs;
    uint8_t q = w_packed[n * (K/gs) * gs + g * gs + e];
    half s = scale[n * (K/gs) + g];
    float zp = zero_point[n * (K/gs) + g];
    w_fp16[n * K + k] = __float2half((__half2float(__half(s)) * (float(q) - zp)));
}

// Host function:
// 1. Allocate w_fp16 [N, K] temp buffer
// 2. Launch dequantize_groupwise_kernel
// 3. Call cublasGemmEx for y = x @ w_fp16.T
// 4. Free w_fp16 temp buffer
// 5. Return y
```

**Pros**: Correctness ensured by cuBLAS-math. Easy to debug.
**Cons**: Temporary FP16 buffer (7.7 GB for all modules). Memory churn on each forward.

### v0.2: Fused Dequant + Matmul (Single Kernel)

```
Template parameters:
  BM, BN, BK    // Tile sizes (e.g., 64, 64, 64)
  THREADS       // = BM * BN / (threads per output element)

Shared memory:
  x_tile:    half[BM][BK]           // x tile loaded cooperatively
  w_tile:    uint8_t[BN][BK]        // weight tile loaded cooperatively  
  s_tile:    half[BN][BK / gs]      // scale tile (per-group)
  zp_tile:   float[BN][BK / gs]     // zero_point tile (per-group)

Registers per thread:
  acc[THREADS_M_PER_THREAD][THREADS_N_PER_THREAD]  // partial sums

Kernel:
  1. Iterate k_start in [0, K) step BK:
     a. Load x_tile[BM][BK] from global → shared (cooperative among threads)
     b. Load w_tile[BN][BK], s_tile[BN][BK/gs], zp_tile[BN][BK/gs] from global → shared
     c. __syncthreads()
     d. For each k in [0, BK):
        For each (m, n) in thread's output range:
          w_fp16 = (float(w_tile[n][k]) - zp_tile[n][k/gs]) * float(s_tile[n][k/gs])
          acc[m][n] += float(x_tile[m][k]) * w_fp16
     e. __syncthreads()
  2. Write acc (as half) to output[BM][BN]

Grid: (ceil(M/BM), ceil(N/BN))
Block: BM * BN threads (e.g., 64×64 = 4096 threads)
```

This is the standard tiled GEMM with a group-wise dequant epilogue in the inner loop.
Performance critical path: inner loop weight dequant + multiply-accumulate.

### v0.3: Tensor Core Path (Optimized)

Replace the inner FMA loop with `wmma::fragment` for Tensor Cores:

```
// Dequantize weights into half precision
nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> a_frag;
nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::row_major> b_frag;
nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, half> acc_frag;

// Dequantize 16×16 weight tile → b_frag
// Load 16×16 x tile → a_frag
// Accumulate: acc_frag = a_frag * b_frag + acc_frag
```

Requires:
- Weight swizzled from (N, K) to 16×16 tiles for coalesced Tensor Core access
- Dequant happens before storing to b_frag's half-precision fragment

### v0.4: Pre-Swizzled Weight Layout

To improve global memory coalescing, restructure the weight layout on the host
during `PackedIntLinear.__init__`:

```
Original:   weight_packed[N][G][gs]           — non-coalesced for K-dim access
Swizzled:   weight_swizzled[N_tiles][K_tiles][16][16]  — Tensor Core-friendly
```

The swizzle converts from (N, G, gs) to 16×16 sub-tiles that CUDA can load
coalesced. This is done once at init time (2-3 ms per module).

---

## 5. Expected Performance

### Baseline: torch_dequant (Phase 7)
- Forward: dequantize to temp FP16 + cublasGemmEx
- VRAM: 7672 MB FP16 dequant cache + 4857 MB packed = ~12.5 GB
- Speed: ~1.5× FP16 (dequant overhead)

### Target: Custom CUDA (v0.2 fused)
- Forward: fused dequant + matmul, no temp FP16 materialization
- VRAM: 682 MB packed weights only (no dequant cache)
- Peak VRAM: ~4900 MB (model + temp buffers, fits 8GB with ~3.1 GB headroom)
- Expected speed: **~1.0-1.5× FP16** (dequant overhead hidden by compute)
  - For 2560×2560 with M=1: ~0.05-0.10 ms (FP16 is ~0.04 ms)
  - Memory-bound regime: dequant scales weight bandwidth from 6.6 MB to 13.1 MB
    (= 6.6 MB uint8 + 1.6 MB scale + 3.1 MB zp per forward), still within GPU bandwidth

### Ideal: Custom CUDA (v0.3 Tensor Core)
- Forward: Tensor Core int8 matmul with dequant in shared memory
- Expected speed: **~0.8-1.2× FP16** (weight bandwidth reduction helps)
- VRAM: same as v0.2

### Comparison with Other Approaches

| Method | Speed vs FP16 | Peak VRAM | Quality vs FP16 | Status |
|--------|:------------:|:---------:|:---------------:|:------:|
| FP16 baseline | 1.0× | 7750 MB | 1.0× | ✅ Reference |
| torch_dequant | 1.55× | 12603 MB | ✅ cert 0.9914 | Phase 7 |
| torch_int8pack | 2.5-13× | **4290 MB** | ❌ cert 0.9513 | Phase 8 — failed |
| triton_groupwise | 60× | 12397 MB | ✅ cert 0.9918 | Phase 9 — slow |
| **CUDA v0.2 (fused)** | **~1.3× target** | **~4900 MB target** | ✅ Same math | **This plan** |

---

## 6. Integration Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| **CUDA build on Windows** | nvcc + MSVC toolchain issues | Phase 9 resolved MinGW issue; use MSVC |
| **Kernel correctness** | Wrong output (silent) | Compare vs `torch_dequant` in tests |
| **Kernel too slow** | Speed regresses like Triton | Start with cuBLAS split kernel (guaranteed speed), iterate to fused |
| **VRAM not reduced** | Still exceeds 8GB | Measure peak with `torch.cuda.max_memory_allocated()` |
| **PyTorch version mismatch** | `torch.utils.cpp_extension` API changes | Pin to PyTorch ≥ 2.0 |
| **Group boundary misalignment** | Load beyond tensor bounds | Pad K to multiple of gs (already done in `pack_weight`) |

---

## 7. Development Plan

### Phase 11a: Skeleton & Toolchain (This Phase)
- [x] Create design document
- [x] CUDA extension skeleton (compilable `setup.py` + `.cu` + `.cpp`)
- [ ] Verify `python setup.py build_ext --inplace` works on Linux/WSL2
- [ ] Tests that skip if extension not built

### Phase 11b: Split Dequant + cuBLAS (Correctness First)
- [ ] `dequantize_groupwise_kernel`: dequant to temp fp16
- [ ] Host function calling cuBLAS via `torch.mm`
- [ ] Compare output with `torch_dequant` (allclose at 1e-3)
- [ ] Benchmark: verify speed is ~ same as `torch_dequant`
- [ ] Measure VRAM: verify no persistent cache

### Phase 11c: Fused Kernel (Single Pass)
- [ ] Tiled fused kernel (shared memory, no Tensor Cores)
- [ ] Compare with split kernel (exact match)
- [ ] Benchmark: verify speed improvement over split
- [ ] Measure VRAM: verify lower peak

### Phase 11d: Tensor Core Optimization
- [ ] Pre-swizzle weight layout at init
- [ ] WMMA-based Tensor Core kernel
- [ ] Benchmark vs cuBLAS FP16 baseline

### Phase 11e: Full Integration
- [ ] Add `backend="cuda_groupwise_int8"` to `PackedIntLinear`
- [ ] AWQ scaling support
- [ ] Bias support
- [ ] Run full Qwen3-4B AWQ E cert eval
- [ ] Run generation eval (10 prompts)
- [ ] Verify cert/ppl/gen match Phase 7

---

## 8. Success Criteria

### Minimum Viable (Phase 11b)

| Criterion | Target | Verification |
|-----------|--------|-------------|
| Kernel compiles | On Linux + Windows | `python setup.py build_ext --inplace` succeeds |
| Output correct | Allclose with torch_dequant atol=1e-3 | `test_cuda_ext.py::test_vs_torch_dequant` |
| No persistent dequant cache | Peak VRAM < packed+activations | `torch.cuda.max_memory_allocated()` before/after |
| Fallback works | Windows without CUDA uses torch_dequant | `test_cuda_ext.py::test_fallback` |

### Target (Phase 11c/d)

| Criterion | Target | Notes |
|-----------|--------|-------|
| Speed (2560×2560, M=1) | ≤ 0.15 ms (< 3.75× FP16) | FP16 = ~0.04 ms. Generous target. |
| Speed (9728×2560, M=1) | ≤ 0.50 ms | Gen critical path |
| Peak VRAM (generation) | ≤ 6500 MB | Fits 8GB with headroom |
| Cert rate | ≥ 0.991 (matches Phase 7) | verifies group-wise math identical |
| Gen identical | ≥ 70% (matches Phase 7) | verifies generation quality preserved |

### Stretch (Phase 11d)

| Criterion | Target |
|-----------|--------|
| Speed (2560×2560, M=1) | ≤ 0.06 ms (< 1.5× FP16) |
| Speed (9728×2560, M=1) | ≤ 0.20 ms |
| Speed vs FP16 (4B gen) | ≤ 1.5× slower (ideally faster) |

---

## 9. Files to Create / Modify

| File | Action | Purpose |
|------|--------|---------|
| `src/cmelt/cuda_ext/setup.py` | **Create** | Build config for CUDA extension |
| `src/cmelt/cuda_ext/__init__.py` | **Create** | Import/fallback logic |
| `src/cmelt/cuda_ext/groupwise_int8_linear.cpp` | **Create** | PyTorch binding (torch.autograd.Function) |
| `src/cmelt/cuda_ext/groupwise_int8_linear.cu` | **Create** | CUDA kernel implementation |
| `src/cmelt/quant.py` | **Modify** | Add `cuda_groupwise_int8` backend option |
| `tests/test_cuda_ext.py` | **Create** | Tests (skip if extension not built) |
| `reports/phase11_custom_cuda_plan.md` | **Create** | This design document |

---

## 10. Why This Is Needed

| Path | Problem |
|------|---------|
| `torch_dequant` | Dequant cache uses 7.7 GB → 4B exceeds 8GB VRAM |
| `torch_int8pack` | Per-channel re-quantization → quality collapse (cert 0.951) |
| `triton_groupwise` | Correct but 60× slower — impractical for generation |
| Existing backends | INT4 focused or per-channel format → don't match group-wise INT8 |

**The custom CUDA kernel is the only path that simultaneously**: 
1. Preserves group-wise asymmetric INT8 math (→ cert quality matches `torch_dequant`)
2. Eliminates the persistent dequant cache (→ fits 8GB)
3. Achieves production speed (→ cuBLAS/Tensor Cores, not Triton JIT)

---

## Appendix: CUDA vs Triton Comparison

| Aspect | CUDA (this plan) | Triton (Phase 9) |
|--------|-----------------|------------------|
| JIT compilation | At install time (nvcc) | At runtime (triton.jit) |
| Compile overhead | Once per install | Every process launch |
| Tensor Core support | `wmma::mma_sync` | `tl.dot` (soft, no hardware TC) |
| Shared memory | Full control | Abstracted |
| Memory coalescing | Manual (optimal) | Automatic (suboptimal for group-wise) |
| Autotuning | Manual (tune once) | `@triton.autotune` (optional) |
| Fallback path | `torch_dequant` | `torch_dequant` |
| Windows support | ✅ MSVC + nvcc | ❌ MinGW path issue |
| Debugging | nvcc -G + Nsight | print() inside JIT kernel |
