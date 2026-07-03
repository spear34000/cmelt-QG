# C-MELT-QG Final Report

**Certified Margin-Energy Low-bit Compression for Qwen3**

## One-line Summary

Int8 group-wise AWQ packing with a custom CUDA kernel enables Qwen3-4B inference on RTX 4060 8GB — 4.2 tok/s, 99.17% certificate rate, 4973 MB peak VRAM. This is the first 8GB-feasible 4B result in this project.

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

## Mathematical Certificate

For each token position t:
```
gamma_t = z_t[top1] - z_t[top2]
e_t = ||z_t - z'_t||_inf
safe_t = e_t < gamma_t / 2
```
If `safe_t` is true, the greedy top-1 token is preserved. Proof: see `src/cmelt/certificate.py`.

## Final Comparison Table

### Qwen3-4B: All Backends

| Backend | Cert rate | Token agree | PPL delta | Flips | Gen identical | First-20 agree | Speed vs FP16 | Peak VRAM | Fits 8GB? |
|---|---|---|---|---|---|---|---|---|---|
| FP16 (baseline) | — | — | — | — | — | — | 1.0× | 7750 MB | YES |
| `torch_dequant` (P7) | 0.991412 | 0.993586 | +0.351 | 79/9199 | 70% | 92.5% | 1.55× slower | 12603 MB | **NO** |
| `torch_int8pack` (P8) | 0.951299 | — | — | 448/9199 | 0% | — | 13.25× slower | 4290 MB | YES* |
| `triton_groupwise` (P9) | 0.9918 | — | +0.356 | 79/9199 | 100% (1-pt) | — | 60× slower | 12397 MB | **NO** |
| **`cuda_groupwise_int8`** (P11) | **0.991738** | **0.994130** | **+0.342** | **76/9199** | **30%** (10-pt) | **100%** | **~1.05× slower** | **4973 MB** | **YES** |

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

| Metric | Value |
|---|---|
| Cert rate | **0.991738** |
| Wilson lower 95% | 0.989672 |
| Token agreement | 0.994130 |
| Compressed PPL | 9.3623 |
| Baseline PPL (Phase 7) | 9.0203 |
| PPL delta | **+0.342** |
| Flipped tokens | **76/9199** (0.83%) |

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

## Final Recommended Config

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
149 passed, 1 xfailed (Triton on MinGW)
```

## Known Limitations

1. **Packing requires >8GB VRAM** (peaks ~12279 MB for 4B AWQ). Only inference fits 8GB.
2. **CUDA extension supports 8-bit only**. 4/6-bit falls back to `torch_dequant`.
3. **Generation identical rate 30%** (vs 70% for torch_dequant). First-20 agreement is 100%, but later tokens diverge due to cumulative quantization drift.
4. **Thinking mode not verified**. All evaluation uses `enable_thinking: false`.
5. **AWQ calibration was minimal** (4 mini prompts). Larger calibration may improve PPL.
6. **Windows-only CUDA extension**. Linux users fall back to `torch_dequant` or Triton.
7. **Batch size 1 only**. Multi-batch inference not tested.

## Future Work

1. Streaming/lazy packing to fit the packing step in 8GB
2. 4/6-bit CUDA kernel for higher compression ratios
3. Thinking-mode packed checkpoint verification
4. Larger AWQ calibration for improved generalization
5. CUTLASS/Tensor Core WMMA kernel for additional speedup
6. Multi-batch and multi-GPU support

## What Is Certified

For calibration tokens where the logit perturbation (`||z - z'||_inf`) is below half of the original top-1/top-2 margin (`gamma/2`), greedy top-1 token preservation is **certified**.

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
