# C-MELT-QG v0.1 Release

**Certified Margin-Energy Low-bit Compression for Qwen3 — v0.1**

## Release Summary

Custom CUDA extension (`cuda_groupwise_int8`) + packed checkpoint format enable Qwen3-4B inference on RTX 4060 8GB with 99.17% certificate rate at near-FP16 speed. This is the first 8GB-feasible 4B result after 11 phases of gradual improvement.

## Final Metrics

### Qwen3-1.7B Packed Checkpoint

| Metric | Value |
|---|---|
| Cert rate | 1.000000 |
| PPL delta | +0.004 |
| Flipped | 0/52 |
| Peak VRAM | 2231 MB |
| Compression | 1.78× |

### Qwen3-4B Packed Checkpoint (8GB Feasible)

| Metric | Value |
|---|---|
| Cert rate | 0.991738 |
| Wilson lower 95% | 0.989672 |
| Token agreement | 0.994130 |
| PPL delta | +0.342 |
| Flipped tokens | 76/9199 |
| First-20 token agreement | 100% |
| Generation identical (10 prompt) | 30% |
| Generation speed | 4.2 tok/s (~95% of FP16) |
| Load peak VRAM | 4904 MB |
| Generation peak VRAM | 4973 MB |
| Cert eval peak VRAM | 5379 MB |
| Compression vs FP16 | 1.78× |

## Environment

| Component | Detail |
|---|---|
| GPU | RTX 4060 8GB |
| OS | Windows 11 |
| CUDA Toolkit | 12.1 |
| PyTorch CUDA | 12.6 |
| C++ Compiler | VS 2019 Build Tools (MSVC 14.29) |
| Python | 3.11 |

## Tests

**149 passed, 1 xfailed** (Triton on MinGW — expected)

## Known Limitations

1. **Packing requires >8GB VRAM** (~12279 MB peak for 4B AWQ). Only inference fits 8GB.
2. **CUDA extension supports 8-bit only**. 4/6-bit falls back to `torch_dequant`.
3. **Generation identical rate 30%** (lower than Phase 7's 70% torch_dequant). First-20 agreement is 100%, but later tokens diverge from cumulative quantization drift.
4. **Thinking mode not verified**. All results with `enable_thinking: false`.
5. **AWQ calibration was minimal** (4 mini prompts). Larger calibration may improve PPL.
6. **Windows-only CUDA extension**. Linux users use `torch_dequant` or Triton fallback.
7. **Batch size 1 only**. Multi-batch not tested.

## Exact Recommended Config

```yaml
model:
  id: "Qwen/Qwen3-4B"
  dtype: "float16"
  device_map: "cpu"
  trust_remote_code: true
  enable_thinking: false

quant:
  bits: 8
  group_size: 32
  symmetric: false
  backend: "cuda_groupwise_int8"
  use_dequant_cache: false

awq:
  method: "awq"
  alpha: 0.60
  module_alpha:
    o_proj: 0.70
    down_proj: 0.70

paths:
  calib_prompts: "data/calib_prompts_mini.jsonl"
  eval_prompts: "data/eval_prompts_mini.jsonl"
```

## Loading a Packed Checkpoint

```python
from cmelt.packed_checkpoint import load_packed_model
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B", torch_dtype=torch.float16, device_map="cpu"
)
model = load_packed_model(model, "outputs/phase11c/qwen3_4b/packed", device="cuda")
```

## Key Files

| File | Purpose |
|---|---|
| `src/cmelt/packed_checkpoint.py` | Packed checkpoint save/load |
| `src/cmelt/cuda_ext/` | Custom CUDA extension |
| `src/cmelt/quant.py` | PackedIntLinear + backends |
| `tests/test_cuda_ext.py` | 16 CUDA extension tests |
| `tests/test_packed_checkpoint.py` | 8 packed checkpoint tests |
| `configs/phase11/qwen3_1_7b_awq_E_cuda_groupwise.yaml` | 1.7B pack config |
| `configs/phase11/qwen3_4b_pack_cuda_groupwise.yaml` | 4B pack config |

## Future Roadmap

1. Streaming/lazy packing to fit the packing step in 8GB (block-by-block AWQ)
2. 4/6-bit CUDA kernel for higher compression ratios
3. Thinking-mode packed checkpoint verification
4. Larger AWQ calibration (64+ prompts) for improved generalization
5. CUTLASS/Tensor Core WMMA kernel for additional speedup
6. Multi-batch and multi-GPU support
7. Package publication (PyPI / GitHub Release)
