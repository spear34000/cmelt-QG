# C-MELT-QG

**Certified Margin-Energy Low-bit Compression for Qwen3**

Int8 group-wise packing with AWQ scaling and a custom CUDA kernel enables Qwen3-4B inference on RTX 4060 8GB with 99.17% certificate rate at 4.2 tok/s — the first 8GB-feasible 4B result in this project.

This is NOT a lossless compression system. It is a certificate-driven quantization study under a calibration distribution.

## Final Results

### Qwen3-1.7B (Packed Checkpoint)

| Metric | Value |
|---|---|
| Cert rate | **1.000000** |
| Token agreement | 1.0 |
| PPL delta | +0.004 |
| Flipped tokens | 0/52 |
| Peak VRAM | 2231 MB |
| Compression vs FP16 | 1.78× |

### Qwen3-4B (Packed Checkpoint — Fits 8GB)

| Metric | Value |
|---|---|
| Cert rate | **0.991738** |
| Wilson lower 95% | 0.989672 |
| Token agreement | 0.994130 |
| PPL delta | +0.342 |
| Flipped tokens | 76/9199 |
| Generation speed | **4.2 tok/s** (~95% of FP16) |
| Load peak VRAM | 4904 MB |
| Generation peak VRAM | 4973 MB |
| Cert eval peak VRAM | 5379 MB |
| Compression vs FP16 | 1.78× |

### How the Backends Compare

| Backend | Cert rate | Gen identical | Speed vs FP16 | Peak VRAM | Fits 8GB? |
|---|---|---|---|---|---|
| `torch_dequant` (Phase 7) | 0.9914 | 70% | 1.55× slower | 12603 MB | NO |
| `torch_int8pack` (Phase 8) | 0.9513 | 0% | 13.25× slower | 4290 MB | YES (quality fail) |
| `triton_groupwise_int8` (Phase 9) | 0.9918 | 100% (1-pt) | 60× slower | 12397 MB | NO |
| **`cuda_groupwise_int8` + packed (Phase 11)** | **0.9917** | **30%** (10-pt) | **~1.05× slower** | **4973 MB** | **YES** |

**Why Phase 8 failed**: `torch_int8pack` re-quantizes AWQ group-wise weights into per-channel int8 format, destroying the AWQ scaling structure. This compounds autoregressively: 0% identical generations, cert rate drops to 0.9513.

**Why Phase 9 failed**: The Triton group-wise kernel preserves the correct math (cert 0.9918 matches torch_dequant), but the kernel is 60× slower than FP16 — impractical for any use.

**Why Phase 11 succeeded**: A custom fused CUDA kernel (`cuda_groupwise_int8`) keeps weights in their original group-wise int8 format (no re-quantization), eliminates the 7.7 GB dequant cache, and achieves near-FP16 speed via scalar FP32 accumulation. Combined with the packed checkpoint format, the 4B model loads into 8GB with peak VRAM under 5 GB.

## The Journey

1. **Phase 1-3**: Symmetric + asymmetric int8 quantization at gs=128, cert ~0.96
2. **Phase 4**: AWQ alpha sweep on 1.7B, cert reaches 1.0 on small eval
3. **Phase 5**: Per-module-type alpha tuning, cert 0.9944 on larger eval
4. **Phase 6**: AWQ transfer to 4B, cert 1.0 on 380 tokens, VRAM 12+ GB
5. **Phase 7**: Large-scale 4B eval (9199 tokens), cert 0.9914, PPL Δ +0.351 — quality good but VRAM 12.6 GB exceeds 8GB
6. **Phase 8**: `torch_int8pack` fits 8GB but destroys quality (0% gen match)
7. **Phase 9**: Triton group-wise kernel preserves math but is 60× too slow
8. **Phase 10**: Survey of 10 production CUDA backends — none support group-wise int8 asymmetric format
9. **Phase 11a-b**: Custom CUDA extension (`cuda_groupwise_int8`): fused dequant + matmul, no persistent cache
10. **Phase 11c**: Packed checkpoint format: save/load quantized weights to disk
11. **Phase 11d**: Full validation: 4B fits 8GB, cert 0.9917, speed 4.2 tok/s, first-20 token agreement 100%

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

### CUDA Extension Build

The custom CUDA kernel requires Visual Studio 2019 Build Tools (MSVC 14.29) and CUDA Toolkit 12.1.

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64
set DISTUTILS_USE_SDK=1
cd src\cmelt\cuda_ext
python setup.py build_ext --inplace
```

If the `--inplace` copy fails with a path error, copy manually:
```bat
copy build\lib.win-amd64-cpython-311\cmelt\cuda_ext\_C.cp311-win_amd64.pyd .
```

## Packed Checkpoint Usage

### Pack a model (requires >8GB for 4B)

```bash
python -m cmelt.cli pack-model --config configs/phase11/qwen3_1_7b_awq_E_cuda_groupwise.yaml
```

### Load and run inference

```python
from cmelt.packed_checkpoint import load_packed_model
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B", torch_dtype=torch.float16, device_map="cpu"
)
model = load_packed_model(model, "outputs/phase11c/qwen3_4b/packed", device="cuda")
```

## Reproduction Commands

```bash
# Tests
python -m pytest tests -v --tb=short

# 1.7B smoke
python -m cmelt.cli smoke --config configs/qwen3_1_7b.yaml

# 4B packed smoke (requires packed checkpoint)
python -m cmelt.cli load-packed-smoke --packed-dir outputs/phase11c/qwen3_4b/packed

# Full Phase 11d eval
python scripts/phase11d_full_eval.py

# Phase 11d generation eval
python scripts/phase11d_gen_eval.py

# Pack model
python -m cmelt.cli pack-model --config configs/phase11/qwen3_1_7b_awq_E_cuda_groupwise.yaml
```

## Known Limitations

- **Packing requires >8GB**: 4B AWQ packing peaks at ~12279 MB. Only inference fits 8GB.
- **8-bit only**: The CUDA extension supports 8-bit packing only. 4/6-bit falls back to `torch_dequant`.
- **Generation identical rate 30%**: Though first-20 token agreement is 100%, later tokens diverge due to cumulative quantization drift. Phase 7 torch_dequant had 70% on the same prompts.
- **Thinking mode not verified**: All results use `enable_thinking: false`.
- **AWQ calibration limited**: The packed checkpoint was calibrated on 4 mini prompts. More calibration data may improve PPL and generalization.
- **Windows only for CUDA extension**: The custom kernel is built for Windows + MSVC. Linux users can use `torch_dequant` or the Triton fallback.

## Next Roadmap

1. **Lazy/streaming packing**: Reduce packing peak VRAM to fit 8GB
2. **Lower-bit CUDA kernels**: Add 4/6-bit support to the CUDA extension
3. **Thinking mode eval**: Verify packed checkpoint with thinking mode enabled
4. **Larger AWQ calibration**: Re-pack with more calibration prompts for better quality
5. **Multi-GPU support**: Extend beyond single-GPU inference
6. **CUTLASS/Tensor Core kernel**: Replace naive CUDA kernel with WMMA for additional speedup

## What This Is

- Certificate-aware int8 quantization study for Qwen3
- Empirical evaluation of AWQ packing on Qwen3-1.7B and Qwen3-4B
- Custom CUDA kernel for fused dequant + matmul
- Packed checkpoint format for portable quantized model storage
- Documentation of failure modes (per-channel, 6-bit, meta-device)

## What This Is NOT

- Lossless compression system
- Universal "no performance loss" guarantee
- Sampling behavior preservation certificate
- Production-ready deployment package
- Verified for all prompts or domains outside calibration

## Project Structure

```
cmelt-qwen3/
  reports/                  # Phase reports
  configs/                  # YAML configs
  src/cmelt/                # Core library
    cuda_ext/               # Custom CUDA extension
  tests/                    # Unit tests (149 pass, 1 xfailed)
  scripts/                  # Pipeline/eval scripts
  data/                     # Calibration/eval prompts
  outputs/                  # Experiment results (gitignored)
```

## References

- [AWQ: Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.03713)
- [Margin Certificate Theorem](reports/latest.md)

## License

MIT
