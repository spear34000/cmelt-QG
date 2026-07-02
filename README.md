# C-MELT-QG

**Certified Margin-Energy Low-bit Compression for Qwen3**

A certificate-aware packed quantization study for Qwen3 models on RTX 4060 8GB. This is NOT a lossless compression system — it is a study of how far int8 packing can go while preserving the greedy top-1 decision certificate under a calibration distribution.

## Results Summary

### Qwen3-1.7B (RTX 4060 8GB)

Best AWQ config: E_o_down_high_alpha (o_proj α=0.70, down_proj α=0.70, others α=0.60, gs=32).

| Metric | Value |
|---|---|
| Cert rate | **0.9944** (ceiling at 8-bit gs=32) |
| PPL delta | +0.0104 |
| Flipped tokens | 44 / 7858 |
| Memory ratio vs FP16 | 0.64× (peak) |

**Finding**: 0.995 target unreachable at 8-bit gs=32. All 44 flipped tokens have original FP16 margin < 0.08 (irreducible noise floor). Generation: 60% identical at α=0.60.

### Qwen3-4B — AWQ Transfer (Phase 6 + Phase 7)

Same config (E_o_down_high_alpha) transferred to 4B. **Critical: requires `device_map="cuda"`** (not `"auto"`) to avoid meta-device issue.

| Metric | Phase 3 (plain asym 8-bit gs=128) | Phase 6 (AWQ gs=32, α-tuned E) | Phase 7 (larger heldout, 9199 tokens) |
|---|---|---|---|---|
| **Cert rate** | **0.966** | **1.000** (380 tokens) | **0.991** (9199 tokens) |
| **PPL delta** | **+0.17** | **+0.011** | **+0.351** |
| Flipped tokens | 12 / 380 | **0 / 380** | **79 / 9199** |
| Memory ratio | 0.66× | 0.64× | 0.64× |
| Gen identical (20 prompts) | — | not measured | **70.0%** |
| Gen token agreement | — | not measured | **81.7%** |
| Gen speed vs FP16 | 3.27× slower | not measured | **1.55× slower** |
| Peak VRAM (AWQ) | 11884 MB | 12021 MB | **12603 MB** |

**Partial transfer success**: Generation quality is strong (70% identical, no failures). However, the Phase 6 cert 1.000 does not generalize to larger heldout (0.991 on 9199 tokens), PPL delta rises to +0.351, and VRAM (12.6 GB) exceeds the 8GB target. A fused CUDA kernel is needed to eliminate the dequantization cache and fit within 8GB.

## Mathematical Certificate

```
gamma_t = z_t[top1] - z_t[top2]
e_t = ||z_t - z'_t||_inf
safe_t = e_t < gamma_t / 2
```

If `safe_t` is true, greedy top-1 token is preserved. See `reports/latest.md` for full proof.

## device_map Requirement for 4B

Loading Qwen3-4B with `device_map="auto"` causes accelerate to offload layers to CPU/meta device. When `PackedIntLinear` replaces a module from a meta-device layer, its internal buffers are created on meta but the forward input is on CUDA, causing:

```
Tensor on device meta is not on the expected device cuda:0!
```

**Fix**: Use `device_map: "cuda"` in the model config for any 4B experiment that replaces modules. Qwen3-4B FP16 (7672 MB) fits in 8GB with ~520 MB headroom. Baseline collection (teacher-forced forward without module replacement) works with `"auto"`.

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Tests

```bash
python -m pytest tests
```

All 87 tests must pass.

## Smoke Test

```bash
python -m cmelt.cli smoke --config configs/qwen3_1_7b.yaml
```

## Full Reproduction

### Qwen3-1.7B Best AWQ Config (cert 0.9944)

```bash
python -m cmelt.cli collect-activations --config configs/phase5/E_o_down_high_alpha.yaml
python -m cmelt.cli awq-verify --config configs/phase5/E_o_down_high_alpha.yaml
```

### Qwen3-4B Best AWQ Config (cert 1.000 on calib, 0.991 heldout)

```bash
python -m cmelt.cli collect-activations --config configs/phase6/qwen3_4b_awq_E.yaml
python -m cmelt.cli awq-verify --config configs/phase6/qwen3_4b_awq_E.yaml
```

Note: 4B config uses `device_map: "cuda"`.

### Qwen3-4B Phase 7: Complete Generation + Certificate Evaluation

```bash
python scripts/phase7_qwen3_4b_eval.py
```

### CLI Commands (step by step)

```bash
python -m cmelt.cli collect-baseline --config configs/qwen3_1_7b.yaml
python -m cmelt.cli search --config configs/qwen3_1_7b.yaml
python -m cmelt.cli verify --config configs/qwen3_1_7b.yaml
python -m cmelt.cli report --config configs/qwen3_1_7b.yaml
```

## Reports

| Report | Description |
|---|---|
| `reports/latest.md` | Full final report (all phases) |
| `reports/phase4_awq.md` | Phase 4: AWQ sweep on 1.7B |
| `reports/phase5_module_alpha.md` | Phase 5: per-module-type alpha tuning on 1.7B |
| `reports/phase6_qwen3_4b_awq.md` | Phase 6: AWQ transfer to 4B |
| `reports/phase7_qwen3_4b_generation.md` | Phase 7: 4B generation and robustness eval |

## Hardware Target

RTX 4060 8GB, Windows + CUDA PyTorch, batch size 1.

## Project Structure

```
cmelt-qwen3/
  reports/latest.md        # Full final report
  configs/                 # YAML configs
  src/cmelt/               # Core library
  tests/                   # 87 unit tests
  scripts/                 # Pipeline scripts
  outputs/                 # Experiment results (gitignored)
```

## What This Is

- ✅ Certificate-aware mixed-bit quantization study
- ✅ Empirical evaluation of int8 packing on Qwen3-1.7B and Qwen3-4B
- ✅ AWQ activation-aware scaling with per-module alpha tuning
- ✅ Documentation of failure modes (per-channel, 6-bit, meta-device)
- ✅ Reproduction commands and test suite

## What This Is NOT

- ❌ Lossless compression system
- ❌ Universal "no performance loss" guarantee
- ❌ Sampling behavior preservation certificate
- ❌ Production-ready deployment package
- ❌ Verified for all prompts or domains outside calibration

## License

MIT
