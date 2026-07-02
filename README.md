# C-MELT-QG

**Certified Margin-Energy Low-bit Compression for Qwen3**

A certificate-aware packed quantization study for Qwen3 models. This is NOT a lossless compression system — it is a study of how far int8 packing can go while preserving the greedy top-1 decision certificate under a calibration distribution.

## Results Summary

### Qwen3-1.7B (RTX 4060 8GB)

| Config | Metric | Value |
|---|---|---|
| **Best certificate** | asymmetric 8-bit gs=32 | Cert 0.988, PPL Δ +0.16, 1.50× |
| **Best generation** | asymmetric 8-bit gs=16 | 45% identical, PPL Δ +0.04, 1.34× |

### Qwen3-4B (Cross-Model Verification)

| Metric | Value |
|---|---|
| Config tested | asymmetric 8-bit gs=32 |
| Cert | 0.966 (does not transfer cleanly from 1.7B) |
| VRAM | 11.9 GB (exceeds 8GB limit) |
| Gen speed | 3.27× slower than FP16 |
| **Conclusion** | 1.7B config does not transfer to 4B |

## Mathematical Certificate

For each token position `t`:

```
gamma_t = z_t[top1] - z_t[top2]
e_t = ||z_t - z'_t||_inf
safe_t = e_t < gamma_t / 2
```

If `safe_t` is true, the greedy top-1 token is preserved. See `reports/latest.md` for full proof and interpretation.

## Invalidated Results

**Earlier mixed-pack results reporting perfect certificate (cert 1.000) and identical generation are INVALIDATED** because `apply_mixed_packing` did not resolve short module names correctly (used `get_module_by_name(model, "q_proj")` which returns `None`). After fixing module resolution (using suffix-based `find_linear_modules`), packed quantization produced measurable degradation. All final conclusions in this repository are based **only** on post-fix runs.

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Tests

```bash
python -m pytest tests
```

All 74 tests must pass.

## Smoke Test

```bash
python -m cmelt.cli smoke --config configs/qwen3_1_7b.yaml
```

## Full Reproduction

### Qwen3-1.7B Pipeline (requires model download ~3GB)

```bash
# Recommended config: asymmetric 8-bit gs=32
python scripts/run_pipeline.py --config-name qwen3_1_7b \
  quant.symmetric=false quant.group_size=32 quant.bits="[8]"

# Best generation config: asymmetric 8-bit gs=16
python scripts/run_pipeline.py --config-name qwen3_1_7b \
  quant.symmetric=false quant.group_size=16 quant.bits="[8]"
```

### Qwen3-4B Verification

```bash
python scripts/verify_qwen3_4b_asym.py
```

### CLI Commands (step by step)

```bash
python -m cmelt.cli collect-baseline --config configs/qwen3_1_7b.yaml
python -m cmelt.cli search --config configs/qwen3_1_7b.yaml
python -m cmelt.cli verify --config configs/qwen3_1_7b.yaml
python -m cmelt.cli report --config configs/qwen3_1_7b.yaml
```

## Report

The full report is at `reports/latest.md`. It includes certificate definitions, bug fix history, experiment details, asymmetric vs symmetric comparison, group size ablation, Qwen3-4B verification, limitations, and future work.

## Hardware Target

RTX 4060 8GB, Windows + CUDA PyTorch, batch size 1.

## Project Structure

```
cmelt-qwen3/
  reports/latest.md        # Full final report
  configs/                 # YAML configs for 1.7B and 4B
  src/cmelt/               # Core library (certificate, quant, metrics, etc.)
  tests/                   # 74 unit tests
  scripts/                 # Pipeline scripts
  outputs/                 # Experiment results (gitignored except summary files)
```

## What This Is

- ✅ Certificate-aware mixed-bit quantization study
- ✅ Empirical evaluation of int8 packing on Qwen3-1.7B and Qwen3-4B
- ✅ Documentation of failure modes (per-channel, 6-bit, cross-model transfer)
- ✅ Reproduction scripts and test suite

## What This Is NOT

- ❌ Lossless compression system
- ❌ Universal "no performance loss" guarantee
- ❌ Sampling behavior preservation certificate
- ❌ Production-ready deployment package
- ❌ Verified for all prompts or domains outside calibration

## License

MIT
