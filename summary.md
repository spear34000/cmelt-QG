# C-MELT-QG

Int8 group-wise AWQ packing with a custom CUDA kernel for Qwen3 on RTX 4060 8GB.

## Achievement

**Qwen3-4B inference fits 8GB VRAM for the first time:** 4.2 tok/s, 99.17% certificate rate, 4973 MB peak VRAM.

| Metric | 1.7B Packed | 4B Packed |
|---|---|---|
| Cert rate | 1.000000 | 0.991738 |
| PPL delta | +0.004 | +0.342 |
| Flipped tokens | 0/52 | 76/9199 |
| Gen speed | fast | 4.2 tok/s |
| Peak VRAM | 2231 MB | 4973 MB |
| Compression | 1.78× | 1.78× |
| Fits 8GB? | YES | YES |

## Recommended Backend

`cuda_groupwise_int8` — custom CUDA fused dequant+matmul kernel.

```yaml
backend: cuda_groupwise_int8
bits: 8
group_size: 32
symmetric: false
```

## Known Limitations

- Only inference fits 8GB; the packing step peaks at ~12.3 GB
- CUDA kernel supports 8-bit only; 4/6-bit falls back to torch_dequant
- Generation identical rate 30% (first-20 agreement 100%)
- Thinking mode not verified
- Windows-only CUDA extension

## Next

- Lower-bit CUDA kernels (4/6-bit)
- Streaming packing to fit 8GB
- Thinking mode verification
- More calibration data for better quality

Full report: `reports/latest.md`
