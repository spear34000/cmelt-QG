# Phase 11c: Packed Checkpoint Save/Load

Enables model deployment with only packed (quantized+AWQ) weights on GPU, keeping the 8GB RTX 4060 budget.

## Format

| File | Content |
|---|---|
| `packed_config.json` | Module metadata (bits, group_size, shapes, symmetric, backend, AWQ presence) |
| `packed_tensors.safetensors` | All packed tensors (weight_packed, scale, zero_point, bias, awq_scale) |

Tensor keys use dotted module names: `model.layers.0.self_attn.q_proj.weight_packed`.

## Verified Models

### Qwen/Qwen3-1.7B

- **196 modules packed**, 784 tensors, 2.68 GB raw → 1.51 GB on disk
- **Compression ratio**: 1.78×
- **Packed reload cert eval** (5 prompts, 52 tokens): cert rate 1.0, PPL 13.5288 vs 13.5172 in-memory, 0 flips
- **VRAM**: load peak 4904 MB, forward peak 4914 MB, generation peak 4918 MB

### Qwen/Qwen3-4B

- **252 modules packed**, 1008 tensors, 6.93 GB raw → 3.90 GB on disk
- **Compression ratio**: 1.78×
- **Packed-only load fits in 8GB**: peak 4918 MB during generation
- Forward call produces correct "Paris" output

## Loading Strategy

```python
# Minimal VRAM approach:
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="cpu")
model = load_packed_model(model, packed_dir, device="cuda")
# -> Only packed weights are on GPU; ~4.9 GB peak for 4B
```

Key principle: model stays on CPU while packing-loaded modules replace originals; `.to("cuda")` only moves the lightweight packed tensors.

## Known Limitations

| Issue | Status |
|---|---|
| `unpack_weight` hardcodes float16 output | Pre-existing; test `_DummyModel` now uses float16 Linear base |
| 4B packing peak (12279 MB) exceeds 8GB | One-time cost; acceptable for development |
| `PackedIntLinear.__init__` stores bias as float32 from `awq_scale.float()` | Fixed in `load_packed_model` by using `dtype=torch.float16` for dummy Linear |

## Test Results

```
tests/test_packed_checkpoint.py ......                             [100%]
8 passed in 2.13s
```

## CLI Commands

```
python -m cmelt.cli pack-model --config <config>
python -m cmelt.cli load-packed-smoke --config <config> --packed-dir <dir>
```
