# C-MELT-QG

**Certified Margin-Energy Low-bit Compression for Qwen3 — v0.9**

Int8 group-wise packing with AWQ scaling and a custom CUDA kernel (tiled4 decode kernel) enables **end-to-end Qwen3-4B workflow on RTX 4060 8GB**: pack (7772 MB), load (4904 MB), generate (4973 MB), and evaluate (5379 MB). **99.37% certificate rate at ~8.8–10.2 tok/s.** v0.6.1 includes a **FastAPI production server** with **KV-cached SSE streaming (10.4 tok/s — matching non-streaming speed)**, async request queue, optional API key auth, and all endpoints validated on real RTX 4060 hardware (11/11 auth, 8/8 robustness, 8 streamer tests passed, ~1.9 GB VRAM headroom).

This is NOT a lossless compression system. It is a certificate-driven quantization study under a calibration distribution.

> ⚠ **Small eval results are not sufficient for final profile selection.**
> Phase 18 showed a 0.009 cert drop when Config I moved from 520-token eval
> to 9199-token eval. Mixed 8/6-bit profiles (Config I, Config E) are
> **experimental only**. The sole recommended profile is **8-bit v0.2**.
> See [`reports/profile_selection_policy.md`](reports/profile_selection_policy.md)
> for the eval tier policy and gating rules.

## Final Results

### Qwen3-1.7B (Packed Checkpoint)

| Metric | Value |
|---|---|
| Cert rate | **0.9985** (no-fusion vs fusion) |
| Token agreement | 0.9985 |
| PPL delta | **0.0000** (identical) |
| Real-task exact match | **33/33 (100%)** |
| Generation speed (fusion, 256 tok) | **11.41 tok/s** |
| Generation speed (fusion, 512 tok) | **11.34 tok/s** |
| Peak VRAM | 2091 MB |
| Projection fusion calls/step | **144** (was 252, 43% reduction) |

### Qwen3-4B (Packed Checkpoint — Fits 8GB)

**v0.9 Default** (`alpha_attn_stable` + tiled4 decode kernel + **projection fusion** + FastAPI serving runtime + **CTF/Lab Mode**):

Projection fusion (enabled by default) reduces `PackedIntLinear` forward calls per decoder layer from 252 to 144 (43% reduction) by fusing q/k/v and gate/up projections into single kernel launches. Average decode speedup: **1.1436× (14.4%)** across all prompt lengths. VRAM impact: negligible (+0.04 GB). Disable via `--no-projection-fusion`.

### FastAPI Benchmark (RTX 4060, validated 2026-07-05)

| Endpoint | Metric | Value |
|----------|--------|-------|
| POST /generate (64 tok) | Throughput | **10.4 tok/s** |
| POST /generate (range) | Throughput | 7.3–10.6 tok/s |
| POST /generate_stream (streamer, 64 tok) | Throughput | **10.4 tok/s** |
| POST /generate_stream (manual, 64 tok) | Throughput | 2.29 tok/s |
| POST /batch_generate bs=4 | Combined throughput | **30.2 tok/s** |
| First-token latency (streamer) | SSE latency | **~3.1s** |
| First-token latency (manual) | SSE latency | ~13.8s |
| Concurrent requests (3) | Serialized via queue | 4.56s total |
| VRAM (idle) | GPU memory | 6297 MB / 8188 MB |
| Robustness | Invalid input handling | All return 422 |

| Metric | Value |
|---|---|
| Cert rate (robust, 9199 tok) | **0.993695** |
| Wilson lower 95% | 0.991859 |
| Token agreement | 0.994673 |
| PPL delta | **+0.0002** |
| Flipped tokens | 49/9199 (0.53%) |
| Generation speed (decode) | **~8.8–10.2 tok/s** (tiled4 kernel, ×1.183 vs previous) |
| Load peak VRAM | 4904 MB |
| Generation peak VRAM | ~5000 MB |
| Cert eval peak VRAM | 5379 MB |
| Compression vs FP16 | 1.78× |
| Real-task exact match | 75.8% |
| Thinking-mode score | 1.70/2 |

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
12. **Phase 12**: Streaming CPU/GPU pack: load on CPU → collect stats on GPU → pack on CPU. Cuts packing peak from 12279 MB to **7772 MB** — end-to-end 8GB workflow achieved
13. **Phase 13**: Real-task evaluation: packed Qwen3-4B evaluated on 33 prompts across 15 categories. Usable on real tasks: 4.5 tok/s, 4968 MB, 90.9% first-20 match, cert 0.991. Summarization/math/thinking-mode identical to FP16.
14. **Phase 14-19**: Lower-bit CUDA (4/6-bit), true 6-bit packing, mixed 8/6-bit tuning, eval protocol hardening. Mixed-bit fails robust validation — 8-bit remains sole default.
15. **Phase 20**: Robust AWQ calibration (4→64 prompts) + per-module alpha tuning → `alpha_attn_stable` (v0.3): cert 0.9937, PPL Δ +0.0002.
16. **Phase 21**: Thinking-mode validation: packed v0.3 passes all criteria (score 1.70/2, cert 0.991).
17. **Phase 22**: CUDA kernel optimization: decode 1.88× faster, prefill 12.3× faster via hybrid dispatch.
18. **Phase 23**: Model-level gen benchmark: v0.3 decode 1.4–4.4× faster than FP16, 1024-token gen fits 8GB (5143 MB).
19. **Phase 24**: Weight layout transpose — negative result (0.34–0.97× slower than default). Infrastructure merged as experimental.
20. **Phase 25**: Multi-group register-tiled decode kernel (tiled4): 1.09–1.37× M=1 decode speedup.
21. **Phase 25b — v0.4**: Model-level validation: ×1.183 mean decode speedup, zero quality regression. tiled4 promoted to default. **v0.4 release.**
22. **Phase 26 — v0.5**: Serving runtime: CLI chat, interactive REPL, HTTP API server with `/generate` and `/batch_generate`. Batch gen scales linearly (30.3 tok/s at bs=4). **v0.5 release.**
23. **Phase 27 — v0.6**: FastAPI production server with SSE streaming (`/generate_stream`), async request queue (FIFO, max_concurrent, timeouts), and optional API key auth. Stdlib server preserved as `--server-backend stdlib`. **v0.6 release candidate.**
    24. **Phase 27b — v0.6 finalized**: Real RTX 4060 validation of all endpoints. 10.61 tok/s non-streaming, 2.29 tok/s streaming, 30.2 tok/s batch bs=4, 16/16 robustness/auth/queue tests passed. Pydantic input validation added. VRAM stable at ~6300 MB. **v0.6 release.**
    25. **Phase 28 — v0.6.1**: Streamer-mode SSE generation. 10.4 tok/s streaming (4.5x vs manual). KV-cached TextIteratorStreamer.
    26. **Phase 28b — v0.6.2**: Chat template hotfix. Qwen chat mode default for all endpoints.
    27. **Phase 29 — v0.7**: Coding preset (+10% via prompt_lookup_num_tokens=3). Speculative decoding investigated (not viable on 8GB with separate draft model). `--preset coding`, `--preset korean-coding`, `--speculative` (experimental) flags. 15 new preset tests. ~10 tok/s coding benchmarked.
    28. **Phase 30 — v0.8 decode bottleneck profile**: Identified PackedIntLinear calls as the bottleneck — 72.9% of decode time spent in tiled4 kernel. Count: 252 PackedIntLinear forward calls per decode step (36 layers × 7 modules).
    29. **Phase 31 — v0.8 projection fusion**: Fused q/k/v and gate/up projections into single `PackedIntLinear` calls per layer. Calls reduced from 252 to 144 (43% reduction). Average decode speedup: **1.1436× (14.4%)**. Bug fixes: monkey-patching → wrapper modules (11–31× slowdown eliminated), free_original=True to avoid VRAM thrashing, past_key_value bugfix for KV cache. **Phase 32 — Robust validation**: Cert/PPL 0.9985 token agreement, PPL delta 0.0, 33/33 real-task exact match, 11.34–11.41 tok/s long-gen, −9.66 MB VRAM delta, no memory leak. **Promoted to v0.8 default (opt-out via `--no-projection-fusion`).**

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

### Pack a model (streaming — fits 8GB)

```bash
# 1.7B
python -m cmelt.cli pack-model-streaming --config configs/phase11/qwen3_1_7b_awq_E_cuda_groupwise.yaml

# 4B (peaks at 7772 MB on RTX 4060)
python -m cmelt.cli pack-model-streaming --config configs/phase11/qwen3_4b_pack_cuda_groupwise.yaml
```

### Chat Template (v0.6.2+)

**Qwen chat mode is now the default.** All `chat`, `interactive`, and `serve` endpoints use `tokenizer.apply_chat_template()` to send structured conversation messages (`<|im_start|>system/user/assistant`) instead of raw text.

```bash
# Chat template is ON by default — works out of the box:
python -m cmelt.cli chat --packed outputs/qwen3_4b/packed --prompt "Hello"

# Custom system prompt (Korean):
python -m cmelt.cli interactive --packed outputs/qwen3_4b/packed \
  --system-prompt "너는 한국어로 짧고 자연스럽게 답하는 AI assistant다."

# Raw text completion (opt out of chat template):
python -m cmelt.cli chat --packed outputs/qwen3_4b/packed --prompt "The capital of France is" --no-chat-template
```

### Coding Preset (v0.7+)

```bash
# Coding mode (low temperature, concise, code-first)
python -m cmelt.cli chat --packed outputs/qwen3_4b/packed --preset coding --prompt "Write a FastAPI route"

# Korean coding mode
python -m cmelt.cli chat --packed outputs/qwen3_4b/packed --preset korean-coding --prompt "파이썬으로 CSV 읽는 함수"

# With explicit token limit
python -m cmelt.cli chat --packed outputs/qwen3_4b/packed --preset coding --max-new-tokens 512
```

### Speculative Decoding (v0.7+, experimental)

```bash
# Requires extra ~1.5 GB VRAM for draft model
python -m cmelt.cli chat --packed outputs/qwen3_4b/packed --speculative \
  --draft-model Qwen/Qwen2.5-0.5B-Instruct
```

**Known limitation**: Speculative decoding with a separate draft model is **slower** on RTX 4060 8GB (0.27× baseline) due to VRAM contention between target and draft models. Recommended only on GPUs with 12+ GB VRAM.

### Four serving modes (v0.6+)

```bash
# One-shot generation
python -m cmelt.cli chat --packed outputs/qwen3_4b/packed --prompt "The capital of France is"

# Interactive REPL
python -m cmelt.cli interactive --packed outputs/qwen3_4b/packed

# HTTP API server (FastAPI, default — streaming, queue, auth)
python -m cmelt.cli serve --packed outputs/qwen3_4b/packed --port 8080
# Then: curl http://127.0.0.1:8080/generate -d '{"prompt":"Hello"}'

# Streaming with SSE
# curl -N -X POST http://127.0.0.1:8080/generate_stream -H "Content-Type: application/json" -d '{"prompt":"Hello"}' --no-buffer

# With API key
python -m cmelt.cli serve --packed outputs/qwen3_4b/packed --api-key my-secret --max-concurrent 2 --queue-size 10

# Stdlib server (fallback)
python -m cmelt.cli serve --packed outputs/qwen3_4b/packed --server-backend stdlib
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
# Build CUDA extension
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64
set DISTUTILS_USE_SDK=1
cd src\cmelt\cuda_ext
python setup.py build_ext --inplace
copy build\lib.win-amd64-cpython-311\cmelt\cuda_ext\_C.cp311-win_amd64.pyd .
cd ..\..\..

# Run all tests
python -m pytest tests -v --tb=short

# Streaming pack Qwen3-4B (fits 8GB)
python -m cmelt.cli pack-model-streaming --config configs/phase11/qwen3_4b_pack_cuda_groupwise.yaml

# Load packed checkpoint and generate
python -c "
from transformers import AutoTokenizer, AutoModelForCausalLM
from cmelt.packed_checkpoint import load_packed_model
import torch

tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B', trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-4B', torch_dtype=torch.float16, device_map='cpu', trust_remote_code=True)
model = load_packed_model(model, 'outputs/phase12/qwen3_4b_streaming/packed', device='cuda')
inputs = tokenizer('The capital of France is', return_tensors='pt').to('cuda')
out = model.generate(**inputs, max_new_tokens=20, do_sample=False, pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(out[0], skip_special_tokens=True))
"

# Certificate eval (small, 5 prompts)
python -m cmelt.cli verify --config configs/qwen3_1_7b.yaml

# Generation eval
python scripts/phase11d_gen_eval.py --packed-dir outputs/phase12/qwen3_4b_streaming/packed
```

## Known Limitations

- ~~Packing requires >8GB~~ ✅ **Streaming pack (Phase 12) fits 8GB**: uses CPU for packing after a brief GPU stats-collection forward pass. Peak VRAM: 7772 MB.
- ~~AWQ calibration limited~~ ✅ **Improved to 64 prompts (Phase 20)**: PPL delta reduced from +0.342 to +0.0002.
- ~~Thinking mode verified~~ ✅ **Passes (Phase 21)**: score 1.70/2, cert 0.991 on thinking prompts.
- **8-bit is the default, 6-bit is memory-saving**: The CUDA extension supports 8-bit (stable default, cert 0.9937), true 6-bit (memory-saving profile, 21% smaller, cert 0.982), and 4-bit (fails cert). 4-bit and mixed-bit are not recommended (best cert 0.936).
- **tiled4 kernel is M=1 decode only**: M≥32 uses dequant+cuBLAS hybrid. Prefill speed unchanged.
- **Windows only for CUDA extension**: The custom kernel is built for Windows + MSVC. Linux users can use `torch_dequant` or the Triton fallback.
- **Generation identical rate 30-55%**: First-20 match is high (90-100%), but later tokens diverge due to cumulative quantization drift.
- **HTTP server (stdlib) is single-threaded**: Use `--server-backend fastapi` (default) for production with streaming, queue, and auth.

## Next Roadmap

- **CTF/Lab Mode**: System-prompt-based policy profiles for legal CTF/wargame challenges (`--policy ctf-lab`). `/ctf on|off|status` interactive commands. Korean+English auto-detection. Server API support. Does not modify model weights or disable safety. See [summary.md](summary.md) for details.

1. ~~Streaming/lazy packing~~ ✅ Done (Phase 12)
2. ~~Real-task usability eval~~ ✅ Done (Phase 13)
3. ~~Lower-bit CUDA kernels~~ ✅ Done (Phase 14)
4. ~~True 6-bit packing~~ ✅ Done (Phase 15)
5. ~~Thinking-mode verification~~ ✅ Done (Phase 21)
6. ~~Larger AWQ calibration~~ ✅ Done (Phase 20)
7. ~~Model-level gen benchmark~~ ✅ Done (Phase 23)
8. ~~CUDA kernel optimization (tiled4)~~ ✅ Done (Phase 25/25b, default)
9. ~~Serving runtime (CLI chat, REPL, HTTP API)~~ ✅ Done (Phase 26, v0.5)
10. ~~Streaming server, request queue, auth~~ ✅ Done (Phase 27, v0.6)
11. ~~Projection fusion (Phase 30-32)~~ ✅ Done (Phase 31-32, v0.8 default)
11. **CUDA int6 kernel optimization** (currently 1.7-2.4× slower than int8)
12. **Multi-GPU support**: Extend beyond single-GPU inference
13. **CUTLASS/WMMA kernel**: Replace naive CUDA kernel with Tensor Core operations for additional speedup
14. **Triton on Windows**: Re-evaluate Triton kernel when it becomes available on Windows

## What This Is

- Certificate-aware int8 quantization study for Qwen3
- Empirical evaluation of AWQ packing on Qwen3-1.7B and Qwen3-4B
- Custom CUDA kernel for fused dequant + matmul
- Packed checkpoint format for portable quantized model storage
- Documentation of failure modes (per-channel, 6-bit, meta-device)

## Quickstart

### Requirements

| Component | Version |
|-----------|---------|
| Python | 3.10 – 3.12 |
| PyTorch | 2.0+ (CUDA 12+ recommended) |
| CUDA Toolkit | 12.1 (for CUDA extension) |
| C++ Compiler | VS 2019 Build Tools / MSVC 14.29 |
| GPU | RTX 4060 8GB (target), 8GB+ VRAM |

**Windows CUDA build note**: VS 2022 Build Tools 17.14+ (MSVC 14.44) may fail with `STL1002` assertion against CUDA 12.1. Use VS 2019 Build Tools (MSVC 14.29).

### Install

```bash
# From PyPI
pip install cmelt-qwen3

# With server dependencies
pip install cmelt-qwen3[server]

# From source (development)
git clone <repo>
cd cmelt-qwen3
pip install -e .[server,dev]
```

### Build CUDA Extension (optional, for GPU inference)

```bat
:: Activate VS 2019 toolchain
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64
set DISTUTILS_USE_SDK=1

cd src\cmelt\cuda_ext
python setup.py build_ext --inplace

:: The --inplace copy step may fail; manually copy if needed:
copy build\lib.win-amd64-cpython-311\cmelt\cuda_ext\_C.cp311-win_amd64.pyd .
```

### Verify Installation

```bash
python scripts/verify_install.py
```

### Run Inference

```bash
# Basic generation with a packed checkpoint
python -m cmelt.cli chat --packed outputs/qwen3_4b/packed --prompt "Hello, how are you?"

# Interactive REPL
python -m cmelt.cli interactive --packed outputs/qwen3_4b/packed

# With CTF/Lab Mode
python -m cmelt.cli chat --packed outputs/qwen3_4b/packed --policy ctf-lab --prompt "CTF web challenge help"

# With coding preset
python -m cmelt.cli chat --packed outputs/qwen3_4b/packed --preset coding --prompt "Write a Python function to sort a list"
```

### Start FastAPI Server

```bash
python -m cmelt.cli serve --packed outputs/qwen3_4b/packed --server-backend fastapi --port 8080

# With API key and CTF/Lab Mode
python -m cmelt.cli serve --packed outputs/qwen3_4b/packed --server-backend fastapi --policy ctf-lab --api-key my-secret

# Test server health
curl http://127.0.0.1:8080/health

# Generate text
curl -X POST http://127.0.0.1:8080/generate -H "Content-Type: application/json" -d '{"prompt":"Hello","max_new_tokens":32}'
```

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
      server.py               # HTTP API server (stdlib, blocking)
      server_fastapi.py       # FastAPI server (streaming, queue, auth)
      request_queue.py        # Async request queue
      batch_gen.py            # Static batch generation
      cuda_ext/               # Custom CUDA extension
      tests/                    # Unit tests (430 pass, 1 xfailed)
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
