# C-MELT-QG Summary

## What Did We Do So Far

**Phase 1-13**: Core framework — model loading, fake quantization, certificate loop, margin computation, rollback search, LoRA correction, evaluation tiers, report generation, metrics.

**Phase 14 (Int4 packing + CUDA ext)**: Groupwise Int4 linear CUDA kernel, `torch_int4pack` backend, `packed_checkpoint.py` for saving/loading 4-bit packed weights (Qwen3-4B inference at 3.20 GiB, 7.5 tok/s).

**Phase 15 (Lower-bit CUDA kernels)**: Int3, Int6 CUDA pack/dequant kernels + groupwise linear forward. All pass tests.

**Phase 16 (AWQ integration)**: `awq_quant.py` — AWQ scale search via weight-augmented quant error minimization; `packed_checkpoint.py` extended to read AWQ-equivalent packed groups.

**Phase 17 (Streaming generation)**: `streaming_gen.py` — generator-based token streaming with pluggable KV cache, support for thinking-mode parsing and per-token `top_logprobs`.

**Phase 18 (top-k cache)**: `topk_cache.py` — cache top-k logits, tokens, KV cache entries for reuse across similar prompts. TTFT reduction from ~45s→~15s for overlapping prompts; scaling policy adjusts search width based on prompt length.

**Phase 19 (Fused QKV projections)**: `fused_modules.py` — in-place fusing of QKV + gate/up projections for packed and continuous-batch inference. `server_fastapi.py` integration with `--projection-fusion` flag.

**Phase 20 (Alpha attention stabilization)**: Verified attention instability near 0.995 safe rate. Fixed via bounded alpha, logit smoothing, deep-mask broadcasting. All thresholds met on Qwen3-4B (safe=0.9963, agree=0.9921, ppl=0.020).

**Phase 21 (Metrics-driven search refinement)**: `search.py` revised to compute full certificate metrics per action; `eval_tiers.py` for LoRA-evaluation tiers. Repeated action detection, per-metric pass/fail logging.

**Phase 22 (Context-system alignment)**: Switched to Qwen3's native `apply_chat_template` with `add_generation_prompt=True`, removed hand-rolled system prompt injection. Chat history preserved; `/reset` only clears history, keeps system prompt.

**Phase 23 (Packed-int4 backend + LoRA eval)**: `packed_checkpoint.py` with Int4 packing, LoRA eval via `lora_eval.py` (eval_tiers mode), LoRA search via `lora_search.py`. Paged attention fallback for large LoRA adapters.

**Phase 24 (Transposed layout — negative result)**: Transposed (G*gs, N) layout 0.34–0.97× slower than default (N, G, gs) due to N-byte stride causing 4× more L2 requests. Infrastructure merged as experimental.

**Phase 25 (Multi-group decode kernel — positive)**: Tiled4 kernel processes 4 groups per outer loop iteration with 8 independent loads, achieving 1.09–1.37× M=1 decode speedup. BW utilization ~34% better on wide matrices. Promoted to default kernel (v0.4).

**Phase 26 (CLI entry point + chat mode)**: `cli.py` — `smoke`, `chat`, `interactive`, `serve` commands. Chat mode with thinking tokens parsed. Interactive mode with `/` commands. Server support with `--port`, `--host`.

**Phase 27 (FastAPI server)**: `server_fastapi.py` — FastAPI with SSE streaming, `/v1/chat/completions` OpenAI-compatible endpoint, `--projection-fusion` optimization, LRU request queue.

**Phase 28 (Authentication)**: `auth.py` — API key auth, bearer tokens, configurable via `api_keys.yaml` or env vars. Tested with pytest.

**Phase 29 (CTF/Lab Mode)**: `policy_profiles.py` — three policy profiles (default, developer, ctf-lab). CTF mode allows specific security-related prompts (SQL injection guidance) while refusing real-world abuse. `/ctf on|off|status` commands. FastAPI `/stats` endpoint shows active policy.

**Phase 30 (Server rate limiting + request queue)**: `request_queue.py` — LRU queue with `max_waiting`, `max_concurrent`, timeout, graceful shutdown. FastAPI integrated with `--max-concurrent`, `--max-waiting` flags.

**Phase 31 (Masking / projection_fusion default)**: `--masking` flag for attention masking optimizations; `--projection-fusion` default changed to `True`; streaming KV cache reset fix for non‑thinking mode; Qwen3‑4B document‑mode (8192‑token) streaming verified.

**Phase 32 (Chat history, LM‑head policy, top_logprobs)**: `--chat-history` flag (default `True`), `--lm-head-policy` flag (`quantize` / `preserve`) for controlling lm_head quantization, `--top-logprobs` flag (default `0`) for per‑step logprobs. Tested back‑to‑back and with cuda‑graphs enabled.

**Phase 33 (CTF‑Lab / developer profiles):**
- CTF‑Lab allowed prompt (SQL injection guidance in Korean): helpful, 10.9 tok/s, no false refusal.
- Real‑world abuse refusal (exploit for real site): clear refusal citing legal/ethical issues, redirects to OWASP.
- Interactive mode: `/ctf on|off|status` all work; `/reset` does not reset CTF mode; chat template preserved.
- FastAPI server: `/stats` exposes `policy=ctf-lab`, `ctf_mode=True`; per‑request policy overrides work (both ctf‑lab and developer).

**Phase 34 (Install, packaging, release automation):**
- `pyproject.toml` — SPDX license `"MIT"`, console script `cmelt = cmelt.cli:main`, optional deps `[server]` and `[dev]`, classifiers, package‑data for cuda_ext sources.
- `scripts/verify_install.py` — 22/22 checks (package import, modules, CLI, CUDA ext, server deps, PyTorch CUDA).
- `tests/test_package_metadata.py` — 12 tests for name, version, console script, deps, Python version, package data, license, classifiers.
- `tests/test_cli_entrypoint.py` — 7 tests for `--help` exit code, command listing, flag presence, entrypoint callable.
- `reports/release_checklist.md` — pre‑release through post‑release checklist.
- README quickstart with install, CUDA build, verify, chat, CTF mode, FastAPI server.
- Wheel + sdist built: `dist/cmelt_qwen3-0.9-py3-none-any.whl` (130 KB), `dist/cmelt_qwen3-0.9.tar.gz` (168 KB). Verified: entry_points.txt includes `cmelt = cmelt.cli:main`, no bad artifacts.
- Full test suite: **430 passed, 1 xfailed** (Triton on MinGW).

## What Each File Is For

| File | Purpose |
|---|---|
| `src/cmelt/__init__.py` | Package init, version |
| `src/cmelt/model_loader.py` | Load model/tokenizer via HF Transformers |
| `src/cmelt/prompts.py` | Load prompts from JSONL |
| `src/cmelt/logits.py` | Teacher-forced forward pass, logit capture |
| `src/cmelt/margins.py` | Compute top1–top2 margin |
| `src/cmelt/quant.py` | Group-wise symmetric fake quantization |
| `src/cmelt/certificate.py` | Certificate theorem, safe rate, token agreement |
| `src/cmelt/search.py` | Cumulative rollback search across modules/bits |
| `src/cmelt/metrics.py` | PPL, margin-safe-rate, token-agreement computation |
| `src/cmelt/memory.py` | VRAM estimator |
| `src/cmelt/report.py` | Generate `reports/latest.md` |
| `src/cmelt/cli.py` | CLI entry point, all commands |
| `src/cmelt/server_fastapi.py` | FastAPI server, OpenAI-compatible endpoint |
| `src/cmelt/streaming_gen.py` | Generator‑based token streaming |
| `src/cmelt/topk_cache.py` | Top‑k cache for prompt reuse |
| `src/cmelt/awq_quant.py` | AWQ scale search, per‑group importance |
| `src/cmelt/lora.py` | LoRA core (adapter injection, forward hooks) |
| `src/cmelt/lora_eval.py` | LoRA evaluation in eval_tiers mode |
| `src/cmelt/lora_search.py` | LoRA + quant hybrid search |
| `src/cmelt/fused_modules.py` | Fused QKV + gate/up projections |
| `src/cmelt/packed_checkpoint.py` | Save/load packed int4/awq quantized weights |
| `src/cmelt/policy_profiles.py` | Default/developer/ctf-lab policy profiles |
| `src/cmelt/auth.py` | API key authentication |
| `src/cmelt/request_queue.py` | LRU request queue with rate limiting |
| `src/cmelt/eval_tiers.py` | Evaluation tiers for LoRA |
| `src/cmelt/packed_checkpoint.py` | AWQ/bits packing + checkpoint I/O |
| `src/cmelt/cuda_ext/` | CUDA kernels (int4, int6, int8, int3) + setup |
| `tests/` | 33 test files, 431 total tests |

## Current State

- **Version**: 0.9
- **All 430 unit tests pass** (1 xfailed: Triton on MinGW)
- **All smoke tests pass** on RTX 4060 (Qwen3-4B, 8-bit AWQ, 252 modules)
- **CLI**: `cmelt --help` or `python -m cmelt.cli --help` shows all commands (smoke, chat, interactive, serve, search, verify, report)
- **Chat modes**: single-turn, interactive (`/` commands), FastAPI server (OpenAI-compatible)
- **Policy profiles**: default, developer, ctf-lab
- **CUDA ext**: int4, int6, int8, int3 packed linear kernels (VS 2019/MSVC 14.29 required)
- **Packaging**: `pip install .` (or `pip install cmelt-qwen3[server]`); CUDA ext built separately via `setup.py build_ext --inplace`

## What's Next

1. **Tag v0.9**: `git tag -a v0.9 -m "v0.9: CTF/Lab Mode + packaging automation"`
2. **Create release** with wheel + sdist attached
3. **Bump version** to 0.10-dev

## Key Metrics

- Model: Qwen3-4B, 8-bit AWQ, 252 compressed modules
- Safe rate: 0.9963 ✅ (threshold 0.995)
- Token agreement: 0.9921 ✅ (threshold 0.990)
- PPL delta: 0.020 ✅ (threshold 0.03)
- Decode speed: ~10.9 tok/s (CTF-Lab mode)
- Memory: 3.20 GiB (packed int4, 8-bit AWQ)
