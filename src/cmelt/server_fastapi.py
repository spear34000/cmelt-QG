"""FastAPI production server for C-MELT-QG packed models.

Provides streaming, request queueing, and optional API key auth.

Usage:
    python -m cmelt.cli serve --packed outputs/qwen3_4b/packed --host 127.0.0.1 --port 8080 --server-backend fastapi
"""
import json
import os
import time
import asyncio
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional, Any

import torch
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

from cmelt.batch_gen import single_generate, static_batch_generate
from cmelt.request_queue import RequestQueue, QueueFullError
from cmelt.streaming_gen import STREAMING_MODES, stream_generate_manual


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_new_tokens: int = Field(default=65536, ge=1, le=65536)
    temperature: float = Field(default=0.0, ge=0.0, le=10.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=1)
    do_sample: bool = False
    preset: Optional[str] = Field(default=None, description="Generation preset (overrides sampling params)")
    policy: Optional[str] = Field(default=None, description="Policy profile (default/strict/developer/security-research/ctf-lab)")
    ctf_mode: Optional[bool] = Field(default=None, description="Enable CTF/Lab mode")


class BatchGenerateRequest(BaseModel):
    prompts: list[str] = Field(..., min_length=1, max_length=16)
    max_new_tokens: int = Field(default=65536, ge=1, le=65536)
    temperature: float = Field(default=0.0, ge=0.0, le=10.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=1)
    do_sample: bool = False
    preset: Optional[str] = Field(default=None, description="Generation preset (overrides sampling params)")
    policy: Optional[str] = Field(default=None, description="Policy profile (default/strict/developer/security-research/ctf-lab)")
    ctf_mode: Optional[bool] = Field(default=None, description="Enable CTF/Lab mode")


_global_model = None
_global_tokenizer = None
_global_device = "cuda"
_global_queue: Optional[RequestQueue] = None
_global_api_key: Optional[str] = None
_global_server_start: float = 0.0
_global_stats = {
    "requests_served": 0,
    "total_generated_tokens": 0,
    "total_generation_time": 0.0,
}


def verify_api_key(authorization: Optional[str] = None) -> bool:
    if _global_api_key is None:
        return True
    if authorization is None:
        return False
    if authorization.startswith("Bearer "):
        return authorization[7:] == _global_api_key
    return authorization == _global_api_key


async def get_api_key(request: Request) -> str:
    auth = request.headers.get("Authorization") or request.query_params.get("api_key")
    if _global_api_key is None:
        return True
    token = (auth or "").removeprefix("Bearer ").strip()
    if token != _global_api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return True


_global_streaming_mode = "streamer"
_global_chat_template = True
_global_system_prompt = "You are a helpful assistant."
_global_enable_thinking = False
_global_preset = None
_global_speculative = False
_global_draft_model = None
_global_num_assistant_tokens = 5
_global_projection_fusion = False
_global_policy = "default"
_global_ctf_mode = False
_global_system_prompt_mode = "merge"
_global_gen_kwargs = {}  # default gen kwargs from preset

PRESETS = {
    "coding": {
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 50,
        "do_sample": True,
        "system_prompt": "You are a concise coding assistant. Provide correct code first, then short explanation. Avoid unnecessary reasoning.",
    },
    "korean-coding": {
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 50,
        "do_sample": True,
        "system_prompt": "너는 간결한 개발 도우미다. 먼저 정답 코드부터 주고, 설명은 짧게 해라.",
    },
}


def _apply_preset(params: dict) -> dict:
    """Apply preset overrides to generation params if a preset is set."""
    preset_name = params.get("preset") or _global_preset
    if preset_name is None:
        return params
    preset = PRESETS.get(preset_name)
    if preset is None:
        return params
    overrides = {}
    for key in ("temperature", "top_p", "top_k", "do_sample"):
        if key in preset:
            overrides[key] = preset[key]
    result = dict(params)
    result.update(overrides)
    return result


def _resolve_system_prompt(request_params: dict) -> str:
    """Resolve the system prompt from policy profile, preset, and request params."""
    from cmelt.policy_profiles import resolve_policy_profile, merge_system_prompt

    policy_name = request_params.get("policy") or _global_policy
    ctf_on = request_params.get("ctf_mode") if request_params.get("ctf_mode") is not None else _global_ctf_mode
    if ctf_on:
        policy_name = "ctf-lab"

    profile = resolve_policy_profile(policy_name)
    preset_name = request_params.get("preset") or _global_preset or _global_gen_kwargs.get("preset")
    preset_prompt = None
    if preset_name and preset_name in PRESETS:
        preset_prompt = PRESETS[preset_name].get("system_prompt")

    return merge_system_prompt(
        policy_prompt=profile["system_prompt"],
        preset_prompt=preset_prompt,
        custom_system_prompt=_global_system_prompt,
        mode=_global_system_prompt_mode,
    )


def _format_prompt(prompt: str, params: Optional[dict] = None) -> str:
    """Apply chat template if enabled. Returns formatted prompt text."""
    if not _global_chat_template:
        return prompt
    tokenizer = _global_tokenizer
    if tokenizer is None:
        return prompt
    system_prompt = _resolve_system_prompt(params or {})
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    try:
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if _global_enable_thinking:
            kwargs["enable_thinking"] = True
        return tokenizer.apply_chat_template(messages, **kwargs)
    except (TypeError, ValueError):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            return prompt


async def streaming_generate(params: dict, result_queue: asyncio.Queue):
    """Worker function called by the request queue for streaming.

    Dispatches to streamer (model.generate + KV cache, fast) or
    manual (token-by-token loop, slow) based on _global_streaming_mode.
    """
    if _global_streaming_mode == "streamer":
        await _streaming_generate_streamer(params, result_queue)
    else:
        await _streaming_generate_manual(params, result_queue)


async def _streaming_generate_streamer(params: dict, result_queue: asyncio.Queue):
    """Streaming generation using model.generate() with KV cache.

    model.generate() with TextIteratorStreamer runs in a background thread.
    This avoids blocking the asyncio event loop and benefits from
    Hugging Face's KV caching (use_cache=True).
    """
    params = _apply_preset(params)
    prompt = _format_prompt(params["prompt"], params)
    max_new_tokens = params.get("max_new_tokens", 65536)
    temperature = params.get("temperature", 0.0)
    top_p = params.get("top_p", 1.0)
    top_k = params.get("top_k", 50)
    do_sample = params.get("do_sample", False)

    from threading import Thread
    from cmelt.streaming_gen import _StreamerEventCollector

    model = _global_model
    tokenizer = _global_tokenizer
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]

    streamer = _StreamerEventCollector(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        streamer=streamer,
        use_cache=True,
    )
    if temperature > 0 and do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
        gen_kwargs["top_k"] = top_k

    # Speculative decoding support (if enabled and draft model available)
    if _global_speculative and _global_draft_model is not None:
        gen_kwargs["assistant_model"] = _global_draft_model
        gen_kwargs["num_assistant_tokens"] = _global_num_assistant_tokens

    t0 = time.time()
    thread = Thread(
        target=model.generate,
        args=(input_ids,),
        kwargs=gen_kwargs,
        daemon=True,
    )
    thread.start()

    try:
        for text in streamer:
            await result_queue.put({
                "type": "token",
                "text": text,
                "index": streamer.generated_tokens,
            })
    except Exception as e:
        await result_queue.put({"type": "error", "error": f"Streaming failed: {e}"})
        thread.join(timeout=5)
        return

    thread.join()
    elapsed = time.time() - t0
    tok_count = streamer.generated_tokens
    _global_stats["requests_served"] += 1
    _global_stats["total_generated_tokens"] += tok_count
    _global_stats["total_generation_time"] += elapsed

    await result_queue.put({
        "type": "done",
        "tokens_generated": tok_count,
        "elapsed_s": round(elapsed, 3),
        "tokens_per_sec": round(tok_count / elapsed, 2) if elapsed > 0 else 0.0,
    })


async def _streaming_generate_manual(params: dict, result_queue: asyncio.Queue):
    """Original manual token-by-token loop without KV cache (fallback).

    This is the v0.6 streaming mode. ~3-5x slower than the streamer path.
    """
    params = _apply_preset(params)
    prompt = _format_prompt(params["prompt"], params)
    max_new_tokens = params.get("max_new_tokens", 65536)
    temperature = params.get("temperature", 0.0)
    top_p = params.get("top_p", 1.0)
    top_k = params.get("top_k", 50)
    do_sample = params.get("do_sample", False)

    model = _global_model
    tokenizer = _global_tokenizer
    device = next(model.parameters()).device

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]
    attention_mask = inputs.get("attention_mask")

    t0 = time.time()
    total_tokens = 0

    for _ in range(max_new_tokens):
        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits[:, -1, :]

        if do_sample and temperature > 0:
            logits = logits / temperature
            probs = torch.nn.functional.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = logits.argmax(dim=-1, keepdim=True)

        next_token_id = next_token.item()
        total_tokens += 1
        token_text = tokenizer.decode([next_token_id], skip_special_tokens=False)

        await result_queue.put({
            "type": "token",
            "text": token_text,
            "index": total_tokens,
        })

        input_ids = torch.cat([input_ids, next_token], dim=1)
        if attention_mask is not None:
            attention_mask = torch.cat(
                [attention_mask, torch.ones((1, 1), dtype=torch.long, device=device)],
                dim=1,
            )

        if next_token_id == tokenizer.eos_token_id:
            break

    elapsed = time.time() - t0
    _global_stats["requests_served"] += 1
    _global_stats["total_generated_tokens"] += total_tokens
    _global_stats["total_generation_time"] += elapsed

    await result_queue.put({
        "type": "done",
        "tokens_generated": total_tokens,
        "elapsed_s": round(elapsed, 3),
        "tokens_per_sec": round(total_tokens / elapsed, 2) if elapsed > 0 else 0.0,
    })


async def sse_generator(request: Request, params: dict) -> AsyncGenerator[str, None]:
    """SSE generator that reads from the request queue and yields events."""
    try:
        result_queue = await _global_queue.submit(params)
    except QueueFullError as e:
        yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
        return

    while True:
        try:
            if await request.is_disconnected():
                break
            item = await asyncio.wait_for(result_queue.get(), timeout=30.0)
            if item["type"] == "done":
                yield f"data: {json.dumps(item)}\n\n"
                break
            yield f"data: {json.dumps(item)}\n\n"
        except asyncio.TimeoutError:
            continue


def nonstream_generate(params: dict) -> dict:
    params = _apply_preset(params)
    prompt = _format_prompt(params["prompt"], params)

    gen_kwargs = dict(
        max_new_tokens=params.get("max_new_tokens", 65536),
        temperature=params.get("temperature", 0.0),
        top_p=params.get("top_p", 1.0),
        top_k=params.get("top_k", 50),
        do_sample=params.get("do_sample", False),
    )

    # Speculative decoding support
    if _global_speculative and _global_draft_model is not None:
        gen_kwargs["assistant_model"] = _global_draft_model
        gen_kwargs["num_assistant_tokens"] = _global_num_assistant_tokens

    result = single_generate(
        _global_model,
        _global_tokenizer,
        prompt,
        **gen_kwargs,
    )
    _global_stats["requests_served"] += 1
    _global_stats["total_generated_tokens"] += result["tokens_generated"]
    _global_stats["total_generation_time"] += result["elapsed_s"]
    return result


@asynccontextmanager
async def lifespan(app: FastAPI):
    queue = RequestQueue(
        process_fn=streaming_generate,
        max_concurrent=_global_queue_max_concurrent,
        queue_size=_global_queue_size,
        request_timeout=_global_request_timeout,
    )
    global _global_queue
    _global_queue = queue
    await queue.start()
    global _global_server_start
    _global_server_start = time.time()
    yield
    await queue.stop()


app = FastAPI(
    title="C-MELT-QG Serving API",
    version="0.7",
    lifespan=lifespan,
    docs_url="/docs" if os.environ.get("CMELT_DISABLE_DOCS") != "1" else None,
    redoc_url=None,
)

_global_queue_max_concurrent = 1
_global_queue_size = 0
_global_request_timeout = None


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": _global_model is not None}


@app.get("/stats", dependencies=[Depends(get_api_key)])
async def stats():
    elapsed = time.time() - _global_server_start if _global_server_start > 0 else 0
    avg_speed = (
        _global_stats["total_generated_tokens"] / _global_stats["total_generation_time"]
        if _global_stats["total_generation_time"] > 0 else 0
    )
    qstats = _global_queue.get_stats() if _global_queue else {}
    return {
        "uptime_sec": round(elapsed, 1),
        "requests_served": _global_stats["requests_served"],
        "total_generated_tokens": _global_stats["total_generated_tokens"],
        "total_generation_time_sec": round(_global_stats["total_generation_time"], 3),
        "avg_tokens_per_sec": round(avg_speed, 2),
        "device": _global_device,
        "queue": qstats,
        "speculative": _global_speculative,
        "preset": _global_preset,
        "projection_fusion": _global_projection_fusion,
        "policy": _global_policy,
        "ctf_mode": _global_ctf_mode,
        "system_prompt_mode": _global_system_prompt_mode,
    }


@app.post("/generate", dependencies=[Depends(get_api_key)])
async def generate(req: GenerateRequest):
    try:
        result = await asyncio.get_event_loop().run_in_executor(
            None, nonstream_generate, req.model_dump()
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate_stream", dependencies=[Depends(get_api_key)])
async def generate_stream(request: Request, req: GenerateRequest):
    return StreamingResponse(
        sse_generator(request, req.model_dump()),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/batch_generate", dependencies=[Depends(get_api_key)])
async def batch_generate(req: BatchGenerateRequest):
    try:
        results = static_batch_generate(
            _global_model,
            _global_tokenizer,
            req.prompts,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            do_sample=req.do_sample,
        )
        _global_stats["requests_served"] += 1
        total_gen = sum(r["tokens_generated"] for r in results)
        _global_stats["total_generated_tokens"] += total_gen
        _global_stats["total_generation_time"] += results[0]["elapsed_s"]
        return {
            "results": [
                {"text": r["text"], "tokens_generated": r["tokens_generated"]}
                for r in results
            ],
            "batch_size": len(req.prompts),
            "elapsed_s": results[0]["elapsed_s"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def start_fastapi_server(
    model,
    tokenizer,
    host: str = "127.0.0.1",
    port: int = 8080,
    device: str = "cuda",
    api_key: Optional[str] = None,
    max_concurrent: int = 1,
    queue_size: int = 0,
    request_timeout: Optional[float] = None,
    streaming_mode: str = "streamer",
    chat_template: bool = True,
    system_prompt: str = "You are a helpful assistant.",
    enable_thinking: bool = False,
    preset: Optional[str] = None,
    gen_kwargs: Optional[dict] = None,
    speculative: bool = False,
    draft_model=None,
    draft_model_id: Optional[str] = None,
    num_assistant_tokens: int = 5,
    projection_fusion: bool = False,
    policy: str = "default",
    ctf_mode: bool = False,
    system_prompt_mode: str = "merge",
):
    global _global_model, _global_tokenizer, _global_device, _global_api_key
    global _global_queue_max_concurrent, _global_queue_size, _global_request_timeout
    global _global_streaming_mode, _global_chat_template, _global_system_prompt
    global _global_enable_thinking
    global _global_preset, _global_speculative, _global_draft_model, _global_num_assistant_tokens, _global_gen_kwargs
    global _global_projection_fusion
    global _global_policy, _global_ctf_mode, _global_system_prompt_mode
    _global_model = model
    _global_tokenizer = tokenizer
    _global_device = device
    _global_api_key = api_key
    _global_queue_max_concurrent = max_concurrent
    _global_queue_size = queue_size
    _global_request_timeout = request_timeout
    _global_streaming_mode = streaming_mode
    _global_chat_template = chat_template
    _global_system_prompt = system_prompt
    _global_enable_thinking = enable_thinking
    _global_preset = preset
    _global_gen_kwargs = gen_kwargs or {}
    _global_speculative = speculative
    _global_draft_model = draft_model if speculative else None
    _global_num_assistant_tokens = num_assistant_tokens
    _global_projection_fusion = projection_fusion
    _global_policy = policy
    _global_ctf_mode = ctf_mode
    _global_system_prompt_mode = system_prompt_mode

    import uvicorn
    print(f"C-MELT-QG FastAPI Serving API running on http://{host}:{port}")
    if api_key:
        print(f"  API key auth enabled")
    print(f"  Endpoints:")
    print(f"    GET  /health              Health check (no auth)")
    print(f"    GET  /stats               Server stats")
    print(f"    POST /generate            Generate text (single, blocking)")
    print(f"    POST /generate_stream     Generate text (SSE streaming) [mode={streaming_mode}]")
    print(f"    POST /batch_generate      Batch generate text")
    print(f"  Chat template: {chat_template}, thinking: {enable_thinking}")
    print(f"  Policy: {policy}, ctf_mode: {ctf_mode}, system_prompt_mode: {system_prompt_mode}")
    print(f"  Preset: {preset}, speculative: {speculative}, projection_fusion: {projection_fusion}")
    if speculative and draft_model:
        print(f"  Draft model: {draft_model}, num_assistant_tokens={num_assistant_tokens}")
    print(f"  Queue: max_concurrent={max_concurrent}, queue_size={queue_size}")
    if request_timeout:
        print(f"  Request timeout: {request_timeout}s")
    print()
    uvicorn.run(app, host=host, port=port, log_level="info")
