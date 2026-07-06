"""Streaming generation with KV cache via Hugging Face TextIteratorStreamer.

Provides two streaming modes:
- streamer (default): Uses model.generate() with TextIteratorStreamer in a background
  thread. Benefits from KV caching (use_cache=True). ~10x faster than manual mode.
- manual (fallback): Original token-by-token loop without KV caching.

Both modes produce the same SSE event schema so clients are unaffected.
"""
import time
import asyncio
from threading import Thread
from queue import Queue
from typing import AsyncGenerator, Optional

import torch
from transformers import TextIteratorStreamer


class _StreamerEventCollector(TextIteratorStreamer):
    """TextIteratorStreamer that tracks token count for SSE done events.

    Yields text chunks via the standard TextIteratorStreamer interface.
    Also tracks generated_tokens and elapsed time.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.generated_tokens = 0

    def put(self, value):
        if len(value.shape) > 1:
            value = value[0]
        if not (self.skip_prompt and self.next_tokens_are_prompt):
            self.generated_tokens += 1
        super().put(value)


def stream_generate_streamer(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 65536,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 50,
    do_sample: bool = False,
    assistant_model=None,
    num_assistant_tokens: int = 5,
):
    """Generate text using model.generate() with TextIteratorStreamer.

    Yields SSE-compatible event dicts:
        {"type": "token", "text": <str>, "index": <int>}
        {"type": "done", "tokens_generated": <int>, "elapsed_s": <float>,
         "tokens_per_sec": <float>}
        {"type": "error", "error": <str>}

    Args:
        model: HF model (with packed weights loaded)
        tokenizer: HF tokenizer
        prompt: input text
        max_new_tokens: max tokens to generate
        temperature: sampling temperature (0.0 = greedy)
        top_p: nucleus sampling threshold
        top_k: top-k sampling
        do_sample: whether to sample
        assistant_model: draft model for speculative decoding
        num_assistant_tokens: candidates per speculative step

    Yields:
        dicts representing SSE events
    """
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

    if assistant_model is not None:
        gen_kwargs["assistant_model"] = assistant_model
        gen_kwargs["num_assistant_tokens"] = num_assistant_tokens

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
            yield {
                "type": "token",
                "text": text,
                "index": streamer.generated_tokens,
            }
    except Exception as e:
        yield {"type": "error", "error": f"Streaming generation failed: {e}"}
        return

    thread.join()
    elapsed = time.time() - t0
    tok_count = streamer.generated_tokens
    yield {
        "type": "done",
        "tokens_generated": tok_count,
        "elapsed_s": round(elapsed, 3),
        "tokens_per_sec": round(tok_count / elapsed, 2) if elapsed > 0 else 0.0,
    }


async def stream_generate_streamer_async(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 65536,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 50,
    do_sample: bool = False,
    loop: Optional[asyncio.AbstractEventLoop] = None,
    assistant_model=None,
    num_assistant_tokens: int = 5,
) -> AsyncGenerator[dict, None]:
    """Async wrapper around stream_generate_streamer.

    Runs the blocking streamer in a thread executor to avoid blocking
    the asyncio event loop. Yields events as they arrive.

    Used directly by the FastAPI /generate_stream endpoint.
    """
    if loop is None:
        loop = asyncio.get_event_loop()

    event_queue: asyncio.Queue = asyncio.Queue()
    MAX_WAIT = 0.5

    def _produce():
        try:
            for event in stream_generate_streamer(
                model, tokenizer, prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                assistant_model=assistant_model,
                num_assistant_tokens=num_assistant_tokens,
            ):
                loop.call_soon_threadsafe(
                    event_queue.put_nowait, event
                )
        except Exception as e:
            loop.call_soon_threadsafe(
                event_queue.put_nowait,
                {"type": "error", "error": str(e)},
            )
        finally:
            loop.call_soon_threadsafe(
                event_queue.put_nowait, None  # sentinel
            )

    thread = Thread(target=_produce, daemon=True)
    thread.start()

    while True:
        try:
            event = await asyncio.wait_for(event_queue.get(), timeout=MAX_WAIT)
        except asyncio.TimeoutError:
            continue
        if event is None:
            break
        yield event

    thread.join()


def stream_generate_manual(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 65536,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 50,
    do_sample: bool = False,
):
    """Original manual token-by-token loop (fallback, no KV cache).

    This is the v0.6 streaming mode. Kept for backward compatibility.
    It is ~3-5x slower than stream_generate_streamer because each forward
    pass processes the entire context without KV caching.

    Yields the same SSE event schema as stream_generate_streamer.
    """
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

        yield {
            "type": "token",
            "text": token_text,
            "index": total_tokens,
        }

        input_ids = torch.cat([input_ids, next_token], dim=1)
        if attention_mask is not None:
            attention_mask = torch.cat(
                [attention_mask, torch.ones((1, 1), dtype=torch.long, device=device)],
                dim=1,
            )

        if next_token_id == tokenizer.eos_token_id:
            break

    elapsed = time.time() - t0
    yield {
        "type": "done",
        "tokens_generated": total_tokens,
        "elapsed_s": round(elapsed, 3),
        "tokens_per_sec": round(total_tokens / elapsed, 2) if elapsed > 0 else 0.0,
    }


STREAMING_MODES = {
    "streamer": stream_generate_streamer_async,
    "manual": None,  # manual is handled separately via request queue
}
