"""Static batch generation for packed Qwen3 models.

Supports batch sizes 1, 2, 4 with padding and attention mask handling.
"""
import time
import torch
import torch.nn.functional as F
from typing import Optional


def pad_to_max_len(
    input_ids_list: list[torch.Tensor],
    max_length: int,
    pad_token_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a list of 1D token tensors to a common length.

    Args:
        input_ids_list: list of (seq_len,) token tensors
        max_length: target padded length
        pad_token_id: token id for padding

    Returns:
        input_ids: (batch, max_length) padded tensor
        attention_mask: (batch, max_length) long tensor (1=real, 0=pad)
    """
    batch_size = len(input_ids_list)
    device = input_ids_list[0].device
    padded = torch.full((batch_size, max_length), pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros((batch_size, max_length), dtype=torch.long, device=device)
    for i, ids in enumerate(input_ids_list):
        seq_len = ids.shape[0]
        padded[i, :seq_len] = ids
        mask[i, :seq_len] = 1
    return padded, mask


def static_batch_generate(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 50,
    do_sample: bool = False,
    pad_token_id: Optional[int] = None,
    assistant_model=None,
    num_assistant_tokens: int = 5,
) -> list[dict]:
    """Generate text for a batch of prompts with static padding.

    All prompts are padded to the max prompt length in the batch,
    then fed to model.generate() in a single forward pass.

    Args:
        model: HuggingFace model (with packed weights loaded)
        tokenizer: tokenizer with pad_token set
        prompts: list of prompt strings
        max_new_tokens: max tokens to generate per prompt
        temperature: sampling temperature (0.0 = greedy)
        top_p: nucleus sampling threshold
        top_k: top-k sampling
        do_sample: whether to sample (False = greedy)
        pad_token_id: pad token (defaults to tokenizer.eos_token_id)

    Returns:
        list of dicts with keys: text, tokens, tokens_generated, elapsed_s
    """
    n = len(prompts)
    if pad_token_id is None:
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    enc = tokenizer(prompts, return_tensors=None, padding=False, truncation=True)
    input_ids_list = [torch.tensor(e, dtype=torch.long) for e in enc["input_ids"]]
    max_seq_len = max(ids.shape[0] for ids in input_ids_list)

    device = next(model.parameters()).device
    input_ids_list = [ids.to(device) for ids in input_ids_list]
    input_ids_batch, attention_mask = pad_to_max_len(
        input_ids_list, max_seq_len, pad_token_id=pad_token_id,
    )

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=pad_token_id,
        attention_mask=attention_mask,
        eos_token_id=tokenizer.eos_token_id,
    )
    if temperature > 0 and do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
        gen_kwargs["top_k"] = top_k

    if assistant_model is not None:
        gen_kwargs["assistant_model"] = assistant_model
        gen_kwargs["num_assistant_tokens"] = num_assistant_tokens

    t0 = time.time()
    with torch.no_grad():
        output_ids = model.generate(input_ids_batch, **gen_kwargs)
    elapsed = time.time() - t0

    results = []
    for i in range(n):
        prompt_len = input_ids_list[i].shape[0]
        gen_ids = output_ids[i, prompt_len:].cpu().tolist()
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        results.append({
            "text": gen_text,
            "tokens": prompt_len + len(gen_ids),
            "tokens_generated": len(gen_ids),
            "elapsed_s": elapsed,
        })
    return results


def single_generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 50,
    do_sample: bool = False,
    track_vram: bool = False,
    assistant_model=None,
    num_assistant_tokens: int = 5,
) -> dict:
    """Generate text for a single prompt.

    Args:
        model: HuggingFace model (with packed weights loaded)
        tokenizer: tokenizer
        prompt: input text
        max_new_tokens: max tokens to generate
        temperature: sampling temperature (0.0 = greedy)
        top_p: nucleus sampling threshold
        top_k: top-k sampling
        do_sample: whether to sample
        track_vram: whether to reset and report peak VRAM

    Returns:
        dict with keys: text, tokens_generated, elapsed_s, tokens_per_sec,
                        peak_vram_mb (if track_vram=True)
    """
    if track_vram and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if temperature > 0 and do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
        gen_kwargs["top_k"] = top_k

    if assistant_model is not None:
        gen_kwargs["assistant_model"] = assistant_model
        gen_kwargs["num_assistant_tokens"] = num_assistant_tokens

    t0 = time.time()
    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)
    elapsed = time.time() - t0

    gen_ids = output_ids[0, prompt_len:].cpu().tolist()
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    result = {
        "text": text,
        "tokens_generated": len(gen_ids),
        "elapsed_s": round(elapsed, 3),
        "tokens_per_sec": round(len(gen_ids) / elapsed, 2) if elapsed > 0 else 0.0,
    }
    if track_vram and torch.cuda.is_available():
        result["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    return result
