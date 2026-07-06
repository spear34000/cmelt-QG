"""
Model loader for Qwen3 models using Hugging Face Transformers.

Supports:
    - AutoTokenizer, AutoModelForCausalLM
    - trust_remote_code=True
    - torch_dtype: auto, float16, bfloat16
    - device_map: auto, cuda, cpu
    - enable_thinking option
    - Teacher-forced forward logits extraction
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def load_model_and_tokenizer(
    model_id: str = "huihui-ai/Qwen2.5-Coder-7B-Instruct-abliterated",
    dtype: str = "float16",
    device_map: str = "auto",
    trust_remote_code: bool = True,
    enable_thinking: bool = False,
    max_length: int = 1024,
) -> tuple:
    """Load a Qwen3 model and tokenizer.

    Args:
        model_id: Hugging Face model ID
        dtype: torch dtype string ('float16', 'bfloat16', 'auto')
        device_map: device map strategy
        trust_remote_code: whether to trust remote code
        enable_thinking: whether to enable thinking mode
        max_length: maximum sequence length

    Returns:
        (model, tokenizer) tuple
    """
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = dtype_map.get(dtype, None)

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=trust_remote_code,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    from_pretrained_kwargs = {
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
    }
    if torch_dtype is not None:
        from_pretrained_kwargs["dtype"] = torch_dtype

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        **from_pretrained_kwargs,
    )

    model.eval()

    return model, tokenizer


def get_teacher_logits(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Get teacher-forced forward logits.

    Args:
        model: the model
        input_ids: (batch, seq_len) token ids
        attention_mask: (batch, seq_len) attention mask

    Returns:
        logits: (batch, seq_len, vocab_size) float32 tensor
    """
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
    logits = outputs.logits.float()
    return logits


def check_device() -> str:
    """Check available device and return device string."""
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.current_device()}"
    return "cpu"


def get_gpu_name() -> str:
    """Get GPU name if available."""
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "N/A (CPU)"


def clear_cuda_cache():
    """Clear CUDA cache if available."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_peak_memory() -> int:
    """Get peak allocated memory in bytes."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated()
    return 0


def reset_peak_memory():
    """Reset peak memory stats."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
