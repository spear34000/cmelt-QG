"""Tests for streaming pack (Phase 12).

Uses locally-available Qwen3-1.7B tokenizer with a tiny local model.
The tiny model's vocab_size matches the tokenizer to avoid embedding OOB.
"""

import sys, os, json, tempfile, shutil
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

from cmelt.packed_checkpoint import pack_model_streaming, load_packed_model
import cmelt.cuda_ext as cuda_ext

# Use Qwen3-1.7B tokenizer which is already cached
TOKENIZER_ID = "Qwen/Qwen3-1.7B"


def _create_tiny_config():
    config = AutoConfig.for_model(
        "llama",
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_hidden_layers=2,
        num_key_value_heads=4,
        # Must match Qwen3 tokenizer vocab size
        vocab_size=151936,
    )
    config.torch_dtype = "float16"
    return config


def _get_tiny_model_and_tokenizer():
    config = _create_tiny_config()
    model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float16)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def _get_model_loaded(tmpdir, output_dir, device):
    """Create fresh model, apply packed weights."""
    config = _create_tiny_config()
    model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float16)
    model.eval()
    model = load_packed_model(model, output_dir, device=device)
    return model


def test_streaming_pack_creates_loadable_checkpoint():
    """Streaming pack creates a checkpoint that can be loaded and forward pass works."""
    tmpdir = tempfile.mkdtemp()
    try:
        model, tokenizer = _get_tiny_model_and_tokenizer()
        prompts = ["Hello world", "The capital of France"]
        output_dir = os.path.join(tmpdir, "streaming")
        os.makedirs(output_dir, exist_ok=True)

        backend = "cuda_groupwise_int8" if cuda_ext._HAS_CUDA_EXT else "awq"
        device = "cuda" if torch.cuda.is_available() else "cpu"

        result = pack_model_streaming(
            model, tokenizer, prompts, output_dir,
            model_id="tiny-test",
            max_length=32,
            device=device,
            bits=8,
            group_size=32,
            backend=backend,
        )

        assert os.path.exists(os.path.join(output_dir, "packed_config.json"))
        with open(os.path.join(output_dir, "packed_config.json")) as f:
            cfg = json.load(f)
        assert cfg["num_packed_modules"] > 0
        # Verify first module has correct backend
        first_name = list(cfg["module_configs"].keys())[0]
        assert cfg["module_configs"][first_name]["backend"] == backend
        print(f"  Packed {cfg['num_packed_modules']} modules")
        print(f"  Compression: {result.get('compression_ratio', 'N/A')}x")

        # Load and forward pass
        model_loaded = _get_model_loaded(tmpdir, output_dir, device)
        inputs = tokenizer("Hello world", return_tensors="pt").to(device)
        with torch.no_grad():
            out = model_loaded(**inputs)
        assert out.logits.shape[-1] == model_loaded.config.vocab_size
        print(f"  Forward pass OK, logits shape={out.logits.shape}")
        print("  test_streaming_pack_creates_loadable_checkpoint PASSED")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_streaming_pack_low_gpu_memory():
    """Streaming pack should not use excessive GPU memory on tiny model."""
    if not torch.cuda.is_available():
        return

    import gc
    gc.collect()
    torch.cuda.empty_cache()

    tmpdir = tempfile.mkdtemp()
    try:
        model, tokenizer = _get_tiny_model_and_tokenizer()
        prompts = ["Hello world"]
        output_dir = os.path.join(tmpdir, "streaming2")
        os.makedirs(output_dir, exist_ok=True)

        backend = "cuda_groupwise_int8" if cuda_ext._HAS_CUDA_EXT else "awq"

        pack_model_streaming(
            model, tokenizer, prompts, output_dir,
            model_id="tiny-test",
            max_length=16,
            device="cuda",
            bits=8,
            group_size=32,
            backend=backend,
        )

        peak = torch.cuda.max_memory_allocated()
        assert peak < 2 * 1024**3, f"Peak GPU memory {peak/1024**3:.1f}GB >= 2GB"
        print(f"  Peak GPU during streaming pack: {peak/1024**2:.0f} MB")
        print("  test_streaming_pack_low_gpu_memory PASSED")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        gc.collect()
        torch.cuda.empty_cache()
