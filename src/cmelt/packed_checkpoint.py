"""Save and load packed model checkpoints (PackedIntLinear state).

Supports safetensors for tensor storage and JSON for module metadata.

Typical usage:
    # Save
    packed_checkpoint.save_packed_model(model, "outputs/packed/my_model")

    # Load into a fresh model
    model = packed_checkpoint.load_packed_model(fresh_model, "outputs/packed/my_model")
"""
import json
import os
import torch
import torch.nn as nn
from typing import Optional

from .quant import PackedIntLinear, set_module_by_name, PACKING_LAYOUT_DEFAULT


def pack_model_streaming(
    model: nn.Module,
    tokenizer,
    prompts: list[str],
    output_dir: str,
    model_id: str = "unknown",
    *,
    max_length: int = 128,
    device: str = "cuda",
    bits: int = 8,
    group_size: int = 32,
    symmetric: bool = False,
    alpha: float = 0.60,
    module_alpha: Optional[dict] = None,
    backend: str = "cuda_groupwise_int8",
    calib_limit: int = 0,
):
    """Memory-efficient model packing: collects activation stats on GPU,
    then moves model to CPU before packing to avoid holding both FP16
    and packed weights in GPU memory simultaneously.

    Args:
        model: FP16 model (on GPU or CPU). Will be moved to CPU after stats.
        tokenizer: tokenizer for calibration prompts
        prompts: calibration prompt texts
        output_dir: where to save the packed checkpoint
        model_id: model identifier string
        max_length: max sequence length for calibration
        device: GPU device for stats collection
        bits: target bit width
        group_size: group size for quantization
        symmetric: use symmetric quantization
        alpha: AWQ scaling exponent
        module_alpha: per-module-type alpha overrides
        backend: PackedIntLinear backend
        calib_limit: limit on number of calibration prompts (0 = no limit)

    Returns:
        dict with packing statistics
    """
    import time
    from cmelt.activation_stats import collect_activation_stats
    from cmelt.awq_quant import apply_awq_packing

    model.eval()
    t0 = time.time()

    if calib_limit and calib_limit < len(prompts):
        prompts = prompts[:calib_limit]

    # ── Step 1: Actication stats collection (model NEEDs to be on GPU) ──
    if device == "cuda" and next(model.parameters()).device.type != "cuda":
        print(f"  Moving model to {device} for stats collection...")
        model.to(device)
    stats = collect_activation_stats(
        model, tokenizer, prompts, max_length=max_length,
        device=device, clear_cache=True,
    )
    t1 = time.time()
    print(f"  Stats collected: {len(stats)} modules in {t1-t0:.1f}s")

    # ── Step 2: Move model to CPU to free GPU memory ──
    if device == "cuda":
        model = model.to("cpu")
        torch.cuda.empty_cache()
    t2 = time.time()
    print(f"  Model moved to CPU in {t2-t1:.1f}s")
    if torch.cuda.is_available():
        print(f"  GPU memory after CPU move: {torch.cuda.memory_allocated(device)/1024**2:.0f} MB")

    # ── Step 3: Apply AWQ packing on CPU ──
    print(f"  Applying AWQ packing (bits={bits}, gs={group_size}, backend={backend}) on CPU...")
    replaced = apply_awq_packing(
        model, stats, bits=bits, group_size=group_size,
        symmetric=symmetric, alpha=alpha, module_alpha=module_alpha,
        backend=backend,
    )
    t3 = time.time()
    print(f"  Replaced {len(replaced)} modules in {t3-t2:.1f}s")

    # ── Step 4: Save packed checkpoint from CPU ──
    print(f"  Saving packed checkpoint to {output_dir}...")
    pack_metadata = {
        "packing_mode": "streaming_cpu",
        "packing_bits": bits,
        "packing_backend": backend,
        "num_calib_prompts": len(prompts),
        "max_length": max_length,
    }
    save_packed_model(
        model, output_dir, model_id=model_id, metadata=pack_metadata,
    )
    t4 = time.time()
    print(f"  Saved in {t4-t3:.1f}s")

    peak = 0
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated(device)
        print(f"  Peak GPU memory during pack: {peak/1024**2:.0f} MB")

    print(f"\n  === STREAMING PACK COMPLETE: {len(replaced)} modules -> {output_dir} ===")

    return {
        "n_modules": len(replaced),
        "stats_collection_s": round(t1 - t0, 1),
        "cpu_move_s": round(t2 - t1, 1),
        "packing_s": round(t3 - t2, 1),
        "save_s": round(t4 - t3, 1),
        "total_s": round(t4 - t0, 1),
        "peak_gpu_mb": round(peak / 1024**2, 0),
    }


def save_packed_model(
    model: nn.Module,
    output_dir: str,
    model_id: str = "unknown",
    metadata: Optional[dict] = None,
):
    """Save all PackedIntLinear modules to a packed checkpoint.

    Args:
        model: model containing PackedIntLinear modules (saved in-place)
        output_dir: directory to write checkpoint files
        model_id: source Hugging Face model ID
        metadata: optional extra metadata dict
    """
    os.makedirs(output_dir, exist_ok=True)

    state_dict = {}
    module_configs = {}

    for name, module in model.named_modules():
        if not isinstance(module, PackedIntLinear):
            continue

        cfg = {
            "bits": module.bits,
            "group_size": module.group_size,
            "symmetric": module.symmetric,
            "in_features": module.in_features,
            "out_features": module.out_features,
            "backend": module.backend,
            "backend_resolved": module._backend_resolved,
            "has_bias": module.bias is not None,
            "has_awq_scale": module.awq_scale is not None,
            "has_zero_point": module.zero_point is not None,
            "is_torch_int8pack": module._backend_resolved == "torch_int8pack",
            "packing_layout": getattr(module, "packing_layout", PACKING_LAYOUT_DEFAULT),
        }

        tensor_keys = []

        def save_tensor(key, tensor, required=True):
            if tensor is not None:
                tname = f"{name}.{key}"
                state_dict[tname] = tensor.cpu().contiguous()
                tensor_keys.append(key)
            elif required:
                raise ValueError(f"Required tensor {key} is None for {name}")

        # core tensors
        save_tensor("weight_packed", module.weight_packed)
        save_tensor("scale", module.scale)

        if module.zero_point is not None:
            save_tensor("zero_point", module.zero_point)
        if module.awq_scale is not None:
            save_tensor("awq_scale", module.awq_scale)
        if module.bias is not None:
            save_tensor("bias", module.bias)

        # torch_int8pack tensors (stored separately when that backend is used)
        if cfg["is_torch_int8pack"] and hasattr(module, "_weight_int8pack"):
            save_tensor("_weight_int8pack", module._weight_int8pack)
            save_tensor("_scale_int8pack", module._scale_int8pack)

        cfg["tensor_keys"] = tensor_keys
        module_configs[name] = cfg

    # Save tensors with safetensors
    try:
        from safetensors.torch import save_file as st_save
        st_path = os.path.join(output_dir, "packed_tensors.safetensors")
        st_save(state_dict, st_path)
    except ImportError:
        pt_path = os.path.join(output_dir, "packed_tensors.pt")
        torch.save(state_dict, pt_path)

    # Save config
    full_metadata = {
        "format_version": "1.0",
        "model_id": model_id,
        "num_packed_modules": len(module_configs),
        "module_configs": module_configs,
    }
    if metadata:
        full_metadata.update(metadata)

    with open(os.path.join(output_dir, "packed_config.json"), "w") as f:
        json.dump(full_metadata, f, indent=2, default=str)

    n_tensors = len(state_dict)
    print(f"  Saved {n_tensors} tensors for {len(module_configs)} modules to {output_dir}")
    return output_dir


def load_packed_model(
    model: nn.Module,
    packed_dir: str,
    device: str = "cuda",
) -> nn.Module:
    """Load packed weights into a model, replacing linear layers.

    Creates PackedIntLinear modules from saved state and swaps them
    into the model in-place. The model must have the same architecture
    as the original (e.g., a freshly loaded model).

    Args:
        model: a fresh model (e.g., from AutoModelForCausalLM).
               Should be on CPU to minimize GPU memory during loading.
        packed_dir: directory containing packed checkpoint files
        device: device to place loaded tensors and final model

    Returns:
        model with PackedIntLinear modules loaded, moved to device
    """
    # Load config
    config_path = os.path.join(packed_dir, "packed_config.json")
    with open(config_path, "r") as f:
        full_metadata = json.load(f)
    module_configs = full_metadata["module_configs"]

    # Load tensors to CPU first (then move to GPU per-module)
    st_path = os.path.join(packed_dir, "packed_tensors.safetensors")
    pt_path = os.path.join(packed_dir, "packed_tensors.pt")
    if os.path.exists(st_path):
        from safetensors.torch import load_file as st_load
        state_dict_cpu = st_load(st_path)
    elif os.path.exists(pt_path):
        state_dict_cpu = torch.load(pt_path, map_location="cpu")
    else:
        raise FileNotFoundError(f"No packed tensors found in {packed_dir}")

    n_loaded = 0
    for name, cfg in module_configs.items():
        parent_name, _, attr_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model

        # Build a dummy linear on CPU to construct PackedIntLinear
        dummy_linear = nn.Linear(
            cfg["in_features"], cfg["out_features"],
            bias=cfg["has_bias"],
            dtype=torch.float16,
        )

        # Create fresh PackedIntLinear with matching params but dummy weight
        dummy_awq = torch.randn(cfg["in_features"]) if cfg["has_awq_scale"] else None
        packing_layout = cfg.get("packing_layout", PACKING_LAYOUT_DEFAULT)
        packed = PackedIntLinear(
            dummy_linear,
            bits=cfg["bits"],
            group_size=cfg["group_size"],
            symmetric=cfg["symmetric"],
            awq_scale=dummy_awq,
            backend=cfg["backend"],
            packing_layout=packing_layout,
        )

        # Override backend resolution
        packed._backend_resolved = cfg["backend_resolved"]

        # Load tensors from CPU state dict (all on CPU)
        def load_tensor_cpu(key):
            tname = f"{name}.{key}"
            if tname in state_dict_cpu:
                return state_dict_cpu[tname]
            return None

        # Core tensors - overwrite existing buffers (all on CPU)
        weight_packed = load_tensor_cpu("weight_packed")
        scale = load_tensor_cpu("scale")

        if weight_packed is not None:
            packed.weight_packed.data.copy_(weight_packed)
        if scale is not None:
            packed.scale.data.copy_(scale)

        zero_point = load_tensor_cpu("zero_point")
        if zero_point is not None:
            packed.zero_point.data.copy_(zero_point)

        awq_scale = load_tensor_cpu("awq_scale")
        if awq_scale is not None:
            packed.awq_scale.data.copy_(awq_scale)

        bias = load_tensor_cpu("bias")
        if bias is not None:
            packed.bias.data.copy_(bias)

        # torch_int8pack tensors
        if cfg.get("is_torch_int8pack", False):
            _wi = load_tensor_cpu("_weight_int8pack")
            _si = load_tensor_cpu("_scale_int8pack")
            if _wi is not None and _si is not None:
                if hasattr(packed, "_weight_int8pack"):
                    packed._weight_int8pack.data.copy_(_wi)
                else:
                    packed.register_buffer("_weight_int8pack", _wi)
                if hasattr(packed, "_scale_int8pack"):
                    packed._scale_int8pack.data.copy_(_si)
                else:
                    packed.register_buffer("_scale_int8pack", _si)

        # Set CUDA/Triton function handlers (lazy, initialized on first forward)
        if packed._backend_resolved == "cuda_groupwise_int8":
            try:
                from cmelt.cuda_ext import groupwise_int8_linear as _cuda_linear
                packed._cuda_func = _cuda_linear
            except (ImportError, RuntimeError):
                packed._backend_resolved = "torch_dequant"

        # Replace module in parent (all on CPU)
        set_module_by_name(model, name, packed)
        n_loaded += 1

    # Move entire model to target device
    model.to(device)

    print(f"  Loaded {n_loaded} packed modules from {packed_dir} -> {device}")
    return model


def get_packed_memory_estimate(packed_dir: str) -> dict:
    """Estimate the memory footprint of a packed checkpoint."""
    config_path = os.path.join(packed_dir, "packed_config.json")
    with open(config_path, "r") as f:
        metadata = json.load(f)

    st_path = os.path.join(packed_dir, "packed_tensors.safetensors")
    pt_path = os.path.join(packed_dir, "packed_tensors.pt")
    tensors_path = st_path if os.path.exists(st_path) else pt_path
    disk_bytes = os.path.getsize(tensors_path) + os.path.getsize(config_path)

    total_param_elements = 0
    total_param_bytes_fp16 = 0
    total_param_bytes_packed = 0

    for name, cfg in metadata["module_configs"].items():
        in_f = cfg["in_features"]
        out_f = cfg["out_features"]
        bits = cfg["bits"]
        group_size = cfg["group_size"]
        has_zp = cfg["has_zero_point"]
        has_awq = cfg["has_awq_scale"]
        has_bias = cfg["has_bias"]

        # Original FP16: out_f * in_f * 2 bytes
        orig_bytes = out_f * in_f * 2
        total_param_bytes_fp16 += orig_bytes

        # Packed: scales + weights + optional zp + awq_scale + bias
        n_groups = (in_f + group_size - 1) // group_size
        scale_bytes = out_f * n_groups * 2  # fp16
        if bits == 4:
            weight_bytes = out_f * in_f // 2  # uint4 packed
        elif bits == 6:
            weight_bytes = out_f * in_f * 6 // 8  # true 6-bit packing
        elif bits == 8:
            weight_bytes = out_f * in_f
        else:
            weight_bytes = out_f * in_f * bits // 8

        zp_bytes = out_f * n_groups * 2 if has_zp else 0
        awq_bytes = in_f * 2 if has_awq else 0
        bias_bytes = out_f * 2 if has_bias else 0

        total = weight_bytes + scale_bytes + zp_bytes + awq_bytes + bias_bytes
        total_param_bytes_packed += total
        total_param_elements += out_f * in_f

    reduction = 1.0 - (total_param_bytes_packed / total_param_bytes_fp16) if total_param_bytes_fp16 > 0 else 0.0
    fp16_mb = total_param_bytes_fp16 / 1024**2
    packed_mb = total_param_bytes_packed / 1024**2

    return {
        "disk_bytes": disk_bytes,
        "disk_mb": disk_bytes / 1024**2,
        "original_fp16_mb": fp16_mb,
        "packed_param_mb": packed_mb,
        "compression_ratio": total_param_bytes_fp16 / total_param_bytes_packed if total_param_bytes_packed > 0 else 0.0,
        "memory_reduction_pct": reduction * 100,
    }
