"""
Group-wise symmetric fake and real quantization for nn.Linear weights.

Supports bits: 2, 3, 4, 6, 8, 16
Default group_size: 128

Provides:
    - fake_quantize_weight: quantize and dequantize a weight tensor
    - apply_fake_quant_to_module: replace a module's weight with fake-quantized version
    - restore_original_weight: restore original weight from backup
    - QuantAction: dataclass describing a compression action
    - pack_int4: pack float16 weights into real packed uint4 storage
    - unpack_int4: dequantize packed int4 weights back to float16
    - PackedInt4Linear: nn.Module storing real packed int4 weights
"""

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Optional


SUPPORTED_BITS = {2, 3, 4, 6, 8, 16}

INT4_GROUP_SIZE = 128

PACKING_LAYOUT_DEFAULT = "int8_groupwise"
PACKING_LAYOUT_TRANSPOSED = "int8_groupwise_transposed_v1"

# Backward compatibility aliases (return full padded tensor, caller trims)
def pack_int4(w, group_size=INT4_GROUP_SIZE):
    result = pack_weight(w, bits=4, group_size=group_size)
    return result[0], result[1]  # (packed, scale) for backward compat

def unpack_int4(weight_packed, scale, group_size=INT4_GROUP_SIZE):
    return unpack_weight(weight_packed, scale, bits=4, group_size=group_size, original_in_features=10**9)


@dataclass
class QuantAction:
    module_name: str
    bits: int
    group_size: int = 128
    original_weight: Optional[torch.Tensor] = None

    def __repr__(self):
        return f"QuantAction({self.module_name}, bits={self.bits}, gs={self.group_size})"


def _get_scale_and_zero(
    w: torch.Tensor, bits: int, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute symmetric per-group scale factor.

    Uses absmax quantization: scale = max(abs(w_group)) / (2^(bits-1) - 1)
    """
    orig_shape = w.shape
    if w.dim() == 2:
        out_features, in_features = orig_shape
        w_reshaped = w.reshape(out_features, -1, group_size)
    else:
        raise ValueError(f"Expected 2D weight, got {w.dim()}D")

    absmax = w_reshaped.abs().amax(dim=-1, keepdim=True)
    qmax = float(2 ** (bits - 1) - 1)
    scale = absmax / qmax
    scale = scale.clamp(min=1e-12)
    return scale, qmax


def fake_quantize_weight(
    w: torch.Tensor, bits: int, group_size: int = 128
) -> torch.Tensor:
    """Apply group-wise symmetric fake quantization.

    Args:
        w: (out_features, in_features) float tensor
        bits: target bit width (2, 3, 4, 6, 8, 16)
        group_size: group size for quantization

    Returns:
        w_fake: fake-quantized tensor with same shape and dtype
    """
    if bits == 16:
        return w.clone()

    if bits not in SUPPORTED_BITS:
        raise ValueError(f"Unsupported bits {bits}. Supported: {SUPPORTED_BITS}")

    orig_dtype = w.dtype
    w_float = w.float()
    orig_shape = w_float.shape
    out_features, in_features = orig_shape

    if group_size > in_features:
        group_size = in_features

    w_reshaped = w_float.reshape(out_features, -1, group_size)
    scale, qmax = _get_scale_and_zero(w_float, bits, group_size)

    w_int = (w_reshaped / scale).round().clamp(-qmax, qmax)
    w_deq = w_int * scale

    w_fake = w_deq.reshape(orig_shape).to(orig_dtype)
    return w_fake


def _quantize_to_int(
    w: torch.Tensor, bits: int, group_size: int, symmetric: bool = True
) -> tuple[torch.Tensor, torch.Tensor, int, Optional[torch.Tensor]]:
    """Quantize float weight to int representation with per-group scale.

    Args:
        w: (out_features, in_features) float tensor
        bits: target bit width (4, 6, or 8)
        group_size: group size for quantization
        symmetric: if True, use absmax (signed); if False, use min-max with zero-point

    Returns:
        weight_quant: quantized int tensor
        scale: float16 scale tensor (out_features, num_groups)
        padded_in_features: padded in_features after group alignment
        zero_point: None if symmetric, else float32 zero-point tensor
    """
    w_f = w.float()
    out_features, in_features = w_f.shape
    if group_size > in_features:
        group_size = in_features
    groups_per_row = (in_features + group_size - 1) // group_size
    padded_in = groups_per_row * group_size
    w_padded = torch.zeros(out_features, padded_in, dtype=torch.float32, device=w.device)
    w_padded[:, :in_features] = w_f
    w_reshaped = w_padded.reshape(out_features, groups_per_row, group_size)

    if symmetric:
        absmax = w_reshaped.abs().amax(dim=-1, keepdim=True)
        qmax = float(2 ** (bits - 1) - 1)
        scale = (absmax / qmax).clamp(min=1e-12).squeeze(-1)
        w_int = (w_reshaped / scale.unsqueeze(-1)).round().clamp(-qmax, qmax)
        return w_int, scale.to(torch.float16), padded_in, None
    else:
        qmax = float(2 ** bits - 1)
        qmin = 0.0
        min_val = w_reshaped.amin(dim=-1, keepdim=True)
        max_val = w_reshaped.amax(dim=-1, keepdim=True)
        scale = ((max_val - min_val) / qmax).clamp(min=1e-12).squeeze(-1)
        zero_point = (-min_val.squeeze(-1) / scale).round()
        w_int = (w_reshaped / scale.unsqueeze(-1) + zero_point.reshape(out_features, groups_per_row, 1)).round()
        w_int = w_int.clamp(qmin, qmax)
        return w_int.to(torch.float32), scale.to(torch.float16), padded_in, zero_point.to(torch.float32)


def pack_6bit_values(values: torch.Tensor) -> torch.Tensor:
    """Pack 4 six-bit values into 3 bytes.

    Args:
        values: (..., 4) int32 tensor with values in [0, 63]

    Returns:
        (..., 3) uint8 tensor with packed bytes
    """
    v0 = values[..., 0]
    v1 = values[..., 1]
    v2 = values[..., 2]
    v3 = values[..., 3]
    b0 = ((v0 << 2) | (v1 >> 4)).to(torch.uint8)
    b1 = (((v1 & 0x0F) << 4) | (v2 >> 2)).to(torch.uint8)
    b2 = (((v2 & 0x03) << 6) | v3).to(torch.uint8)
    return torch.stack([b0, b1, b2], dim=-1)


def unpack_6bit_values(packed: torch.Tensor) -> torch.Tensor:
    """Unpack 3 bytes into 4 six-bit values.

    Args:
        packed: (..., 3) uint8 tensor with packed bytes

    Returns:
        (..., 4) int32 tensor with values in [0, 63]
    """
    b0 = packed[..., 0].to(torch.int32)
    b1 = packed[..., 1].to(torch.int32)
    b2 = packed[..., 2].to(torch.int32)
    v0 = (b0 >> 2) & 0x3F
    v1 = ((b0 & 0x03) << 4) | ((b1 >> 4) & 0x0F)
    v2 = ((b1 & 0x0F) << 2) | ((b2 >> 6) & 0x03)
    v3 = b2 & 0x3F
    return torch.stack([v0, v1, v2, v3], dim=-1)


def pack_weight(
    w: torch.Tensor, bits: int, group_size: int = 128, symmetric: bool = True
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Quantize float weight to packed int representation.

    For bits=4: packs two 4-bit values per uint8 byte.
    For bits=6: packs 4 six-bit values into 3 bytes (true 6-bit packing).
    For bits=8: stores one uint8 value per element.

    Returns:
        weight_packed: packed tensor
        scale: float16 scale tensor (out_features, num_groups)
        zero_point: None if symmetric, else float32 zero-point tensor
    """
    w_int, scale, padded_in, zero_point = _quantize_to_int(w, bits, group_size, symmetric=symmetric)
    out_features = w.shape[0]
    # Use actual group count from quantized tensor (may differ from padded_in // group_size
    # when _quantize_to_int reduces group_size to fit in_features)
    groups_per_row = w_int.shape[1]
    group_size = w_int.shape[2]  # use actual group_size from quant

    if bits == 4:
        w_int = w_int.to(torch.int8)
        w_even = w_int[:, :, 0::2]
        w_odd = w_int[:, :, 1::2]
        if symmetric:
            w_even_u = (w_even + 8).clamp(0, 15).to(torch.uint8)
            w_odd_u = (w_odd + 8).clamp(0, 15).to(torch.uint8)
        else:
            w_even_u = w_even.clamp(0, 15).to(torch.uint8)
            w_odd_u = w_odd.clamp(0, 15).to(torch.uint8)
        packed = (w_even_u & 0x0F) | ((w_odd_u & 0x0F) << 4)
        return packed, scale, zero_point
    elif bits == 6:
        if group_size % 4 != 0:
            raise ValueError(f"Group size {group_size} not divisible by 4 for 6-bit packing")
        N = out_features
        G = groups_per_row
        gs = group_size
        # Symmetric: shift from [-31, 31] to [1, 63]; Asymmetric: already [0, 63]
        if symmetric:
            w_pack = (w_int.to(torch.int32) + 32).clamp(0, 63)
        else:
            w_pack = w_int.to(torch.int32)
        blocks_per_group = gs // 4
        w_blocks = w_pack.reshape(N, G, blocks_per_group, 4)
        packed_blocks = pack_6bit_values(w_blocks)
        packed = packed_blocks.reshape(N, G, blocks_per_group * 3)
        return packed, scale, zero_point
    elif bits == 8:
        if symmetric:
            packed = w_int.to(torch.int8)
        else:
            packed = w_int.to(torch.uint8)
        return packed, scale, zero_point
    else:
        raise ValueError(f"Unsupported bits {bits} for packing. Use 4, 6, or 8.")


def unpack_weight(
    weight_packed: torch.Tensor, scale: torch.Tensor,
    bits: int, group_size: int, original_in_features: int,
    zero_point: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dequantize packed weights back to float16.

    Args:
        weight_packed: packed weight tensor
        scale: float16 scale tensor
        bits: bit width used during packing
        group_size: group size used during packing
        original_in_features: original in_features (to trim padding)
        zero_point: optional float32 zero-point tensor (for asymmetric quant)

    Returns:
        w_deq: float16 tensor (out_features, original_in_features)
    """
    if group_size > original_in_features:
        group_size = original_in_features
    out_features, num_groups = scale.shape
    full_in = num_groups * group_size

    if bits == 4:
        lo = (weight_packed & 0x0F).to(torch.int8)
        hi = ((weight_packed >> 4) & 0x0F).to(torch.int8)
        if zero_point is None:
            lo = lo - 8
            hi = hi - 8
        w_int = torch.zeros(out_features, num_groups, group_size, dtype=torch.int8, device=weight_packed.device)
        w_int[:, :, 0::2] = lo
        w_int[:, :, 1::2] = hi
    elif bits == 6:
        if group_size % 4 != 0:
            raise ValueError(f"Group size {group_size} not divisible by 4 for 6-bit unpacking")
        N = out_features
        G = num_groups
        gs = group_size
        blocks_per_group = gs // 4
        w_blocks = weight_packed.reshape(N, G, blocks_per_group, 3)
        w_values = unpack_6bit_values(w_blocks)
        w_int = w_values.reshape(N, G, gs)
        if zero_point is None:
            # Symmetric: stored with +32 bias, undo to get [-31, 31]
            w_int = w_int - 32
    elif bits == 8:
        w_int = weight_packed.view(out_features, num_groups, group_size)
    else:
        raise ValueError(f"Unsupported bits {bits} for unpacking.")

    scale_r = scale.reshape(out_features, num_groups, 1)
    w_deq = w_int.float() * scale_r
    if zero_point is not None:
        zp_r = zero_point.reshape(out_features, num_groups, 1)
        w_deq = w_deq - zp_r * scale_r  # (w_int - zero_point) * scale
    w_deq = w_deq.reshape(out_features, full_in)
    return w_deq[:, :original_in_features].to(torch.float16)


class PackedInt4Linear(nn.Module):
    """Legacy: 4-bit packed linear (backward compat)."""

    def __init__(self, base: nn.Linear, group_size: int = INT4_GROUP_SIZE):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.group_size = group_size
        weight_int4, scale, _ = pack_weight(base.weight.data, bits=4, group_size=group_size)
        self.register_buffer("weight_packed", weight_int4)
        self.register_buffer("scale", scale)
        if base.bias is not None:
            self.register_buffer("bias", base.bias.data.clone())
        else:
            self.bias = None
        self._dequantized_weight = None

    def _dequantize(self) -> torch.Tensor:
        if self._dequantized_weight is None:
            self._dequantized_weight = unpack_weight(
                self.weight_packed, self.scale, bits=4,
                group_size=self.group_size, original_in_features=self.in_features)
        return self._dequantized_weight

    def invalidate_cache(self):
        self._dequantized_weight = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._dequantize()
        return F.linear(x, w, self.bias)

    def get_storage_bytes(self) -> int:
        weight_bytes = self.weight_packed.numel()
        scale_bytes = self.scale.numel() * 2
        return weight_bytes + scale_bytes


class PackedIntLinear(nn.Module):
    """Linear layer with real packed int-N weight storage.

    Supports bits=4 (packed uint4, 2 values/byte) and bits=6,8 (int8/uint8 storage).
    Supports symmetric (absmax) and asymmetric (min-max with zero-point) quantization.
    Optionally supports AWQ-style activation scaling (awq_scale).

    Backends:
        - "torch_dequant": dequantize weights via unpack_weight then F.linear.
          Uses caching if use_dequant_cache=True (legacy behavior).
        - "torch_dequant_nocache": same as torch_dequant but never caches.
        - "torch_int8pack": fused matmul via torch._weight_int8pack_mm.
          Converts group-wise int8 weight to per-channel format internally.
          No dequant cache needed. Supported for bits >= 6.
        - "triton_int8" (deprecated): renamed to triton_groupwise_int8.
        - "triton_groupwise_int8": fused group-wise dequant + matmul via Triton
          kernel (Linux only). NO per-channel re-quantization. NO persistent
          dequant cache. Falls back to torch_dequant if Triton unavailable.
        - "cuda_groupwise_int8": fused group-wise dequant + matmul via custom
          CUDA kernel (Windows/CUDA only). NO per-channel re-quantization.
          NO persistent dequant cache. Falls back to torch_dequant if CUDA
          extension is not built.
    """

    def __init__(self, base: nn.Linear, bits: int, group_size: int = 128, symmetric: bool = True,
                 awq_scale: Optional[torch.Tensor] = None,
                 backend: str = "torch_dequant", use_dequant_cache: bool = False,
                 packing_layout: str = PACKING_LAYOUT_DEFAULT,
                 kernel_mode: str = "default"):
        super().__init__()
        self.bits = bits
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.group_size = group_size
        self.symmetric = symmetric
        self.backend = backend
        self.use_dequant_cache = use_dequant_cache
        self._backend_resolved = backend
        self.packing_layout = packing_layout
        self.kernel_mode = kernel_mode

        w = base.weight.data
        if awq_scale is not None:
            w = w * awq_scale.to(w.dtype).unsqueeze(0)

        if self._backend_resolved == "torch_int8pack" and bits >= 8:
            # Direct per-channel int8 from original FP16 weight
            # Skip group-wise packing to avoid double-quantization error
            if not hasattr(torch, "_weight_int8pack_mm"):
                import warnings
                warnings.warn("torch._weight_int8pack_mm not available. Falling back to torch_dequant.")
                self._backend_resolved = "torch_dequant"
            else:
                self._build_int8pack_from_fp16(w)
        else:
            weight_packed, scale, zero_point = pack_weight(
                w, bits=bits, group_size=group_size, symmetric=symmetric)
            if packing_layout == PACKING_LAYOUT_TRANSPOSED:
                # Convert (N, G, gs) to (G*gs, N) transposed layout
                N = weight_packed.shape[0]
                G = weight_packed.shape[1]
                gs_actual = weight_packed.shape[2]
                weight_packed = (weight_packed
                                 .reshape(N, G, gs_actual)
                                 .permute(1, 2, 0)
                                 .reshape(G * gs_actual, N)
                                 .contiguous())
            self.register_buffer("weight_packed", weight_packed)
            self.register_buffer("scale", scale)
            if zero_point is not None:
                self.register_buffer("zero_point", zero_point)
            else:
                self.zero_point = None

        if awq_scale is not None:
            self.register_buffer("awq_scale", awq_scale.float())
        else:
            self.awq_scale = None

        if base.bias is not None:
            self.register_buffer("bias", base.bias.data.clone())
        else:
            self.bias = None

        self._dequantized_weight = None

        # Fallback: torch_int8pack requires _weight_int8pack buffer; if not built, downgrade
        if self._backend_resolved == "torch_int8pack" and not hasattr(self, "_weight_int8pack"):
            self._backend_resolved = "torch_dequant"

        if self._backend_resolved in ("triton_int8", "triton_groupwise_int8"):
            try:
                from cmelt.triton_kernels import triton_groupwise_int8_linear
                self._triton_func = triton_groupwise_int8_linear
            except (ImportError, RuntimeError) as e:
                import warnings
                warnings.warn(f"Triton backend unavailable (requires Linux + Triton): {e}. Falling back to torch_dequant.")
                self._backend_resolved = "torch_dequant"

        if self._backend_resolved == "cuda_groupwise_int8":
            try:
                from cmelt.cuda_ext import groupwise_int8_linear as _cuda_linear
                self._cuda_func = _cuda_linear
            except (ImportError, RuntimeError) as e:
                import warnings
                warnings.warn(f"CUDA extension unavailable: {e}. Falling back to torch_dequant.")
                self._backend_resolved = "torch_dequant"

    def _dequantize(self) -> torch.Tensor:
        if self.use_dequant_cache and self._dequantized_weight is not None:
            return self._dequantized_weight
        if self._backend_resolved == "torch_int8pack" and hasattr(self, "_weight_int8pack"):
            w = (self._weight_int8pack.float() * self._scale_int8pack.unsqueeze(1).float()).to(torch.float16)
        else:
            wp = self.weight_packed
            if self.packing_layout == PACKING_LAYOUT_TRANSPOSED and wp.dim() == 2:
                wp = untranspose_packed_weight(wp, self.group_size, self.out_features)
            w = unpack_weight(
                wp, self.scale, bits=self.bits,
                group_size=self.group_size, original_in_features=self.in_features,
                zero_point=self.zero_point)
        if self.use_dequant_cache:
            self._dequantized_weight = w
        return w

    def invalidate_cache(self):
        self._dequantized_weight = None

    def _build_int8pack_from_fp16(self, w_fp16: torch.Tensor):
        """Convert original FP16 weight directly to per-channel int8.

        Skips the group-wise quantization step entirely, avoiding
        double-quantization error. Used when backend=torch_int8pack.
        """
        w_fp16 = w_fp16.float()
        w_abs_max = w_fp16.abs().max(dim=1, keepdim=True).values
        w_scale = w_abs_max / 127.0
        w_scale = w_scale.clamp(min=1e-8)
        w_i8 = (w_fp16 / w_scale).round().clamp(-128, 127).to(torch.int8)
        w_i8 = w_i8.contiguous()

        self.register_buffer("_weight_int8pack", w_i8)
        self.register_buffer("_scale_int8pack", w_scale.squeeze(1).to(torch.float16))

        # Create dummy buffers for _dequantize compatibility
        dev = w_i8.device
        self.register_buffer("weight_packed", torch.empty(0, dtype=torch.uint8, device=dev))
        self.register_buffer("scale", torch.empty(0, dtype=torch.float16, device=dev))
        self.zero_point = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._backend_resolved in ("triton_int8", "triton_groupwise_int8"):
            return self._forward_triton(x)
        if self._backend_resolved == "cuda_groupwise_int8":
            return self._forward_cuda(x)
        if self._backend_resolved == "torch_int8pack":
            return self._forward_int8pack(x)
        return self._forward_torch(x)

    def _forward_torch(self, x: torch.Tensor) -> torch.Tensor:
        w = self._dequantize()
        if self.awq_scale is not None:
            x = x / self.awq_scale.to(x.dtype).unsqueeze(0)
        return F.linear(x, w, self.bias)

    def _forward_int8pack(self, x: torch.Tensor) -> torch.Tensor:
        if self.awq_scale is not None:
            x = x / self.awq_scale.to(x.dtype).unsqueeze(0)
        ndim = x.dim()
        if ndim == 3:
            # (batch, seq_len, in_features) -> flatten to 2D for _weight_int8pack_mm
            b, s, h = x.shape
            x_2d = x.reshape(b * s, h)
            y = torch._weight_int8pack_mm(x_2d, self._weight_int8pack, self._scale_int8pack)
            if self.bias is not None:
                y = y + self.bias
            return y.reshape(b, s, -1)
        elif ndim == 2:
            y = torch._weight_int8pack_mm(x, self._weight_int8pack, self._scale_int8pack)
            if self.bias is not None:
                y = y + self.bias
            return y
        else:
            return F.linear(x, self._weight_int8pack.to(x.dtype) * self._scale_int8pack.unsqueeze(1), self.bias)

    def _forward_triton(self, x: torch.Tensor) -> torch.Tensor:
        return self._triton_func(
            x, self.weight_packed, self.scale, self.zero_point,
            self.awq_scale, self.bias, self.in_features, self.out_features,
            self.group_size, self.bits, self.symmetric,
        )

    def _forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        return self._cuda_func(
            x, self.weight_packed, self.scale, self.zero_point,
            self.awq_scale, self.bias, self.in_features, self.out_features,
            self.group_size, self.bits, self.symmetric,
            packing_layout=self.packing_layout,
            kernel_mode=self.kernel_mode,
        )

    def get_storage_bytes(self) -> int:
        if self.bits == 4:
            weight_bytes = self.weight_packed.numel()
        else:
            weight_bytes = self.weight_packed.numel() * self.weight_packed.element_size()
        scale_bytes = self.scale.numel() * self.scale.element_size()
        zp_bytes = self.zero_point.numel() * self.zero_point.element_size() if self.zero_point is not None else 0
        scale_awq = self.awq_scale.numel() * self.awq_scale.element_size() if self.awq_scale is not None else 0
        if self._backend_resolved == "torch_int8pack" and hasattr(self, "_weight_int8pack"):
            int8p_weight = self._weight_int8pack.numel() * self._weight_int8pack.element_size()
            int8p_scale = self._scale_int8pack.numel() * self._scale_int8pack.element_size()
            return int8p_weight + int8p_scale + scale_awq
        return weight_bytes + scale_bytes + zp_bytes + scale_awq

    def extra_repr(self) -> str:
        mode = "asym" if not self.symmetric else "sym"
        awq = f", awq={self.awq_scale is not None}"
        layout = f", layout={self.packing_layout}" if self.packing_layout != PACKING_LAYOUT_DEFAULT else ""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.group_size}, "
            f"mode={mode}{awq}, backend={self._backend_resolved}, "
            f"cache={self.use_dequant_cache}{layout}, "
            f"storage_kb={self.get_storage_bytes()/1024:.1f}KB"
        )


def _get_module_weight(module: nn.Module) -> Optional[torch.Tensor]:
    """Get weight from a linear or embedding module."""
    if isinstance(module, nn.Linear):
        return module.weight.data
    elif isinstance(module, nn.Embedding):
        return module.weight.data
    return None


def _set_module_weight(module: nn.Module, weight: torch.Tensor):
    """Set weight on a linear or embedding module."""
    if isinstance(module, (nn.Linear, nn.Embedding)):
        module.weight.data = weight


def apply_fake_quant_to_module(
    module: nn.Module, bits: int, group_size: int = 128
) -> torch.Tensor:
    """Apply fake quantization to a module's weight, return original weight.

    Args:
        module: nn.Linear or nn.Embedding module
        bits: target bit width
        group_size: group size

    Returns:
        original weight tensor (for rollback)
    """
    original = _get_module_weight(module)
    if original is None:
        raise TypeError(f"Unsupported module type: {type(module)}")

    w_fake = fake_quantize_weight(original, bits, group_size)
    _set_module_weight(module, w_fake)
    return original.clone()


def restore_original_weight(module: nn.Module, original: torch.Tensor):
    """Restore original weight from backup.

    Args:
        module: nn.Linear or nn.Embedding module
        original: original weight tensor
    """
    _set_module_weight(module, original.to(module.weight.dtype).to(module.weight.device))


def get_module_by_name(model: nn.Module, name: str) -> Optional[nn.Module]:
    """Get a submodule by dot-separated name."""
    parts = name.split(".")
    current = model
    for part in parts:
        if hasattr(current, part):
            current = getattr(current, part)
        elif isinstance(current, nn.ModuleList) or isinstance(current, nn.Sequential):
            try:
                idx = int(part)
                current = current[idx]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return current


def find_linear_modules(model: nn.Module, target_types: Optional[list[str]] = None) -> dict[str, nn.Linear]:
    """Find all linear modules in the model matching target types.

    Args:
        model: the model
        target_types: list of target suffix names (e.g. ['q_proj', 'k_proj'])

    Returns:
        dict mapping module_name -> module
    """
    if target_types is None:
        target_types = ["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj", "lm_head"]

    found = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            for suffix in target_types:
                if name.endswith(suffix):
                    found[name] = module
                    break
    return found


def find_embedding_modules(model: nn.Module) -> dict[str, nn.Embedding]:
    """Find embedding modules in the model."""
    found = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            found[name] = module
    return found


def find_norm_modules(model: nn.Module) -> dict[str, nn.Module]:
    """Find normalization modules in the model.

    Includes LayerNorm, RMSNorm, and any norm-like modules.
    """
    found = {}
    for name, module in model.named_modules():
        if isinstance(module, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
            found[name] = module
        elif "norm" in name.lower() and not isinstance(module, (nn.Linear, nn.Embedding)):
            found[name] = module
    return found


def apply_naive_quant_to_model(
    model: nn.Module, bits: int, group_size: int = 128,
    preserve_suffixes: Optional[list[str]] = None,
    preserve_embed: bool = True,
    preserve_lm_head: bool = True,
) -> dict[str, torch.Tensor]:
    """Apply uniform fake quantization to all Linear modules.

    Args:
        model: the model
        bits: target bit width for quantized modules
        group_size: group size
        preserve_suffixes: list of module name suffixes to skip (e.g. ['norm'])
        preserve_embed: preserve embed_tokens at FP16
        preserve_lm_head: preserve lm_head at FP16

    Returns:
        dict of module_name -> original_weight for rollback
    """
    if preserve_suffixes is None:
        preserve_suffixes = []
    backups = {}
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if any(name.endswith(s) for s in preserve_suffixes):
            continue
        if preserve_lm_head and name.endswith("lm_head"):
            continue
        backup = apply_fake_quant_to_module(module, bits, group_size)
        backups[name] = backup
    if preserve_embed:
        embed_modules = find_embedding_modules(model)
        for name, module in embed_modules.items():
            pass  # leave embed at FP16
    return backups


def restore_all_weights(model: nn.Module, backups: dict[str, torch.Tensor]):
    """Restore all backed-up module weights."""
    for name, original in backups.items():
        module = get_module_by_name(model, name)
        if module is not None:
            restore_original_weight(module, original)


def transpose_packed_weight(
    weight_packed: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    in_features: int,
) -> torch.Tensor:
    """Convert (N, G, gs) int8 weight to transposed (G*gs, N) layout.

    The transposed layout stores elements so that adjacent output channels
    have adjacent bytes in memory, enabling coalesced reads during M=1 decode.

    Args:
        weight_packed: (N, G, gs) uint8 — original packed layout
        scale: (N, G) float16 — per-group scale (unused, for API symmetry)
        group_size: group size gs
        in_features: K (original in_features before padding)

    Returns:
        (padded_K, N) uint8 — transposed layout where padded_K = G * gs
    """
    N, G, gs = weight_packed.shape
    padded_K = G * gs
    # (N, G, gs) -> (G, gs, N) -> (G*gs, N)
    return weight_packed.permute(1, 2, 0).reshape(padded_K, N).contiguous()


def untranspose_packed_weight(
    weight_packed_transposed: torch.Tensor,
    group_size: int,
    out_features: int,
) -> torch.Tensor:
    """Convert transposed (padded_K, N) weight back to (N, G, gs) layout.

    Args:
        weight_packed_transposed: (padded_K, N) uint8 — transposed layout
        group_size: gs
        out_features: N

    Returns:
        (N, G, gs) uint8 — original packed layout
    """
    padded_K, N = weight_packed_transposed.shape
    G = padded_K // group_size
    # (G*gs, N) -> (G, gs, N) -> (N, G, gs)
    return (weight_packed_transposed
            .reshape(G, group_size, N)
            .permute(2, 0, 1)
            .contiguous())


def set_module_by_name(model: nn.Module, name: str, new_module: nn.Module):
    """Set a submodule by dot-separated name, navigating to parent first."""
    parts = name.split(".")
    current = model
    for part in parts[:-1]:
        if hasattr(current, part):
            current = getattr(current, part)
        else:
            raise AttributeError(f"Module {name} not found at part {part}")
    setattr(current, parts[-1], new_module)


def apply_mixed_packing(
    model: nn.Module,
    bit_plan: dict,
    pack_int4_modules: list[str],
    group_size: int = 64,
    int4_group_size: int = 128,
    symmetric: bool = True,
) -> dict[str, torch.Tensor]:
    """Apply mixed packing: real int4 for packed modules, fake quant for others.

    Modules matching any suffix in pack_int4_modules get PackedIntLinear.
    Other modules matching a bit_plan key suffix with bits < 16 get fake quantization.

    Args:
        model: The model (will be modified in-place).
        bit_plan: Module name suffix -> bits mapping (e.g. {"q_proj": 6}).
        pack_int4_modules: Module name suffixes to pack with real int4.
        group_size: Group size for fake quantization.
        int4_group_size: Group size for int4 packing.
        symmetric: Use symmetric (absmax) or asymmetric (min-max) quantization.

    Returns:
        dict of fake-quant module_name -> original_weight (for rollback).
    """
    import copy

    target_suffixes = list(bit_plan.keys())
    linear_modules = find_linear_modules(model, target_types=target_suffixes)
    embed_modules = find_embedding_modules(model)

    def _match_suffix(full_name: str) -> str | None:
        for suffix in target_suffixes:
            if full_name.endswith(suffix) or full_name.endswith("." + suffix):
                return suffix
        return None

    backups = {}

    # Handle linear modules
    for full_name, module in linear_modules.items():
        suffix = _match_suffix(full_name)
        if suffix is None:
            continue
        bits = bit_plan[suffix]
        if bits >= 16:
            continue

        should_pack = suffix in pack_int4_modules or any(full_name.endswith("." + p) for p in pack_int4_modules)
        if should_pack:
            packed = PackedIntLinear(module, bits=bits, group_size=int4_group_size, symmetric=symmetric)
            set_module_by_name(model, full_name, packed)
        else:
            backup = apply_fake_quant_to_module(module, bits, group_size=group_size)
            backups[full_name] = backup

    # Handle embedding modules (e.g. embed_tokens)
    for full_name, module in embed_modules.items():
        suffix = _match_suffix(full_name)
        if suffix is None:
            continue
        bits = bit_plan[suffix]
        if bits >= 16:
            continue
        backup = apply_fake_quant_to_module(module, bits, group_size=group_size)
        backups[full_name] = backup

    return backups
