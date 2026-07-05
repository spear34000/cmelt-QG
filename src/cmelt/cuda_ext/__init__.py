"""PyTorch CUDA extension for group-wise asymmetric int8 fused dequant + matmul.

To build (requires CUDA toolkit + MSVC/nvcc):

    cd src/cmelt/cuda_ext
    python setup.py build_ext --inplace

To use:

    from cmelt.cuda_ext import groupwise_int8_linear
    y = groupwise_int8_linear(x, weight_packed, scale, zero_point)

All functions fall back to PyTorch if the extension is not built.
"""

from typing import Optional
import torch

_HAS_CUDA_EXT = False
_HAS_CUDA_TILED4 = False

try:
    from cmelt.cuda_ext._C import (
        groupwise_int8_linear_forward as _cuda_forward,
        groupwise_int8_linear_forward_transposed as _cuda_forward_transposed,
        groupwise_int8_linear_forward_tiled4 as _cuda_forward_tiled4,
        dequantize_groupwise as _cuda_dequantize,
        groupwise_int4_linear_forward as _cuda_int4_forward,
        dequantize_int4_groupwise as _cuda_int4_dequantize,
        groupwise_int6_linear_forward as _cuda_int6_forward,
        dequantize_int6_groupwise as _cuda_int6_dequantize,
    )
    _HAS_CUDA_EXT = True
    _HAS_CUDA_TILED4 = True
except (ImportError, RuntimeError, AttributeError):
    pass


_CUDA_KERNEL_TILED4 = True  # Phase 25b: 4-group register-tiled kernel is default (1.18x decode speedup, zero quality regression)


def groupwise_int8_linear(
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    scale: torch.Tensor,
    zero_point: Optional[torch.Tensor],
    awq_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    in_features: Optional[int] = None,
    out_features: Optional[int] = None,
    group_size: Optional[int] = None,
    bits: int = 8,
    symmetric: bool = False,
    packing_layout: str = "int8_groupwise",
    kernel_mode: str = "default",  # "default", "tiled4", "transposed"
) -> torch.Tensor:
    """Fused group-wise int8/int6/int4 dequant + matmul.

    Uses the CUDA extension if available. Falls back to PyTorch otherwise.

    Args:
        x: (..., K) float16 input
        weight_packed: (N, G, gs) uint8 for default layout,
                       (G*gs, N) uint8 for transposed layout.
        scale: (N, G) float16 per-group scale
        zero_point: (N, G) float32 per-group zero-point (or None for symmetric)
        awq_scale: (K,) float32 per-channel AWQ input scale (optional)
        bias: (N,) float16 bias (optional)
        in_features: K (inferred from x if None)
        out_features: N (inferred from weight_packed if None)
        group_size: gs (inferred from weight_packed if None)
        bits: bit width (4, 6, or 8)
        symmetric: whether symmetric quantization (only asymmetric supported)
        packing_layout: "int8_groupwise" (default, (N, G, gs)) or
                        "int8_groupwise_transposed_v1" ((G*gs, N))

    Returns:
        (..., N) float16 output
    """
    use_cuda = (
        _HAS_CUDA_EXT and x.is_cuda and weight_packed.is_cuda
        and not symmetric  # only asymmetric supported in CUDA kernels
    )
    if not use_cuda:
        return _fallback(x, weight_packed, scale, zero_point, awq_scale, bias,
                         in_features, out_features, group_size, bits, symmetric)

    orig_shape = x.shape
    if x.dim() == 3:
        B, S, K = orig_shape
        x_2d = x.reshape(B * S, K)
    elif x.dim() == 2:
        x_2d = x
    else:
        return _fallback(x, weight_packed, scale, zero_point, awq_scale, bias,
                         in_features, out_features, group_size, bits, symmetric)

    is_transposed = (packing_layout == "int8_groupwise_transposed_v1")
    K_in = x_2d.shape[-1]

    if is_transposed:
        # Transposed layout: weight_packed is (padded_K, N) 2D
        padded_K, N = weight_packed.shape
        gs = group_size if group_size is not None else 32
        G = padded_K // gs
    else:
        # Default layout: weight_packed is (N, G, gs) 3D
        N = weight_packed.shape[0] if out_features is None else out_features
        gs = weight_packed.shape[2] if group_size is None else group_size
        G = weight_packed.shape[1]

    x_c = x_2d.contiguous()
    w_c = weight_packed.contiguous()
    s_c = scale.contiguous()
    zp_c = (zero_point.to(dtype=torch.float32).contiguous()
            if zero_point is not None and zero_point.numel() > 0
            else torch.empty(0, dtype=torch.float32, device=x.device))
    bs_c = (bias.contiguous()
            if bias is not None and bias.numel() > 0
            else torch.empty(0, dtype=torch.float16, device=x.device))

    # Pre-divide x by AWQ scale (avoids per-iteration division in fused kernel).
    if awq_scale is not None and awq_scale.numel() > 0:
        x_c = x_c / awq_scale.to(x_c.dtype).unsqueeze(0)
        awq_c = torch.empty(0, dtype=torch.float32, device=x.device)
    else:
        awq_c = torch.empty(0, dtype=torch.float32, device=x.device)

    if bits == 4:
        y = _cuda_int4_forward(x_c, w_c, s_c, zp_c, bs_c, awq_c)
    elif bits == 6:
        y = _cuda_int6_forward(x_c, w_c, s_c, zp_c, bs_c, awq_c)
    elif bits == 8:
        M = x_c.shape[0]
        if M >= 32 and not is_transposed:
            # For prefill (M >= 32): dequant once + cuBLAS is faster than fused kernel
            # Only applies to default layout (dequant kernel expects 3D weight_packed)
            # This path is used regardless of kernel_mode — tiled4 is decode-only.
            N_out = w_c.shape[0]
            G = w_c.shape[1]
            gs = w_c.shape[2]
            padded_K = G * gs
            w_fp16 = _cuda_dequantize(w_c, s_c, zp_c, N_out, padded_K, gs)
            if K_in < padded_K:
                w_fp16 = w_fp16[:, :K_in]
            y = torch.nn.functional.linear(x_c, w_fp16, bs_c if bs_c.numel() > 0 else None)
        else:
            if is_transposed:
                y = _cuda_forward_transposed(x_c, w_c, s_c, zp_c, bs_c, awq_c, gs)
            elif (kernel_mode == "tiled4" or (kernel_mode == "default" and _CUDA_KERNEL_TILED4)) and _HAS_CUDA_TILED4:
                y = _cuda_forward_tiled4(x_c, w_c, s_c, zp_c, bs_c, awq_c)
            else:
                y = _cuda_forward(x_c, w_c, s_c, zp_c, bs_c, awq_c)
    else:
        return _fallback(x, weight_packed, scale, zero_point, awq_scale, bias,
                         in_features, out_features, group_size, bits, symmetric)

    if x.dim() == 3:
        y = y.reshape(B, S, N)
    return y


def dequantize_groupwise(
    weight_packed: torch.Tensor,
    scale: torch.Tensor,
    zero_point: Optional[torch.Tensor],
    original_in_features: int,
    bits: int = 8,
) -> torch.Tensor:
    """Dequantize group-wise int8/int6/int4 weights to float16.

    Uses the CUDA extension if available. Falls back to PyTorch otherwise.

    Args:
        weight_packed: (N, G, gs) uint8 (for 4-bit: (N, G, gs/2) nibble-packed)
        scale: (N, G) float16
        zero_point: (N, G) float32 or None
        original_in_features: original K before padding
        bits: bit width (4, 6, or 8)

    Returns:
        (N, K) float16 dequantized weight
    """
    if _HAS_CUDA_EXT and weight_packed.is_cuda and scale.is_cuda:
        if bits == 4:
            N, G, packed_gs = weight_packed.shape
            gs = packed_gs * 2
            K = original_in_features
            w_dq = weight_packed.contiguous()
            s_dq = scale.contiguous()
            zp_dq = (zero_point.to(dtype=torch.float32).contiguous()
                     if zero_point is not None and zero_point.numel() > 0
                     else torch.empty(0, dtype=torch.float32, device=weight_packed.device))
            w_fp16 = _cuda_int4_dequantize(w_dq, s_dq, zp_dq, N, G * gs, gs)
            return w_fp16[:, :K]
        elif bits == 6:
            N, G, packed_gs = weight_packed.shape  # packed_gs = gs * 3 / 4
            gs = packed_gs * 4 // 3
            K = original_in_features
            w_dq = weight_packed.contiguous()
            s_dq = scale.contiguous()
            zp_dq = (zero_point.to(dtype=torch.float32).contiguous()
                     if zero_point is not None and zero_point.numel() > 0
                     else torch.empty(0, dtype=torch.float32, device=weight_packed.device))
            w_fp16 = _cuda_int6_dequantize(w_dq, s_dq, zp_dq, N, G * gs, gs)
            return w_fp16[:, :K]
        else:
            N, G, gs = weight_packed.shape
            K = original_in_features
            w_dq = weight_packed.contiguous()
            s_dq = scale.contiguous()
            zp_dq = (zero_point.to(dtype=torch.float32).contiguous()
                     if zero_point is not None and zero_point.numel() > 0
                     else torch.empty(0, dtype=torch.float32, device=weight_packed.device))
            w_fp16 = _cuda_dequantize(w_dq, s_dq, zp_dq, N, G * gs, gs)
            return w_fp16[:, :K]
    from cmelt.quant import unpack_weight
    if bits == 4:
        inferred_gs = weight_packed.shape[2] * 2
    elif bits == 6:
        inferred_gs = weight_packed.shape[2] * 4 // 3
    else:
        inferred_gs = weight_packed.shape[2]
    return unpack_weight(
        weight_packed, scale, bits=bits,
        group_size=inferred_gs if weight_packed.dim() == 3 else original_in_features,
        original_in_features=original_in_features,
        zero_point=zero_point,
    )


def _fallback(x, weight_packed, scale, zero_point, awq_scale, bias,
              in_features, out_features, group_size, bits, symmetric):
    """PyTorch fallback: dequantize to FP16, then F.linear."""
    from cmelt.quant import unpack_weight
    k = in_features if in_features is not None else x.shape[-1]
    if group_size is not None:
        gs = group_size
    elif bits == 4:
        gs = weight_packed.shape[2] * 2  # packed gs is half for 4-bit
    elif bits == 6:
        gs = weight_packed.shape[2] * 4 // 3  # 6-bit: 4 values in 3 bytes
    else:
        gs = weight_packed.shape[2]
    w = unpack_weight(weight_packed, scale, bits=bits,
                      group_size=gs,
                      original_in_features=k,
                      zero_point=zero_point)
    if awq_scale is not None:
        x = x / awq_scale.to(x.dtype).unsqueeze(0)
    return torch.nn.functional.linear(x, w, bias)
