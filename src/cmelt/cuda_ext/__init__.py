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

try:
    from cmelt.cuda_ext._C import (
        groupwise_int8_linear_forward as _cuda_forward,
        dequantize_groupwise as _cuda_dequantize,
    )
    _HAS_CUDA_EXT = True
except (ImportError, RuntimeError, AttributeError):
    pass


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
) -> torch.Tensor:
    """Fused group-wise int8 dequant + matmul.

    Uses the CUDA extension if available. Falls back to PyTorch otherwise.

    Args:
        x: (..., K) float16 input
        weight_packed: (N, G, gs) uint8 packed weight
        scale: (N, G) float16 per-group scale
        zero_point: (N, G) float32 per-group zero-point (or None for symmetric)
        awq_scale: (K,) float32 per-channel AWQ input scale (optional)
        bias: (N,) float16 bias (optional)
        in_features: K (inferred from x if None)
        out_features: N (inferred from weight_packed if None)
        group_size: gs (inferred from weight_packed if None)
        bits: bit width (only 8 supported by CUDA kernel)
        symmetric: whether symmetric quantization (only asymmetric supported)

    Returns:
        (..., N) float16 output
    """
    if _HAS_CUDA_EXT and bits == 8 and not symmetric and x.is_cuda and weight_packed.is_cuda:
        orig_shape = x.shape
        if x.dim() == 3:
            B, S, K = orig_shape
            x_2d = x.reshape(B * S, K)
        elif x.dim() == 2:
            x_2d = x
        else:
            return _fallback(x, weight_packed, scale, zero_point, awq_scale, bias,
                             in_features, out_features, group_size, bits, symmetric)

        N = weight_packed.shape[0] if out_features is None else out_features

        # Ensure contiguous, correct dtype before passing to C++ kernel
        x_c = x_2d.contiguous()
        w_c = weight_packed.contiguous()
        s_c = scale.contiguous()
        zp_c = (zero_point.to(dtype=torch.float32).contiguous()
                if zero_point is not None and zero_point.numel() > 0
                else torch.empty(0, dtype=torch.float32, device=x.device))
        bs_c = (bias.contiguous()
                if bias is not None and bias.numel() > 0
                else torch.empty(0, dtype=torch.float16, device=x.device))
        awq_c = (awq_scale.to(dtype=torch.float32).contiguous()
                 if awq_scale is not None and awq_scale.numel() > 0
                 else torch.empty(0, dtype=torch.float32, device=x.device))

        y = _cuda_forward(x_c, w_c, s_c, zp_c, bs_c, awq_c)

        if x.dim() == 3:
            y = y.reshape(B, S, N)
        return y

    return _fallback(x, weight_packed, scale, zero_point, awq_scale, bias,
                     in_features, out_features, group_size, bits, symmetric)


def dequantize_groupwise(
    weight_packed: torch.Tensor,
    scale: torch.Tensor,
    zero_point: Optional[torch.Tensor],
    original_in_features: int,
) -> torch.Tensor:
    """Dequantize group-wise int8 weights to float16.

    Uses the CUDA extension if available.

    Args:
        weight_packed: (N, G, gs) uint8
        scale: (N, G) float16
        zero_point: (N, G) float32 or None
        original_in_features: original K before padding

    Returns:
        (N, K) float16 dequantized weight
    """
    if _HAS_CUDA_EXT and weight_packed.is_cuda and scale.is_cuda:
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
    return unpack_weight(
        weight_packed, scale, bits=8,
        group_size=weight_packed.shape[2] if weight_packed.dim() == 3 else original_in_features,
        original_in_features=original_in_features,
        zero_point=zero_point,
    )


def _fallback(x, weight_packed, scale, zero_point, awq_scale, bias,
              in_features, out_features, group_size, bits, symmetric):
    """PyTorch fallback: dequantize to FP16, then F.linear."""
    from cmelt.quant import unpack_weight
    k = in_features if in_features is not None else x.shape[-1]
    w = unpack_weight(weight_packed, scale, bits=bits,
                      group_size=group_size if group_size is not None else weight_packed.shape[2],
                      original_in_features=k,
                      zero_point=zero_point)
    if awq_scale is not None:
        x = x / awq_scale.to(x.dtype).unsqueeze(0)
    return torch.nn.functional.linear(x, w, bias)
