"""
Triton fused dequant + matmul kernels for PackedIntLinear group-wise int8 backend.

Supports:
    - 8-bit asymmetric quantization with group_size (default 32) — PyTorch fallback for bits != 8
    - AWQ input scaling (optional)
    - Bias (optional)
    - Group-wise scale and zero_point — NO per-channel re-quantization
    - No persistent FP16 dequant cache

The kernel keeps weights in their original group-wise quantized format (weight_packed,
scale, zero_point) and dequantizes on-the-fly during the matmul.

Requires: Linux + CUDA + Triton (triton-lang >= 2.0)
Windows: Kernel launch will fail gracefully; callers fall back to PyTorch.
"""

import torch

_HAS_TRITON = False
try:
    import triton  # noqa: F401
    import triton.language as tl
    _HAS_TRITON = True
except (ImportError, RuntimeError):
    pass


def triton_groupwise_int8_linear(
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor | None,
    awq_scale: torch.Tensor | None,
    bias: torch.Tensor | None,
    in_features: int,
    out_features: int,
    group_size: int,
    bits: int,
    symmetric: bool,
) -> torch.Tensor:
    """Group-wise int8 fused dequant + matmul.

    Args:
        x: input tensor (..., in_features)
        weight_packed: uint8/int8 quantized weights (out_features, num_groups, group_size)
        scale: float16 per-group scale (out_features, num_groups)
        zero_point: float32 per-group zero-point (out_features, num_groups) or None
        awq_scale: float32 per-input-channel AWQ scale (in_features,) or None
        bias: float16 bias (out_features,) or None
        in_features: input dimension
        out_features: output dimension
        group_size: quantization group size
        bits: bit width (must be 8 for Triton path)
        symmetric: whether symmetric quantization was used

    Returns:
        output tensor (..., out_features)

    Notes:
        Does NOT create a persistent FP16 dequant cache.
        Falls back to PyTorch if Triton is unavailable, bits != 8, or shapes are unsuitable.
    """
    if not _HAS_TRITON or bits != 8 or group_size > in_features:
        return _fallback_torch(x, weight_packed, scale, zero_point, awq_scale, bias,
                               in_features, out_features, group_size, bits, symmetric)

    try:
        return _triton_groupwise_impl(
            x, weight_packed, scale, zero_point, awq_scale, bias,
            in_features, out_features, group_size,
        )
    except Exception:
        return _fallback_torch(x, weight_packed, scale, zero_point, awq_scale, bias,
                               in_features, out_features, group_size, bits, symmetric)


def triton_int8_linear(
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor | None,
    awq_scale: torch.Tensor | None,
    bias: torch.Tensor | None,
    in_features: int,
    out_features: int,
    group_size: int,
    bits: int,
    symmetric: bool,
) -> torch.Tensor:
    """Deprecated alias for triton_groupwise_int8_linear."""
    return triton_groupwise_int8_linear(
        x, weight_packed, scale, zero_point, awq_scale, bias,
        in_features, out_features, group_size, bits, symmetric,
    )


def _fallback_torch(x, weight_packed, scale, zero_point, awq_scale, bias,
                    in_features, out_features, group_size, bits, symmetric):
    """PyTorch fallback: dequantize to FP16, then F.linear."""
    from cmelt.quant import unpack_weight
    w = unpack_weight(weight_packed, scale, bits=bits,
                      group_size=group_size, original_in_features=in_features,
                      zero_point=zero_point)
    if awq_scale is not None:
        x = x / awq_scale.to(x.dtype).unsqueeze(0)
    return torch.nn.functional.linear(x, w, bias)


if _HAS_TRITON:
    @triton.jit
    def _dequant_matmul_kernel(
        x_ptr, w_packed_ptr, scale_ptr, zp_ptr, awq_ptr, bias_ptr, out_ptr,
        stride_x_b, stride_x_k,
        stride_w_ok, stride_w_k,
        stride_s_og, stride_z_og,
        stride_a_c, stride_b_c,
        B: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
        GROUP_SIZE: tl.constexpr, HAS_ZP: tl.constexpr, HAS_AWQ: tl.constexpr, HAS_BIAS: tl.constexpr,
    ):
        """Fused group-wise dequant + matmul.

        For each output block (BLOCK_M rows, BLOCK_N cols), dequantize the
        weight values on-the-fly using per-group scale and zero_point, then
        accumulate into output via dot product.

        Weight layout: weight_packed[out_channel, group, elem_in_group]
        loaded as: output_channel * stride_w_ok + (start_k + offs_k) * stride_w_k
        where stride_w_k = 1 (contiguous last dim) and (start_k + offs_k) steps
        through in_features linearly through the 3D layout.

        Scale/zp layout: scale[out_channel, group], loaded via:
        scale_ptr + out_channel * stride_s_og + group_idx
        where group_idx = (start_k + offs_k) // GROUP_SIZE.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        num_pid_m = tl.num_programs(0)
        num_pid_n = tl.num_programs(1)

        BLOCK_M: tl.constexpr = 16
        BLOCK_N: tl.constexpr = 64
        BLOCK_K: tl.constexpr = 64
        GROUPS_PER_BLOCK: tl.constexpr = BLOCK_K // GROUP_SIZE

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        x_ptrs = x_ptr + offs_m[:, None] * stride_x_b + offs_k[None, :] * stride_x_k

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for start_k in range(0, K, BLOCK_K):
            k_remaining = K - start_k
            current_k = tl.minimum(BLOCK_K, k_remaining)

            w_ptrs = w_packed_ptr + offs_n[:, None] * stride_w_ok + (start_k + offs_k[None, :]) * stride_w_k
            w_int = tl.load(w_ptrs, mask=(start_k + offs_k[None, :] < K), other=0)

            g_idx = (start_k + offs_k) // GROUP_SIZE
            s_ptrs = scale_ptr + offs_n[:, None] * stride_s_og + g_idx[None, :]
            s = tl.load(s_ptrs, mask=(start_k + offs_k[None, :] < K), other=1.0).to(tl.float32)

            w_float = w_int.to(tl.float32) * s

            if HAS_ZP:
                z_ptrs = zp_ptr + offs_n[:, None] * stride_z_og + g_idx[None, :]
                z = tl.load(z_ptrs, mask=(start_k + offs_k[None, :] < K), other=0.0).to(tl.float32)
                w_float = w_float - z * s

            x_tile = tl.load(x_ptrs, mask=(offs_m[:, None] < B) & ((start_k + offs_k[None, :]) < K), other=0.0)
            acc = tl.dot(x_tile, w_float, acc)

        if HAS_AWQ:
            awq_ptrs = awq_ptr + offs_n * stride_a_c
            awq_val = tl.load(awq_ptrs, mask=offs_n < N, other=1.0).to(tl.float32)
            acc = acc / awq_val[None, :]

        if HAS_BIAS:
            bias_ptrs = bias_ptr + offs_n
            bias_val = tl.load(bias_ptrs, mask=offs_n < N, other=0.0).to(tl.float32)
            acc = acc + bias_val[None, :]

        out_ptrs = out_ptr + offs_m[:, None] * stride_b_c + offs_n[None, :] * stride_a_c
        tl.store(out_ptrs, acc.to(x_ptr.dtype.element_ty), mask=(offs_m[:, None] < B) & (offs_n[None, :] < N))


    def _triton_groupwise_impl(
        x, weight_packed, scale, zero_point, awq_scale, bias,
        in_features, out_features, group_size,
    ):
        B = x.shape[0]
        K = in_features
        N = out_features

        if x.dim() == 3:
            B = x.shape[0] * x.shape[1]
            x_2d = x.reshape(B, K)
        else:
            x_2d = x

        output = torch.empty(B, N, device=x.device, dtype=x.dtype)

        # Fallback for shapes not well-suited to Triton kernel
        if K % 64 != 0 or N % 64 != 0:
            return _fallback_torch(x, weight_packed, scale, zero_point, awq_scale, bias,
                                   in_features, out_features, group_size, 8, zero_point is None)

        grid = (triton.cdiv(B, 16), triton.cdiv(N, 64))
        _dequant_matmul_kernel[grid](
            x_2d, weight_packed, scale,
            zero_point if zero_point is not None else scale,
            awq_scale if awq_scale is not None else scale,
            bias if bias is not None else scale,
            output,
            x_2d.stride(0), x_2d.stride(1),
            weight_packed.stride(0), 1 if weight_packed.dim() == 2 else weight_packed.stride(2),
            scale.stride(0), scale.stride(1),
            zero_point.stride(0) if zero_point is not None else 1,
            awq_scale.stride(0) if awq_scale is not None else 1,
            B, N, K, group_size,
            HAS_ZP=zero_point is not None, HAS_AWQ=awq_scale is not None,
            HAS_BIAS=bias is not None,
        )

        if x.dim() == 3:
            return output.reshape(x.shape[0], x.shape[1], N)
        return output

else:
    def _triton_groupwise_impl(
        x, weight_packed, scale, zero_point, awq_scale, bias,
        in_features, out_features, group_size,
    ):
        raise RuntimeError("Triton not available (requires Linux + CUDA + triton-lang)")
