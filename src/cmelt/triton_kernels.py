"""
Triton fused dequant + matmul kernels for PackedIntLinear.

Supports:
    - 8-bit asymmetric quantization with group_size=32
    - AWQ input scaling (optional)
    - Bias (optional)

Requires: Linux + CUDA + Triton (triton-lang >= 2.0)
Windows: Import will fail with ImportError; callers should fall back gracefully.
"""

import torch

_HAS_TRITON = False
try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except (ImportError, RuntimeError):
    pass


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
    """Fused dequant + matmul using Triton.

    Falls back to PyTorch if Triton is unavailable or bits != 8.
    """
    if not _HAS_TRITON or bits != 8 or group_size > in_features:
        return _fallback_torch(x, weight_packed, scale, zero_point, awq_scale, bias,
                               in_features, out_features, group_size, bits, symmetric)

    return _triton_int8_linear_impl(
        x, weight_packed, scale, zero_point, awq_scale, bias,
        in_features, out_features, group_size,
    )


def _fallback_torch(x, weight_packed, scale, zero_point, awq_scale, bias,
                    in_features, out_features, group_size, bits, symmetric):
    from cmelt.quant import unpack_weight
    w = unpack_weight(weight_packed, scale, bits=bits,
                      group_size=group_size, original_in_features=in_features,
                      zero_point=zero_point)
    if awq_scale is not None:
        x = x / awq_scale.to(x.dtype).unsqueeze(0)
    return torch.nn.functional.linear(x, w, bias)


if _HAS_TRITON and hasattr(triton, "runtime") and triton.runtime.driver is not None:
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
        """Fused kernel: for each output block, dequantize weight on-the-fly and matmul with input."""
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


    def _triton_int8_linear_impl(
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
    def _triton_int8_linear_impl(
        x, weight_packed, scale, zero_point, awq_scale, bias,
        in_features, out_features, group_size,
    ):
        raise RuntimeError("Triton not available (requires Linux + CUDA + triton-lang)")
