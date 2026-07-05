#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// ── CUDA kernel launch declarations (defined in .cu files) ──

// 8-bit kernels (groupwise_int8_linear.cu)
void launch_dequantize_kernel(
    const uint8_t* w_packed,
    const half* scale,
    const float* zero_point,
    half* w_fp16,
    int N, int K, int gs,
    cudaStream_t stream
);

void launch_fused_linear_kernel(
    const half* x,
    const uint8_t* w_packed,
    const half* scale,
    const float* zero_point,
    const half* bias,
    half* y,
    int M, int N, int K, int gs,
    cudaStream_t stream
);

void launch_fused_linear_kernel_transposed(
    const half* x,
    const uint8_t* w_packed,
    const half* scale,
    const float* zero_point,
    const half* bias,
    half* y,
    int M, int N, int K, int gs,
    cudaStream_t stream
);

void launch_fused_linear_kernel_tiled4(
    const half* x,
    const uint8_t* w_packed,
    const half* scale,
    const float* zero_point,
    const half* bias,
    half* y,
    int M, int N, int K, int gs,
    cudaStream_t stream
);

// 4-bit kernels (groupwise_int4_linear.cu)
void launch_dequantize_int4_kernel(
    const uint8_t* w_packed,
    const half* scale,
    const float* zero_point,
    half* w_fp16,
    int N, int K, int gs,
    cudaStream_t stream
);

void launch_fused_int4_linear_kernel(
    const half* x,
    const uint8_t* w_packed,
    const half* scale,
    const float* zero_point,
    const half* bias,
    const float* awq_scale,
    half* y,
    int M, int N, int K, int gs,
    cudaStream_t stream
);


// ── Dequantize: group-wise int8 weights → float16 ──

at::Tensor dequantize_groupwise(
    const at::Tensor& weight_packed,  // (N, G, gs) uint8
    const at::Tensor& scale,          // (N, G) float16
    const at::Tensor& zero_point,     // (N, G) float32 (or empty)
    int N, int padded_K,
    int group_size
) {
    TORCH_CHECK(weight_packed.is_cuda(), "weight_packed must be CUDA");

    auto w_fp16 = at::empty({N, padded_K},
                            at::dtype(at::kHalf).device(weight_packed.device()));
    auto stream = c10::cuda::getCurrentCUDAStream();

    launch_dequantize_kernel(
        weight_packed.data_ptr<uint8_t>(),
        static_cast<const half*>(scale.data_ptr()),
        zero_point.numel() > 0 ? zero_point.data_ptr<float>() : nullptr,
        static_cast<half*>(w_fp16.data_ptr()),
        N, padded_K, group_size,
        stream
    );

    return w_fp16;
}


// ── Fused group-wise int8 dequant + matmul ──
//
// Always uses the fused kernel (no temp FP16 buffer).

at::Tensor groupwise_int8_linear_forward(
    const at::Tensor& x,
    const at::Tensor& weight_packed,
    const at::Tensor& scale,
    const at::Tensor& zero_point,
    const at::Tensor& bias,
    const at::Tensor& awq_scale
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    TORCH_CHECK(weight_packed.is_cuda(), "weight_packed must be CUDA");
    TORCH_CHECK(x.dtype() == at::kHalf, "x must be float16");
    TORCH_CHECK(weight_packed.dtype() == at::kByte, "weight_packed must be uint8");
    TORCH_CHECK(scale.dtype() == at::kHalf, "scale must be float16");
    TORCH_CHECK(zero_point.numel() == 0 || zero_point.dtype() == at::kFloat,
                "zero_point must be float32 or empty");

    int M = x.size(0);
    int K = x.size(1);
    int N = weight_packed.size(0);
    int gs = weight_packed.size(2);

    auto y = at::empty({M, N}, at::dtype(at::kHalf).device(x.device()));
    auto stream = c10::cuda::getCurrentCUDAStream();

    // Use data_ptr() (non-templated, returns void*) with reinterpret_cast
    // to avoid CppTypeToScalarType assertions on Windows MSVC.
    auto x_ptr = static_cast<const half*>(x.data_ptr());
    auto w_ptr = weight_packed.data_ptr<uint8_t>();
    auto s_ptr = static_cast<const half*>(scale.data_ptr());
    auto zp_ptr = zero_point.numel() > 0 ? zero_point.data_ptr<float>() : nullptr;
    auto b_ptr = (bias.defined() && bias.numel() > 0)
        ? static_cast<const half*>(bias.data_ptr())
        : nullptr;
    auto a_ptr = (awq_scale.defined() && awq_scale.numel() > 0)
        ? awq_scale.data_ptr<float>()
        : nullptr;
    auto y_ptr = static_cast<half*>(y.data_ptr());

    // AWQ scale pre-divide is done in the Python wrapper.
    // Kernel no longer takes awq_scale.
    launch_fused_linear_kernel(
        x_ptr, w_ptr, s_ptr, zp_ptr, b_ptr, y_ptr,
        M, N, K, gs, stream
    );

    return y;
}


// ── Fused group-wise int8 dequant + matmul — MULTI-GROUP REGISTER-TILED ──
//
// Uses the fused kernel with 4-group register tiling for improved ILP/MLP
// at M=1 decode. Processes 128 bytes (4 groups × 32) per outer iteration.

at::Tensor groupwise_int8_linear_forward_tiled4(
    const at::Tensor& x,
    const at::Tensor& weight_packed,
    const at::Tensor& scale,
    const at::Tensor& zero_point,
    const at::Tensor& bias,
    const at::Tensor& awq_scale
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    TORCH_CHECK(weight_packed.is_cuda(), "weight_packed must be CUDA");
    TORCH_CHECK(x.dtype() == at::kHalf, "x must be float16");
    TORCH_CHECK(weight_packed.dtype() == at::kByte, "weight_packed must be uint8");
    TORCH_CHECK(scale.dtype() == at::kHalf, "scale must be float16");
    TORCH_CHECK(zero_point.numel() == 0 || zero_point.dtype() == at::kFloat,
                "zero_point must be float32 or empty");

    int M = x.size(0);
    int K = x.size(1);
    int N = weight_packed.size(0);
    int gs = weight_packed.size(2);

    auto y = at::empty({M, N}, at::dtype(at::kHalf).device(x.device()));
    auto stream = c10::cuda::getCurrentCUDAStream();

    auto x_ptr = static_cast<const half*>(x.data_ptr());
    auto w_ptr = weight_packed.data_ptr<uint8_t>();
    auto s_ptr = static_cast<const half*>(scale.data_ptr());
    auto zp_ptr = zero_point.numel() > 0 ? zero_point.data_ptr<float>() : nullptr;
    auto b_ptr = (bias.defined() && bias.numel() > 0)
        ? static_cast<const half*>(bias.data_ptr())
        : nullptr;
    auto y_ptr = static_cast<half*>(y.data_ptr());

    launch_fused_linear_kernel_tiled4(
        x_ptr, w_ptr, s_ptr, zp_ptr, b_ptr, y_ptr,
        M, N, K, gs, stream
    );

    return y;
}


// ── Fused group-wise int8 dequant + matmul — TRANSPOSED LAYOUT ──
//
// weight_packed is 2D (padded_K, N) = (G*gs, N) instead of 3D (N, G, gs).
// The transposed layout enables coalesced memory reads across output channels.

at::Tensor groupwise_int8_linear_forward_transposed(
    const at::Tensor& x,
    const at::Tensor& weight_packed,
    const at::Tensor& scale,
    const at::Tensor& zero_point,
    const at::Tensor& bias,
    const at::Tensor& awq_scale,
    int group_size
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    TORCH_CHECK(weight_packed.is_cuda(), "weight_packed must be CUDA");
    TORCH_CHECK(x.dtype() == at::kHalf, "x must be float16");
    TORCH_CHECK(weight_packed.dtype() == at::kByte, "weight_packed must be uint8");
    TORCH_CHECK(weight_packed.dim() == 2, "transposed weight_packed must be 2D (padded_K, N)");
    TORCH_CHECK(scale.dtype() == at::kHalf, "scale must be float16");
    TORCH_CHECK(zero_point.numel() == 0 || zero_point.dtype() == at::kFloat,
                "zero_point must be float32 or empty");

    int M = x.size(0);
    int K = x.size(1);
    int padded_K = weight_packed.size(0);
    int N = weight_packed.size(1);
    int gs = group_size;
    TORCH_CHECK(padded_K % gs == 0, "padded_K must be divisible by group_size");

    auto y = at::empty({M, N}, at::dtype(at::kHalf).device(x.device()));
    auto stream = c10::cuda::getCurrentCUDAStream();

    auto x_ptr = static_cast<const half*>(x.data_ptr());
    auto w_ptr = weight_packed.data_ptr<uint8_t>();
    auto s_ptr = static_cast<const half*>(scale.data_ptr());
    auto zp_ptr = zero_point.numel() > 0 ? zero_point.data_ptr<float>() : nullptr;
    auto b_ptr = (bias.defined() && bias.numel() > 0)
        ? static_cast<const half*>(bias.data_ptr())
        : nullptr;
    auto y_ptr = static_cast<half*>(y.data_ptr());

    launch_fused_linear_kernel_transposed(
        x_ptr, w_ptr, s_ptr, zp_ptr, b_ptr, y_ptr,
        M, N, K, gs, stream
    );

    return y;
}


// ── 4-bit variants ──

at::Tensor dequantize_int4_groupwise(
    const at::Tensor& weight_packed,  // (N, G, gs/2) uint8 (nibble-packed)
    const at::Tensor& scale,          // (N, G) float16
    const at::Tensor& zero_point,     // (N, G) float32 (or empty)
    int N, int padded_K,
    int group_size
) {
    TORCH_CHECK(weight_packed.is_cuda(), "weight_packed must be CUDA");

    auto w_fp16 = at::empty({N, padded_K},
                            at::dtype(at::kHalf).device(weight_packed.device()));
    auto stream = c10::cuda::getCurrentCUDAStream();

    launch_dequantize_int4_kernel(
        weight_packed.data_ptr<uint8_t>(),
        static_cast<const half*>(scale.data_ptr()),
        zero_point.numel() > 0 ? zero_point.data_ptr<float>() : nullptr,
        static_cast<half*>(w_fp16.data_ptr()),
        N, padded_K, group_size,
        stream
    );

    return w_fp16;
}


at::Tensor groupwise_int4_linear_forward(
    const at::Tensor& x,
    const at::Tensor& weight_packed,
    const at::Tensor& scale,
    const at::Tensor& zero_point,
    const at::Tensor& bias,
    const at::Tensor& awq_scale
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    TORCH_CHECK(weight_packed.is_cuda(), "weight_packed must be CUDA");
    TORCH_CHECK(x.dtype() == at::kHalf, "x must be float16");
    TORCH_CHECK(weight_packed.dtype() == at::kByte, "weight_packed must be uint8");
    TORCH_CHECK(scale.dtype() == at::kHalf, "scale must be float16");
    TORCH_CHECK(zero_point.numel() == 0 || zero_point.dtype() == at::kFloat,
                "zero_point must be float32 or empty");

    int M = x.size(0);
    int K = x.size(1);
    int N = weight_packed.size(0);
    int G = weight_packed.size(1);
    int packed_gs = weight_packed.size(2);  // gs/2 for 4-bit
    int gs = packed_gs * 2;

    auto y = at::empty({M, N}, at::dtype(at::kHalf).device(x.device()));
    auto stream = c10::cuda::getCurrentCUDAStream();

    auto x_ptr = static_cast<const half*>(x.data_ptr());
    auto w_ptr = weight_packed.data_ptr<uint8_t>();
    auto s_ptr = static_cast<const half*>(scale.data_ptr());
    auto zp_ptr = zero_point.numel() > 0 ? zero_point.data_ptr<float>() : nullptr;
    auto b_ptr = (bias.defined() && bias.numel() > 0)
        ? static_cast<const half*>(bias.data_ptr())
        : nullptr;
    auto a_ptr = (awq_scale.defined() && awq_scale.numel() > 0)
        ? awq_scale.data_ptr<float>()
        : nullptr;
    auto y_ptr = static_cast<half*>(y.data_ptr());

    launch_fused_int4_linear_kernel(
        x_ptr, w_ptr, s_ptr, zp_ptr, b_ptr, a_ptr, y_ptr,
        M, N, K, gs, stream
    );

    return y;
}


// ── 6-bit launch declarations (groupwise_int6_linear.cu) ──

void launch_dequantize_int6_kernel(
    const uint8_t* w_packed,
    const half* scale,
    const float* zero_point,
    half* w_fp16,
    int N, int K, int gs,
    cudaStream_t stream
);

void launch_fused_int6_linear_kernel(
    const half* x,
    const uint8_t* w_packed,
    const half* scale,
    const float* zero_point,
    const half* bias,
    const float* awq_scale,
    half* y,
    int M, int N, int K, int gs,
    cudaStream_t stream
);


// ── 6-bit variants ──

at::Tensor dequantize_int6_groupwise(
    const at::Tensor& weight_packed,  // (N, G, gs*3/4) uint8 (int6-packed: 4 vals in 3 bytes)
    const at::Tensor& scale,          // (N, G) float16
    const at::Tensor& zero_point,     // (N, G) float32 (or empty)
    int N, int padded_K,
    int group_size
) {
    TORCH_CHECK(weight_packed.is_cuda(), "weight_packed must be CUDA");

    auto w_fp16 = at::empty({N, padded_K},
                            at::dtype(at::kHalf).device(weight_packed.device()));
    auto stream = c10::cuda::getCurrentCUDAStream();

    launch_dequantize_int6_kernel(
        weight_packed.data_ptr<uint8_t>(),
        static_cast<const half*>(scale.data_ptr()),
        zero_point.numel() > 0 ? zero_point.data_ptr<float>() : nullptr,
        static_cast<half*>(w_fp16.data_ptr()),
        N, padded_K, group_size,
        stream
    );

    return w_fp16;
}


at::Tensor groupwise_int6_linear_forward(
    const at::Tensor& x,
    const at::Tensor& weight_packed,
    const at::Tensor& scale,
    const at::Tensor& zero_point,
    const at::Tensor& bias,
    const at::Tensor& awq_scale
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    TORCH_CHECK(weight_packed.is_cuda(), "weight_packed must be CUDA");
    TORCH_CHECK(x.dtype() == at::kHalf, "x must be float16");
    TORCH_CHECK(weight_packed.dtype() == at::kByte, "weight_packed must be uint8");
    TORCH_CHECK(scale.dtype() == at::kHalf, "scale must be float16");
    TORCH_CHECK(zero_point.numel() == 0 || zero_point.dtype() == at::kFloat,
                "zero_point must be float32 or empty");

    int M = x.size(0);
    int K = x.size(1);
    int N = weight_packed.size(0);
    int G = weight_packed.size(1);
    // Packed format: gs * 3 / 4 bytes per group
    // So gs = packed_gs * 4 / 3
    int packed_gs = weight_packed.size(2);  // gs * 3/4
    int gs = packed_gs * 4 / 3;             // recover group_size

    auto y = at::empty({M, N}, at::dtype(at::kHalf).device(x.device()));
    auto stream = c10::cuda::getCurrentCUDAStream();

    auto x_ptr = static_cast<const half*>(x.data_ptr());
    auto w_ptr = weight_packed.data_ptr<uint8_t>();
    auto s_ptr = static_cast<const half*>(scale.data_ptr());
    auto zp_ptr = zero_point.numel() > 0 ? zero_point.data_ptr<float>() : nullptr;
    auto b_ptr = (bias.defined() && bias.numel() > 0)
        ? static_cast<const half*>(bias.data_ptr())
        : nullptr;
    auto a_ptr = (awq_scale.defined() && awq_scale.numel() > 0)
        ? awq_scale.data_ptr<float>()
        : nullptr;
    auto y_ptr = static_cast<half*>(y.data_ptr());

    launch_fused_int6_linear_kernel(
        x_ptr, w_ptr, s_ptr, zp_ptr, b_ptr, a_ptr, y_ptr,
        M, N, K, gs, stream
    );

    return y;
}


// ── Module bindings ──

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dequantize_groupwise", &dequantize_groupwise,
          "Dequantize group-wise int8 weights to float16 (CUDA)");
    m.def("groupwise_int8_linear_forward", &groupwise_int8_linear_forward,
          "Fused group-wise int8 dequant + matmul (CUDA)");
    m.def("groupwise_int8_linear_forward_transposed", &groupwise_int8_linear_forward_transposed,
          "Fused group-wise int8 dequant + matmul with transposed weight layout (CUDA)");
    m.def("groupwise_int8_linear_forward_tiled4", &groupwise_int8_linear_forward_tiled4,
          "Fused group-wise int8 dequant + matmul with 4-group register tiling (CUDA)");
    m.def("dequantize_int4_groupwise", &dequantize_int4_groupwise,
          "Dequantize group-wise int4 (nibble-packed) weights to float16 (CUDA)");
    m.def("groupwise_int4_linear_forward", &groupwise_int4_linear_forward,
          "Fused group-wise int4 dequant + matmul (CUDA)");
    m.def("dequantize_int6_groupwise", &dequantize_int6_groupwise,
          "Dequantize group-wise int6 (4-values-in-3-bytes) weights to float16 (CUDA)");
    m.def("groupwise_int6_linear_forward", &groupwise_int6_linear_forward,
          "Fused group-wise int6 dequant + matmul (CUDA)");
}
