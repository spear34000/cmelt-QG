#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// ── Dequantize kernel: weight_packed (N, G, gs) uint8 → w_fp16 (N, K) half ──
//
// Each thread dequantizes one element (n, k).
// Block: (32, 32) threads → 32 output channels × 32 K-elements
// Grid:  (ceil(N/32), ceil(K/32))
//
// With gs=32 and a 32-wide K-tile, all threads in a block are in the same
// group, so weight_packed reads are coalesced within warps.

__global__ void dequantize_kernel(
    const uint8_t* __restrict__ w_packed,
    const half*    __restrict__ scale,
    const float*   __restrict__ zero_point,
    half*          __restrict__ w_fp16,
    int N, int K, int gs
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y * blockDim.y + threadIdx.y;
    if (n >= N || k >= K) return;

    int G = (K + gs - 1) / gs;
    int g = k / gs;
    int e = k % gs;

    uint8_t q = w_packed[static_cast<size_t>(n) * G * gs + static_cast<size_t>(g) * gs + e];
    float s = __half2float(scale[static_cast<size_t>(n) * G + g]);

    float w_val;
    if (zero_point != nullptr) {
        float zp = zero_point[static_cast<size_t>(n) * G + g];
        w_val = (static_cast<float>(q) - zp) * s;
    } else {
        w_val = static_cast<float>(static_cast<int>(q) - 128) * s;
    }

    w_fp16[static_cast<size_t>(n) * K + k] = __float2half(w_val);
}


// ── Fused dequant + matmul kernel (single pass, no temp FP16 buffer) ──
//
// Each thread computes one output element y[m, n].
// Block: (4, 64) = 256 threads
// Grid:  (ceil(M/4), ceil(N/64))
//
// AWQ scaling and bias applied inside the kernel.

__global__ void fused_groupwise_linear_kernel(
    const half*    __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const half*    __restrict__ scale,
    const float*   __restrict__ zero_point,
    const half*    __restrict__ bias,
    const float*   __restrict__ awq_scale,
    half*          __restrict__ y,
    int M, int N, int K, int gs,
    bool has_zp, bool has_bias, bool has_awq
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;

    int G = (K + gs - 1) / gs;
    float acc = 0.0f;

    for (int k = 0; k < K; k++) {
        float x_val = __half2float(x[static_cast<size_t>(m) * K + k]);

        if (has_awq) {
            x_val = x_val / awq_scale[k];
        }

        int g = k / gs;
        int e = k % gs;
        uint8_t q = w_packed[static_cast<size_t>(n) * G * gs + static_cast<size_t>(g) * gs + e];
        float s = __half2float(scale[static_cast<size_t>(n) * G + g]);

        float w_val;
        if (has_zp) {
            float zp = zero_point[static_cast<size_t>(n) * G + g];
            w_val = (static_cast<float>(q) - zp) * s;
        } else {
            w_val = static_cast<float>(static_cast<int>(q) - 128) * s;
        }
        acc += x_val * w_val;
    }

    if (has_bias) {
        acc += __half2float(bias[n]);
    }

    y[static_cast<size_t>(m) * N + n] = __float2half(acc);
}


// ── Launch wrappers ──

void launch_dequantize_kernel(
    const uint8_t* w_packed,
    const half* scale,
    const float* zero_point,
    half* w_fp16,
    int N, int K, int gs,
    cudaStream_t stream
) {
    dim3 block(32, 32);
    int padded_K = ((K + gs - 1) / gs) * gs;
    dim3 grid((N + 31) / 32, (padded_K + 31) / 32);

    dequantize_kernel<<<grid, block, 0, stream>>>(
        w_packed, scale, zero_point, w_fp16, N, padded_K, gs
    );
}

void launch_fused_linear_kernel(
    const half* x,
    const uint8_t* w_packed,
    const half* scale,
    const float* zero_point,
    const half* bias,
    const float* awq_scale,
    half* y,
    int M, int N, int K, int gs,
    cudaStream_t stream
) {
    dim3 block(4, 64);
    dim3 grid((M + 3) / 4, (N + 63) / 64);

    fused_groupwise_linear_kernel<<<grid, block, 0, stream>>>(
        x, w_packed, scale, zero_point, bias, awq_scale,
        y, M, N, K, gs,
        zero_point != nullptr,
        bias != nullptr,
        awq_scale != nullptr
    );
}
