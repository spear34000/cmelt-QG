#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// ── Dequantize kernel: weight_packed (N, G, gs/2) uint8 (nibble-packed) → w_fp16 (N, K) half ──
//
// Each uint8 stores two 4-bit values: low nibble = element 2j, high nibble = element 2j+1.
// Block: (32, 32) threads → 32 output channels × 32 K-elements
// Grid:  (ceil(N/32), ceil(K/32))

__global__ void dequantize_int4_kernel(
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
    int pi = e / 2;                     // packed index within group
    int ni = e % 2;                     // nibble index (0=low, 1=high)

    size_t group_stride = static_cast<size_t>(g) * (gs / 2);
    size_t base = static_cast<size_t>(n) * G * (gs / 2) + group_stride;

    uint8_t byte_val = w_packed[base + pi];
    int nibble = static_cast<int>((byte_val >> (ni * 4)) & 0x0F);

    float s = __half2float(scale[static_cast<size_t>(n) * G + g]);

    float w_val;
    if (zero_point != nullptr) {
        float zp = zero_point[static_cast<size_t>(n) * G + g];
        w_val = (static_cast<float>(nibble) - zp) * s;
    } else {
        // Symmetric: stored with +8 bias → undo
        w_val = static_cast<float>(nibble - 8) * s;
    }

    w_fp16[static_cast<size_t>(n) * K + k] = __float2half(w_val);
}


// ── Fused dequant + matmul kernel for 4-bit packed weights ──

__global__ void fused_int4_linear_kernel(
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
        int pi = e / 2;
        int ni = e % 2;

        size_t group_stride = static_cast<size_t>(g) * (gs / 2);
        size_t base = static_cast<size_t>(n) * G * (gs / 2) + group_stride;

        uint8_t byte_val = w_packed[base + pi];
        int nibble = static_cast<int>((byte_val >> (ni * 4)) & 0x0F);

        float s = __half2float(scale[static_cast<size_t>(n) * G + g]);

        float w_val;
        if (has_zp) {
            float zp = zero_point[static_cast<size_t>(n) * G + g];
            w_val = (static_cast<float>(nibble) - zp) * s;
        } else {
            w_val = static_cast<float>(nibble - 8) * s;
        }
        acc += x_val * w_val;
    }

    if (has_bias) {
        acc += __half2float(bias[n]);
    }

    y[static_cast<size_t>(m) * N + n] = __float2half(acc);
}


// ── Launch wrappers ──

void launch_dequantize_int4_kernel(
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

    dequantize_int4_kernel<<<grid, block, 0, stream>>>(
        w_packed, scale, zero_point, w_fp16, N, padded_K, gs
    );
}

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
) {
    dim3 block(4, 64);
    dim3 grid((M + 3) / 4, (N + 63) / 64);

    fused_int4_linear_kernel<<<grid, block, 0, stream>>>(
        x, w_packed, scale, zero_point, bias, awq_scale,
        y, M, N, K, gs,
        zero_point != nullptr,
        bias != nullptr,
        awq_scale != nullptr
    );
}
