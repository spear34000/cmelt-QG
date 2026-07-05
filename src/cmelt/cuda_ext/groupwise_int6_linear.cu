#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// ── Helper: extract 4 six-bit values from 3 bytes ──
//
// Layout (little-endian block of 3 bytes):
//   b0[7:0]  = v0[5:0] | v1[7:6]
//   b1[7:0]  = v1[5:4] | v2[7:4]
//   b2[7:0]  = v2[3:2] | v3[5:0]
//
// Each value is 0-63 (6 bits).

__device__ __forceinline__ int extract_int6_value(
    const uint8_t* block_start,
    int val_idx
) {
    int b0 = block_start[0];
    int b1 = block_start[1];
    int b2 = block_start[2];

    int val;
    switch (val_idx) {
        case 0:
            val = (b0 >> 2) & 0x3F;
            break;
        case 1:
            val = ((b0 & 0x03) << 4) | ((b1 >> 4) & 0x0F);
            break;
        case 2:
            val = ((b1 & 0x0F) << 2) | ((b2 >> 6) & 0x03);
            break;
        default:  // case 3
            val = b2 & 0x3F;
            break;
    }
    return val;
}


// ── Dequantize kernel: packed int6 → float16 ──
//
// weight_packed layout: (N, G, gs * 3 / 4) uint8
//   Each group is stored as (gs/4) blocks of 3 bytes.
//   Each 3-byte block holds 4 six-bit values.
//
// Output: w_fp16 (N, padded_K) half

__global__ void dequantize_int6_kernel(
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
    int e = k % gs;                      // element within group (0..gs-1)
    int block_idx = e / 4;               // which 3-byte block within group
    int val_idx   = e % 4;               // which value in the block (0-3)

    size_t packed_gs_bytes = static_cast<size_t>(gs) * 3 / 4;
    size_t byte_offset = static_cast<size_t>(n) * G * packed_gs_bytes
                       + static_cast<size_t>(g) * packed_gs_bytes
                       + static_cast<size_t>(block_idx) * 3;

    int val = extract_int6_value(w_packed + byte_offset, val_idx);

    float s = __half2float(scale[static_cast<size_t>(n) * G + g]);
    float w_val;
    if (zero_point != nullptr) {
        float zp = zero_point[static_cast<size_t>(n) * G + g];
        w_val = (static_cast<float>(val) - zp) * s;
    } else {
        // Symmetric 6-bit (unusual, but supported)
        w_val = (static_cast<float>(val) - 32.0f) * s;
    }

    w_fp16[static_cast<size_t>(n) * K + k] = __float2half(w_val);
}


// ── Fused dequant + matmul kernel for 6-bit packed weights ──
//
// Each thread computes one output element y[m][n].
// Loops over K, reading x[m][k] and dequantizing w[n][k] on-the-fly.

__global__ void fused_int6_linear_kernel(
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
    size_t packed_gs_bytes = static_cast<size_t>(gs) * 3 / 4;
    float acc = 0.0f;

    for (int k = 0; k < K; k++) {
        float x_val = __half2float(x[static_cast<size_t>(m) * K + k]);

        if (has_awq) {
            x_val = x_val / awq_scale[k];
        }

        int g = k / gs;
        int e = k % gs;
        int block_idx = e / 4;
        int val_idx   = e % 4;

        size_t byte_offset = static_cast<size_t>(n) * G * packed_gs_bytes
                           + static_cast<size_t>(g) * packed_gs_bytes
                           + static_cast<size_t>(block_idx) * 3;

        int val = extract_int6_value(w_packed + byte_offset, val_idx);

        float s = __half2float(scale[static_cast<size_t>(n) * G + g]);

        float w_val;
        if (has_zp) {
            float zp = zero_point[static_cast<size_t>(n) * G + g];
            w_val = (static_cast<float>(val) - zp) * s;
        } else {
            w_val = (static_cast<float>(val) - 32.0f) * s;
        }

        acc += x_val * w_val;
    }

    if (has_bias) {
        acc += __half2float(bias[n]);
    }

    y[static_cast<size_t>(m) * N + n] = __float2half(acc);
}


// ── Launch wrappers ──

void launch_dequantize_int6_kernel(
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

    dequantize_int6_kernel<<<grid, block, 0, stream>>>(
        w_packed, scale, zero_point, w_fp16, N, padded_K, gs
    );
}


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
) {
    dim3 block(4, 64);
    dim3 grid((M + 3) / 4, (N + 63) / 64);

    fused_int6_linear_kernel<<<grid, block, 0, stream>>>(
        x, w_packed, scale, zero_point, bias, awq_scale,
        y, M, N, K, gs,
        zero_point != nullptr,
        bias != nullptr,
        awq_scale != nullptr
    );
}
