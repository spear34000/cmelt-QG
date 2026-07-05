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
// AWQ scaling is pre-applied in the Python wrapper (x /= awq_scale).
// Each thread computes one output element y[m, n].
// Block config adapts to M: (1,256) for M<=1, (2,128) for M=2, (4,64) for M>=4.
//
// Inner loop processes by groups (G=K/gs): loads scale/zp once per group,
// then iterates e=0..gs-1 for the group elements. This reduces scale/zp
// global loads from K to G per thread (e.g. 2560→80 for qkv_proj).
//
// LAYOUT: w_packed is (N, G, gs) — default layout.
// Threads at adjacent n access bytes G*gs apart — UNCOALESCED.

__global__ void fused_groupwise_linear_kernel(
    const half*    __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const half*    __restrict__ scale,
    const float*   __restrict__ zero_point,
    const half*    __restrict__ bias,
    half*          __restrict__ y,
    int M, int N, int K, int gs,
    bool has_zp, bool has_bias
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;

    int G = (K + gs - 1) / gs;
    float acc = 0.0f;

    size_t x_row = static_cast<size_t>(m) * K;
    size_t n_group_offset = static_cast<size_t>(n) * static_cast<size_t>(G) * gs;

    for (int g = 0; g < G; g++) {
        float s = __half2float(scale[static_cast<size_t>(n) * G + g]);
        float zp_val = has_zp ? zero_point[static_cast<size_t>(n) * G + g] : 128.0f;

        size_t w_base = n_group_offset + static_cast<size_t>(g) * gs;

        for (int e = 0; e < gs; e++) {
            int k = g * gs + e;
            if (k >= K) break;

            float x_val = __half2float(x[x_row + k]);
            uint8_t q = w_packed[w_base + e];
            float w_val = (static_cast<float>(q) - zp_val) * s;
            acc += x_val * w_val;
        }
    }

    if (has_bias) {
        acc += __half2float(bias[n]);
    }

    y[static_cast<size_t>(m) * N + n] = __float2half(acc);
}


// ── Fused dequant + matmul kernel — TRANSPOSED LAYOUT ──
//
// LAYOUT: w_packed is (padded_K, N) = (G*gs, N) — transposed layout.
// Threads at adjacent n access bytes at offset 0,1,2,... — COALESCED.
//
// For each k in 0..K-1, all threads in a warp read adjacent bytes from
// w_packed[k * N + n], achieving perfectly coalesced memory access.
// Scale/zp are loaded once per group (every gs elements of k).

__global__ void fused_groupwise_linear_kernel_transposed(
    const half*    __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const half*    __restrict__ scale,
    const float*   __restrict__ zero_point,
    const half*    __restrict__ bias,
    half*          __restrict__ y,
    int M, int N, int K, int gs,
    bool has_zp, bool has_bias
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;

    int G = (K + gs - 1) / gs;
    float acc = 0.0f;

    size_t x_row = static_cast<size_t>(m) * K;
    // Transposed: w_packed is (G*gs, N) row-major
    // Element (k, n) is at byte k * N + n
    size_t n_offset = static_cast<size_t>(n);  // offset within a row

    int cur_g = -1;
    float cur_s = 0.0f;
    float cur_zp = 128.0f;

    for (int k = 0; k < K; k++) {
        int g = k / gs;
        if (g != cur_g) {
            cur_g = g;
            cur_s = __half2float(scale[static_cast<size_t>(n) * G + g]);
            cur_zp = has_zp ? zero_point[static_cast<size_t>(n) * G + g] : 128.0f;
        }

        float x_val = __half2float(x[x_row + k]);
        uint8_t q = w_packed[static_cast<size_t>(k) * N + n_offset];
        float w_val = (static_cast<float>(q) - cur_zp) * cur_s;
        acc += x_val * w_val;
    }

    if (has_bias) {
        acc += __half2float(bias[n]);
    }

    y[static_cast<size_t>(m) * N + n] = __float2half(acc);
}


// ── Multi-group register-tiled decode kernel ──
//
// Processes 4 groups (= 128 bytes = 1 full cache line) per outer loop iteration.
// Pre-loads 4 scale/zp values into registers before the inner e-loop.
// Each e-iteration loads and accumulates contributions from all 4 groups,
// giving the compiler 8 independent loads (4 x, 4 w_packed) to pipeline
// instead of 2. This improves memory-level parallelism (MLP) at M=1 decode.
//
// LAYOUT: w_packed is (N, G, gs) — same as default.
// The 4-group tile accesses 128 consecutive bytes within each tile,
// which fits in one 128-byte cache line.
//
// The inner e-loop is unrolled to expose ILP. For gs=32, the full unroll
// gives the compiler 32 × 4 = 128 independent load+compute chains to schedule.

__global__ void fused_groupwise_linear_kernel_tiled4(
    const half*    __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const half*    __restrict__ scale,
    const float*   __restrict__ zero_point,
    const half*    __restrict__ bias,
    half*          __restrict__ y,
    int M, int N, int K, int gs,
    bool has_zp, bool has_bias
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;

    const int G = (K + gs - 1) / gs;
    const int TILE_G = 4;
    float acc = 0.0f;

    size_t x_row = static_cast<size_t>(m) * K;
    size_t n_offset = static_cast<size_t>(n) * static_cast<size_t>(G);

    int g = 0;

    // Main tiled loop: process 4 groups per iteration
    for (; g + TILE_G <= G; g += TILE_G) {
        size_t nG = n_offset * gs;
        size_t gs_off = static_cast<size_t>(g) * gs;

        // Pre-load 4 scale and zp values into registers
        float s0 = __half2float(scale[n_offset + g + 0]);
        float s1 = __half2float(scale[n_offset + g + 1]);
        float s2 = __half2float(scale[n_offset + g + 2]);
        float s3 = __half2float(scale[n_offset + g + 3]);

        float zp0 = has_zp ? zero_point[n_offset + g + 0] : 128.0f;
        float zp1 = has_zp ? zero_point[n_offset + g + 1] : 128.0f;
        float zp2 = has_zp ? zero_point[n_offset + g + 2] : 128.0f;
        float zp3 = has_zp ? zero_point[n_offset + g + 3] : 128.0f;

        // Pre-compute base offsets for each group's weight row
        size_t wb0 = nG + gs_off;
        size_t wb1 = nG + gs_off + static_cast<size_t>(gs);
        size_t wb2 = nG + gs_off + static_cast<size_t>(gs) * 2;
        size_t wb3 = nG + gs_off + static_cast<size_t>(gs) * 3;

        // x offsets for each group's start
        size_t xb0 = x_row + static_cast<size_t>(g + 0) * gs;
        size_t xb1 = x_row + static_cast<size_t>(g + 1) * gs;
        size_t xb2 = x_row + static_cast<size_t>(g + 2) * gs;
        size_t xb3 = x_row + static_cast<size_t>(g + 3) * gs;

        // Inner e-loop across all 4 groups
        // Each iteration loads from all 4 groups, creating 8 independent loads
        #pragma unroll
        for (int e = 0; e < gs; e++) {
            float xv0 = __half2float(x[xb0 + e]);
            float xv1 = __half2float(x[xb1 + e]);
            float xv2 = __half2float(x[xb2 + e]);
            float xv3 = __half2float(x[xb3 + e]);

            uint8_t q0 = w_packed[wb0 + e];
            uint8_t q1 = w_packed[wb1 + e];
            uint8_t q2 = w_packed[wb2 + e];
            uint8_t q3 = w_packed[wb3 + e];

            float wv0 = (static_cast<float>(q0) - zp0) * s0;
            float wv1 = (static_cast<float>(q1) - zp1) * s1;
            float wv2 = (static_cast<float>(q2) - zp2) * s2;
            float wv3 = (static_cast<float>(q3) - zp3) * s3;

            acc += xv0 * wv0 + xv1 * wv1 + xv2 * wv2 + xv3 * wv3;
        }
    }

    // Remainder groups (< TILE_G)
    for (; g < G; g++) {
        float s = __half2float(scale[n_offset + g]);
        float zp_val = has_zp ? zero_point[n_offset + g] : 128.0f;
        size_t w_base = n_offset * gs + static_cast<size_t>(g) * gs;

        for (int e = 0; e < gs; e++) {
            int k = g * gs + e;
            if (k >= K) break;

            float x_val = __half2float(x[x_row + k]);
            uint8_t q = w_packed[w_base + e];
            float w_val = (static_cast<float>(q) - zp_val) * s;
            acc += x_val * w_val;
        }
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
    half* y,
    int M, int N, int K, int gs,
    cudaStream_t stream
) {
    dim3 block;
    dim3 grid;

    if (M <= 1) {
        // Decode (M=1): 100% thread utilization, 64 N-values per block.
        // 64 threads (2 warps) per block → up to 16 blocks per SM → good hiding.
        block = dim3(1, 64);
        grid = dim3(1, (N + 63) / 64);
    } else if (M <= 2) {
        // M=2: 2 m-values × 128 n-values = 256 threads, all active
        block = dim3(2, 128);
        grid = dim3(1, (N + 127) / 128);
    } else {
        // Prefill (M>=4): balance M and N parallelism
        block = dim3(4, 64);
        grid = dim3((M + 3) / 4, (N + 63) / 64);
    }

    fused_groupwise_linear_kernel<<<grid, block, 0, stream>>>(
        x, w_packed, scale, zero_point, bias,
        y, M, N, K, gs,
        zero_point != nullptr,
        bias != nullptr
    );
}


// ── Launch wrapper for multi-group register-tiled kernel ──

void launch_fused_linear_kernel_tiled4(
    const half* x,
    const uint8_t* w_packed,
    const half* scale,
    const float* zero_point,
    const half* bias,
    half* y,
    int M, int N, int K, int gs,
    cudaStream_t stream
) {
    dim3 block;
    dim3 grid;

    if (M <= 1) {
        block = dim3(1, 64);
        grid = dim3(1, (N + 63) / 64);
    } else if (M <= 2) {
        block = dim3(2, 128);
        grid = dim3(1, (N + 127) / 128);
    } else {
        block = dim3(4, 64);
        grid = dim3((M + 3) / 4, (N + 63) / 64);
    }

    fused_groupwise_linear_kernel_tiled4<<<grid, block, 0, stream>>>(
        x, w_packed, scale, zero_point, bias,
        y, M, N, K, gs,
        zero_point != nullptr,
        bias != nullptr
    );
}


// ── Launch wrapper for transposed kernel ──

void launch_fused_linear_kernel_transposed(
    const half* x,
    const uint8_t* w_packed,
    const half* scale,
    const float* zero_point,
    const half* bias,
    half* y,
    int M, int N, int K, int gs,
    cudaStream_t stream
) {
    dim3 block;
    dim3 grid;

    if (M <= 1) {
        block = dim3(1, 64);
        grid = dim3(1, (N + 63) / 64);
    } else if (M <= 2) {
        block = dim3(2, 128);
        grid = dim3(1, (N + 127) / 128);
    } else {
        block = dim3(4, 64);
        grid = dim3((M + 3) / 4, (N + 63) / 64);
    }

    fused_groupwise_linear_kernel_transposed<<<grid, block, 0, stream>>>(
        x, w_packed, scale, zero_point, bias,
        y, M, N, K, gs,
        zero_point != nullptr,
        bias != nullptr
    );
}
