#include "gemm_tc.h"
#include "common.cuh"
#include "dense_i8.h"
#include "gemm_naive.h"
#include "gemv_fast.h"
#include "prefill_ops.h"

#include <atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define TC_THREADS 128
#define TC_TILE_T 64
#define TC_TILE_M 64
#define TC_TILE_K 64
#define TC_TILE_ELEMS (TC_TILE_T * TC_TILE_K)
#define TC_BF16_PIECES (64 * TC_TILE_K / 8 / TC_THREADS)
#define TC_I8_PIECES   (64 * TC_TILE_K / 16 / TC_THREADS)

/* Full-rate sm_86 FP16 Tensor Core MMA (142 TFLOPS, 2.25x faster than f32.bf16!). */
__device__ __forceinline__ void tc_mma_f16_acc(
    uint32_t d[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* Exact 5-instruction INT8x4 -> FP16x4 converter (0x6400|u = 1024+u, + (-1152.0 = 0xE480) = u-128). */
__device__ __forceinline__ void tc_i8x4_to_f16x4(uint32_t word, uint32_t &h01, uint32_t &h23) {
    uint32_t u = word ^ 0x80808080u;
    uint32_t p01 = __byte_perm(u, 0x00000064u, 0x4140u);
    uint32_t p23 = __byte_perm(u, 0x00000064u, 0x4342u);
    asm("add.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(p01), "r"(0xE480E480u));
    asm("add.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(p23), "r"(0xE480E480u));
}

__device__ __forceinline__ void tc_ldmatrix_x4(uint32_t r[4], const uint16_t *p) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(p);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
}

__device__ __forceinline__ void tc_cp_async16(void *smem, const void *gmem, bool valid) {
    unsigned dst = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(gmem), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void tc_cp_commit(void) {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void tc_cp_wait(void) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

/* XOR-swizzled 16-byte chunk index (0..7) in row r, bank-conflict-free for cp.async & ldmatrix.x4. */
__device__ __forceinline__ int tc_swiz(int row, int chunk8) {
    return row * TC_TILE_K + ((chunk8 ^ (row & 7)) * 8);
}

/* Fetch ROWS x 64 BF16 rows into registers (8 consecutive lanes per 64-elem row). */
template <int THREADS, int ROWS>
__device__ __forceinline__ void tc_fetch_bf16_rows(
    uint4 *raw, const uint16_t *m, size_t stride, int first, int count, int k0
) {
    constexpr int PASSES = (ROWS * 8) / THREADS;
    int r0 = threadIdx.x >> 3;
    int c8 = (threadIdx.x & 7) << 3;
    int row_step = THREADS >> 3;
    #pragma unroll
    for (int p = 0; p < PASSES; p++) {
        int r = r0 + p * row_step;
        if (first + r < count) {
            raw[p] = *(const uint4 *)(m + (size_t)(first + r) * stride + (size_t)(k0 + c8));
        } else {
            raw[p] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

/* Normalize ROWS x 64 BF16 register rows -> [-1, 1] FP16 in XOR-swizzled smem + FP32 row amax scales. */
template <int THREADS, int ROWS>
__device__ __forceinline__ void tc_store_norm_f16_rows(
    uint16_t *tile, float *s_scale, const uint4 *raw
) {
    constexpr int PASSES = (ROWS * 8) / THREADS;
    int r0 = threadIdx.x >> 3;
    int l8 = threadIdx.x & 7;
    int row_step = THREADS >> 3;
    #pragma unroll
    for (int p = 0; p < PASSES; p++) {
        int r = r0 + p * row_step;
        uint4 v = raw[p];
        float f0 = __uint_as_float(v.x << 16), f1 = __uint_as_float(v.x & 0xFFFF0000u);
        float f2 = __uint_as_float(v.y << 16), f3 = __uint_as_float(v.y & 0xFFFF0000u);
        float f4 = __uint_as_float(v.z << 16), f5 = __uint_as_float(v.z & 0xFFFF0000u);
        float f6 = __uint_as_float(v.w << 16), f7 = __uint_as_float(v.w & 0xFFFF0000u);
        float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                           fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        int ok = (amax >= 1e-35f && isfinite(amax));
        float inv = ok ? (1.0f / amax) : 0.0f;
        if (l8 == 0) s_scale[r] = ok ? amax : 0.0f;
        __half2 h0 = __floats2half2_rn(f0 * inv, f1 * inv);
        __half2 h1 = __floats2half2_rn(f2 * inv, f3 * inv);
        __half2 h2 = __floats2half2_rn(f4 * inv, f5 * inv);
        __half2 h3 = __floats2half2_rn(f6 * inv, f7 * inv);
        uint4 out;
        memcpy(&out.x, &h0, 4); memcpy(&out.y, &h1, 4);
        memcpy(&out.z, &h2, 4); memcpy(&out.w, &h3, 4);
        *(uint4 *)(tile + tc_swiz(r, l8)) = out;
    }
}

/* Fetch ROWS x 64 INT8 weights via streaming __ldcs into registers. */
template <int THREADS, int ROWS>
__device__ __forceinline__ void tc_fetch_i8_rows(
    uint4 *raw, const int8_t *w_q, size_t stride, int first, int count, int k0
) {
    constexpr int PIECES = (ROWS * 4) / THREADS;
    #pragma unroll
    for (int p = 0; p < PIECES; p++) {
        int i = threadIdx.x + p * THREADS;
        int r = i >> 2;
        int c16 = (i & 3) << 4;
        if (first + r < count) {
            raw[p] = __ldcs((const uint4 *)(w_q + (size_t)(first + r) * stride + (size_t)(k0 + c16)));
        } else {
            raw[p] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

/* Decode ROWS x 64 INT8 register weights -> exact FP16 in XOR-swizzled smem (5 inst / 4 elems!). */
template <int THREADS, int ROWS>
__device__ __forceinline__ void tc_store_i8_f16_rows(uint16_t *tile, const uint4 *raw) {
    constexpr int PIECES = (ROWS * 4) / THREADS;
    #pragma unroll
    for (int p = 0; p < PIECES; p++) {
        int i = threadIdx.x + p * THREADS;
        int r = i >> 2;
        int c8 = (i & 3) << 1;
        uint32_t o0, o1, o2, o3, o4, o5, o6, o7;
        tc_i8x4_to_f16x4(raw[p].x, o0, o1);
        tc_i8x4_to_f16x4(raw[p].y, o2, o3);
        tc_i8x4_to_f16x4(raw[p].z, o4, o5);
        tc_i8x4_to_f16x4(raw[p].w, o6, o7);
        *(uint4 *)(tile + tc_swiz(r, c8))     = make_uint4(o0, o1, o2, o3);
        *(uint4 *)(tile + tc_swiz(r, c8 + 1)) = make_uint4(o4, o5, o6, o7);
    }
}

/* Full-rate sm_86 FP16-accum 64x128x64 W8A16 Tensor Core GEMM (142 TFLOPS peak, 24.25 KB smem, 2 CTAs/SM!). */
__global__ void __launch_bounds__(256, 2) gemm_tc_i8_f16_64x128x64_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y,
    int T,
    int M,
    int K
) {
    __shared__ __align__(16) uint16_t s_x[64 * 64];   /*  8 KB */
    __shared__ __align__(16) uint16_t s_w[128 * 64];  /* 16 KB */
    __shared__ __align__(16) float s_xs[64];          /* 256 B -> 24.25 KB */

    int t0 = blockIdx.x * 64;
    int m0 = blockIdx.y * 128;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int warp_t = (warp >> 2) * 32;
    int warp_m = (warp & 3) * 32;

    int a_row0 = warp_t + (lane & 15);
    int a_row1 = a_row0 + 16;
    int a_c8 = lane >> 4;
    int b_row0 = warp_m + (lane >> 4) * 8 + (lane & 7);
    int b_row1 = b_row0 + 16;
    int b_c8 = (lane >> 3) & 1;
    int g = lane >> 2;
    int lt = lane & 3;

    float acc[2][4][4] = {{{0.0f}}};
    uint4 x_raw[2];
    uint4 w_raw[2];

    tc_fetch_bf16_rows<256, 64>(x_raw, X, (size_t)K, t0, T, 0);
    tc_fetch_i8_rows<256, 128>(w_raw, W_q, (size_t)K, m0, M, 0);

    for (int k0 = 0; k0 < K; k0 += 64) {
        bool has_next = (k0 + 64) < K;
        tc_store_norm_f16_rows<256, 64>(s_x, s_xs, x_raw);
        tc_store_i8_f16_rows<256, 128>(s_w, w_raw);
        __syncthreads();

        if (has_next) {
            tc_fetch_bf16_rows<256, 64>(x_raw, X, (size_t)K, t0, T, k0 + 64);
            tc_fetch_i8_rows<256, 128>(w_raw, W_q, (size_t)K, m0, M, k0 + 64);
        }

        uint32_t d[2][4][2] = {{{0u, 0u}}};
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            int k8 = kk >> 3;
            uint32_t a[2][4], b[2][4];
            tc_ldmatrix_x4(a[0], s_x + tc_swiz(a_row0, k8 + a_c8));
            tc_ldmatrix_x4(a[1], s_x + tc_swiz(a_row1, k8 + a_c8));
            tc_ldmatrix_x4(b[0], s_w + tc_swiz(b_row0, k8 + b_c8));
            tc_ldmatrix_x4(b[1], s_w + tc_swiz(b_row1, k8 + b_c8));
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                tc_mma_f16_acc(d[i][0], a[i][0], a[i][1], a[i][2], a[i][3], b[0][0], b[0][1]);
                tc_mma_f16_acc(d[i][1], a[i][0], a[i][1], a[i][2], a[i][3], b[0][2], b[0][3]);
                tc_mma_f16_acc(d[i][2], a[i][0], a[i][1], a[i][2], a[i][3], b[1][0], b[1][1]);
                tc_mma_f16_acc(d[i][3], a[i][0], a[i][1], a[i][2], a[i][3], b[1][2], b[1][3]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            float xs0 = s_xs[warp_t + i * 16 + g];
            float xs1 = s_xs[warp_t + i * 16 + g + 8];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                __half2 h0, h1;
                memcpy(&h0, &d[i][j][0], 4);
                memcpy(&h1, &d[i][j][1], 4);
                float2 f0 = __half22float2(h0);
                float2 f1 = __half22float2(h1);
                acc[i][j][0] = fmaf(f0.x, xs0, acc[i][j][0]);
                acc[i][j][1] = fmaf(f0.y, xs0, acc[i][j][1]);
                acc[i][j][2] = fmaf(f1.x, xs1, acc[i][j][2]);
                acc[i][j][3] = fmaf(f1.y, xs1, acc[i][j][3]);
            }
        }
        if (has_next) __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int col0 = m0 + warp_m + j * 8 + 2 * lt;
        if (col0 < M) {
            float ws0 = __ldg(W_s + col0);
            bool has1 = (col0 + 1) < M;
            float ws1 = has1 ? __ldg(W_s + col0 + 1) : 0.0f;
            bool paired = has1 && ((M & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int tok0 = t0 + warp_t + i * 16 + g;
                int tok1 = tok0 + 8;
                if (tok0 < T) {
                    if (paired) {
                        __nv_bfloat162 p = __floats2bfloat162_rn(acc[i][j][0] * ws0, acc[i][j][1] * ws1);
                        uint32_t u; memcpy(&u, &p, 4);
                        *(uint32_t *)(Y + (size_t)tok0 * (size_t)M + (size_t)col0) = u;
                    } else {
                        Y[(size_t)tok0 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][0] * ws0));
                        if (has1) Y[(size_t)tok0 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][1] * ws1));
                    }
                }
                if (tok1 < T) {
                    if (paired) {
                        __nv_bfloat162 p = __floats2bfloat162_rn(acc[i][j][2] * ws0, acc[i][j][3] * ws1);
                        uint32_t u; memcpy(&u, &p, 4);
                        *(uint32_t *)(Y + (size_t)tok1 * (size_t)M + (size_t)col0) = u;
                    } else {
                        Y[(size_t)tok1 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][2] * ws0));
                        if (has1) Y[(size_t)tok1 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][3] * ws1));
                    }
                }
            }
        }
    }
}

/* Full-rate sm_86 FP16-accum 64x64x64 Tensor Core GEMM (W8A16 and BF16, 16.5 KB smem, 3 CTAs/SM!). */
template <bool INT8>
__global__ void __launch_bounds__(TC_THREADS, 3) gemm_tc_64x64_kernel(
    const void * __restrict__ W_ptr,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y,
    int T,
    int M,
    int K
) {
    __shared__ __align__(16) uint16_t s_x[TC_TILE_ELEMS]; /* 8 KB */
    __shared__ __align__(16) uint16_t s_w[TC_TILE_ELEMS]; /* 8 KB */
    __shared__ __align__(16) float s_xs[64];              /* 256 B */
    __shared__ __align__(16) float s_ws[64];              /* 256 B -> 16.5 KB total! */

    int m0 = blockIdx.x * TC_TILE_M;
    int t0 = blockIdx.y * TC_TILE_T;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warp_t = (warp >> 1) * 32;
    int warp_m = (warp & 1) * 32;

    int a_row0 = warp_t + (lane & 15);
    int a_row1 = a_row0 + 16;
    int a_c8 = lane >> 4;
    int b_row0 = warp_m + (lane >> 4) * 8 + (lane & 7);
    int b_row1 = b_row0 + 16;
    int b_c8 = (lane >> 3) & 1;
    int g = lane >> 2;
    int lt = lane & 3;

    float acc[2][4][4] = {{{0.0f}}};
    uint4 x_raw[4];
    uint4 w_raw[INT8 ? 2 : 4];

    tc_fetch_bf16_rows<TC_THREADS, 64>(x_raw, X, (size_t)K, t0, T, 0);
    if constexpr (INT8) {
        tc_fetch_i8_rows<TC_THREADS, 64>(w_raw, (const int8_t *)W_ptr, (size_t)K, m0, M, 0);
    } else {
        tc_fetch_bf16_rows<TC_THREADS, 64>(w_raw, (const uint16_t *)W_ptr, (size_t)K, m0, M, 0);
    }

    for (int k0 = 0; k0 < K; k0 += TC_TILE_K) {
        bool has_next = (k0 + TC_TILE_K) < K;

        tc_store_norm_f16_rows<TC_THREADS, 64>(s_x, s_xs, x_raw);
        if constexpr (INT8) {
            tc_store_i8_f16_rows<TC_THREADS, 64>(s_w, w_raw);
        } else {
            tc_store_norm_f16_rows<TC_THREADS, 64>(s_w, s_ws, w_raw);
        }
        __syncthreads();

        if (has_next) {
            int k_next = k0 + TC_TILE_K;
            tc_fetch_bf16_rows<TC_THREADS, 64>(x_raw, X, (size_t)K, t0, T, k_next);
            if constexpr (INT8) {
                tc_fetch_i8_rows<TC_THREADS, 64>(w_raw, (const int8_t *)W_ptr, (size_t)K, m0, M, k_next);
            } else {
                tc_fetch_bf16_rows<TC_THREADS, 64>(w_raw, (const uint16_t *)W_ptr, (size_t)K, m0, M, k_next);
            }
        }

        uint32_t d[2][4][2] = {{{0u, 0u}}};
        #pragma unroll
        for (int kk = 0; kk < TC_TILE_K; kk += 16) {
            int k8 = kk >> 3;
            uint32_t a[2][4];
            uint32_t b[2][4];
            tc_ldmatrix_x4(a[0], s_x + tc_swiz(a_row0, k8 + a_c8));
            tc_ldmatrix_x4(a[1], s_x + tc_swiz(a_row1, k8 + a_c8));
            tc_ldmatrix_x4(b[0], s_w + tc_swiz(b_row0, k8 + b_c8));
            tc_ldmatrix_x4(b[1], s_w + tc_swiz(b_row1, k8 + b_c8));
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                tc_mma_f16_acc(d[i][0], a[i][0], a[i][1], a[i][2], a[i][3], b[0][0], b[0][1]);
                tc_mma_f16_acc(d[i][1], a[i][0], a[i][1], a[i][2], a[i][3], b[0][2], b[0][3]);
                tc_mma_f16_acc(d[i][2], a[i][0], a[i][1], a[i][2], a[i][3], b[1][0], b[1][1]);
                tc_mma_f16_acc(d[i][3], a[i][0], a[i][1], a[i][2], a[i][3], b[1][2], b[1][3]);
            }
        }

        #pragma unroll
        for (int i = 0; i < 2; i++) {
            float xs0 = s_xs[warp_t + i * 16 + g];
            float xs1 = s_xs[warp_t + i * 16 + g + 8];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                __half2 h0, h1;
                memcpy(&h0, &d[i][j][0], 4);
                memcpy(&h1, &d[i][j][1], 4);
                float2 f0 = __half22float2(h0);
                float2 f1 = __half22float2(h1);
                if constexpr (INT8) {
                    acc[i][j][0] = fmaf(f0.x, xs0, acc[i][j][0]);
                    acc[i][j][1] = fmaf(f0.y, xs0, acc[i][j][1]);
                    acc[i][j][2] = fmaf(f1.x, xs1, acc[i][j][2]);
                    acc[i][j][3] = fmaf(f1.y, xs1, acc[i][j][3]);
                } else {
                    float ws0 = s_ws[warp_m + j * 8 + 2 * lt];
                    float ws1 = s_ws[warp_m + j * 8 + 2 * lt + 1];
                    acc[i][j][0] = fmaf(f0.x, xs0 * ws0, acc[i][j][0]);
                    acc[i][j][1] = fmaf(f0.y, xs0 * ws1, acc[i][j][1]);
                    acc[i][j][2] = fmaf(f1.x, xs1 * ws0, acc[i][j][2]);
                    acc[i][j][3] = fmaf(f1.y, xs1 * ws1, acc[i][j][3]);
                }
            }
        }
        if (has_next) __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int col0 = m0 + warp_m + j * 8 + 2 * lt;
        if (col0 < M) {
            float ws0 = INT8 ? __ldg(W_s + col0) : 1.0f;
            bool has1 = (col0 + 1) < M;
            float ws1 = (INT8 && has1) ? __ldg(W_s + col0 + 1) : 1.0f;
            bool paired = has1 && ((M & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int tok0 = t0 + warp_t + i * 16 + g;
                int tok1 = tok0 + 8;
                if (tok0 < T) {
                    if (paired) {
                        __nv_bfloat162 p = __floats2bfloat162_rn(acc[i][j][0] * ws0, acc[i][j][1] * ws1);
                        uint32_t u; memcpy(&u, &p, 4);
                        *(uint32_t *)(Y + (size_t)tok0 * (size_t)M + (size_t)col0) = u;
                    } else {
                        Y[(size_t)tok0 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][0] * ws0));
                        if (has1) Y[(size_t)tok0 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][1] * ws1));
                    }
                }
                if (tok1 < T) {
                    if (paired) {
                        __nv_bfloat162 p = __floats2bfloat162_rn(acc[i][j][2] * ws0, acc[i][j][3] * ws1);
                        uint32_t u; memcpy(&u, &p, 4);
                        *(uint32_t *)(Y + (size_t)tok1 * (size_t)M + (size_t)col0) = u;
                    } else {
                        Y[(size_t)tok1 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][2] * ws0));
                        if (has1) Y[(size_t)tok1 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][3] * ws1));
                    }
                }
            }
        }
    }
}

/* Fast vectorized narrow-M GEMM for M <= 32 (e.g., block_inject M=4, in_proj_a/b M=32, shared_gate_inp M=1). */
__device__ __forceinline__ float tc_dot4_i8_bf16x2(uint32_t q32, uint32_t xb0, uint32_t xb1) {
    uint32_t u = q32 ^ 0x80808080u;
    float w0 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u)) - 8388736.0f;
    float w1 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7651u)) - 8388736.0f;
    float w2 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652u)) - 8388736.0f;
    float w3 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653u)) - 8388736.0f;
    float x0 = __uint_as_float(xb0 << 16);
    float x1 = __uint_as_float(xb0 & 0xFFFF0000u);
    float x2 = __uint_as_float(xb1 << 16);
    float x3 = __uint_as_float(xb1 & 0xFFFF0000u);
    return fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, w3 * x3)));
}

template <bool INT8>
__global__ void gemm_narrow_m_kernel(
    const void * __restrict__ W_ptr,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y,
    int T,
    int M,
    int K
) {
    /* 1 block = 4 warps = 4 tokens; fuse up to 4 rows per X pass (4x less X traffic for block_inject M=4). */
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tok = blockIdx.x * 4 + warp;
    if (tok >= T) return;

    const uint4 *x8 = (const uint4 *)(X + (size_t)tok * (size_t)K);
    int k16 = K >> 4;
    for (int m0 = 0; m0 < M; m0 += 4) {
        int mcnt = M - m0;
        if (mcnt > 4) mcnt = 4;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if constexpr (INT8) {
            const uint4 *w0 = (const uint4 *)(((const int8_t *)W_ptr) + (size_t)(m0 + 0) * (size_t)K);
            const uint4 *w1 = (mcnt > 1) ? (const uint4 *)(((const int8_t *)W_ptr) + (size_t)(m0 + 1) * (size_t)K) : NULL;
            const uint4 *w2 = (mcnt > 2) ? (const uint4 *)(((const int8_t *)W_ptr) + (size_t)(m0 + 2) * (size_t)K) : NULL;
            const uint4 *w3 = (mcnt > 3) ? (const uint4 *)(((const int8_t *)W_ptr) + (size_t)(m0 + 3) * (size_t)K) : NULL;
            for (int i = lane; i < k16; i += 32) {
                uint4 xa = x8[i * 2];
                uint4 xb = x8[i * 2 + 1];
                uint4 q0 = w0[i];
                acc0 += tc_dot4_i8_bf16x2(q0.x, xa.x, xa.y) + tc_dot4_i8_bf16x2(q0.y, xa.z, xa.w)
                      + tc_dot4_i8_bf16x2(q0.z, xb.x, xb.y) + tc_dot4_i8_bf16x2(q0.w, xb.z, xb.w);
                if (mcnt > 1) {
                    uint4 q1 = w1[i];
                    acc1 += tc_dot4_i8_bf16x2(q1.x, xa.x, xa.y) + tc_dot4_i8_bf16x2(q1.y, xa.z, xa.w)
                          + tc_dot4_i8_bf16x2(q1.z, xb.x, xb.y) + tc_dot4_i8_bf16x2(q1.w, xb.z, xb.w);
                }
                if (mcnt > 2) {
                    uint4 q2 = w2[i];
                    acc2 += tc_dot4_i8_bf16x2(q2.x, xa.x, xa.y) + tc_dot4_i8_bf16x2(q2.y, xa.z, xa.w)
                          + tc_dot4_i8_bf16x2(q2.z, xb.x, xb.y) + tc_dot4_i8_bf16x2(q2.w, xb.z, xb.w);
                }
                if (mcnt > 3) {
                    uint4 q3 = w3[i];
                    acc3 += tc_dot4_i8_bf16x2(q3.x, xa.x, xa.y) + tc_dot4_i8_bf16x2(q3.y, xa.z, xa.w)
                          + tc_dot4_i8_bf16x2(q3.z, xb.x, xb.y) + tc_dot4_i8_bf16x2(q3.w, xb.z, xb.w);
                }
            }
            acc0 = warp_sum_f32(acc0);
            if (mcnt > 1) acc1 = warp_sum_f32(acc1);
            if (mcnt > 2) acc2 = warp_sum_f32(acc2);
            if (mcnt > 3) acc3 = warp_sum_f32(acc3);
            if (lane == 0) {
                Y[(size_t)tok * (size_t)M + (size_t)(m0 + 0)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc0 * W_s[m0 + 0]));
                if (mcnt > 1) Y[(size_t)tok * (size_t)M + (size_t)(m0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc1 * W_s[m0 + 1]));
                if (mcnt > 2) Y[(size_t)tok * (size_t)M + (size_t)(m0 + 2)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc2 * W_s[m0 + 2]));
                if (mcnt > 3) Y[(size_t)tok * (size_t)M + (size_t)(m0 + 3)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc3 * W_s[m0 + 3]));
            }
        } else {
            int k8 = K >> 3;
            for (int m = m0; m < m0 + mcnt; m++) {
                const uint4 *w8 = (const uint4 *)(((const uint16_t *)W_ptr) + (size_t)m * (size_t)K);
                float acc = 0.0f;
                for (int i = lane; i < k8; i += 32) {
                    uint4 wv = w8[i];
                    uint4 xv = x8[i];
                    acc = fmaf(__uint_as_float(wv.x << 16), __uint_as_float(xv.x << 16), acc);
                    acc = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), __uint_as_float(xv.x & 0xFFFF0000u), acc);
                    acc = fmaf(__uint_as_float(wv.y << 16), __uint_as_float(xv.y << 16), acc);
                    acc = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), __uint_as_float(xv.y & 0xFFFF0000u), acc);
                    acc = fmaf(__uint_as_float(wv.z << 16), __uint_as_float(xv.z << 16), acc);
                    acc = fmaf(__uint_as_float(wv.z & 0xFFFF0000u), __uint_as_float(xv.z & 0xFFFF0000u), acc);
                    acc = fmaf(__uint_as_float(wv.w << 16), __uint_as_float(xv.w << 16), acc);
                    acc = fmaf(__uint_as_float(wv.w & 0xFFFF0000u), __uint_as_float(xv.w & 0xFFFF0000u), acc);
                }
                acc = warp_sum_f32(acc);
                if (lane == 0) {
                    Y[(size_t)tok * (size_t)M + (size_t)m] = __bfloat16_as_ushort(__float2bfloat16_rn(acc));
                }
            }
        }
    }
}

/* Vectorized uint4 chunk RMSNorm (8 BF16s per load/store, alias-safe). */
__global__ void tc_rmsnorm_bf16_chunk_vec_kernel(
    const uint16_t *x,
    const uint16_t * __restrict__ w,
    uint16_t *out,
    int T,
    int groups,
    int dim,
    int weight_shared,
    float eps
) {
    int g = blockIdx.x;
    int t = blockIdx.y;
    if (g >= groups || t >= T) return;

    size_t row_off = ((size_t)t * (size_t)groups + (size_t)g) * (size_t)dim;
    const uint4 *x8 = (const uint4 *)(x + row_off);
    const uint4 *w8 = (const uint4 *)(weight_shared ? w : (w + (size_t)g * (size_t)dim));
    uint4 *o8 = (uint4 *)(out + row_off);

    int n8 = dim >> 3;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float sum_sq = 0.0f;
    for (int i = tid; i < n8; i += blockDim.x) {
        uint4 v = x8[i];
        float f0 = __uint_as_float(v.x << 16), f1 = __uint_as_float(v.x & 0xFFFF0000u);
        float f2 = __uint_as_float(v.y << 16), f3 = __uint_as_float(v.y & 0xFFFF0000u);
        float f4 = __uint_as_float(v.z << 16), f5 = __uint_as_float(v.z & 0xFFFF0000u);
        float f6 = __uint_as_float(v.w << 16), f7 = __uint_as_float(v.w & 0xFFFF0000u);
        sum_sq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, sum_sq))));
        sum_sq = fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, sum_sq))));
    }
    sum_sq = warp_sum_f32(sum_sq);
    __shared__ float smem[8];
    __shared__ float s_inv;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nwarps) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_inv;

    for (int i = tid; i < n8; i += blockDim.x) {
        uint4 xv = x8[i];
        uint4 wv = w8[i];
        uint32_t out_w[4];
        uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
        uint32_t warr[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float x0 = __uint_as_float(xarr[j] << 16) * inv;
            float x1 = __uint_as_float(xarr[j] & 0xFFFF0000u) * inv;
            float s0 = 1.0f + __uint_as_float(warr[j] << 16);
            float s1 = 1.0f + __uint_as_float(warr[j] & 0xFFFF0000u);
            __nv_bfloat162 p = __floats2bfloat162_rn(x0 * s0, x1 * s1);
            memcpy(&out_w[j], &p, sizeof(uint32_t));
        }
        o8[i] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
}

/* Vectorized uint4 HC scatter-add: 1024 uint4s per token -> grid(4, T), block(256). */
__global__ void tc_hc_scatter_add_vec_kernel(
    uint16_t * __restrict__ res_hc,
    const uint16_t * __restrict__ branch,
    const uint16_t * __restrict__ inject,
    int T
) {
    int t = blockIdx.y;
    int i8 = blockIdx.x * blockDim.x + threadIdx.x; /* 0..1023 -> 8192 bf16s */
    if (t >= T || i8 >= 1024) return;

    int s = i8 >> 8;     /* 0..3 stream */
    int d8 = i8 & 255;   /* 0..255 (x8 = 2048 dims) */
    float inj = qw_bf16_to_f32(inject[(size_t)t * 4u + (size_t)s]);

    uint4 *rp = (uint4 *)(res_hc + (size_t)t * 8192u) + i8;
    const uint4 *bp = (const uint4 *)(branch + (size_t)t * 2048u) + d8;
    uint4 rv = *rp;
    uint4 bv = *bp;
    uint32_t rarr[4] = {rv.x, rv.y, rv.z, rv.w};
    uint32_t barr[4] = {bv.x, bv.y, bv.z, bv.w};
    uint32_t oarr[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float b0 = __uint_as_float(barr[j] << 16);
        float b1 = __uint_as_float(barr[j] & 0xFFFF0000u);
        float p0 = qw_bf16_to_f32(qw_f32_to_bf16(b0 * inj));
        float p1 = qw_bf16_to_f32(qw_f32_to_bf16(b1 * inj));
        float r0 = __uint_as_float(rarr[j] << 16);
        float r1 = __uint_as_float(rarr[j] & 0xFFFF0000u);
        __nv_bfloat162 out_p = __floats2bfloat162_rn(r0 + p0, r1 + p1);
        memcpy(&oarr[j], &out_p, sizeof(uint32_t));
    }
    *rp = make_uint4(oarr[0], oarr[1], oarr[2], oarr[3]);
}

/*
 * Stage 13 fused prefill HC kernel:
 *   tc_hc_rmsnorm_and_inject_i8_kernel<QUANT_G128>: computes 4-stream RMSNorm -> xn_buf,
 *   dots xn in registers against block_inject_i8[4, 8192] + 2*sigmoid(0.25*v), AND when
 *   QUANT_G128=true simultaneously quantizes xn into group-128 INT8 (xq_out, xs_out) in
 *   registers using 16-lane half-warp max reduction (0-ULP bit-exact to qw_quant_bf16_to_i8_g128!).
 */
__device__ __forceinline__ uint32_t tc_pack4_s8_early(float f0, float f1, float f2, float f3) {
    int32_t q0 = __float2int_rn(f0);
    int32_t q1 = __float2int_rn(f1);
    int32_t q2 = __float2int_rn(f2);
    int32_t q3 = __float2int_rn(f3);
    uint32_t r23, r;
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, 0;" : "=r"(r23) : "r"(q3), "r"(q2));
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(q1), "r"(q0), "r"(r23));
    return r;
}

template <bool QUANT_G128, bool FUSE_SCATTER>
__global__ void tc_hc_rmsnorm_and_inject_i8_kernel(
    uint16_t * __restrict__ res_hc,         /* [T, 8192] bf16 (updated in-place when FUSE_SCATTER) */
    const uint16_t * __restrict__ prev_br,  /* [T, 2048] bf16 (when FUSE_SCATTER) */
    const uint16_t *prev_inj,               /* [T, 4] bf16 (may alias inj_out; when FUSE_SCATTER) */
    const uint16_t * __restrict__ hc_norm,  /* [8192] bf16 */
    const int8_t * __restrict__ inj_q,      /* [4, 8192] i8 (or NULL) */
    const float * __restrict__ inj_s,       /* [4] f32 (or NULL) */
    uint16_t * __restrict__ xn_out,         /* [T, 8192] bf16 */
    uint16_t *inj_out,                      /* [T, 4] bf16 (or NULL; may alias prev_inj) */
    int8_t * __restrict__ xq_out,           /* [T, 8192] i8 (when QUANT_G128) */
    float * __restrict__ xs_out,            /* [T, 64] f32 (when QUANT_G128) */
    int T,
    float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; /* 0..255: 64 threads (2 warps) per stream s=0..3 */
    int s = tid >> 6;      /* 0..3 */
    int ls = tid & 63;     /* 0..63 (handles 4 uint4s = 32 dims of stream s) */
    int warp = tid >> 5;   /* 0..7 */
    int lane = tid & 31;

    uint4 *xv = (uint4 *)(res_hc + (size_t)t * 8192u + (size_t)s * 2048u);
    const uint4 *wv = (const uint4 *)(hc_norm + (size_t)s * 2048u);
    uint4 *ov = (uint4 *)(xn_out + (size_t)t * 8192u + (size_t)s * 2048u);

    /* Read prev_inject into registers BEFORE any writes to inj_out (100% safe when prev_inj == inj_out!). */
    float pinj = 0.0f;
    const uint4 *bv = NULL;
    if constexpr (FUSE_SCATTER) {
        pinj = qw_bf16_to_f32(prev_inj[(size_t)t * 4u + (size_t)s]);
        bv = (const uint4 *)(prev_br + (size_t)t * 2048u);
    }

    uint4 xr[4];
    float sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; p++) {
        int idx = ls + p * 64;
        uint4 rv = xv[idx];
        if constexpr (FUSE_SCATTER) {
            uint4 br = bv[idx];
            uint32_t ra[4] = {rv.x, rv.y, rv.z, rv.w};
            uint32_t ba[4] = {br.x, br.y, br.z, br.w};
            uint32_t na[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float b0 = __uint_as_float(ba[j] << 16);
                float b1 = __uint_as_float(ba[j] & 0xFFFF0000u);
                float p0 = qw_bf16_to_f32(qw_f32_to_bf16(b0 * pinj));
                float p1 = qw_bf16_to_f32(qw_f32_to_bf16(b1 * pinj));
                float r0 = __uint_as_float(ra[j] << 16);
                float r1 = __uint_as_float(ra[j] & 0xFFFF0000u);
                __nv_bfloat162 out_p = __floats2bfloat162_rn(r0 + p0, r1 + p1);
                memcpy(&na[j], &out_p, 4);
                float v0 = __uint_as_float(na[j] << 16);
                float v1 = __uint_as_float(na[j] & 0xFFFF0000u);
                sq += v0 * v0 + v1 * v1;
            }
            xr[p] = make_uint4(na[0], na[1], na[2], na[3]);
            xv[idx] = xr[p];
        } else {
            xr[p] = rv;
            uint32_t a[4] = {rv.x, rv.y, rv.z, rv.w};
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float v0 = __uint_as_float(a[j] << 16);
                float v1 = __uint_as_float(a[j] & 0xFFFF0000u);
                sq += v0 * v0 + v1 * v1;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);

    __shared__ float s_sq[8];
    __shared__ float s_inj[4][8];
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();

    float inv_rms = rsqrtf((s_sq[s * 2] + s_sq[s * 2 + 1]) * (1.0f / 2048.0f) + eps);
    int do_inj = (inj_q != NULL && inj_s != NULL && inj_out != NULL);
    float idot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int p = 0; p < 4; p++) {
        int idx = ls + p * 64; /* 0..255 -> 8 dims each; 16 consecutive ls = 128 dims = 1 group! */
        uint4 wr = wv[idx];
        uint32_t xa[4] = {xr[p].x, xr[p].y, xr[p].z, xr[p].w};
        uint32_t wa[4] = {wr.x, wr.y, wr.z, wr.w};
        uint32_t oa[4];
        float of0[4], of1[4];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float x0 = __uint_as_float(xa[j] << 16);
            float x1 = __uint_as_float(xa[j] & 0xFFFF0000u);
            float w0 = __uint_as_float(wa[j] << 16);
            float w1 = __uint_as_float(wa[j] & 0xFFFF0000u);
            uint16_t y0 = qw_f32_to_bf16((x0 * inv_rms) * (1.0f + w0));
            uint16_t y1 = qw_f32_to_bf16((x1 * inv_rms) * (1.0f + w1));
            oa[j] = (uint32_t)y0 | ((uint32_t)y1 << 16);
            if constexpr (QUANT_G128) {
                of0[j] = __uint_as_float(oa[j] << 16);
                of1[j] = __uint_as_float(oa[j] & 0xFFFF0000u);
                amax = fmaxf(amax, fmaxf(fabsf(of0[j]), fabsf(of1[j])));
            }
        }
        ov[idx] = make_uint4(oa[0], oa[1], oa[2], oa[3]);

        if constexpr (QUANT_G128) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 16));
            float scale = amax * (1.0f / 127.0f);
            float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if ((ls & 15) == 0) {
                xs_out[(size_t)t * 64u + (size_t)s * 16u + (size_t)(idx >> 4)] = scale;
            }
            uint32_t q0 = tc_pack4_s8_early(of0[0] * inv_s, of1[0] * inv_s, of0[1] * inv_s, of1[1] * inv_s);
            uint32_t q1 = tc_pack4_s8_early(of0[2] * inv_s, of1[2] * inv_s, of0[3] * inv_s, of1[3] * inv_s);
            ((uint2 *)(xq_out + (size_t)t * 8192u + (size_t)s * 2048u))[idx] = make_uint2(q0, q1);
        }

        if (do_inj) {
            size_t col_off = (size_t)s * 2048u + (size_t)idx * 8u;
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                uint2 qq = *(const uint2 *)(inj_q + (size_t)r * 8192u + col_off);
                idot[r] += tc_dot4_i8_bf16x2(qq.x, oa[0], oa[1])
                         + tc_dot4_i8_bf16x2(qq.y, oa[2], oa[3]);
            }
        }
    }

    if (do_inj) {
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            float d = idot[r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, off);
            if (lane == 0) s_inj[r][warp] = d;
        }
        __syncthreads();
        if (tid < 4) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; w++) tot += s_inj[tid][w];
            uint16_t raw = qw_f32_to_bf16(tot * inj_s[tid]);
            uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(raw) * 0.25f);
            uint16_t sig = bf16_sigmoid(scaled);
            inj_out[(size_t)t * 4u + (size_t)tid] = qw_f32_to_bf16(2.0f * qw_bf16_to_f32(sig));
        }
    }
}

/*
 * Wave 2 Full-Rate FP16-Accum (142 TFLOPS!) 32x128 fused mix_up [8192, 256] + sigmoid(up)*xn +
 * mean(4 streams) + optional group-128 INT8 quant of mixed_out (0-ULP bit-exact!).
 *   Grid = (2048/128 = 16, (T+31)/32), Block = 128 (4 warps), 20.1 KB smem -> 3 CTAs/SM, 0 spills!
 *   Each warp owns 1 complete 128-element row (32 lanes x 4 elems) for coalesced xn reads,
 *   register-only 4-stream FP32 sum, AND warp-only 0-smem group-128 INT8 quant!
 */
template <bool QUANT_G128>
__global__ void __launch_bounds__(128, 3) tc_hc_mix_up_gate_mean_i8_kernel(
    const int8_t * __restrict__ mix_up_q, /* [8192, 256] i8 */
    const float * __restrict__ mix_up_s,  /* [8192] f32 */
    const uint16_t * __restrict__ lo,     /* [T, 256] bf16 */
    const uint16_t * __restrict__ xn,     /* [T, 8192] bf16 */
    uint16_t * __restrict__ mixed_out,    /* [T, 2048] bf16 */
    int8_t * __restrict__ mixed_q_out,    /* [T, 2048] i8 (when QUANT_G128) */
    float * __restrict__ mixed_s_out,     /* [T, 16] f32 (when QUANT_G128) */
    int T
) {
    __shared__ __align__(16) uint16_t s_x[32 * 64];  /*  4 KB: normalized FP16 lo[32,64] */
    __shared__ __align__(16) uint16_t s_w[128 * 64]; /* 16 KB: FP16 W[128,64], reused as up_s[32,128] */
    __shared__ __align__(16) float s_xs[32];         /* 128 B -> 20.1 KB total (3 CTAs/SM!) */

    int d0 = blockIdx.x * 128;
    int t0 = blockIdx.y * 32;
    int tid = threadIdx.x; /* 0..127 */
    int lane = tid & 31;
    int warp = tid >> 5;   /* 0..3 -> 1x4: warp_t = 0 (32 tok), warp_m = warp * 32 */
    int warp_m = warp * 32;

    int a_row0 = lane & 15;
    int a_row1 = a_row0 + 16;
    int a_c8 = lane >> 4;
    int b_row0 = warp_m + (lane >> 4) * 8 + (lane & 7);
    int b_row1 = b_row0 + 16;
    int b_c8 = (lane >> 3) & 1;
    int g = lane >> 2;
    int lt = lane & 3;

    float4 sum[8];
    #pragma unroll
    for (int rb = 0; rb < 8; rb++) sum[rb] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    int col4_c = lane * 4; /* 0..124 -> 32 lanes * 4 = 128 cols = 1 exact group-128! */

    for (int s = 0; s < 4; s++) {
        int m_base = s * 2048 + d0;
        float acc[2][4][4] = {{{0.0f}}};
        uint4 x_raw[2];
        uint4 w_raw[4];
        tc_fetch_bf16_rows<128, 32>(x_raw, lo, 256u, t0, T, 0);
        tc_fetch_i8_rows<128, 128>(w_raw, mix_up_q, 256u, m_base, 8192, 0);

        #pragma unroll 1
        for (int kt = 0; kt < 4; kt++) {
            tc_store_norm_f16_rows<128, 32>(s_x, s_xs, x_raw);
            tc_store_i8_f16_rows<128, 128>(s_w, w_raw);
            __syncthreads();

            if (kt < 3) {
                int k_next = (kt + 1) * 64;
                tc_fetch_bf16_rows<128, 32>(x_raw, lo, 256u, t0, T, k_next);
                tc_fetch_i8_rows<128, 128>(w_raw, mix_up_q, 256u, m_base, 8192, k_next);
            }

            uint32_t d[2][4][2] = {{{0u, 0u}}};
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                int k8 = kk >> 3;
                uint32_t a[4], b[2][4];
                tc_ldmatrix_x4(b[0], s_w + tc_swiz(b_row0, k8 + b_c8));
                tc_ldmatrix_x4(b[1], s_w + tc_swiz(b_row1, k8 + b_c8));
                tc_ldmatrix_x4(a, s_x + tc_swiz(a_row0, k8 + a_c8));
                tc_mma_f16_acc(d[0][0], a[0], a[1], a[2], a[3], b[0][0], b[0][1]);
                tc_mma_f16_acc(d[0][1], a[0], a[1], a[2], a[3], b[0][2], b[0][3]);
                tc_mma_f16_acc(d[0][2], a[0], a[1], a[2], a[3], b[1][0], b[1][1]);
                tc_mma_f16_acc(d[0][3], a[0], a[1], a[2], a[3], b[1][2], b[1][3]);
                tc_ldmatrix_x4(a, s_x + tc_swiz(a_row1, k8 + a_c8));
                tc_mma_f16_acc(d[1][0], a[0], a[1], a[2], a[3], b[0][0], b[0][1]);
                tc_mma_f16_acc(d[1][1], a[0], a[1], a[2], a[3], b[0][2], b[0][3]);
                tc_mma_f16_acc(d[1][2], a[0], a[1], a[2], a[3], b[1][0], b[1][1]);
                tc_mma_f16_acc(d[1][3], a[0], a[1], a[2], a[3], b[1][2], b[1][3]);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                float xs0 = s_xs[i * 16 + g];
                float xs1 = s_xs[i * 16 + g + 8];
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    __half2 h0, h1;
                    memcpy(&h0, &d[i][j][0], 4);
                    memcpy(&h1, &d[i][j][1], 4);
                    float2 f0 = __half22float2(h0);
                    float2 f1 = __half22float2(h1);
                    acc[i][j][0] = fmaf(f0.x, xs0, acc[i][j][0]);
                    acc[i][j][1] = fmaf(f0.y, xs0, acc[i][j][1]);
                    acc[i][j][2] = fmaf(f1.x, xs1, acc[i][j][2]);
                    acc[i][j][3] = fmaf(f1.y, xs1, acc[i][j][3]);
                }
            }
            __syncthreads();
        }

        /* Reuse s_w[16 KB] as up_s[32, 128] BF16 (8 KB; s_w is dead after kt=3 __syncthreads!). */
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col0 = warp_m + j * 8 + 2 * lt;
            float ws0 = __ldg(mix_up_s + (size_t)(m_base + col0));
            float ws1 = __ldg(mix_up_s + (size_t)(m_base + col0 + 1));
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int r0 = i * 16 + g;
                int r1 = r0 + 8;
                __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[i][j][0] * ws0, acc[i][j][1] * ws1);
                __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[i][j][2] * ws0, acc[i][j][3] * ws1);
                uint32_t u0, u1;
                memcpy(&u0, &p0, 4);
                memcpy(&u1, &p1, 4);
                *(uint32_t *)(s_w + r0 * 128 + col0) = u0;
                *(uint32_t *)(s_w + r1 * 128 + col0) = u1;
            }
        }
        __syncthreads();

        /* 100% coalesced 256B warp reads of xn[tok, s, d0..d0+127] -> gate & accumulate in registers! */
        #pragma unroll
        for (int rb = 0; rb < 8; rb++) {
            int r = rb * 4 + warp;
            int tok = t0 + r;
            if (tok < T) {
                uint2 xv = *(const uint2 *)(xn + (size_t)tok * 8192u + (size_t)s * 2048u + (size_t)(d0 + col4_c));
                uint2 uv = *(const uint2 *)(s_w + r * 128 + col4_c);
                uint16_t g0 = bf16_sigmoid((uint16_t)(uv.x & 0xFFFFu));
                uint16_t g1 = bf16_sigmoid((uint16_t)(uv.x >> 16));
                uint16_t g2 = bf16_sigmoid((uint16_t)(uv.y & 0xFFFFu));
                uint16_t g3 = bf16_sigmoid((uint16_t)(uv.y >> 16));
                sum[rb].x += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(g0) * __uint_as_float(xv.x << 16)));
                sum[rb].y += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(g1) * __uint_as_float(xv.x & 0xFFFF0000u)));
                sum[rb].z += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(g2) * __uint_as_float(xv.y << 16)));
                sum[rb].w += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(g3) * __uint_as_float(xv.y & 0xFFFF0000u)));
            }
        }
        if (s < 3) __syncthreads();
    }

    #pragma unroll
    for (int rb = 0; rb < 8; rb++) {
        int r = rb * 4 + warp;
        int tok = t0 + r;
        if (tok < T) {
            __nv_bfloat162 p0 = __floats2bfloat162_rn(sum[rb].x * 0.25f, sum[rb].y * 0.25f);
            __nv_bfloat162 p1 = __floats2bfloat162_rn(sum[rb].z * 0.25f, sum[rb].w * 0.25f);
            uint32_t u0, u1;
            memcpy(&u0, &p0, 4);
            memcpy(&u1, &p1, 4);
            *(uint2 *)(mixed_out + (size_t)tok * 2048u + (size_t)(d0 + col4_c)) = make_uint2(u0, u1);
            if constexpr (QUANT_G128) {
                float f0 = __uint_as_float(u0 << 16);
                float f1 = __uint_as_float(u0 & 0xFFFF0000u);
                float f2 = __uint_as_float(u1 << 16);
                float f3 = __uint_as_float(u1 & 0xFFFF0000u);
                float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                }
                float scale = amax * (1.0f / 127.0f);
                float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                if (lane == 0) {
                    mixed_s_out[(size_t)tok * 16u + (size_t)blockIdx.x] = scale;
                }
                ((uint32_t *)(mixed_q_out + (size_t)tok * 2048u + (size_t)d0))[lane] =
                    tc_pack4_s8_early(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s);
            }
        }
    }
}

/* Vectorized warp-per-head GDN gated RMSNorm + optional fused group-128 INT8 quant (0-ULP bit-exact!). */
template <bool WRITE_BF16, bool QUANT_G128>
__global__ void tc_rmsnorm_gated_chunk_kernel(
    const uint16_t * __restrict__ x,   /* [T, 32, 128] */
    const uint16_t * __restrict__ z,   /* [T, 32, 128] */
    const uint16_t * __restrict__ w,   /* [128] (plain weight, NO +1) */
    uint16_t * __restrict__ out_bf16,  /* [T, 32, 128] (when WRITE_BF16) */
    int8_t * __restrict__ out_q,       /* [T, 4096] i8 (when QUANT_G128) */
    float * __restrict__ out_s,        /* [T, 32] f32 (when QUANT_G128) */
    int total_heads,
    float eps
) {
    int warp = threadIdx.x >> 5; /* 0..7 -> 8 heads per CTA */
    int lane = threadIdx.x & 31; /* 0..31 -> 4 dims (uint2) per lane */
    int h = blockIdx.x * 8 + warp;
    if (h >= total_heads) return;

    size_t off = (size_t)h * 128u + (size_t)lane * 4u;
    uint2 xv = *(const uint2 *)(x + off);
    uint2 zv = *(const uint2 *)(z + off);
    uint2 wv = *(const uint2 *)(w + (size_t)lane * 4u);

    float xf[4] = {
        __uint_as_float(xv.x << 16), __uint_as_float(xv.x & 0xFFFF0000u),
        __uint_as_float(xv.y << 16), __uint_as_float(xv.y & 0xFFFF0000u)
    };
    float zf[4] = {
        __uint_as_float(zv.x << 16), __uint_as_float(zv.x & 0xFFFF0000u),
        __uint_as_float(zv.y << 16), __uint_as_float(zv.y & 0xFFFF0000u)
    };
    float wf[4] = {
        __uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xFFFF0000u),
        __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xFFFF0000u)
    };

    float sq = xf[0] * xf[0] + xf[1] * xf[1] + xf[2] * xf[2] + xf[3] * xf[3];
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    uint16_t o16[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        uint16_t xn = qw_f32_to_bf16(xf[k] * inv_rms);
        uint16_t xw = qw_f32_to_bf16(wf[k] * qw_bf16_to_f32(xn));
        float g = 1.0f / (1.0f + expf(-zf[k]));
        o16[k] = qw_f32_to_bf16(qw_bf16_to_f32(xw) * g);
    }
    if constexpr (WRITE_BF16) {
        uint2 ov = make_uint2(
            (uint32_t)o16[0] | ((uint32_t)o16[1] << 16),
            (uint32_t)o16[2] | ((uint32_t)o16[3] << 16)
        );
        *(uint2 *)(out_bf16 + off) = ov;
    }
    if constexpr (QUANT_G128) {
        float f0 = qw_bf16_to_f32(o16[0]);
        float f1 = qw_bf16_to_f32(o16[1]);
        float f2 = qw_bf16_to_f32(o16[2]);
        float f3 = qw_bf16_to_f32(o16[3]);
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
        float scale = amax * (1.0f / 127.0f);
        float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (lane == 0) out_s[h] = scale;
        ((uint32_t *)(out_q + (size_t)h * 128u))[lane] =
            tc_pack4_s8_early(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s);
    }
}

__global__ void tc_embed_repeat_hc_chunk_kernel(
    const uint16_t * __restrict__ embed_in, /* [T, 2048] */
    uint16_t * __restrict__ res_hc_out,     /* [T, 8192] */
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int d8 = threadIdx.x; /* 0..255 */
    uint4 v = *((const uint4 *)(embed_in + (size_t)t * 2048u) + d8);
    uint4 *dst = (uint4 *)(res_hc_out + (size_t)t * 8192u);
    dst[0 * 256 + d8] = v;
    dst[1 * 256 + d8] = v;
    dst[2 * 256 + d8] = v;
    dst[3 * 256 + d8] = v;
}

/* Chunk elementwise helpers (vectorized for fast prefill). */
__global__ void tc_hc_down_act_chunk_kernel(uint16_t *lo, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(lo[i]) * 0.25f);
    lo[i] = bf16_silu(scaled);
}

__global__ void tc_hc_inject_act_chunk_kernel(uint16_t *inj, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(inj[i]) * 0.25f);
    uint16_t sig = bf16_sigmoid(scaled);
    inj[i] = qw_f32_to_bf16(2.0f * qw_bf16_to_f32(sig));
}

__global__ void tc_hc_gate_mean_chunk_kernel(
    const uint16_t * __restrict__ up,
    const uint16_t * __restrict__ xn,
    uint16_t * __restrict__ mixed_out,
    int T
) {
    /* Vectorized uint4: 256 threads per token handle all 2048 dims (8 dims/thread). */
    int t = blockIdx.y;
    int d8 = threadIdx.x; /* 0..255 */
    if (t >= T) return;
    const uint4 *up_t = (const uint4 *)(up + (size_t)t * 8192u);
    const uint4 *xn_t = (const uint4 *)(xn + (size_t)t * 8192u);
    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        uint4 uv = up_t[s * 256 + d8];
        uint4 xv = xn_t[s * 256 + d8];
        uint32_t uarr[4] = {uv.x, uv.y, uv.z, uv.w};
        uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            uint16_t u0 = (uint16_t)(uarr[j] & 0xFFFFu);
            uint16_t u1 = (uint16_t)(uarr[j] >> 16);
            uint16_t x0 = (uint16_t)(xarr[j] & 0xFFFFu);
            uint16_t x1 = (uint16_t)(xarr[j] >> 16);
            uint16_t g0 = bf16_sigmoid(u0);
            uint16_t g1 = bf16_sigmoid(u1);
            sum[2 * j + 0] += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(g0) * qw_bf16_to_f32(x0)));
            sum[2 * j + 1] += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(g1) * qw_bf16_to_f32(x1)));
        }
    }
    uint32_t out_w[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        __nv_bfloat162 p = __floats2bfloat162_rn(sum[2 * j + 0] * 0.25f, sum[2 * j + 1] * 0.25f);
        memcpy(&out_w[j], &p, sizeof(uint32_t));
    }
    *((uint4 *)(mixed_out + (size_t)t * 2048u) + d8) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
}

__global__ void tc_hc_gate_mean_chunk_scalar_kernel(
    const uint16_t * __restrict__ up,
    const uint16_t * __restrict__ xn,
    uint16_t * __restrict__ mixed_out,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 2048) return;
    int t = idx >> 11;
    int d = idx & 2047;
    const uint16_t *up_t = up + (size_t)t * 8192u;
    const uint16_t *xn_t = xn + (size_t)t * 8192u;
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        uint16_t g = bf16_sigmoid(up_t[s * 2048 + d]);
        sum += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(g) * qw_bf16_to_f32(xn_t[s * 2048 + d])));
    }
    mixed_out[idx] = qw_f32_to_bf16(sum * 0.25f);
}

__global__ void tc_ple_gate_chunk_kernel(
    const uint16_t * __restrict__ key_normed,
    const uint16_t * __restrict__ query_normed,
    const uint16_t * __restrict__ val,
    uint16_t * __restrict__ gated_out,
    int T
) {
    int s = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    if (s >= 4 || t >= T) return;

    const uint16_t *kp = key_normed + ((size_t)t * 4u + (size_t)s) * 2048u;
    const uint16_t *qp = query_normed + ((size_t)t * 4u + (size_t)s) * 2048u;
    const uint16_t *vp = val + (size_t)t * 2048u;
    uint16_t *gp = gated_out + ((size_t)t * 4u + (size_t)s) * 2048u;

    __shared__ float smem[8];
    float dot = 0.0f;
    for (int d = tid; d < 2048; d += 256) {
        uint16_t p = qw_f32_to_bf16(qw_bf16_to_f32(kp[d]) * qw_bf16_to_f32(qp[d]));
        dot += qw_bf16_to_f32(p);
    }
    dot = warp_sum_f32(dot);
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) smem[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
            uint16_t db = qw_f32_to_bf16(tot);
            uint16_t gb = qw_f32_to_bf16(qw_bf16_to_f32(db) * rsqrtf(2048.0f));
            float gf = qw_bf16_to_f32(gb);
            float sign = (gf > 0.0f) ? 1.0f : ((gf < 0.0f) ? -1.0f : 0.0f);
            uint16_t mb = qw_f32_to_bf16(sqrtf(fmaxf(fabsf(gf), 1e-6f)));
            uint16_t sb = qw_f32_to_bf16(qw_bf16_to_f32(mb) * sign);
            smem[0] = qw_bf16_to_f32(bf16_sigmoid(sb));
        }
    }
    __syncthreads();
    float sig = smem[0];
    for (int d = tid; d < 2048; d += 256) {
        gp[d] = qw_f32_to_bf16(sig * qw_bf16_to_f32(vp[d]));
    }
}

__global__ void tc_ple_dilated_conv_chunk_kernel(
    const uint16_t * __restrict__ gated,
    const uint16_t * __restrict__ gated_normed,
    const uint16_t * __restrict__ conv_w,
    uint16_t * __restrict__ conv_state,
    uint16_t * __restrict__ ple_out,
    int T
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    uint16_t *st = conv_state + (size_t)c * 9u;
    float w0 = qw_bf16_to_f32(conv_w[c * 4 + 0]);
    float w1 = qw_bf16_to_f32(conv_w[c * 4 + 1]);
    float w2 = qw_bf16_to_f32(conv_w[c * 4 + 2]);
    float w3 = qw_bf16_to_f32(conv_w[c * 4 + 3]);

    uint16_t s[9];
    #pragma unroll
    for (int j = 0; j < 9; j++) s[j] = st[j];

    for (int t = 0; t < T; t++) {
        size_t off = (size_t)t * 8192u + (size_t)c;
        uint16_t cur = gated_normed[off];
        float acc = w0 * qw_bf16_to_f32(s[0])
                  + w1 * qw_bf16_to_f32(s[3])
                  + w2 * qw_bf16_to_f32(s[6])
                  + w3 * qw_bf16_to_f32(cur);
        #pragma unroll
        for (int j = 0; j < 8; j++) s[j] = s[j + 1];
        s[8] = cur;
        uint16_t ca = bf16_silu(qw_f32_to_bf16(acc));
        ple_out[off] = qw_f32_to_bf16(qw_bf16_to_f32(gated[off]) + qw_bf16_to_f32(ca));
    }
    #pragma unroll
    for (int j = 0; j < 9; j++) st[j] = s[j];
}

__global__ void tc_swiglu_inplace_kernel(uint16_t *gate, const uint16_t *up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    gate[i] = qw_f32_to_bf16(f32_silu(qw_bf16_to_f32(gate[i])) * qw_bf16_to_f32(up[i]));
}

/* Fused SwiGLU(gate, up) + group-128 INT8 quant (K=512 -> 4 groups/tok; 0-ULP exact to swiglu+quant!). */
__global__ void tc_swiglu_quant_g128_kernel(
    const uint16_t * __restrict__ gate,
    const uint16_t * __restrict__ up,
    int8_t * __restrict__ out_q,
    float * __restrict__ out_s,
    int T,
    int K
) {
    int ng = K >> 7;
    int g_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (g_idx >= T * ng) return;
    int t = g_idx / ng;
    int g = g_idx - t * ng;

    size_t off = (size_t)t * (size_t)K + (size_t)(g << 7);
    uint2 gv = ((const uint2 *)(gate + off))[lane];
    uint2 uv = ((const uint2 *)(up + off))[lane];

    float f0 = qw_bf16_to_f32(qw_f32_to_bf16(f32_silu(__uint_as_float(gv.x << 16)) * __uint_as_float(uv.x << 16)));
    float f1 = qw_bf16_to_f32(qw_f32_to_bf16(f32_silu(__uint_as_float(gv.x & 0xFFFF0000u)) * __uint_as_float(uv.x & 0xFFFF0000u)));
    float f2 = qw_bf16_to_f32(qw_f32_to_bf16(f32_silu(__uint_as_float(gv.y << 16)) * __uint_as_float(uv.y << 16)));
    float f3 = qw_bf16_to_f32(qw_f32_to_bf16(f32_silu(__uint_as_float(gv.y & 0xFFFF0000u)) * __uint_as_float(uv.y & 0xFFFF0000u)));

    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    float scale = amax * (1.0f / 127.0f);
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) out_s[(size_t)t * (size_t)ng + (size_t)g] = scale;
    ((uint32_t *)(out_q + off))[lane] = tc_pack4_s8_early(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s);
}

/* Vectorized uint4 MoE + sigmoid(sh_scalar) * sh_down add (256 threads/token = 8 dims/thread, 0 integer div!). */
__global__ void tc_moe_add_shared_chunk_vec_kernel(
    const uint16_t * __restrict__ moe_out,
    const uint16_t * __restrict__ sh_down,
    const uint16_t * __restrict__ sh_scalar,
    uint16_t * __restrict__ branch_out,
    int T
) {
    int t = blockIdx.x;
    int d8 = threadIdx.x; /* 0..255 */
    if (t >= T) return;
    float sig = f32_sigmoid(qw_bf16_to_f32(sh_scalar[t]));
    uint4 mv = ((const uint4 *)(moe_out + (size_t)t * 2048u))[d8];
    uint4 sv = ((const uint4 *)(sh_down + (size_t)t * 2048u))[d8];
    uint32_t ma[4] = {mv.x, mv.y, mv.z, mv.w};
    uint32_t sa[4] = {sv.x, sv.y, sv.z, sv.w};
    uint32_t oa[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float y0 = __uint_as_float(ma[j] << 16) + sig * __uint_as_float(sa[j] << 16);
        float y1 = __uint_as_float(ma[j] & 0xFFFF0000u) + sig * __uint_as_float(sa[j] & 0xFFFF0000u);
        __nv_bfloat162 p = __floats2bfloat162_rn(y0, y1);
        memcpy(&oa[j], &p, 4);
    }
    ((uint4 *)(branch_out + (size_t)t * 2048u))[d8] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
}

__global__ void tc_moe_add_shared_chunk_kernel(
    const uint16_t * __restrict__ moe_out,
    const uint16_t * __restrict__ sh_down,
    const uint16_t * __restrict__ sh_scalar,
    uint16_t * __restrict__ branch_out,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = idx / 2048;
    int d = idx % 2048;
    if (t >= T) return;
    float sig = f32_sigmoid(qw_bf16_to_f32(sh_scalar[t]));
    size_t off = (size_t)t * 2048u + (size_t)d;
    branch_out[off] = qw_f32_to_bf16(qw_bf16_to_f32(moe_out[off]) + sig * qw_bf16_to_f32(sh_down[off]));
}

/* ======================= NATIVE INT8xINT8 TC GEMM (mma.m16n8k32.s8) ======================= */

__device__ __forceinline__ void tc_mma_i8(
    int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void tc_ldmatrix_x4_raw(uint32_t r[4], const void *p) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(p);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
}

__device__ __forceinline__ int tc_i8_swiz128(int row, int c16) {
    return (row << 7) + ((c16 ^ (row & 7)) << 4);
}

__device__ __forceinline__ uint32_t tc_pack4_s8(float f0, float f1, float f2, float f3) {
    int32_t q0 = __float2int_rn(f0);
    int32_t q1 = __float2int_rn(f1);
    int32_t q2 = __float2int_rn(f2);
    int32_t q3 = __float2int_rn(f3);
    uint32_t r23, r;
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, 0;" : "=r"(r23) : "r"(q3), "r"(q2));
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(q1), "r"(q0), "r"(r23));
    return r;
}

__global__ void tc_quant_bf16_to_i8_g128_kernel(
    const uint16_t * __restrict__ X,
    int8_t * __restrict__ X_q,
    float * __restrict__ X_s,
    int T,
    int K
) {
    int ng = K >> 7;
    int g_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (g_idx >= T * ng) return;
    int t = g_idx / ng;
    int g = g_idx - t * ng;

    const uint2 *xp = (const uint2 *)(X + (size_t)t * (size_t)K + (size_t)(g << 7));
    uint2 v = xp[lane];
    float f0 = __uint_as_float(v.x << 16);
    float f1 = __uint_as_float(v.x & 0xFFFF0000u);
    float f2 = __uint_as_float(v.y << 16);
    float f3 = __uint_as_float(v.y & 0xFFFF0000u);
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float scale = amax * (1.0f / 127.0f);
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) X_s[(size_t)t * (size_t)ng + (size_t)g] = scale;
    ((uint32_t *)(X_q + (size_t)t * (size_t)K + (size_t)(g << 7)))[lane] =
        tc_pack4_s8(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s);
}

/*
 * Stage 13 high-occupancy 64x64x128 pre-quantized INT8xINT8 TC GEMM (128 threads, 32 KB static smem -> 3 CTAs/SM):
 *   - SPLIT_K == 1: doubles CTA count for M <= 512 (k_proj/v_proj/shared_gate/shared_up: 128 CTAs @ T=1024).
 *   - SPLIT_K == 4: 8x more CTAs for mix_down (M=256, K=8192 -> 256 CTAs @ T=1024, 192 @ T=762 vs 32/24 before!).
 */
template <int SPLIT_K>
__global__ void __launch_bounds__(128, 3) gemm_i8_tc_preq_64x64x128_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const int8_t * __restrict__ X_q,
    const float * __restrict__ X_s,
    uint16_t * __restrict__ Y_bf16,
    float * __restrict__ Y_part,
    int T,
    int M,
    int K
) {
    __shared__ __align__(16) int8_t s_x0[64 * 128]; /*  8 KB */
    __shared__ __align__(16) int8_t s_x1[64 * 128]; /*  8 KB */
    __shared__ __align__(16) int8_t s_w0[64 * 128]; /*  8 KB */
    __shared__ __align__(16) int8_t s_w1[64 * 128]; /*  8 KB -> 32 KB total (3 CTAs/SM!) */

    int t0 = blockIdx.x * 64;
    int m0 = blockIdx.y * 64;
    int sk = (SPLIT_K > 1) ? blockIdx.z : 0;
    int tid = threadIdx.x; /* 0..127 */
    int lane = tid & 31;
    int warp = tid >> 5;   /* 0..3 */
    int warp_t = (warp >> 1) * 32;
    int warp_m = (warp & 1) * 32;

    int a_row0 = warp_t + (lane & 15);
    int a_row1 = a_row0 + 16;
    int a_c16 = lane >> 4;
    int b_row0 = warp_m + (lane >> 4) * 8 + (lane & 7);
    int b_row1 = b_row0 + 16;
    int b_c16 = (lane >> 3) & 1;

    int g = lane >> 2;
    int lt = lane & 3;
    int num_k = K >> 7;
    int kt_begin = (SPLIT_K > 1) ? ((num_k * sk) / SPLIT_K) : 0;
    int kt_end   = (SPLIT_K > 1) ? ((num_k * (sk + 1)) / SPLIT_K) : num_k;

    auto issue_tile = [&](int8_t *sx, int8_t *sw, int k0) {
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            int i = tid + p * 128; /* 0..511 */
            int r = i >> 3;        /* 0..63 */
            int c16 = i & 7;       /* 0..7 */
            bool vx = (t0 + r) < T;
            const void *xsrc = vx
                ? (const void *)(X_q + (size_t)(t0 + r) * (size_t)K + (size_t)(k0 + (c16 << 4)))
                : (const void *)X_q;
            tc_cp_async16(sx + tc_i8_swiz128(r, c16), xsrc, vx);
            bool vw = (m0 + r) < M;
            const void *wsrc = vw
                ? (const void *)(W_q + (size_t)(m0 + r) * (size_t)K + (size_t)(k0 + (c16 << 4)))
                : (const void *)W_q;
            tc_cp_async16(sw + tc_i8_swiz128(r, c16), wsrc, vw);
        }
        tc_cp_commit();
    };

    float f_acc[2][4][4] = {{{0.0f}}};
    if (kt_begin < kt_end) {
        issue_tile(s_x0, s_w0, kt_begin << 7);
    }

    int row_a0 = t0 + warp_t + g;
    int row_a1 = row_a0 + 8;
    int row_a2 = row_a0 + 16;
    int row_a3 = row_a0 + 24;
    bool ok_a0 = (row_a0 < T), ok_a1 = (row_a1 < T), ok_a2 = (row_a2 < T), ok_a3 = (row_a3 < T);
    const float *xs_p0 = ok_a0 ? (X_s + (size_t)row_a0 * (size_t)num_k) : NULL;
    const float *xs_p1 = ok_a1 ? (X_s + (size_t)row_a1 * (size_t)num_k) : NULL;
    const float *xs_p2 = ok_a2 ? (X_s + (size_t)row_a2 * (size_t)num_k) : NULL;
    const float *xs_p3 = ok_a3 ? (X_s + (size_t)row_a3 * (size_t)num_k) : NULL;

    for (int kt = kt_begin; kt < kt_end; kt++) {
        int cur = (kt - kt_begin) & 1;
        int8_t *sx_c = cur ? s_x1 : s_x0;
        int8_t *sw_c = cur ? s_w1 : s_w0;
        int8_t *sx_n = cur ? s_x0 : s_x1;
        int8_t *sw_n = cur ? s_w0 : s_w1;

        if (kt + 1 < kt_end) {
            issue_tile(sx_n, sw_n, (kt + 1) << 7);
            tc_cp_wait<1>();
        } else {
            tc_cp_wait<0>();
        }
        /* Hoist X_s loads BEFORE MMA loop to hide 100% of global/L2 latency! */
        float sx00 = ok_a0 ? __ldg(xs_p0 + kt) : 0.0f;
        float sx01 = ok_a1 ? __ldg(xs_p1 + kt) : 0.0f;
        float sx10 = ok_a2 ? __ldg(xs_p2 + kt) : 0.0f;
        float sx11 = ok_a3 ? __ldg(xs_p3 + kt) : 0.0f;
        __syncthreads();

        int32_t i_acc[2][4][4] = {{{0}}};
        #pragma unroll
        for (int kk = 0; kk < 8; kk += 2) {
            uint32_t a[2][4], b[2][4];
            tc_ldmatrix_x4_raw(a[0], sx_c + tc_i8_swiz128(a_row0, kk + a_c16));
            tc_ldmatrix_x4_raw(a[1], sx_c + tc_i8_swiz128(a_row1, kk + a_c16));
            tc_ldmatrix_x4_raw(b[0], sw_c + tc_i8_swiz128(b_row0, kk + b_c16));
            tc_ldmatrix_x4_raw(b[1], sw_c + tc_i8_swiz128(b_row1, kk + b_c16));
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                tc_mma_i8(i_acc[i][0], a[i][0], a[i][1], a[i][2], a[i][3], b[0][0], b[0][1]);
                tc_mma_i8(i_acc[i][1], a[i][0], a[i][1], a[i][2], a[i][3], b[0][2], b[0][3]);
                tc_mma_i8(i_acc[i][2], a[i][0], a[i][1], a[i][2], a[i][3], b[1][0], b[1][1]);
                tc_mma_i8(i_acc[i][3], a[i][0], a[i][1], a[i][2], a[i][3], b[1][2], b[1][3]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            f_acc[0][j][0] = fmaf((float)i_acc[0][j][0], sx00, f_acc[0][j][0]);
            f_acc[0][j][1] = fmaf((float)i_acc[0][j][1], sx00, f_acc[0][j][1]);
            f_acc[0][j][2] = fmaf((float)i_acc[0][j][2], sx01, f_acc[0][j][2]);
            f_acc[0][j][3] = fmaf((float)i_acc[0][j][3], sx01, f_acc[0][j][3]);
            f_acc[1][j][0] = fmaf((float)i_acc[1][j][0], sx10, f_acc[1][j][0]);
            f_acc[1][j][1] = fmaf((float)i_acc[1][j][1], sx10, f_acc[1][j][1]);
            f_acc[1][j][2] = fmaf((float)i_acc[1][j][2], sx11, f_acc[1][j][2]);
            f_acc[1][j][3] = fmaf((float)i_acc[1][j][3], sx11, f_acc[1][j][3]);
        }
        if (kt + 1 < kt_end) __syncthreads();
    }

    if constexpr (SPLIT_K > 1) {
        size_t sk_off = (size_t)sk * (size_t)T * (size_t)M;
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    int tok = t0 + warp_t + i * 16 + g + (k >> 1) * 8;
                    int row = m0 + warp_m + j * 8 + 2 * lt + (k & 1);
                    if (tok < T && row < M) {
                        Y_part[sk_off + (size_t)tok * (size_t)M + (size_t)row] = f_acc[i][j][k];
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col0 = m0 + warp_m + j * 8 + 2 * lt;
            if (col0 < M) {
                float ws0 = __ldg(W_s + col0);
                bool has1 = (col0 + 1) < M;
                float ws1 = has1 ? __ldg(W_s + col0 + 1) : 0.0f;
                bool paired = has1 && ((M & 1) == 0) && (((uintptr_t)Y_bf16 & 3u) == 0u);
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    int tok0 = t0 + warp_t + i * 16 + g;
                    int tok1 = tok0 + 8;
                    if (tok0 < T) {
                        if (paired) {
                            __nv_bfloat162 p = __floats2bfloat162_rn(f_acc[i][j][0] * ws0, f_acc[i][j][1] * ws1);
                            uint32_t u; memcpy(&u, &p, 4);
                            *(uint32_t *)(Y_bf16 + (size_t)tok0 * (size_t)M + (size_t)col0) = u;
                        } else {
                            Y_bf16[(size_t)tok0 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(f_acc[i][j][0] * ws0));
                            if (has1) Y_bf16[(size_t)tok0 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(f_acc[i][j][1] * ws1));
                        }
                    }
                    if (tok1 < T) {
                        if (paired) {
                            __nv_bfloat162 p = __floats2bfloat162_rn(f_acc[i][j][2] * ws0, f_acc[i][j][3] * ws1);
                            uint32_t u; memcpy(&u, &p, 4);
                            *(uint32_t *)(Y_bf16 + (size_t)tok1 * (size_t)M + (size_t)col0) = u;
                        } else {
                            Y_bf16[(size_t)tok1 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(f_acc[i][j][2] * ws0));
                            if (has1) Y_bf16[(size_t)tok1 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(f_acc[i][j][3] * ws1));
                        }
                    }
                }
            }
        }
    }
}

/* Split-K=4 reduction + scale + silu(0.25*x) epilogue for HC mix_down [T, 256]. */
__global__ void tc_splitk4_hc_down_act_kernel(
    const float * __restrict__ part,  /* [4, T, 256] */
    const float * __restrict__ W_s,   /* [256] */
    uint16_t * __restrict__ lo_out,   /* [T, 256] */
    int T
) {
    int t = blockIdx.x;
    int r = threadIdx.x; /* 0..255 */
    if (t >= T) return;
    size_t stride = (size_t)T * 256u;
    size_t off = (size_t)t * 256u + (size_t)r;
    float sum = part[off] + part[stride + off] + part[2u * stride + off] + part[3u * stride + off];
    uint16_t raw = __bfloat16_as_ushort(__float2bfloat16_rn(sum * W_s[r]));
    uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(raw) * 0.25f);
    lo_out[off] = bf16_silu(scaled);
}

/* Full-rate FP16-accum 32x64x64 W8A16 TC GEMM (142 TFLOPS; doubles CTAs for router_gate M=256!). */
__global__ void __launch_bounds__(128, 3) gemm_tc_32x64_i8_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y,
    int T,
    int M,
    int K
) {
    __shared__ __align__(16) uint16_t s_x[32 * 64]; /* 4 KB normalized FP16 [32, 64] */
    __shared__ __align__(16) uint16_t s_w[64 * 64]; /* 8 KB FP16 [64, 64] */
    __shared__ __align__(16) float s_xs[32];        /* 128 B -> 12.1 KB total! */

    int m0 = blockIdx.x * 64;
    int t0 = blockIdx.y * 32;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5; /* 0..3 -> 2x2: warp_t in {0, 16}, warp_m in {0, 32} */
    int warp_t = (warp >> 1) * 16;
    int warp_m = (warp & 1) * 32;

    int a_row0 = warp_t + (lane & 15);
    int a_c8 = lane >> 4;
    int b_row0 = warp_m + (lane >> 4) * 8 + (lane & 7);
    int b_row1 = b_row0 + 16;
    int b_c8 = (lane >> 3) & 1;
    int g = lane >> 2;
    int lt = lane & 3;

    float acc[4][4] = {{0.0f}};
    uint4 x_raw[2];
    uint4 w_raw[TC_I8_PIECES];

    tc_fetch_bf16_rows<128, 32>(x_raw, X, (size_t)K, t0, T, 0);
    tc_fetch_i8_rows<128, 64>(w_raw, W_q, (size_t)K, m0, M, 0);

    for (int k0 = 0; k0 < K; k0 += 64) {
        bool has_next = (k0 + 64) < K;

        tc_store_norm_f16_rows<128, 32>(s_x, s_xs, x_raw);
        tc_store_i8_f16_rows<128, 64>(s_w, w_raw);
        __syncthreads();

        if (has_next) {
            int k_next = k0 + 64;
            tc_fetch_bf16_rows<128, 32>(x_raw, X, (size_t)K, t0, T, k_next);
            tc_fetch_i8_rows<128, 64>(w_raw, W_q, (size_t)K, m0, M, k_next);
        }

        uint32_t d[4][2] = {{0u, 0u}};
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            int k8 = kk >> 3;
            uint32_t a[4], b[2][4];
            tc_ldmatrix_x4(a,    s_x + tc_swiz(a_row0, k8 + a_c8));
            tc_ldmatrix_x4(b[0], s_w + tc_swiz(b_row0, k8 + b_c8));
            tc_ldmatrix_x4(b[1], s_w + tc_swiz(b_row1, k8 + b_c8));
            tc_mma_f16_acc(d[0], a[0], a[1], a[2], a[3], b[0][0], b[0][1]);
            tc_mma_f16_acc(d[1], a[0], a[1], a[2], a[3], b[0][2], b[0][3]);
            tc_mma_f16_acc(d[2], a[0], a[1], a[2], a[3], b[1][0], b[1][1]);
            tc_mma_f16_acc(d[3], a[0], a[1], a[2], a[3], b[1][2], b[1][3]);
        }
        float xs0 = s_xs[warp_t + g];
        float xs1 = s_xs[warp_t + g + 8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            __half2 h0, h1;
            memcpy(&h0, &d[j][0], 4);
            memcpy(&h1, &d[j][1], 4);
            float2 f0 = __half22float2(h0);
            float2 f1 = __half22float2(h1);
            acc[j][0] = fmaf(f0.x, xs0, acc[j][0]);
            acc[j][1] = fmaf(f0.y, xs0, acc[j][1]);
            acc[j][2] = fmaf(f1.x, xs1, acc[j][2]);
            acc[j][3] = fmaf(f1.y, xs1, acc[j][3]);
        }
        if (has_next) __syncthreads();
    }

    int tok0 = t0 + warp_t + g;
    int tok1 = tok0 + 8;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int col0 = m0 + warp_m + j * 8 + 2 * lt;
        if (col0 < M) {
            float ws0 = __ldg(W_s + col0);
            bool has1 = (col0 + 1) < M;
            float ws1 = has1 ? __ldg(W_s + col0 + 1) : 0.0f;
            bool paired = has1 && ((M & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);
            if (tok0 < T) {
                if (paired) {
                    __nv_bfloat162 p = __floats2bfloat162_rn(acc[j][0] * ws0, acc[j][1] * ws1);
                    uint32_t u; memcpy(&u, &p, 4);
                    *(uint32_t *)(Y + (size_t)tok0 * (size_t)M + (size_t)col0) = u;
                } else {
                    Y[(size_t)tok0 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[j][0] * ws0));
                    if (has1) Y[(size_t)tok0 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[j][1] * ws1));
                }
            }
            if (tok1 < T) {
                if (paired) {
                    __nv_bfloat162 p = __floats2bfloat162_rn(acc[j][2] * ws0, acc[j][3] * ws1);
                    uint32_t u; memcpy(&u, &p, 4);
                    *(uint32_t *)(Y + (size_t)tok1 * (size_t)M + (size_t)col0) = u;
                } else {
                    Y[(size_t)tok1 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[j][2] * ws0));
                    if (has1) Y[(size_t)tok1 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[j][3] * ws1));
                }
            }
        }
    }
}

/* L2-coherent (blockIdx.x=T, blockIdx.y=M) pre-quantized group-128 INT8xINT8 TC GEMM (64x128x128). */
__global__ void __launch_bounds__(256, 2) gemm_i8_tc_preq_64x128x128_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const int8_t * __restrict__ X_q,
    const float * __restrict__ X_s,
    uint16_t * __restrict__ Y,
    int T,
    int M,
    int K
) {
    extern __shared__ __align__(16) uint8_t smem[];
    int8_t *s_x0 = (int8_t *)(smem);
    int8_t *s_x1 = s_x0 + 64 * 128;
    int8_t *s_w0 = s_x1 + 64 * 128;
    int8_t *s_w1 = s_w0 + 128 * 128;

    int t0 = blockIdx.x * 64;
    int m0 = blockIdx.y * 128;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int warp_t = (warp >> 2) * 32;
    int warp_m = (warp & 3) * 32;

    int a_row0 = warp_t + (lane & 15);
    int a_row1 = a_row0 + 16;
    int a_c16 = lane >> 4;
    int b_row0 = warp_m + (lane >> 4) * 8 + (lane & 7);
    int b_row1 = b_row0 + 16;
    int b_c16 = (lane >> 3) & 1;

    int g = lane >> 2;
    int lt = lane & 3;
    int num_k = K >> 7;

    auto issue_tile = [&](int8_t *sx, int8_t *sw, int k0) {
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            int i = tid + p * 256;
            int r = i >> 3;
            int c16 = i & 7;
            bool valid = (t0 + r) < T;
            const void *src = valid
                ? (const void *)(X_q + (size_t)(t0 + r) * (size_t)K + (size_t)(k0 + (c16 << 4)))
                : (const void *)X_q;
            tc_cp_async16(sx + tc_i8_swiz128(r, c16), src, valid);
        }
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            int i = tid + p * 256;
            int r = i >> 3;
            int c16 = i & 7;
            bool valid = (m0 + r) < M;
            const void *src = valid
                ? (const void *)(W_q + (size_t)(m0 + r) * (size_t)K + (size_t)(k0 + (c16 << 4)))
                : (const void *)W_q;
            tc_cp_async16(sw + tc_i8_swiz128(r, c16), src, valid);
        }
        tc_cp_commit();
    };

    float f_acc[2][4][4] = {{{0.0f}}};
    issue_tile(s_x0, s_w0, 0);

    int row_a0 = t0 + warp_t + g;
    int row_a1 = row_a0 + 8;
    int row_a2 = row_a0 + 16;
    int row_a3 = row_a0 + 24;
    bool ok_a0 = (row_a0 < T), ok_a1 = (row_a1 < T), ok_a2 = (row_a2 < T), ok_a3 = (row_a3 < T);
    const float *xs_p0 = ok_a0 ? (X_s + (size_t)row_a0 * (size_t)num_k) : NULL;
    const float *xs_p1 = ok_a1 ? (X_s + (size_t)row_a1 * (size_t)num_k) : NULL;
    const float *xs_p2 = ok_a2 ? (X_s + (size_t)row_a2 * (size_t)num_k) : NULL;
    const float *xs_p3 = ok_a3 ? (X_s + (size_t)row_a3 * (size_t)num_k) : NULL;

    for (int kt = 0; kt < num_k; kt++) {
        int cur = kt & 1;
        int8_t *sx_c = cur ? s_x1 : s_x0;
        int8_t *sw_c = cur ? s_w1 : s_w0;
        int8_t *sx_n = cur ? s_x0 : s_x1;
        int8_t *sw_n = cur ? s_w0 : s_w1;

        if (kt + 1 < num_k) {
            issue_tile(sx_n, sw_n, (kt + 1) << 7);
            tc_cp_wait<1>();
        } else {
            tc_cp_wait<0>();
        }
        /* Hoist X_s loads BEFORE MMA loop to hide 100% of global/L2 latency! */
        float sx00 = ok_a0 ? __ldg(xs_p0 + kt) : 0.0f;
        float sx01 = ok_a1 ? __ldg(xs_p1 + kt) : 0.0f;
        float sx10 = ok_a2 ? __ldg(xs_p2 + kt) : 0.0f;
        float sx11 = ok_a3 ? __ldg(xs_p3 + kt) : 0.0f;
        __syncthreads();

        int32_t i_acc[2][4][4] = {{{0}}};
        #pragma unroll
        for (int kk = 0; kk < 8; kk += 2) {
            uint32_t a[2][4], b[2][4];
            tc_ldmatrix_x4_raw(a[0], sx_c + tc_i8_swiz128(a_row0, kk + a_c16));
            tc_ldmatrix_x4_raw(a[1], sx_c + tc_i8_swiz128(a_row1, kk + a_c16));
            tc_ldmatrix_x4_raw(b[0], sw_c + tc_i8_swiz128(b_row0, kk + b_c16));
            tc_ldmatrix_x4_raw(b[1], sw_c + tc_i8_swiz128(b_row1, kk + b_c16));
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                tc_mma_i8(i_acc[i][0], a[i][0], a[i][1], a[i][2], a[i][3], b[0][0], b[0][1]);
                tc_mma_i8(i_acc[i][1], a[i][0], a[i][1], a[i][2], a[i][3], b[0][2], b[0][3]);
                tc_mma_i8(i_acc[i][2], a[i][0], a[i][1], a[i][2], a[i][3], b[1][0], b[1][1]);
                tc_mma_i8(i_acc[i][3], a[i][0], a[i][1], a[i][2], a[i][3], b[1][2], b[1][3]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            f_acc[0][j][0] = fmaf((float)i_acc[0][j][0], sx00, f_acc[0][j][0]);
            f_acc[0][j][1] = fmaf((float)i_acc[0][j][1], sx00, f_acc[0][j][1]);
            f_acc[0][j][2] = fmaf((float)i_acc[0][j][2], sx01, f_acc[0][j][2]);
            f_acc[0][j][3] = fmaf((float)i_acc[0][j][3], sx01, f_acc[0][j][3]);
            f_acc[1][j][0] = fmaf((float)i_acc[1][j][0], sx10, f_acc[1][j][0]);
            f_acc[1][j][1] = fmaf((float)i_acc[1][j][1], sx10, f_acc[1][j][1]);
            f_acc[1][j][2] = fmaf((float)i_acc[1][j][2], sx11, f_acc[1][j][2]);
            f_acc[1][j][3] = fmaf((float)i_acc[1][j][3], sx11, f_acc[1][j][3]);
        }
        if (kt + 1 < num_k) __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int col0 = m0 + warp_m + j * 8 + 2 * lt;
        if (col0 < M) {
            float ws0 = __ldg(W_s + col0);
            bool has1 = (col0 + 1) < M;
            float ws1 = has1 ? __ldg(W_s + col0 + 1) : 0.0f;
            bool paired = has1 && ((M & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int tok0 = t0 + warp_t + i * 16 + g;
                int tok1 = tok0 + 8;
                if (tok0 < T) {
                    if (paired) {
                        __nv_bfloat162 p = __floats2bfloat162_rn(f_acc[i][j][0] * ws0, f_acc[i][j][1] * ws1);
                        uint32_t u; memcpy(&u, &p, 4);
                        *(uint32_t *)(Y + (size_t)tok0 * (size_t)M + (size_t)col0) = u;
                    } else {
                        Y[(size_t)tok0 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(f_acc[i][j][0] * ws0));
                        if (has1) Y[(size_t)tok0 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(f_acc[i][j][1] * ws1));
                    }
                }
                if (tok1 < T) {
                    if (paired) {
                        __nv_bfloat162 p = __floats2bfloat162_rn(f_acc[i][j][2] * ws0, f_acc[i][j][3] * ws1);
                        uint32_t u; memcpy(&u, &p, 4);
                        *(uint32_t *)(Y + (size_t)tok1 * (size_t)M + (size_t)col0) = u;
                    } else {
                        Y[(size_t)tok1 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(f_acc[i][j][2] * ws0));
                        if (has1) Y[(size_t)tok1 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(f_acc[i][j][3] * ws1));
                    }
                }
            }
        }
    }
}

/* Self-contained on-the-fly group-128 INT8xINT8 TC GEMM (0 workspace, L2-coherent grid). */
__global__ void __launch_bounds__(256, 2) gemm_i8_tc_otf_64x128x128_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y,
    int T,
    int M,
    int K
) {
    extern __shared__ __align__(16) uint8_t smem[];
    int8_t *s_x0 = (int8_t *)(smem);
    int8_t *s_x1 = s_x0 + 64 * 128;
    int8_t *s_w0 = s_x1 + 64 * 128;
    int8_t *s_w1 = s_w0 + 128 * 128;
    float *s_xs0 = (float *)(s_w1 + 128 * 128);
    float *s_xs1 = s_xs0 + 64;

    int t0 = blockIdx.x * 64;
    int m0 = blockIdx.y * 128;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int warp_t = (warp >> 2) * 32;
    int warp_m = (warp & 3) * 32;

    int a_row0 = warp_t + (lane & 15);
    int a_row1 = a_row0 + 16;
    int a_c16 = lane >> 4;
    int b_row0 = warp_m + (lane >> 4) * 8 + (lane & 7);
    int b_row1 = b_row0 + 16;
    int b_c16 = (lane >> 3) & 1;

    int g = lane >> 2;
    int lt = lane & 3;

    int x_row = tid >> 2;
    int x_qtr = tid & 3;
    bool x_valid = (t0 + x_row) < T;
    const uint4 *x_base = (const uint4 *)(X + (size_t)(x_valid ? (t0 + x_row) : 0) * (size_t)K);

    auto issue_w = [&](int8_t *sw, int k0) {
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            int i = tid + p * 256;
            int r = i >> 3;
            int c16 = i & 7;
            bool valid = (m0 + r) < M;
            const void *src = valid
                ? (const void *)(W_q + (size_t)(m0 + r) * (size_t)K + (size_t)(k0 + (c16 << 4)))
                : (const void *)W_q;
            tc_cp_async16(sw + tc_i8_swiz128(r, c16), src, valid);
        }
        tc_cp_commit();
    };

    auto load_quant_x = [&](int8_t *sx, float *sxs, int k0) {
        uint4 xv[4];
        float amax = 0.0f;
        if (x_valid) {
            const uint4 *xp = x_base + ((k0 + x_qtr * 32) >> 3);
            #pragma unroll
            for (int p = 0; p < 4; p++) {
                xv[p] = xp[p];
                uint32_t u[4] = {xv[p].x, xv[p].y, xv[p].z, xv[p].w};
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    amax = fmaxf(amax, fabsf(__uint_as_float(u[j] << 16)));
                    amax = fmaxf(amax, fabsf(__uint_as_float(u[j] & 0xFFFF0000u)));
                }
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float scale = amax * (1.0f / 127.0f);
        float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (x_qtr == 0) sxs[x_row] = scale;

        if (x_valid) {
            #pragma unroll
            for (int q = 0; q < 2; q++) {
                uint4 a = xv[q * 2 + 0];
                uint4 b = xv[q * 2 + 1];
                uint32_t w0 = tc_pack4_s8(
                    __uint_as_float(a.x << 16) * inv_s, __uint_as_float(a.x & 0xFFFF0000u) * inv_s,
                    __uint_as_float(a.y << 16) * inv_s, __uint_as_float(a.y & 0xFFFF0000u) * inv_s);
                uint32_t w1 = tc_pack4_s8(
                    __uint_as_float(a.z << 16) * inv_s, __uint_as_float(a.z & 0xFFFF0000u) * inv_s,
                    __uint_as_float(a.w << 16) * inv_s, __uint_as_float(a.w & 0xFFFF0000u) * inv_s);
                uint32_t w2 = tc_pack4_s8(
                    __uint_as_float(b.x << 16) * inv_s, __uint_as_float(b.x & 0xFFFF0000u) * inv_s,
                    __uint_as_float(b.y << 16) * inv_s, __uint_as_float(b.y & 0xFFFF0000u) * inv_s);
                uint32_t w3 = tc_pack4_s8(
                    __uint_as_float(b.z << 16) * inv_s, __uint_as_float(b.z & 0xFFFF0000u) * inv_s,
                    __uint_as_float(b.w << 16) * inv_s, __uint_as_float(b.w & 0xFFFF0000u) * inv_s);
                *(uint4 *)(sx + tc_i8_swiz128(x_row, x_qtr * 2 + q)) = make_uint4(w0, w1, w2, w3);
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 2; q++) {
                *(uint4 *)(sx + tc_i8_swiz128(x_row, x_qtr * 2 + q)) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float f_acc[2][4][4] = {{{0.0f}}};
    int num_k = K >> 7;
    issue_w(s_w0, 0);
    load_quant_x(s_x0, s_xs0, 0);

    for (int kt = 0; kt < num_k; kt++) {
        int cur = kt & 1;
        int8_t *sx_c = cur ? s_x1 : s_x0;
        int8_t *sw_c = cur ? s_w1 : s_w0;
        float *sxs_c = cur ? s_xs1 : s_xs0;
        int8_t *sx_n = cur ? s_x0 : s_x1;
        int8_t *sw_n = cur ? s_w0 : s_w1;
        float *sxs_n = cur ? s_xs0 : s_xs1;

        if (kt + 1 < num_k) {
            issue_w(sw_n, (kt + 1) << 7);
            tc_cp_wait<1>();
        } else {
            tc_cp_wait<0>();
        }
        __syncthreads();

        int32_t i_acc[2][4][4] = {{{0}}};
        #pragma unroll
        for (int kk = 0; kk < 8; kk += 2) {
            uint32_t a[2][4], b[2][4];
            tc_ldmatrix_x4_raw(a[0], sx_c + tc_i8_swiz128(a_row0, kk + a_c16));
            tc_ldmatrix_x4_raw(a[1], sx_c + tc_i8_swiz128(a_row1, kk + a_c16));
            tc_ldmatrix_x4_raw(b[0], sw_c + tc_i8_swiz128(b_row0, kk + b_c16));
            tc_ldmatrix_x4_raw(b[1], sw_c + tc_i8_swiz128(b_row1, kk + b_c16));
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                tc_mma_i8(i_acc[i][0], a[i][0], a[i][1], a[i][2], a[i][3], b[0][0], b[0][1]);
                tc_mma_i8(i_acc[i][1], a[i][0], a[i][1], a[i][2], a[i][3], b[0][2], b[0][3]);
                tc_mma_i8(i_acc[i][2], a[i][0], a[i][1], a[i][2], a[i][3], b[1][0], b[1][1]);
                tc_mma_i8(i_acc[i][3], a[i][0], a[i][1], a[i][2], a[i][3], b[1][2], b[1][3]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            float sx0 = sxs_c[warp_t + i * 16 + g];
            float sx1 = sxs_c[warp_t + i * 16 + g + 8];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                f_acc[i][j][0] = fmaf((float)i_acc[i][j][0], sx0, f_acc[i][j][0]);
                f_acc[i][j][1] = fmaf((float)i_acc[i][j][1], sx0, f_acc[i][j][1]);
                f_acc[i][j][2] = fmaf((float)i_acc[i][j][2], sx1, f_acc[i][j][2]);
                f_acc[i][j][3] = fmaf((float)i_acc[i][j][3], sx1, f_acc[i][j][3]);
            }
        }
        if (kt + 1 < num_k) {
            __syncthreads();
            load_quant_x(sx_n, sxs_n, (kt + 1) << 7);
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int tok = t0 + warp_t + i * 16 + g + (k >> 1) * 8;
                int row = m0 + warp_m + j * 8 + 2 * lt + (k & 1);
                if (tok < T && row < M) {
                    Y[(size_t)tok * (size_t)M + (size_t)row] =
                        __bfloat16_as_ushort(__float2bfloat16_rn(f_acc[i][j][k] * W_s[row]));
                }
            }
        }
    }
}

static std::atomic<uint64_t> g_i8_otf_smem_mask{0};
static std::atomic<uint64_t> g_i8_preq_smem_mask{0};
static std::atomic<uint64_t> g_i8_preq64_carveout_mask{0};

static int tc_use_w8a8_env(void) {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char *env = getenv("QWEN_GEMM_W8A8");
        v = (env != NULL) ? atoi(env) : 1;
        cached.store(v, std::memory_order_relaxed);
    }
    return v;
}

/* ======================= C EXPORTS ======================= */

extern "C" int qw_gemm_i8_tc_use_w8a8(void) {
    return tc_use_w8a8_env() != 0;
}

extern "C" cudaError_t qw_quant_bf16_to_i8_g128(
    const uint16_t *X, int8_t *X_q, float *X_s, int T, int K, cudaStream_t stream
) {
    if (T <= 0 || K <= 0 || (K & 127) != 0) return cudaErrorInvalidValue;
    int ng = T * (K >> 7);
    tc_quant_bf16_to_i8_g128_kernel<<<(ng + 7) / 8, 256, 0, stream>>>(X, X_q, X_s, T, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemm_i8_tc_preq(
    const int8_t *W_q, const float *W_s, const int8_t *X_q, const float *X_s, uint16_t *Y,
    int T, int M, int K, cudaStream_t stream
) {
    if (T <= 0 || M <= 0 || K <= 0 || (K & 127) != 0) return cudaErrorInvalidValue;
    int dev = 0;
    cudaError_t derr = cudaGetDevice(&dev);
    if (derr != cudaSuccess) return derr;
    uint64_t dev_bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;

    /* Use high-occupancy 64x64x128 tile (32 KB static smem -> 3 CTAs/SM w/ carveout=100!) when 64x128 underfills 82 SMs! */
    int ctas_64x128 = ((T + 63) / 64) * ((M + 127) / 128);
    if (ctas_64x128 < 82) {
        if (dev_bit == 0ULL || (g_i8_preq64_carveout_mask.load(std::memory_order_acquire) & dev_bit) == 0ULL) {
            cudaFuncSetAttribute(gemm_i8_tc_preq_64x64x128_kernel<1>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gemm_i8_tc_preq_64x64x128_kernel<4>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            if (dev_bit != 0ULL) g_i8_preq64_carveout_mask.fetch_or(dev_bit, std::memory_order_release);
        }
        dim3 grid((T + 63) / 64, (M + 63) / 64);
        gemm_i8_tc_preq_64x64x128_kernel<1><<<grid, 128, 0, stream>>>(
            W_q, W_s, X_q, X_s, Y, NULL, T, M, K);
        return cudaGetLastError();
    }
    const int smem_bytes = 2 * 64 * 128 + 2 * 128 * 128; /* 49,152 B */
    if (dev_bit == 0ULL || (g_i8_preq_smem_mask.load(std::memory_order_acquire) & dev_bit) == 0ULL) {
        cudaError_t serr = cudaFuncSetAttribute(
            gemm_i8_tc_preq_64x128x128_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        if (serr != cudaSuccess) return serr;
        cudaFuncSetAttribute(gemm_i8_tc_preq_64x128x128_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (dev_bit != 0ULL) g_i8_preq_smem_mask.fetch_or(dev_bit, std::memory_order_release);
    }
    dim3 grid((T + 63) / 64, (M + 127) / 128);
    gemm_i8_tc_preq_64x128x128_kernel<<<grid, 256, smem_bytes, stream>>>(W_q, W_s, X_q, X_s, Y, T, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemm_i8_tc(
    const int8_t *W_q, const float *W_s, const uint16_t *X, uint16_t *Y,
    int T, int M, int K, cudaStream_t stream
) {
    if (T <= 0 || M <= 0 || K <= 0) return cudaErrorInvalidValue;
    if (T == 1) {
        return qw_gemv_i8_fast(W_q, W_s, X, Y, M, K, stream);
    }
    int aligned16 = (((uintptr_t)W_q & 15u) == 0u) && (((uintptr_t)X & 15u) == 0u);
    if (!aligned16 || (K & 15) != 0) {
        return qw_gemm_i8_naive(W_q, W_s, X, Y, T, M, K, stream);
    }
    if (M <= 16 || (K & 63) != 0) {
        int blocks = (T + 3) / 4;
        gemm_narrow_m_kernel<true><<<blocks, 128, 0, stream>>>(W_q, W_s, X, Y, T, M, K);
        return cudaGetLastError();
    }
    if (tc_use_w8a8_env() >= 2 && T >= 64 && M >= 128 && (K & 127) == 0) {
        const int smem_bytes = 2 * 64 * 128 + 2 * 128 * 128 + 2 * 64 * (int)sizeof(float); /* 49,664 B */
        int dev = 0;
        cudaError_t derr = cudaGetDevice(&dev);
        if (derr != cudaSuccess) return derr;
        uint64_t dev_bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
        if (dev_bit == 0ULL || (g_i8_otf_smem_mask.load(std::memory_order_acquire) & dev_bit) == 0ULL) {
            cudaError_t serr = cudaFuncSetAttribute(
                gemm_i8_tc_otf_64x128x128_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
            if (serr != cudaSuccess) return serr;
            if (dev_bit != 0ULL) g_i8_otf_smem_mask.fetch_or(dev_bit, std::memory_order_release);
        }
        dim3 grid((T + 63) / 64, (M + 127) / 128);
        gemm_i8_tc_otf_64x128x128_kernel<<<grid, 256, smem_bytes, stream>>>(W_q, W_s, X, Y, T, M, K);
        return cudaGetLastError();
    }
    /* High-throughput full-rate FP16-accum 64x128x64 W8A16 kernel when 64x128 fills 82 SMs! */
    int ctas_64x128 = ((T + 63) / 64) * ((M + 127) / 128);
    if (T >= 64 && M >= 128 && ctas_64x128 >= 82) {
        dim3 grid((T + 63) / 64, (M + 127) / 128);
        gemm_tc_i8_f16_64x128x64_kernel<<<grid, 256, 0, stream>>>(W_q, W_s, X, Y, T, M, K);
        return cudaGetLastError();
    }
    /* Use 32x64 tile when 64x64 underfills 82 SMs (e.g., router_gate M=256: 128 CTAs vs 64!). */
    int ctas_64x64 = ((M + 63) / 64) * ((T + 63) / 64);
    if (ctas_64x64 < 82) {
        dim3 grid((M + 63) / 64, (T + 31) / 32);
        gemm_tc_32x64_i8_kernel<<<grid, 128, 0, stream>>>(W_q, W_s, X, Y, T, M, K);
        return cudaGetLastError();
    }
    dim3 grid((M + TC_TILE_M - 1) / TC_TILE_M, (T + TC_TILE_T - 1) / TC_TILE_T);
    gemm_tc_64x64_kernel<true><<<grid, TC_THREADS, 0, stream>>>(W_q, W_s, X, Y, T, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemm_bf16_tc(
    const uint16_t *W, const uint16_t *X, uint16_t *Y,
    int T, int M, int K, cudaStream_t stream
) {
    if (T <= 0 || M <= 0 || K <= 0) return cudaErrorInvalidValue;
    if (T == 1) {
        return qw_gemv_bf16_fast(W, X, Y, M, K, stream);
    }
    int aligned16 = (((uintptr_t)W & 15u) == 0u) && (((uintptr_t)X & 15u) == 0u);
    if (!aligned16 || (K & 15) != 0) {
        return qw_gemm_bf16_naive(W, X, Y, T, M, K, stream);
    }
    if (M <= 16 || (K & 63) != 0) {
        int blocks = (T + 3) / 4;
        gemm_narrow_m_kernel<false><<<blocks, 128, 0, stream>>>(W, NULL, X, Y, T, M, K);
        return cudaGetLastError();
    }
    dim3 grid((M + TC_TILE_M - 1) / TC_TILE_M, (T + TC_TILE_T - 1) / TC_TILE_T);
    gemm_tc_64x64_kernel<false><<<grid, TC_THREADS, 0, stream>>>(W, NULL, X, Y, T, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_rmsnorm_bf16_chunk_fast(
    const uint16_t *x, const uint16_t *w, uint16_t *out,
    int T, int groups, int dim, int weight_shared, float eps, cudaStream_t stream
) {
    if (T <= 0 || groups <= 0 || dim <= 0) return cudaErrorInvalidValue;
    if ((dim & 7) != 0 || (((uintptr_t)x & 15u) != 0u) || (((uintptr_t)w & 15u) != 0u) || (((uintptr_t)out & 15u) != 0u)) {
        return qw_rmsnorm_bf16_chunk_naive(x, w, out, T, groups, dim, weight_shared, eps, stream);
    }
    int threads = (dim >= 1024) ? 256 : 128;
    dim3 grid(groups, T);
    tc_rmsnorm_bf16_chunk_vec_kernel<<<grid, threads, 0, stream>>>(x, w, out, T, groups, dim, weight_shared, eps);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_scatter_add_chunk_fast(
    uint16_t *res_hc, const uint16_t *branch, const uint16_t *inject,
    int T, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    if ((((uintptr_t)res_hc & 15u) != 0u) || (((uintptr_t)branch & 15u) != 0u)) {
        return qw_hc_scatter_add_chunk_naive(res_hc, branch, inject, T, stream);
    }
    dim3 grid(4, T);
    tc_hc_scatter_add_vec_kernel<<<grid, 256, 0, stream>>>(res_hc, branch, inject, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_rmsnorm_gated_chunk_fast(
    const uint16_t *x, const uint16_t *z, const uint16_t *w,
    uint16_t *out, int T, float eps, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    int total_heads = T * 32;
    int blocks = (total_heads + 7) / 8;
    tc_rmsnorm_gated_chunk_kernel<true, false><<<blocks, 256, 0, stream>>>(
        x, z, w, out, NULL, NULL, total_heads, eps);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_rmsnorm_gated_quant_g128_chunk_fast(
    const uint16_t *x, const uint16_t *z, const uint16_t *w,
    uint16_t *out_bf16, int8_t *out_q, float *out_s,
    int T, float eps, cudaStream_t stream
) {
    if (T <= 0 || out_q == NULL || out_s == NULL) return cudaErrorInvalidValue;
    int total_heads = T * 32;
    int blocks = (total_heads + 7) / 8;
    if (out_bf16 != NULL) {
        tc_rmsnorm_gated_chunk_kernel<true, true><<<blocks, 256, 0, stream>>>(
            x, z, w, out_bf16, out_q, out_s, total_heads, eps);
    } else {
        tc_rmsnorm_gated_chunk_kernel<false, true><<<blocks, 256, 0, stream>>>(
            x, z, w, NULL, out_q, out_s, total_heads, eps);
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_embed_repeat_hc_chunk_fast(
    const uint16_t *embed_in, uint16_t *res_hc_out, int T, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    tc_embed_repeat_hc_chunk_kernel<<<T, 256, 0, stream>>>(embed_in, res_hc_out, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_mix_chunk_i8_fused(
    uint16_t *res_hc,
    const uint16_t *prev_branch,
    const uint16_t *prev_inject,
    const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out,
    uint16_t *xn_buf, uint16_t *lo_buf, uint16_t *up_buf,
    int8_t *mixed_q_out, float *mixed_s_out,
    int T, float eps, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    int do_scatter = (prev_branch != NULL && prev_inject != NULL);
    int do_quant_out = (mixed_q_out != NULL && mixed_s_out != NULL);
    int aligned_xn = ((((uintptr_t)res_hc & 15u) == 0u) &&
                      (((uintptr_t)hc_norm & 15u) == 0u) &&
                      (((uintptr_t)xn_buf & 15u) == 0u) &&
                      (!do_scatter || (((uintptr_t)prev_branch & 15u) == 0u)));
    int use_w8a8 = (T >= 64 && qw_gemm_i8_tc_use_w8a8());

    int8_t *xq = (int8_t *)up_buf;
    size_t xs_off = (((size_t)T * 8192u + 255u) & ~(size_t)255u);
    float *xs = (float *)((uint8_t *)up_buf + xs_off);

    if (aligned_xn && use_w8a8) {
        /* 1. Fused [optional scatter-add] + RMSNorm + block_inject + group-128 INT8 quant in ONE pass! */
        if (do_scatter) {
            tc_hc_rmsnorm_and_inject_i8_kernel<true, true><<<T, 256, 0, stream>>>(
                res_hc, prev_branch, prev_inject, hc_norm, block_inject_q, block_inject_s,
                xn_buf, inject_out, xq, xs, T, eps);
        } else {
            tc_hc_rmsnorm_and_inject_i8_kernel<true, false><<<T, 256, 0, stream>>>(
                res_hc, NULL, NULL, hc_norm, block_inject_q, block_inject_s,
                xn_buf, inject_out, xq, xs, T, eps);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    } else if (aligned_xn) {
        if (do_scatter) {
            tc_hc_rmsnorm_and_inject_i8_kernel<false, true><<<T, 256, 0, stream>>>(
                res_hc, prev_branch, prev_inject, hc_norm, block_inject_q, block_inject_s,
                xn_buf, inject_out, NULL, NULL, T, eps);
        } else {
            tc_hc_rmsnorm_and_inject_i8_kernel<false, false><<<T, 256, 0, stream>>>(
                res_hc, NULL, NULL, hc_norm, block_inject_q, block_inject_s,
                xn_buf, inject_out, NULL, NULL, T, eps);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    } else {
        if (do_scatter) {
            err = qw_hc_scatter_add_chunk_fast(res_hc, prev_branch, prev_inject, T, stream);
            if (err != cudaSuccess) return err;
        }
        err = qw_rmsnorm_bf16_chunk_fast(res_hc, hc_norm, xn_buf, T, 4, 2048, 0, eps, stream);
        if (err != cudaSuccess) return err;
        if (block_inject_q != NULL && block_inject_s != NULL && inject_out != NULL) {
            err = qw_gemm_i8_tc(block_inject_q, block_inject_s, xn_buf, inject_out, T, 4, 8192, stream);
            if (err != cudaSuccess) return err;
            tc_hc_inject_act_chunk_kernel<<<(T * 4 + 31) / 32, 32, 0, stream>>>(inject_out, T * 4);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
        if (use_w8a8) {
            err = qw_quant_bf16_to_i8_g128(xn_buf, xq, xs, T, 8192, stream);
            if (err != cudaSuccess) return err;
        }
    }

    if (use_w8a8) {
        /* 2. Split-K=4 64x64x128 mix_down (3 CTAs/SM w/ carveout=100!) + fused reduce & silu(0.25*x). */
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            uint64_t dev_bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
            if (dev_bit == 0ULL || (g_i8_preq64_carveout_mask.load(std::memory_order_acquire) & dev_bit) == 0ULL) {
                cudaFuncSetAttribute(gemm_i8_tc_preq_64x64x128_kernel<1>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gemm_i8_tc_preq_64x64x128_kernel<4>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                if (dev_bit != 0ULL) g_i8_preq64_carveout_mask.fetch_or(dev_bit, std::memory_order_release);
            }
        }
        size_t part_off = ((xs_off + (size_t)T * 64u * sizeof(float) + 255u) & ~(size_t)255u);
        float *part_buf = (float *)((uint8_t *)up_buf + part_off);
        dim3 md_grid((T + 63) / 64, 4, 4);
        gemm_i8_tc_preq_64x64x128_kernel<4><<<md_grid, 128, 0, stream>>>(
            mix_down_q, mix_down_s, xq, xs, NULL, part_buf, T, 256, 8192);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        tc_splitk4_hc_down_act_kernel<<<T, 256, 0, stream>>>(part_buf, mix_down_s, lo_buf, T);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    } else {
        err = qw_gemm_i8_tc(mix_down_q, mix_down_s, xn_buf, lo_buf, T, 256, 8192, stream);
        if (err != cudaSuccess) return err;
        tc_hc_down_act_chunk_kernel<<<(T * 256 + 255) / 256, 256, 0, stream>>>(lo_buf, T * 256);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    /* 3. Fused full-rate FP16-TC 32x128 mix_up + sigmoid(up)*xn + mean(4 streams) [+ group-128 quant]! */
    int aligned_up = ((((uintptr_t)mix_up_q & 15u) == 0u) &&
                      (((uintptr_t)lo_buf & 15u) == 0u) &&
                      (((uintptr_t)xn_buf & 15u) == 0u) &&
                      (((uintptr_t)mixed_out & 15u) == 0u) &&
                      (!do_quant_out || (((uintptr_t)mixed_q_out & 3u) == 0u)));
    if (T >= 16 && aligned_up) {
        dim3 up_grid(2048 / 128, (T + 31) / 32);
        if (do_quant_out) {
            tc_hc_mix_up_gate_mean_i8_kernel<true><<<up_grid, 128, 0, stream>>>(
                mix_up_q, mix_up_s, lo_buf, xn_buf, mixed_out, mixed_q_out, mixed_s_out, T);
        } else {
            tc_hc_mix_up_gate_mean_i8_kernel<false><<<up_grid, 128, 0, stream>>>(
                mix_up_q, mix_up_s, lo_buf, xn_buf, mixed_out, NULL, NULL, T);
        }
        return cudaGetLastError();
    }

    err = qw_gemm_i8_tc(mix_up_q, mix_up_s, lo_buf, up_buf, T, 8192, 256, stream);
    if (err != cudaSuccess) return err;
    if ((((uintptr_t)up_buf & 15u) == 0u) && (((uintptr_t)xn_buf & 15u) == 0u) && (((uintptr_t)mixed_out & 15u) == 0u)) {
        dim3 gm_grid(1, T);
        tc_hc_gate_mean_chunk_kernel<<<gm_grid, 256, 0, stream>>>(up_buf, xn_buf, mixed_out, T);
    } else {
        tc_hc_gate_mean_chunk_scalar_kernel<<<(T * 2048 + 255) / 256, 256, 0, stream>>>(up_buf, xn_buf, mixed_out, T);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    if (do_quant_out) {
        return qw_quant_bf16_to_i8_g128(mixed_out, mixed_q_out, mixed_s_out, T, 2048, stream);
    }
    return cudaSuccess;
}

extern "C" cudaError_t qw_hc_mix_chunk_i8_fast(
    const uint16_t *res_hc, const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out,
    uint16_t *xn_buf, uint16_t *lo_buf, uint16_t *up_buf,
    int T, float eps, cudaStream_t stream
) {
    return qw_hc_mix_chunk_i8_fused(
        (uint16_t *)res_hc, NULL, NULL, hc_norm,
        mix_down_q, mix_down_s, mix_up_q, mix_up_s, block_inject_q, block_inject_s,
        mixed_out, inject_out, xn_buf, lo_buf, up_buf, NULL, NULL, T, eps, stream);
}

extern "C" cudaError_t qw_hc_mix_chunk_bf16_fast(
    const uint16_t *res_hc, const uint16_t *hc_norm,
    const uint16_t *mix_down, const uint16_t *mix_up, const uint16_t *block_inject,
    uint16_t *mixed_out, uint16_t *inject_out,
    uint16_t *xn_buf, uint16_t *lo_buf, uint16_t *up_buf,
    int T, float eps, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err = qw_rmsnorm_bf16_chunk_fast(res_hc, hc_norm, xn_buf, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;

    err = qw_gemm_bf16_tc(mix_down, xn_buf, lo_buf, T, 256, 8192, stream);
    if (err != cudaSuccess) return err;
    tc_hc_down_act_chunk_kernel<<<(T * 256 + 255) / 256, 256, 0, stream>>>(lo_buf, T * 256);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (block_inject != NULL && inject_out != NULL) {
        err = qw_gemm_bf16_tc(block_inject, xn_buf, inject_out, T, 4, 8192, stream);
        if (err != cudaSuccess) return err;
        tc_hc_inject_act_chunk_kernel<<<(T * 4 + 31) / 32, 32, 0, stream>>>(inject_out, T * 4);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    err = qw_gemm_bf16_tc(mix_up, lo_buf, up_buf, T, 8192, 256, stream);
    if (err != cudaSuccess) return err;
    if ((((uintptr_t)up_buf & 15u) == 0u) && (((uintptr_t)xn_buf & 15u) == 0u) && (((uintptr_t)mixed_out & 15u) == 0u)) {
        dim3 gm_grid(1, T);
        tc_hc_gate_mean_chunk_kernel<<<gm_grid, 256, 0, stream>>>(up_buf, xn_buf, mixed_out, T);
    } else {
        tc_hc_gate_mean_chunk_scalar_kernel<<<(T * 2048 + 255) / 256, 256, 0, stream>>>(up_buf, xn_buf, mixed_out, T);
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_ple_chunk_i8_fast(
    const uint16_t *ple_emb, const uint16_t *res_hc,
    const int8_t *key_proj_q, const float *key_proj_s,
    const int8_t *value_proj_q, const float *value_proj_s,
    const uint16_t *norm_key, const uint16_t *norm_query,
    const uint16_t *norm_conv, const uint16_t *conv1d_w,
    uint16_t *conv_state, uint16_t *ple_out,
    uint16_t *buf_key, uint16_t *buf_query, uint16_t *buf_val,
    uint16_t *buf_gated, uint16_t *buf_norm_conv,
    int T, float eps, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    if (T >= 64 && qw_gemm_i8_tc_use_w8a8()) {
        int8_t *xq = (int8_t *)buf_query;
        float *xs = (float *)((uint8_t *)buf_query + (((size_t)T * 2048u + 255u) & ~(size_t)255u));
        err = qw_quant_bf16_to_i8_g128(ple_emb, xq, xs, T, 2048, stream);
        if (err != cudaSuccess) return err;
        err = qw_gemm_i8_tc_preq(key_proj_q, key_proj_s, xq, xs, buf_key, T, 8192, 2048, stream);
        if (err != cudaSuccess) return err;
        err = qw_gemm_i8_tc_preq(value_proj_q, value_proj_s, xq, xs, buf_val, T, 2048, 2048, stream);
        if (err != cudaSuccess) return err;
    } else {
        err = qw_gemm_i8_tc(key_proj_q, key_proj_s, ple_emb, buf_key, T, 8192, 2048, stream);
        if (err != cudaSuccess) return err;
        err = qw_gemm_i8_tc(value_proj_q, value_proj_s, ple_emb, buf_val, T, 2048, 2048, stream);
        if (err != cudaSuccess) return err;
    }
    err = qw_rmsnorm_bf16_chunk_fast(buf_key, norm_key, buf_key, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;
    err = qw_rmsnorm_bf16_chunk_fast(res_hc, norm_query, buf_query, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;
    dim3 ggrid(4, T);
    tc_ple_gate_chunk_kernel<<<ggrid, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated, T);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_rmsnorm_bf16_chunk_fast(buf_gated, norm_conv, buf_norm_conv, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;
    tc_ple_dilated_conv_chunk_kernel<<<32, 256, 0, stream>>>(
        buf_gated, buf_norm_conv, conv1d_w, conv_state, ple_out, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_ple_chunk_bf16_fast(
    const uint16_t *ple_emb, const uint16_t *res_hc,
    const uint16_t *key_proj, const uint16_t *value_proj,
    const uint16_t *norm_key, const uint16_t *norm_query,
    const uint16_t *norm_conv, const uint16_t *conv1d_w,
    uint16_t *conv_state, uint16_t *ple_out,
    uint16_t *buf_key, uint16_t *buf_query, uint16_t *buf_val,
    uint16_t *buf_gated, uint16_t *buf_norm_conv,
    int T, float eps, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    err = qw_gemm_bf16_tc(key_proj, ple_emb, buf_key, T, 8192, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_bf16_tc(value_proj, ple_emb, buf_val, T, 2048, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_rmsnorm_bf16_chunk_fast(buf_key, norm_key, buf_key, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;
    err = qw_rmsnorm_bf16_chunk_fast(res_hc, norm_query, buf_query, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;
    dim3 ggrid(4, T);
    tc_ple_gate_chunk_kernel<<<ggrid, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated, T);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_rmsnorm_bf16_chunk_fast(buf_gated, norm_conv, buf_norm_conv, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;
    tc_ple_dilated_conv_chunk_kernel<<<32, 256, 0, stream>>>(
        buf_gated, buf_norm_conv, conv1d_w, conv_state, ple_out, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_shared_and_add_chunk_i8_preq(
    const uint16_t *cur, const int8_t *cur_q, const float *cur_s, const uint16_t *moe_out,
    const int8_t *shared_gate_q, const float *shared_gate_s,
    const int8_t *shared_up_q, const float *shared_up_s,
    const int8_t *shared_down_q, const float *shared_down_s,
    const int8_t *shared_gate_inp_q, const float *shared_gate_inp_s,
    uint16_t *sh_gate, uint16_t *sh_up, uint16_t *sh_down, uint16_t *sh_scalar,
    uint16_t *branch_out, int T, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    if (T >= 64 && qw_gemm_i8_tc_use_w8a8()) {
        const int8_t *xq = cur_q;
        const float *xs = cur_s;
        if (xq == NULL || xs == NULL) {
            int8_t *xq_tmp = (int8_t *)sh_down;
            float *xs_tmp = (float *)((uint8_t *)sh_down + (((size_t)T * 2048u + 255u) & ~(size_t)255u));
            err = qw_quant_bf16_to_i8_g128(cur, xq_tmp, xs_tmp, T, 2048, stream);
            if (err != cudaSuccess) return err;
            xq = xq_tmp;
            xs = xs_tmp;
        }
        err = qw_gemm_i8_tc_preq(shared_gate_q, shared_gate_s, xq, xs, sh_gate, T, 512, 2048, stream);
        if (err != cudaSuccess) return err;
        err = qw_gemm_i8_tc_preq(shared_up_q, shared_up_s, xq, xs, sh_up, T, 512, 2048, stream);
        if (err != cudaSuccess) return err;

        int can_use_br = (branch_out != cur && branch_out != moe_out &&
                          branch_out != sh_gate && branch_out != sh_up && branch_out != sh_down &&
                          (const void *)branch_out != (const void *)cur_q &&
                          (const void *)branch_out != (const void *)cur_s);
        if (can_use_br) {
            int8_t *dq = (int8_t *)branch_out;
            float *ds = (float *)((uint8_t *)branch_out + (((size_t)T * 512u + 255u) & ~(size_t)255u));
            int ng = T * 4;
            tc_swiglu_quant_g128_kernel<<<(ng + 7) / 8, 256, 0, stream>>>(sh_gate, sh_up, dq, ds, T, 512);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            err = qw_gemm_i8_tc_preq(shared_down_q, shared_down_s, dq, ds, sh_down, T, 2048, 512, stream);
            if (err != cudaSuccess) return err;
        } else {
            tc_swiglu_inplace_kernel<<<(T * 512 + 255) / 256, 256, 0, stream>>>(sh_gate, sh_up, T * 512);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            int8_t *dq = (int8_t *)sh_up;
            float *ds = (float *)((uint8_t *)sh_up + (((size_t)T * 512u + 255u) & ~(size_t)255u));
            err = qw_quant_bf16_to_i8_g128(sh_gate, dq, ds, T, 512, stream);
            if (err != cudaSuccess) return err;
            err = qw_gemm_i8_tc_preq(shared_down_q, shared_down_s, dq, ds, sh_down, T, 2048, 512, stream);
            if (err != cudaSuccess) return err;
        }
    } else {
        err = qw_gemm_i8_tc(shared_gate_q, shared_gate_s, cur, sh_gate, T, 512, 2048, stream);
        if (err != cudaSuccess) return err;
        err = qw_gemm_i8_tc(shared_up_q, shared_up_s, cur, sh_up, T, 512, 2048, stream);
        if (err != cudaSuccess) return err;
        tc_swiglu_inplace_kernel<<<(T * 512 + 255) / 256, 256, 0, stream>>>(sh_gate, sh_up, T * 512);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        err = qw_gemm_i8_tc(shared_down_q, shared_down_s, sh_gate, sh_down, T, 2048, 512, stream);
        if (err != cudaSuccess) return err;
    }
    err = qw_gemm_i8_tc(shared_gate_inp_q, shared_gate_inp_s, cur, sh_scalar, T, 1, 2048, stream);
    if (err != cudaSuccess) return err;
    if ((((uintptr_t)moe_out & 15u) == 0u) && (((uintptr_t)sh_down & 15u) == 0u) && (((uintptr_t)branch_out & 15u) == 0u)) {
        tc_moe_add_shared_chunk_vec_kernel<<<T, 256, 0, stream>>>(moe_out, sh_down, sh_scalar, branch_out, T);
    } else {
        tc_moe_add_shared_chunk_kernel<<<(T * 2048 + 255) / 256, 256, 0, stream>>>(
            moe_out, sh_down, sh_scalar, branch_out, T);
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_shared_and_add_chunk_i8_fast(
    const uint16_t *cur, const uint16_t *moe_out,
    const int8_t *shared_gate_q, const float *shared_gate_s,
    const int8_t *shared_up_q, const float *shared_up_s,
    const int8_t *shared_down_q, const float *shared_down_s,
    const int8_t *shared_gate_inp_q, const float *shared_gate_inp_s,
    uint16_t *sh_gate, uint16_t *sh_up, uint16_t *sh_down, uint16_t *sh_scalar,
    uint16_t *branch_out, int T, cudaStream_t stream
) {
    return qw_moe_shared_and_add_chunk_i8_preq(
        cur, NULL, NULL, moe_out,
        shared_gate_q, shared_gate_s, shared_up_q, shared_up_s,
        shared_down_q, shared_down_s, shared_gate_inp_q, shared_gate_inp_s,
        sh_gate, sh_up, sh_down, sh_scalar, branch_out, T, stream);
}

extern "C" cudaError_t qw_moe_shared_and_add_chunk_bf16_fast(
    const uint16_t *cur, const uint16_t *moe_out,
    const uint16_t *shared_gate, const uint16_t *shared_up,
    const uint16_t *shared_down, const uint16_t *shared_gate_inp,
    uint16_t *sh_gate, uint16_t *sh_up, uint16_t *sh_down, uint16_t *sh_scalar,
    uint16_t *branch_out, int T, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    err = qw_gemm_bf16_tc(shared_gate, cur, sh_gate, T, 512, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_bf16_tc(shared_up, cur, sh_up, T, 512, 2048, stream);
    if (err != cudaSuccess) return err;
    tc_swiglu_inplace_kernel<<<(T * 512 + 255) / 256, 256, 0, stream>>>(sh_gate, sh_up, T * 512);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_gemm_bf16_tc(shared_down, sh_gate, sh_down, T, 2048, 512, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_bf16_tc(shared_gate_inp, cur, sh_scalar, T, 1, 2048, stream);
    if (err != cudaSuccess) return err;
    tc_moe_add_shared_chunk_kernel<<<(T * 2048 + 255) / 256, 256, 0, stream>>>(
        moe_out, sh_down, sh_scalar, branch_out, T);
    return cudaGetLastError();
}
