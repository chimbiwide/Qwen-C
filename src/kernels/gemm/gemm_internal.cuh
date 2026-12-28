#ifndef QWEN_KERNELS_GEMM_INTERNAL_CUH
#define QWEN_KERNELS_GEMM_INTERNAL_CUH

#include "gemm_tc.h"
#include "common.cuh"
#include "common/bf16.cuh"
#include "common/quant_i8.cuh"
#include "dense_i8.h"
#include "gemm_naive.h"
#include "gemv_fast.h"
#include "prefill_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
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

__device__ __forceinline__ void tc_ldmatrix_x4_raw(uint32_t r[4], const void *p) {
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

__device__ __forceinline__ int tc_i8_swiz128(int row, int c16) {
    return (row << 7) + ((c16 ^ (row & 7)) << 4);
}

/* Pack 4 FP32 values -> saturating INT8x4 via sm_86 cvt.pack.sat.s8.s32.b32. */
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

/* Exact reverse-order FMA dot4 matching gemm_narrow_m_kernel & tc_hc_rmsnorm_and_inject_i8_kernel. */
__device__ __forceinline__ float tc_dot4_i8_bf16x2(uint32_t q32, uint32_t xb0, uint32_t xb1) {
    float w0, w1, w2, w3;
    qw_unpack4_i8(q32, w0, w1, w2, w3);
    float x0 = qw_bf16_lo(xb0);
    float x1 = qw_bf16_hi(xb0);
    float x2 = qw_bf16_lo(xb1);
    float x3 = qw_bf16_hi(xb1);
    return fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, w3 * x3)));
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
        float f0 = qw_bf16_lo(v.x), f1 = qw_bf16_hi(v.x);
        float f2 = qw_bf16_lo(v.y), f3 = qw_bf16_hi(v.y);
        float f4 = qw_bf16_lo(v.z), f5 = qw_bf16_hi(v.z);
        float f6 = qw_bf16_lo(v.w), f7 = qw_bf16_hi(v.w);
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

/* Internal cross-TU launch helpers exposed by tc_i8.cu */
int qw_tc_use_w8a8_env(void);
cudaError_t qw_tc_launch_i8_otf_64x128x128(
    const int8_t *W_q, const float *W_s, const uint16_t *X, uint16_t *Y,
    int T, int M, int K, cudaStream_t stream
);
cudaError_t qw_tc_launch_i8_preq_64x64x128_splitk4(
    const int8_t *W_q, const float *W_s, const int8_t *X_q, const float *X_s, float *Y_part,
    int T, int M, int K, cudaStream_t stream
);

#endif
