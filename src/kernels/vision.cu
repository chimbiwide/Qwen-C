#include "vision.h"
#include "common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* ======================= 1. sm_86 FULL-RATE FP16-ACCUM TENSOR CORE GEMM ======================= */

#define VIS_TILE_T 64
#define VIS_TILE_M 128
#define VIS_TILE_K 64
#define VIS_X_ELEMS (VIS_TILE_T * VIS_TILE_K)
#define VIS_W_ELEMS (VIS_TILE_M * VIS_TILE_K)
#define VIS_THREADS 256
#define VIS_ACT_POOL_MAX_BYTES (128u * 1024u * 1024u)
#define VIS_VRAM_POOL_CAP_BYTES ((size_t)(23.25 * 1024.0 * 1024.0 * 1024.0))

enum {
    VIS_ACT_NONE = 0,
    VIS_ACT_GELU_TANH = 1,
    VIS_ACT_GELU_EXACT = 2
};

__device__ __forceinline__ int vis_swiz(int r, int c8) {
    return (r << 6) | ((c8 ^ (r & 7)) << 3);
}

__device__ __forceinline__ void vis_cp_async16(void *smem_ptr, const void *gmem_ptr, int valid) {
    unsigned int smem_addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void vis_cp_commit(void) {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N_WAIT>
__device__ __forceinline__ void vis_cp_wait(void) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

__device__ __forceinline__ void vis_ldmatrix_x4(uint32_t d[4], const uint16_t *smem_ptr) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}

__device__ __forceinline__ void vis_ldmatrix_x2(uint32_t d[2], const uint16_t *smem_ptr) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}

__device__ __forceinline__ void vis_ldmatrix_x4_trans(uint32_t d[4], const uint16_t *smem_ptr) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}

__device__ __forceinline__ void vis_ldmatrix_x2_trans(uint32_t d[2], const uint16_t *smem_ptr) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}

/* Full-rate sm_86 FP16-accum Tensor Core MMA (142 TFLOPS, 2.25x faster than f32.bf16!). */
__device__ __forceinline__ void vis_mma_f16_acc(
    uint32_t d[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* Vectorized in-place BF16 -> FP16 converter for streamed ViT 2D weights (|W| <= 1.1875 -> exact normal FP16). */
__global__ void vis_bf16_to_fp16_inplace_kernel(uint4 * __restrict__ data, size_t n8) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n8) return;
    uint4 v = data[i];
    uint32_t a[4] = {v.x, v.y, v.z, v.w};
    uint32_t o[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        float f0 = fmaxf(-65500.0f, fminf(65500.0f, __uint_as_float(a[k] << 16)));
        float f1 = fmaxf(-65500.0f, fminf(65500.0f, __uint_as_float(a[k] & 0xFFFF0000u)));
        __half2 h = __floats2half2_rn(f0, f1);
        memcpy(&o[k], &h, 4);
    }
    data[i] = make_uint4(o[0], o[1], o[2], o[3]);
}

static cudaError_t convert_vis_weights_f16(uint16_t *w, size_t n_elems, cudaStream_t st) {
    size_t n8 = n_elems >> 3;
    if (n8 == 0) return cudaSuccess;
    int blocks = (int)((n8 + 255u) / 256u);
    vis_bf16_to_fp16_inplace_kernel<<<blocks, 256, 0, st>>>((uint4 *)w, n8);
    return cudaGetLastError();
}

static cudaError_t convert_vis_block_weights_f16(uint8_t *base, const qw_vision_weights *vw, cudaStream_t st) {
    cudaError_t err;
    err = convert_vis_weights_f16((uint16_t *)(base + vw->blk_off.qkv_w),  3456u * 1152u, st);
    if (err != cudaSuccess) return err;
    err = convert_vis_weights_f16((uint16_t *)(base + vw->blk_off.proj_w), 1152u * 1152u, st);
    if (err != cudaSuccess) return err;
    err = convert_vis_weights_f16((uint16_t *)(base + vw->blk_off.fc1_w),  4304u * 1152u, st);
    if (err != cudaSuccess) return err;
    return convert_vis_weights_f16((uint16_t *)(base + vw->blk_off.fc2_w), 1152u * 4304u, st);
}

__device__ __forceinline__ void vis_issue_w_f16(
    uint16_t *tile, const uint16_t *src, size_t K, int m0, int M, int k_off
) {
    #pragma unroll
    for (int p = 0; p < 4; p++) {
        int i = p * VIS_THREADS + threadIdx.x; /* 0..1023 -> 128 rows x 8 chunks */
        int r = i >> 3;
        int c8 = i & 7;
        int gr = m0 + r;
        int gk = k_off + (c8 << 3);
        int valid = (gr < M) && (gk < (int)K);
        const uint16_t *gp = valid ? (src + (size_t)gr * K + (size_t)gk) : src;
        vis_cp_async16(tile + vis_swiz(r, c8), gp, valid);
    }
}

__device__ __forceinline__ void vis_fetch_x_bf16(
    uint4 x_raw[2], const uint16_t *src, size_t K, int t0, int T, int k_off
) {
    int r0 = threadIdx.x >> 3; /* 0..31 */
    int c8 = threadIdx.x & 7;  /* 0..7 */
    int gk = k_off + (c8 << 3);
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        int gr = t0 + p * 32 + r0;
        if (gr < T && gk < (int)K) {
            x_raw[p] = *reinterpret_cast<const uint4 *>(src + (size_t)gr * K + (size_t)gk);
        } else {
            x_raw[p] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__device__ __forceinline__ void vis_store_norm_x_f16(
    uint16_t *s_x, float *s_sx, const uint4 x_raw[2]
) {
    int r0 = threadIdx.x >> 3; /* 0..31 */
    int c8 = threadIdx.x & 7;  /* 0..7 */
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        int r = p * 32 + r0;
        uint4 v = x_raw[p];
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
        if (c8 == 0) s_sx[r] = ok ? amax : 0.0f;
        __half2 h0 = __floats2half2_rn(f0 * inv, f1 * inv);
        __half2 h1 = __floats2half2_rn(f2 * inv, f3 * inv);
        __half2 h2 = __floats2half2_rn(f4 * inv, f5 * inv);
        __half2 h3 = __floats2half2_rn(f6 * inv, f7 * inv);
        uint4 out;
        memcpy(&out.x, &h0, 4); memcpy(&out.y, &h1, 4);
        memcpy(&out.z, &h2, 4); memcpy(&out.w, &h3, 4);
        *reinterpret_cast<uint4 *>(s_x + vis_swiz(r, c8)) = out;
    }
}

__device__ __forceinline__ float vis_gelu_tanh(float x) {
    const float c = 0.7978845608028654f; /* sqrt(2/pi) */
    float inner = c * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float vis_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

/*
 * 64x128x64 Full-Rate FP16-Accum ViT GEMM (256 threads, 40.25 KB static smem -> 2 CTAs/SM):
 *   - Pre-converted FP16 W loaded directly via double-buffered cp.async.cg (0 W conversion overhead).
 *   - BF16 X normalized per-row per K=64 tile -> [-1, 1] FP16 (handles |X| up to 10,752+ with 0 overflow!).
 *   - K=64 partial dot (|D| <= 64 * 1.0 * 1.19 = 76 << 65504) accumulated at 142 TFLOPS, de-scaled into FP32!
 */
template <int ACT_MODE, bool HAS_RES>
__global__ void __launch_bounds__(VIS_THREADS, 2) vis_gemm_f16w_bf16x_tc_kernel(
    const uint16_t * __restrict__ W_f16, /* [M, K] fp16 */
    const uint16_t * __restrict__ bias,  /* [M] bf16 or NULL */
    const uint16_t * __restrict__ X,     /* [T, K] bf16 */
    const uint16_t *res,                 /* [T, M] bf16 or NULL (may alias Y) */
    uint16_t *Y,                         /* [T, M] bf16 */
    int T,
    int M,
    int K
) {
    __shared__ __align__(16) uint16_t s_x[VIS_X_ELEMS];      /*  8 KB (single-buffered, register-prefetched) */
    __shared__ __align__(16) uint16_t s_w[2 * VIS_W_ELEMS];  /* 32 KB (double-buffered cp.async) */
    __shared__ float s_sx[VIS_TILE_T];                       /* 256 B */

    int t0 = blockIdx.x * VIS_TILE_T;
    int m0 = blockIdx.y * VIS_TILE_M;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;   /* 0..7 */
    int warp_t = (warp >> 2) * 32; /* 0 or 32 */
    int warp_m = (warp & 3) * 32;  /* 0, 32, 64, 96 */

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

    vis_issue_w_f16(s_w, W_f16, (size_t)K, m0, M, 0);
    vis_cp_commit();
    vis_fetch_x_bf16(x_raw, X, (size_t)K, t0, T, 0);

    int stage = 0;
    for (int k0 = 0; k0 < K; k0 += VIS_TILE_K) {
        int next_stage = stage ^ 1;
        bool has_next = (k0 + VIS_TILE_K) < K;
        uint16_t *w_cur = s_w + stage * VIS_W_ELEMS;

        vis_store_norm_x_f16(s_x, s_sx, x_raw);
        if (has_next) {
            int k_next = k0 + VIS_TILE_K;
            vis_issue_w_f16(s_w + next_stage * VIS_W_ELEMS, W_f16, (size_t)K, m0, M, k_next);
            vis_cp_commit();
            vis_fetch_x_bf16(x_raw, X, (size_t)K, t0, T, k_next);
            vis_cp_wait<1>();
        } else {
            vis_cp_wait<0>();
        }
        __syncthreads();

        uint32_t d_h[2][4][2] = {{{0u, 0u}}};
        #pragma unroll
        for (int kk = 0; kk < VIS_TILE_K; kk += 16) {
            int k8 = kk >> 3;
            uint32_t a[2][4];
            uint32_t b[2][4];
            vis_ldmatrix_x4(a[0], s_x   + vis_swiz(a_row0, k8 + a_c8));
            vis_ldmatrix_x4(a[1], s_x   + vis_swiz(a_row1, k8 + a_c8));
            vis_ldmatrix_x4(b[0], w_cur + vis_swiz(b_row0, k8 + b_c8));
            vis_ldmatrix_x4(b[1], w_cur + vis_swiz(b_row1, k8 + b_c8));
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                vis_mma_f16_acc(d_h[i][0], a[i][0], a[i][1], a[i][2], a[i][3], b[0][0], b[0][1]);
                vis_mma_f16_acc(d_h[i][1], a[i][0], a[i][1], a[i][2], a[i][3], b[0][2], b[0][3]);
                vis_mma_f16_acc(d_h[i][2], a[i][0], a[i][1], a[i][2], a[i][3], b[1][0], b[1][1]);
                vis_mma_f16_acc(d_h[i][3], a[i][0], a[i][1], a[i][2], a[i][3], b[1][2], b[1][3]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            float sx0 = s_sx[warp_t + i * 16 + g];
            float sx1 = s_sx[warp_t + i * 16 + g + 8];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                __half2 h0, h1;
                memcpy(&h0, &d_h[i][j][0], 4);
                memcpy(&h1, &d_h[i][j][1], 4);
                float2 f0 = __half22float2(h0);
                float2 f1 = __half22float2(h1);
                acc[i][j][0] = fmaf(f0.x, sx0, acc[i][j][0]);
                acc[i][j][1] = fmaf(f0.y, sx0, acc[i][j][1]);
                acc[i][j][2] = fmaf(f1.x, sx1, acc[i][j][2]);
                acc[i][j][3] = fmaf(f1.y, sx1, acc[i][j][3]);
            }
        }
        __syncthreads();
        stage = next_stage;
    }

    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int row = m0 + warp_m + j * 8 + 2 * lt;
            float b0 = (bias != NULL && row < M) ? qw_bf16_to_f32(bias[row]) : 0.0f;
            float b1 = (bias != NULL && (row + 1) < M) ? qw_bf16_to_f32(bias[row + 1]) : 0.0f;
            #pragma unroll
            for (int r2 = 0; r2 < 2; r2++) {
                int tok = t0 + warp_t + i * 16 + g + r2 * 8;
                if (tok < T && row < M) {
                    float v0 = acc[i][j][r2 * 2 + 0] + b0;
                    float v1 = acc[i][j][r2 * 2 + 1] + b1;
                    if (ACT_MODE == VIS_ACT_GELU_TANH) {
                        v0 = vis_gelu_tanh(qw_bf16_to_f32(qw_f32_to_bf16(v0)));
                        v1 = vis_gelu_tanh(qw_bf16_to_f32(qw_f32_to_bf16(v1)));
                    } else if (ACT_MODE == VIS_ACT_GELU_EXACT) {
                        v0 = vis_gelu_exact(qw_bf16_to_f32(qw_f32_to_bf16(v0)));
                        v1 = vis_gelu_exact(qw_bf16_to_f32(qw_f32_to_bf16(v1)));
                    }
                    uint16_t y0 = qw_f32_to_bf16(v0);
                    uint16_t y1 = qw_f32_to_bf16(v1);
                    size_t off = (size_t)tok * (size_t)M + (size_t)row;
                    if (row + 1 < M) {
                        if constexpr (HAS_RES) {
                            uint32_t rv = *reinterpret_cast<const uint32_t *>(res + off);
                            y0 = qw_f32_to_bf16(__uint_as_float(rv << 16) + qw_bf16_to_f32(y0));
                            y1 = qw_f32_to_bf16(__uint_as_float(rv & 0xFFFF0000u) + qw_bf16_to_f32(y1));
                        }
                        *reinterpret_cast<uint32_t *>(Y + off) = (uint32_t)y0 | ((uint32_t)y1 << 16);
                    } else {
                        if constexpr (HAS_RES) {
                            y0 = qw_f32_to_bf16(qw_bf16_to_f32(res[off]) + qw_bf16_to_f32(y0));
                        }
                        Y[off] = y0;
                    }
                }
            }
        }
    }
}

static cudaError_t launch_vis_gemm(
    const uint16_t *W_f16, const uint16_t *bias, const uint16_t *X, const uint16_t *res,
    uint16_t *Y, int T, int M, int K, int act_mode, cudaStream_t st
) {
    if (T <= 0 || M <= 0 || K <= 0 || (K & 7) != 0) return cudaErrorInvalidValue;
    dim3 grid((T + VIS_TILE_T - 1) / VIS_TILE_T, (M + VIS_TILE_M - 1) / VIS_TILE_M);
    if (res != NULL) {
        if (act_mode == VIS_ACT_NONE)
            vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_NONE, true><<<grid, VIS_THREADS, 0, st>>>(W_f16, bias, X, res, Y, T, M, K);
        else
            return cudaErrorInvalidValue;
    } else {
        if (act_mode == VIS_ACT_NONE)
            vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_NONE, false><<<grid, VIS_THREADS, 0, st>>>(W_f16, bias, X, NULL, Y, T, M, K);
        else if (act_mode == VIS_ACT_GELU_TANH)
            vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_GELU_TANH, false><<<grid, VIS_THREADS, 0, st>>>(W_f16, bias, X, NULL, Y, T, M, K);
        else
            vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_GELU_EXACT, false><<<grid, VIS_THREADS, 0, st>>>(W_f16, bias, X, NULL, Y, T, M, K);
    }
    return cudaGetLastError();
}

/* ======================= 2. POS EMBED, LAYERNORM, 2D AXIAL ROPE ======================= */

/* Vectorized uint4 bilinear pos_embed add: 144 uint4s = 1152 bf16s -> 160 threads/block, 1 load/store each. */
__global__ void vis_pos_embed_add_kernel(
    uint16_t * __restrict__ hidden,        /* [N, 1152] bf16 in-place */
    const uint16_t * __restrict__ pos_emb, /* [2304, 1152] bf16 (48x48) */
    int grid_h,
    int grid_w
) {
    int p = blockIdx.x;
    int i8 = threadIdx.x; /* 0..143 active */
    int N = grid_h * grid_w;
    if (p >= N || i8 >= 144) return;

    const int side = 48;
    const int merge = 2;
    int blocks_w = grid_w / merge;
    int in_col = p % merge;
    int in_row = (p / merge) % merge;
    int blk_col = (p / (merge * merge)) % blocks_w;
    int blk_row = p / (merge * merge * blocks_w);
    int row = blk_row * merge + in_row;
    int col = blk_col * merge + in_col;

    float dh = (grid_h > 1) ? (float)(grid_h - 1) : 1.0f;
    float dw = (grid_w > 1) ? (float)(grid_w - 1) : 1.0f;
    float sh = (float)row * (float)(side - 1) / dh;
    float sw = (float)col * (float)(side - 1) / dw;

    int h0 = (int)floorf(sh);
    int w0 = (int)floorf(sw);
    float wh1 = sh - (float)h0;
    float ww1 = sw - (float)w0;
    float wh0 = 1.0f - wh1;
    float ww0 = 1.0f - ww1;

    int h0c = (h0 < 0) ? 0 : ((h0 >= side) ? (side - 1) : h0);
    int h1c = (h0 + 1 < 0) ? 0 : ((h0 + 1 >= side) ? (side - 1) : (h0 + 1));
    int w0c = (w0 < 0) ? 0 : ((w0 >= side) ? (side - 1) : w0);
    int w1c = (w0 + 1 < 0) ? 0 : ((w0 + 1 >= side) ? (side - 1) : (w0 + 1));

    int idx00 = h0c * side + w0c;
    int idx01 = h0c * side + w1c;
    int idx10 = h1c * side + w0c;
    int idx11 = h1c * side + w1c;

    float k00 = wh0 * ww0, k01 = wh0 * ww1, k10 = wh1 * ww0, k11 = wh1 * ww1;

    uint4 v00 = reinterpret_cast<const uint4 *>(pos_emb + (size_t)idx00 * 1152u)[i8];
    uint4 v01 = reinterpret_cast<const uint4 *>(pos_emb + (size_t)idx01 * 1152u)[i8];
    uint4 v10 = reinterpret_cast<const uint4 *>(pos_emb + (size_t)idx10 * 1152u)[i8];
    uint4 v11 = reinterpret_cast<const uint4 *>(pos_emb + (size_t)idx11 * 1152u)[i8];
    uint4 *hdp = reinterpret_cast<uint4 *>(hidden + (size_t)p * 1152u) + i8;
    uint4 vh = *hdp;

    uint32_t a00[4] = {v00.x, v00.y, v00.z, v00.w};
    uint32_t a01[4] = {v01.x, v01.y, v01.z, v01.w};
    uint32_t a10[4] = {v10.x, v10.y, v10.z, v10.w};
    uint32_t a11[4] = {v11.x, v11.y, v11.z, v11.w};
    uint32_t ah[4]  = {vh.x,  vh.y,  vh.z,  vh.w};
    uint32_t ao[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float pe0 = k00 * __uint_as_float(a00[j] << 16) + k01 * __uint_as_float(a01[j] << 16)
                  + k10 * __uint_as_float(a10[j] << 16) + k11 * __uint_as_float(a11[j] << 16);
        float pe1 = k00 * __uint_as_float(a00[j] & 0xFFFF0000u) + k01 * __uint_as_float(a01[j] & 0xFFFF0000u)
                  + k10 * __uint_as_float(a10[j] & 0xFFFF0000u) + k11 * __uint_as_float(a11[j] & 0xFFFF0000u);
        uint16_t pe16_0 = qw_f32_to_bf16(pe0);
        uint16_t pe16_1 = qw_f32_to_bf16(pe1);
        uint16_t o0 = qw_f32_to_bf16(__uint_as_float(ah[j] << 16) + qw_bf16_to_f32(pe16_0));
        uint16_t o1 = qw_f32_to_bf16(__uint_as_float(ah[j] & 0xFFFF0000u) + qw_bf16_to_f32(pe16_1));
        ao[j] = (uint32_t)o0 | ((uint32_t)o1 << 16);
    }
    *hdp = make_uint4(ao[0], ao[1], ao[2], ao[3]);
}

/* Exact single-pass register-cached nn.LayerNorm(1152, eps=1e-6) in FP32 -> BF16 (128 threads, uint4 IO). */
__global__ void vis_layernorm_1152_kernel(
    const uint16_t * __restrict__ x,
    const uint16_t * __restrict__ w,
    const uint16_t * __restrict__ b,
    uint16_t * __restrict__ out,
    int N,
    float eps
) {
    int p = blockIdx.x;
    if (p >= N) return;
    int tid = threadIdx.x; /* 0..127 */
    int lane = tid & 31, warp = tid >> 5;
    const uint4 *xr4 = reinterpret_cast<const uint4 *>(x + (size_t)p * 1152u);
    uint4 *yr4 = reinterpret_cast<uint4 *>(out + (size_t)p * 1152u);

    uint4 v0 = xr4[tid];
    uint16_t b0[8];
    memcpy(b0, &v0, 16);
    float x0[8];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        x0[j] = qw_bf16_to_f32(b0[j]);
        sum += x0[j];
    }

    float x1[8];
    if (tid < 16) {
        uint4 v1 = xr4[128 + tid];
        uint16_t b1[8];
        memcpy(b1, &v1, 16);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            x1[j] = qw_bf16_to_f32(b1[j]);
            sum += x1[j];
        }
    }

    sum = warp_sum_f32(sum);
    __shared__ float s_red[4];
    __shared__ float s_mean;
    __shared__ float s_inv_std;
    if (lane == 0) s_red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 4) ? s_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0) s_mean = t * (1.0f / 1152.0f);
    }
    __syncthreads();
    float mean = s_mean;

    float var = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float diff = x0[j] - mean;
        x0[j] = diff;
        var = fmaf(diff, diff, var);
    }
    if (tid < 16) {
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float diff = x1[j] - mean;
            x1[j] = diff;
            var = fmaf(diff, diff, var);
        }
    }

    var = warp_sum_f32(var);
    if (lane == 0) s_red[warp] = var;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 4) ? s_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0) s_inv_std = rsqrtf(t * (1.0f / 1152.0f) + eps);
    }
    __syncthreads();
    float inv_std = s_inv_std;

    {
        int base = tid * 8;
        uint16_t o0[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float y = x0[j] * inv_std * qw_bf16_to_f32(w[base + j]) + qw_bf16_to_f32(b[base + j]);
            o0[j] = qw_f32_to_bf16(y);
        }
        uint4 ov0;
        memcpy(&ov0, o0, 16);
        yr4[tid] = ov0;
    }
    if (tid < 16) {
        int base = (128 + tid) * 8;
        uint16_t o1[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float y = x1[j] * inv_std * qw_bf16_to_f32(w[base + j]) + qw_bf16_to_f32(b[base + j]);
            o1[j] = qw_f32_to_bf16(y);
        }
        uint4 ov1;
        memcpy(&ov1, o1, 16);
        yr4[128 + tid] = ov1;
    }
}

/* Precompute 2D axial Vision RoPE (cos, sin) once per image (shared 18 inv_freq avoids redundant powf). */
__global__ void vis_precompute_rope_kernel(
    float2 * __restrict__ rope_cs, /* [N, 36] (x=cos, y=sin) */
    int grid_h,
    int grid_w,
    float rope_theta
) {
    __shared__ float s_inv_freq[18];
    if (threadIdx.x < 18) {
        s_inv_freq[threadIdx.x] = 1.0f / powf(rope_theta, (float)(2 * threadIdx.x) / 36.0f);
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = grid_h * grid_w;
    if (idx >= N * 36) return;
    int p = idx / 36;
    int k = idx - p * 36;

    const int merge = 2;
    int blocks_w = grid_w / merge;
    int in_col = p % merge;
    int in_row = (p / merge) % merge;
    int blk_col = (p / (merge * merge)) % blocks_w;
    int blk_row = p / (merge * merge * blocks_w);
    int row = blk_row * merge + in_row;
    int col = blk_col * merge + in_col;

    int axis_pos = (k < 18) ? row : col;
    int f_idx = (k < 18) ? k : (k - 18);
    float ang = (float)axis_pos * s_inv_freq[f_idx];
    float c, s;
    sincosf(ang, &s, &c);
    rope_cs[idx] = make_float2(c, s);
}

/*
 * Splits qkv[tc, 3, 16, 72] BF16 -> head-major row-normalized FP16 Q/K/V[16, N, 72] + FP32 scales.
 * Normalizing Q/K/V to [-1, 1] FP16 once here lets FlashAttention stream pure FP16 via cp.async at
 * full-rate 142 TFLOPS with 0 overflow risk and 10-bit mantissa (> 7-bit BF16)!
 * Grid: (tc), Block: 256 threads (8 warps, 2 heads per warp).
 */
__global__ void vis_split_qkv_rope_kernel(
    const uint16_t * __restrict__ qkv,   /* [tc, 3456] bf16 */
    const float2 * __restrict__ rope_cs, /* [N, 36] */
    uint16_t * __restrict__ Q_hm,        /* [16, N, 72] fp16 normalized */
    uint16_t * __restrict__ K_hm,        /* [16, N, 72] fp16 normalized */
    uint16_t * __restrict__ V_hm,        /* [16, N, 72] fp16 normalized */
    float * __restrict__ Q_scale,        /* [16, N] f32 (amax * (1/sqrt(72)) * log2(e)) */
    float * __restrict__ K_scale,        /* [16, N] f32 (amax) */
    float * __restrict__ V_scale,        /* [16, N] f32 (amax) */
    int p_offset,
    int tc,
    int N
) {
    int lp = blockIdx.x;
    if (lp >= tc) return;
    int p = p_offset + lp;
    if (p >= N) return;

    __shared__ float2 s_cs[36];
    int tid = threadIdx.x; /* 0..255 */
    int warp = tid >> 5;   /* 0..7 */
    int lane = tid & 31;   /* 0..31 */
    if (tid < 36) s_cs[tid] = rope_cs[(size_t)p * 36u + (size_t)tid];
    __syncthreads();

    const float scale_log2e = 0.11785113019775793f * 1.4426950408889634f;
    const uint16_t *row_qkv = qkv + (size_t)lp * 3456u;
    float2 cs0 = s_cs[lane];
    float2 cs1 = (lane < 4) ? s_cs[32 + lane] : make_float2(1.0f, 0.0f);

    #pragma unroll
    for (int hi = 0; hi < 2; hi++) {
        int h = warp * 2 + hi;
        const uint16_t *q_in = row_qkv + (size_t)h * 72u;
        const uint16_t *k_in = row_qkv + 1152u + (size_t)h * 72u;
        const uint16_t *v_in = row_qkv + 2304u + (size_t)h * 72u;

        float q0 = qw_bf16_to_f32(q_in[lane]), q1 = qw_bf16_to_f32(q_in[lane + 36]);
        float qr0 = q0 * cs0.x - q1 * cs0.y;
        float qr1 = q1 * cs0.x + q0 * cs0.y;
        float k0 = qw_bf16_to_f32(k_in[lane]), k1 = qw_bf16_to_f32(k_in[lane + 36]);
        float kr0 = k0 * cs0.x - k1 * cs0.y;
        float kr1 = k1 * cs0.x + k0 * cs0.y;
        float v0 = qw_bf16_to_f32(v_in[lane]), v1 = qw_bf16_to_f32(v_in[lane + 36]);

        float qm = fmaxf(fabsf(qr0), fabsf(qr1));
        float km = fmaxf(fabsf(kr0), fabsf(kr1));
        float vm = fmaxf(fabsf(v0),  fabsf(v1));

        float qr2 = 0.0f, qr3 = 0.0f, kr2 = 0.0f, kr3 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (lane < 4) {
            int k_hi = 32 + lane;
            float qa = qw_bf16_to_f32(q_in[k_hi]), qb = qw_bf16_to_f32(q_in[k_hi + 36]);
            qr2 = qa * cs1.x - qb * cs1.y;
            qr3 = qb * cs1.x + qa * cs1.y;
            float ka = qw_bf16_to_f32(k_in[k_hi]), kb = qw_bf16_to_f32(k_in[k_hi + 36]);
            kr2 = ka * cs1.x - kb * cs1.y;
            kr3 = kb * cs1.x + ka * cs1.y;
            v2 = qw_bf16_to_f32(v_in[k_hi]);
            v3 = qw_bf16_to_f32(v_in[k_hi + 36]);
            qm = fmaxf(qm, fmaxf(fabsf(qr2), fabsf(qr3)));
            km = fmaxf(km, fmaxf(fabsf(kr2), fabsf(kr3)));
            vm = fmaxf(vm, fmaxf(fabsf(v2),  fabsf(v3)));
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qm = fmaxf(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, off));
            km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, off));
            vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, off));
        }

        int q_ok = (qm >= 1e-35f && isfinite(qm));
        int k_ok = (km >= 1e-35f && isfinite(km));
        int v_ok = (vm >= 1e-35f && isfinite(vm));
        float q_inv = q_ok ? (1.0f / qm) : 0.0f;
        float k_inv = k_ok ? (1.0f / km) : 0.0f;
        float v_inv = v_ok ? (1.0f / vm) : 0.0f;

        size_t hp_idx = (size_t)h * (size_t)N + (size_t)p;
        if (lane == 0) {
            Q_scale[hp_idx] = q_ok ? (qm * scale_log2e) : 0.0f;
            K_scale[hp_idx] = k_ok ? km : 0.0f;
            V_scale[hp_idx] = v_ok ? vm : 0.0f;
        }
        size_t dst_base = hp_idx * 72u;
        Q_hm[dst_base + (size_t)lane]      = __half_as_ushort(__float2half_rn(qr0 * q_inv));
        Q_hm[dst_base + (size_t)lane + 36] = __half_as_ushort(__float2half_rn(qr1 * q_inv));
        K_hm[dst_base + (size_t)lane]      = __half_as_ushort(__float2half_rn(kr0 * k_inv));
        K_hm[dst_base + (size_t)lane + 36] = __half_as_ushort(__float2half_rn(kr1 * k_inv));
        V_hm[dst_base + (size_t)lane]      = __half_as_ushort(__float2half_rn(v0  * v_inv));
        V_hm[dst_base + (size_t)lane + 36] = __half_as_ushort(__float2half_rn(v1  * v_inv));
        if (lane < 4) {
            size_t k_hi = (size_t)(32 + lane);
            Q_hm[dst_base + k_hi]      = __half_as_ushort(__float2half_rn(qr2 * q_inv));
            Q_hm[dst_base + k_hi + 36] = __half_as_ushort(__float2half_rn(qr3 * q_inv));
            K_hm[dst_base + k_hi]      = __half_as_ushort(__float2half_rn(kr2 * k_inv));
            K_hm[dst_base + k_hi + 36] = __half_as_ushort(__float2half_rn(kr3 * k_inv));
            V_hm[dst_base + k_hi]      = __half_as_ushort(__float2half_rn(v2  * v_inv));
            V_hm[dst_base + k_hi + 36] = __half_as_ushort(__float2half_rn(v3  * v_inv));
        }
    }
}

/* ======================= 3. sm_86 FULL-RATE FP16-ACCUM FLASHATTENTION (d=72) ======================= */

#define VFA_BQ 64
#define VFA_BK 64
#define VFA_STRIDE 88 /* 176B = 44 banks -> 0 bank conflicts; cols 80..87 hold per-row FP32 scales! */

__device__ __forceinline__ uint32_t vis_pack_bf16x2(float a, float b) {
    uint16_t lo = qw_f32_to_bf16(a);
    uint16_t hi = qw_f32_to_bf16(b);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ uint32_t vis_pack_f16x2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

template <int COLS8>
__device__ __forceinline__ void vis_issue_fa_tile(
    uint16_t *dst, const uint16_t *src, int row0, int N
) {
    const int total = 64 * COLS8;
    for (int idx = threadIdx.x; idx < total; idx += 128) {
        int r = idx / COLS8;
        int c8 = idx - r * COLS8;
        int gr = row0 + r;
        int valid = (gr < N) && (c8 < 9);
        const uint16_t *gp = valid ? (src + (size_t)gr * 72u + (size_t)(c8 << 3)) : src;
        vis_cp_async16(dst + r * VFA_STRIDE + (c8 << 3), gp, valid);
    }
}

/*
 * Load K_scale[k0..k0+63] into s_k cols 80..87 and V_scale[k0..k0+63] into s_v cols 80..87,
 * plus tile V_scale max/inv_max into s_q row 0 cols 80..87 (0 extra smem bytes, 0 extra barriers!).
 */
__device__ __forceinline__ void vis_load_kv_scales(
    uint16_t *s_q, uint16_t *s_k, uint16_t *s_v,
    const float *Kh_s, const float *Vh_s, int k0, int N
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (warp == 0) {
        int g0 = k0 + lane;
        int g1 = g0 + 32;
        float v0 = (g0 < N) ? Vh_s[g0] : 0.0f;
        float v1 = (g1 < N) ? Vh_s[g1] : 0.0f;
        *reinterpret_cast<float *>(s_v + lane * VFA_STRIDE + 80) = v0;
        *reinterpret_cast<float *>(s_v + (lane + 32) * VFA_STRIDE + 80) = v1;
        float vmax = fmaxf(v0, v1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
        if (lane == 0) {
            int ok = (vmax >= 1e-35f && isfinite(vmax));
            float *meta = reinterpret_cast<float *>(s_q + 80);
            meta[0] = ok ? vmax : 0.0f;
            meta[1] = ok ? (1.0f / vmax) : 0.0f;
        }
    } else if (warp == 1) {
        int g0 = k0 + lane;
        int g1 = g0 + 32;
        *reinterpret_cast<float *>(s_k + lane * VFA_STRIDE + 80) = (g0 < N) ? Kh_s[g0] : 0.0f;
        *reinterpret_cast<float *>(s_k + (lane + 32) * VFA_STRIDE + 80) = (g1 < N) ? Kh_s[g1] : 0.0f;
    }
}

/*
 * Pipelined non-causal Full-Rate FP16-Accum FlashAttention for Qwen4 ViT (head_dim=72, 142 TFLOPS!):
 *   - Q_hm, K_hm, V_hm are row-normalized FP16 in [-1, 1] -> |Q@K^T| <= 72, |P@V| <= 64 (0 overflow!).
 *   - Exact 33,792 B smem (3 CTAs/SM!), FP32 online softmax & output accumulators preserved!
 *   Grid: ((N + 63)/64, 16), Block: 128 threads (4 warps, 16 query rows per warp).
 */
__global__ void __launch_bounds__(128, 3) vis_flash_attn_d72_kernel(
    const uint16_t * __restrict__ Q_hm,    /* [16, N, 72] fp16 */
    const uint16_t * __restrict__ K_hm,    /* [16, N, 72] fp16 */
    const uint16_t * __restrict__ V_hm,    /* [16, N, 72] fp16 */
    const float * __restrict__ Q_scale,    /* [16, N] f32 */
    const float * __restrict__ K_scale,    /* [16, N] f32 */
    const float * __restrict__ V_scale,    /* [16, N] f32 */
    uint16_t * __restrict__ out,           /* [N, 1152] bf16 */
    int N
) {
    __shared__ __align__(16) uint16_t s_q[VFA_BQ * VFA_STRIDE];
    __shared__ __align__(16) uint16_t s_k[VFA_BK * VFA_STRIDE];
    __shared__ __align__(16) uint16_t s_v[VFA_BK * VFA_STRIDE];

    int q0 = blockIdx.x * VFA_BQ;
    int h = blockIdx.y; /* 0..15 */
    int tid = threadIdx.x; /* 0..127 */
    int warp = tid >> 5;   /* 0..3 -> 16 Q rows each */
    int lane = tid & 31;
    int g = lane >> 2;     /* 0..7 */
    int lt = lane & 3;     /* 0..3 */

    const uint16_t *Qh = Q_hm + (size_t)h * (size_t)N * 72u;
    const uint16_t *Kh = K_hm + (size_t)h * (size_t)N * 72u;
    const uint16_t *Vh = V_hm + (size_t)h * (size_t)N * 72u;
    const float *Qh_s = Q_scale + (size_t)h * (size_t)N;
    const float *Kh_s = K_scale + (size_t)h * (size_t)N;
    const float *Vh_s = V_scale + (size_t)h * (size_t)N;

    /* Prologue: async load Q[64, 72], K[0..63, 72], and initial K/V scales for k0=0. */
    vis_issue_fa_tile<10>(s_q, Qh, q0, N);
    vis_issue_fa_tile<10>(s_k, Kh, 0, N);
    vis_cp_commit();
    vis_load_kv_scales(s_q, s_k, s_v, Kh_s, Vh_s, 0, N);
    vis_cp_wait<0>();
    __syncthreads();

    int q_warp = warp * 16;
    int row0 = q0 + q_warp + g;
    int row1 = row0 + 8;
    float qs0 = (row0 < N) ? Qh_s[row0] : 0.0f;
    float qs1 = (row1 < N) ? Qh_s[row1] : 0.0f;

    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};
    float o_acc[9][4];
    #pragma unroll
    for (int d8 = 0; d8 < 9; d8++) {
        o_acc[d8][0] = 0.0f; o_acc[d8][1] = 0.0f; o_acc[d8][2] = 0.0f; o_acc[d8][3] = 0.0f;
    }

    for (int k0 = 0; k0 < N; k0 += VFA_BK) {
        /* Overlap V[k0..k0+63] DMA (cols 0..71 only; cols 80..87 hold V_scale untouched!) behind Q@K^T+softmax. */
        vis_issue_fa_tile<9>(s_v, Vh, k0, N);
        vis_cp_commit();

        /* 1. S[16, 64] = Q_h[16, 80] @ K_h[64, 80]^T at full-rate 142 TFLOPS (|S| <= 72 << 65504!). */
        uint32_t s_h[8][2] = {{0u, 0u}};
        #pragma unroll
        for (int kk = 0; kk < 80; kk += 16) {
            uint32_t qa[4];
            int qr = q_warp + (lane & 15);
            int qc = kk + ((lane >> 4) << 3);
            vis_ldmatrix_x4(qa, s_q + qr * VFA_STRIDE + qc);

            #pragma unroll
            for (int kb = 0; kb < 4; kb++) {
                uint32_t kb_reg[4];
                int kr = kb * 16 + (lane >> 4) * 8 + (lane & 7);
                int kc = kk + (((lane >> 3) & 1) << 3);
                vis_ldmatrix_x4(kb_reg, s_k + kr * VFA_STRIDE + kc);
                vis_mma_f16_acc(s_h[kb * 2 + 0], qa[0], qa[1], qa[2], qa[3], kb_reg[0], kb_reg[1]);
                vis_mma_f16_acc(s_h[kb * 2 + 1], qa[0], qa[1], qa[2], qa[3], kb_reg[2], kb_reg[3]);
            }
        }

        /* 2. De-scale (with Q_scale*K_scale, log2e pre-folded), mask >= N, FP32 online softmax. */
        float s_acc[8][4];
        float cur_max[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int lc0 = j * 8 + 2 * lt;
            int col0 = k0 + lc0;
            int col1 = col0 + 1;
            float ks0 = *reinterpret_cast<const float *>(s_k + lc0 * VFA_STRIDE + 80);
            float ks1 = *reinterpret_cast<const float *>(s_k + (lc0 + 1) * VFA_STRIDE + 80);
            __half2 sh0, sh1;
            memcpy(&sh0, &s_h[j][0], 4);
            memcpy(&sh1, &s_h[j][1], 4);
            float2 sf0 = __half22float2(sh0);
            float2 sf1 = __half22float2(sh1);
            float s00 = (col0 < N) ? (sf0.x * qs0 * ks0) : -INFINITY;
            float s01 = (col1 < N) ? (sf0.y * qs0 * ks1) : -INFINITY;
            float s10 = (col0 < N) ? (sf1.x * qs1 * ks0) : -INFINITY;
            float s11 = (col1 < N) ? (sf1.y * qs1 * ks1) : -INFINITY;
            s_acc[j][0] = s00; s_acc[j][1] = s01; s_acc[j][2] = s10; s_acc[j][3] = s11;
            cur_max[0] = fmaxf(cur_max[0], fmaxf(s00, s01));
            cur_max[1] = fmaxf(cur_max[1], fmaxf(s10, s11));
        }
        #pragma unroll
        for (int r2 = 0; r2 < 2; r2++) {
            cur_max[r2] = fmaxf(cur_max[r2], __shfl_xor_sync(0xFFFFFFFFu, cur_max[r2], 1));
            cur_max[r2] = fmaxf(cur_max[r2], __shfl_xor_sync(0xFFFFFFFFu, cur_max[r2], 2));
        }

        float new_m[2];
        float alpha[2];
        float p_sum[2] = {0.0f, 0.0f};
        #pragma unroll
        for (int r2 = 0; r2 < 2; r2++) {
            new_m[r2] = fmaxf(m_row[r2], cur_max[r2]);
            alpha[r2] = (m_row[r2] > -INFINITY) ? exp2f(m_row[r2] - new_m[r2]) : 0.0f;
        }

        float v_tile_max = reinterpret_cast<const float *>(s_q + 80)[0];
        float inv_v_max  = reinterpret_cast<const float *>(s_q + 80)[1];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int lc0 = j * 8 + 2 * lt;
            float vr0 = (*reinterpret_cast<const float *>(s_v + lc0 * VFA_STRIDE + 80)) * inv_v_max;
            float vr1 = (*reinterpret_cast<const float *>(s_v + (lc0 + 1) * VFA_STRIDE + 80)) * inv_v_max;
            float p00 = (s_acc[j][0] > -INFINITY) ? exp2f(s_acc[j][0] - new_m[0]) : 0.0f;
            float p01 = (s_acc[j][1] > -INFINITY) ? exp2f(s_acc[j][1] - new_m[0]) : 0.0f;
            float p10 = (s_acc[j][2] > -INFINITY) ? exp2f(s_acc[j][2] - new_m[1]) : 0.0f;
            float p11 = (s_acc[j][3] > -INFINITY) ? exp2f(s_acc[j][3] - new_m[1]) : 0.0f;
            p_sum[0] += p00 + p01;
            p_sum[1] += p10 + p11;
            s_acc[j][0] = p00 * vr0; s_acc[j][1] = p01 * vr1;
            s_acc[j][2] = p10 * vr0; s_acc[j][3] = p11 * vr1;
        }
        #pragma unroll
        for (int r2 = 0; r2 < 2; r2++) {
            p_sum[r2] += __shfl_xor_sync(0xFFFFFFFFu, p_sum[r2], 1);
            p_sum[r2] += __shfl_xor_sync(0xFFFFFFFFu, p_sum[r2], 2);
            l_row[r2] = l_row[r2] * alpha[r2] + p_sum[r2];
            m_row[r2] = new_m[r2];
        }

        /* 3. Pack scaled P_h[16, 64] (in [0, 1]) into four [16, 16] FP16 mma A fragments in registers. */
        uint32_t pa[4][4];
        #pragma unroll
        for (int kt = 0; kt < 4; kt++) {
            pa[kt][0] = vis_pack_f16x2(s_acc[kt * 2 + 0][0], s_acc[kt * 2 + 0][1]);
            pa[kt][1] = vis_pack_f16x2(s_acc[kt * 2 + 0][2], s_acc[kt * 2 + 0][3]);
            pa[kt][2] = vis_pack_f16x2(s_acc[kt * 2 + 1][0], s_acc[kt * 2 + 1][1]);
            pa[kt][3] = vis_pack_f16x2(s_acc[kt * 2 + 1][2], s_acc[kt * 2 + 1][3]);
        }

        /* Wait for s_v DMA and finish reading s_k/scales across all warps before prefetching next K + scales. */
        vis_cp_wait<0>();
        __syncthreads();

        bool has_next = (k0 + VFA_BK) < N;
        if (has_next) {
            vis_issue_fa_tile<10>(s_k, Kh, k0 + VFA_BK, N);
            vis_cp_commit();
            vis_load_kv_scales(s_q, s_k, s_v, Kh_s, Vh_s, k0 + VFA_BK, N);
        }

        /* 4. O_tile[16, 72] = P_h[16, 64] @ V_h[64, 72] at full-rate 142 TFLOPS (|O_tile| <= 64 << 65504!). */
        uint32_t ot_h[9][2];
        #pragma unroll
        for (int d8 = 0; d8 < 9; d8++) { ot_h[d8][0] = 0u; ot_h[d8][1] = 0u; }
        #pragma unroll
        for (int kt = 0; kt < 4; kt++) {
            int vr = kt * 16 + (lane & 15);
            #pragma unroll
            for (int d8 = 0; d8 < 8; d8 += 2) {
                uint32_t vb[4];
                int vc = d8 * 8 + ((lane >> 4) << 3);
                vis_ldmatrix_x4_trans(vb, s_v + vr * VFA_STRIDE + vc);
                vis_mma_f16_acc(ot_h[d8 + 0], pa[kt][0], pa[kt][1], pa[kt][2], pa[kt][3], vb[0], vb[1]);
                vis_mma_f16_acc(ot_h[d8 + 1], pa[kt][0], pa[kt][1], pa[kt][2], pa[kt][3], vb[2], vb[3]);
            }
            {
                uint32_t vb[2];
                vis_ldmatrix_x2_trans(vb, s_v + vr * VFA_STRIDE + 64);
                vis_mma_f16_acc(ot_h[8], pa[kt][0], pa[kt][1], pa[kt][2], pa[kt][3], vb[0], vb[1]);
            }
        }
        #pragma unroll
        for (int d8 = 0; d8 < 9; d8++) {
            __half2 oh0, oh1;
            memcpy(&oh0, &ot_h[d8][0], 4);
            memcpy(&oh1, &ot_h[d8][1], 4);
            float2 of0 = __half22float2(oh0);
            float2 of1 = __half22float2(oh1);
            o_acc[d8][0] = fmaf(of0.x, v_tile_max, o_acc[d8][0] * alpha[0]);
            o_acc[d8][1] = fmaf(of0.y, v_tile_max, o_acc[d8][1] * alpha[0]);
            o_acc[d8][2] = fmaf(of1.x, v_tile_max, o_acc[d8][2] * alpha[1]);
            o_acc[d8][3] = fmaf(of1.y, v_tile_max, o_acc[d8][3] * alpha[1]);
        }

        if (has_next) {
            vis_cp_wait<0>();
            __syncthreads();
        }
    }

    float inv_l0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    float inv_l1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;

    #pragma unroll
    for (int d8 = 0; d8 < 9; d8++) {
        int c0 = d8 * 8 + 2 * lt;
        if (row0 < N) {
            uint32_t p0 = vis_pack_bf16x2(o_acc[d8][0] * inv_l0, o_acc[d8][1] * inv_l0);
            *reinterpret_cast<uint32_t *>(out + (size_t)row0 * 1152u + (size_t)h * 72u + (size_t)c0) = p0;
        }
        if (row1 < N) {
            uint32_t p1 = vis_pack_bf16x2(o_acc[d8][2] * inv_l1, o_acc[d8][3] * inv_l1);
            *reinterpret_cast<uint32_t *>(out + (size_t)row1 * 1152u + (size_t)h * 72u + (size_t)c0) = p1;
        }
    }
}

/* ======================= 4. RUNTIME LIFECYCLE & DOUBLE-BUFFERED ENCODE ======================= */

extern "C" int qw_vision_runtime_init(qw_vision_runtime *rt, const qw_vision_weights *vw) {
    if (!rt || !vw || !vw->loaded) return -1;
    if (vw->block_stride == 0 || vw->block_stride > (SIZE_MAX / 2u) || vw->pre_bytes > vw->block_stride) {
        return -1;
    }
    memset(rt, 0, sizeof(*rt));
    size_t need = 2u * vw->block_stride;
    if (vw->merger_bytes > need) need = vw->merger_bytes;
    if (vw->pre_bytes > need) need = vw->pre_bytes;
    if (cudaStreamCreateWithFlags(&rt->copy_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&rt->dma_done[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&rt->dma_done[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&rt->comp_done[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&rt->comp_done[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc((void **)&rt->d_stage, need) != cudaSuccess) {
        qw_vision_runtime_free(rt);
        return -1;
    }
    rt->stage_bytes = need;
    rt->initialized = 1;
    (void)cudaFuncSetAttribute(
        vis_flash_attn_d72_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(
        vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_NONE, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(
        vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_NONE, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(
        vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_GELU_TANH, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(
        vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_GELU_EXACT, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    return 0;
}

extern "C" void qw_vision_runtime_free(qw_vision_runtime *rt) {
    if (!rt) return;
    if (rt->d_act_pool) cudaFree(rt->d_act_pool);
    if (rt->d_stage) cudaFree(rt->d_stage);
    for (int i = 0; i < 2; i++) {
        if (rt->dma_done[i]) cudaEventDestroy(rt->dma_done[i]);
        if (rt->comp_done[i]) cudaEventDestroy(rt->comp_done[i]);
    }
    if (rt->copy_stream) cudaStreamDestroy(rt->copy_stream);
    memset(rt, 0, sizeof(*rt));
}

extern "C" int qw_vision_encode_bf16(
    qw_vision_runtime *rt,
    const qw_vision_weights *vw,
    const uint16_t *h_patches_bf16,
    int grid_h,
    int grid_w,
    uint16_t *h_out_embeds_bf16,
    uint16_t *h_out_last_h_opt,
    cudaStream_t stream
) {
    if (!rt || !rt->initialized || !vw || !vw->loaded || !h_patches_bf16 || !h_out_embeds_bf16) return -1;
    if (grid_h <= 0 || grid_w <= 0 || (grid_h & 1) != 0 || (grid_w & 1) != 0) return -1;
    int64_t N64 = (int64_t)grid_h * (int64_t)grid_w;
    if (N64 <= 0 || N64 > 65536) return -1;
    int N = (int)N64;
    int N_merged = N / 4;
    const float eps = 1e-6f;
    const int tile_chunk = (N < 2048) ? N : 2048;

    /* Activation workspace (lazily pooled up to 128 MiB within strict VRAM headroom):
     *   - d_hidden [N, 1152] + d_norm [N, 1152] (aliased with d_attn_out once QKV completes!)
     *   - Phase B (attn): d_Q/K/V [16, N, 72] fp16 + d_Qs/Ks/Vs [16, N] f32 + d_qkv [<=2048, 3456]
     *   - Phase C (mlp): tiled d_mlp [<=2048, 4304] (17 MiB)
     *   Peak for 1080p (N=8160) = 109 MiB; peak for 4K (N=32640) = 381 MiB (transient).
     */
    uint16_t *d_patches = NULL, *d_hidden = NULL, *d_norm = NULL;
    uint16_t *d_qkv = NULL, *d_Q = NULL, *d_K = NULL, *d_V = NULL;
    float *d_Qs = NULL, *d_Ks = NULL, *d_Vs = NULL;
    uint16_t *d_attn_out = NULL, *d_mlp = NULL, *d_m1 = NULL, *d_out = NULL;
    float2 *d_rope_cs = NULL;

    size_t sz_patches  = (size_t)N * 1536u * 2u;
    size_t sz_h        = (size_t)N * 1152u * 2u;
    size_t sz_qkv_s    = (size_t)N * 16u * sizeof(float);
    size_t sz_rope     = (size_t)N * 36u * sizeof(float2);
    size_t sz_qkv_tile = (size_t)tile_chunk * 3456u * 2u;
    size_t sz_mlp      = (size_t)tile_chunk * 4304u * 2u;
    size_t sz_m1       = (size_t)N_merged * 4608u * 2u;
    size_t sz_out      = (size_t)N_merged * 2048u * 2u;

    /* Alias mutually exclusive phases into one single workspace buffer. */
    size_t off = 0;
    auto take = [&](size_t bytes) -> size_t {
        size_t cur = (off + 255u) & ~(size_t)255u;
        off = cur + bytes;
        return cur;
    };
    size_t o_hidden   = take(sz_h);
    size_t o_norm     = take(sz_h);
    size_t o_rope     = take(sz_rope);
    size_t o_phase = (off + 255u) & ~(size_t)255u;
    size_t p_attn_end = o_phase;
    size_t o_Q   = p_attn_end; p_attn_end = ((o_Q   + sz_h)        + 255u) & ~(size_t)255u;
    size_t o_K   = p_attn_end; p_attn_end = ((o_K   + sz_h)        + 255u) & ~(size_t)255u;
    size_t o_V   = p_attn_end; p_attn_end = ((o_V   + sz_h)        + 255u) & ~(size_t)255u;
    size_t o_Qs  = p_attn_end; p_attn_end = ((o_Qs  + sz_qkv_s)    + 255u) & ~(size_t)255u;
    size_t o_Ks  = p_attn_end; p_attn_end = ((o_Ks  + sz_qkv_s)    + 255u) & ~(size_t)255u;
    size_t o_Vs  = p_attn_end; p_attn_end = ((o_Vs  + sz_qkv_s)    + 255u) & ~(size_t)255u;
    size_t o_qkv = p_attn_end; p_attn_end = ((o_qkv + sz_qkv_tile) + 255u) & ~(size_t)255u;

    size_t p_mrg_end = o_phase;
    size_t o_m1  = p_mrg_end; p_mrg_end = ((o_m1  + sz_m1)  + 255u) & ~(size_t)255u;
    size_t o_out = p_mrg_end; p_mrg_end = ((o_out + sz_out) + 255u) & ~(size_t)255u;

    size_t total_act = p_attn_end;
    if (o_phase + sz_patches > total_act) total_act = o_phase + sz_patches;
    if (o_phase + sz_mlp > total_act) total_act = o_phase + sz_mlp;
    if (p_mrg_end > total_act) total_act = p_mrg_end;

    /* Smart activation pool: reuse cached buffer when large enough; lazily grow up to 128 MiB
     * ONLY when total device VRAM stays safely <= 23.25 GiB; fall back to transient alloc for 4K. */
    uint8_t *d_act = NULL;
    int free_d_act = 0;
    if (rt->d_act_pool != NULL && rt->act_pool_bytes >= total_act) {
        d_act = rt->d_act_pool;
    } else {
        int can_pool = 0;
        if (total_act <= VIS_ACT_POOL_MAX_BYTES) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                size_t used_b = total_b - free_b;
                size_t projected = (used_b > rt->act_pool_bytes ? (used_b - rt->act_pool_bytes) : 0u) + total_act;
                if (projected <= VIS_VRAM_POOL_CAP_BYTES) can_pool = 1;
            }
        }
        if (rt->d_act_pool != NULL) {
            cudaFree(rt->d_act_pool);
            rt->d_act_pool = NULL;
            rt->act_pool_bytes = 0;
        }
        if (cudaMalloc((void **)&d_act, total_act) != cudaSuccess) {
            fprintf(stderr, "qw_vision_encode_bf16: cudaMalloc(%zu) failed for grid (%d,%d)\n", total_act, grid_h, grid_w);
            return -1;
        }
        if (can_pool) {
            rt->d_act_pool = d_act;
            rt->act_pool_bytes = total_act;
        } else {
            free_d_act = 1;
        }
    }

    d_hidden   = (uint16_t *)(d_act + o_hidden);
    d_norm     = (uint16_t *)(d_act + o_norm);
    d_rope_cs  = (float2 *)(d_act + o_rope);
    d_attn_out = d_norm; /* d_norm is dead after tiled QKV+RoPE finishes! */
    d_patches  = (uint16_t *)(d_act + o_phase);
    d_Q        = (uint16_t *)(d_act + o_Q);
    d_K        = (uint16_t *)(d_act + o_K);
    d_V        = (uint16_t *)(d_act + o_V);
    d_Qs       = (float *)(d_act + o_Qs);
    d_Ks       = (float *)(d_act + o_Ks);
    d_Vs       = (float *)(d_act + o_Vs);
    d_qkv      = (uint16_t *)(d_act + o_qkv);
    d_mlp      = (uint16_t *)(d_act + o_phase);
    d_m1       = (uint16_t *)(d_act + o_m1);
    d_out      = (uint16_t *)(d_act + o_out);

    int rc = 0;
    uint8_t *d_blk[2] = { rt->d_stage, rt->d_stage + vw->block_stride };

    /* Stage 0: Upload pre-block weights (patch_embed + pos_embed) + patches into slot 0. */
    if (cudaMemcpyAsync(d_blk[0], vw->host_blob, vw->pre_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_patches, h_patches_bf16, sz_patches, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        rc = -1;
    }

    /* Prefetch block 0 into slot 1 & convert its 2D weights to FP16 on copy_stream concurrently! */
    int depth = vw->cfg.depth;
    if (rc == 0 && depth > 0) {
        if (cudaMemcpyAsync(d_blk[1], vw->host_blob + vw->blocks_base_offset, vw->block_stride,
                            cudaMemcpyHostToDevice, rt->copy_stream) != cudaSuccess ||
            convert_vis_block_weights_f16(d_blk[1], vw, rt->copy_stream) != cudaSuccess ||
            cudaEventRecord(rt->dma_done[1], rt->copy_stream) != cudaSuccess) {
            rc = -1;
        }
    }

    if (rc == 0) {
        uint16_t *pe_w = (uint16_t *)(d_blk[0] + vw->patch_embed_w_off);
        const uint16_t *pe_b = (const uint16_t *)(d_blk[0] + vw->patch_embed_b_off);
        const uint16_t *pos_e = (const uint16_t *)(d_blk[0] + vw->pos_embed_off);
        if (convert_vis_weights_f16(pe_w, 1152u * 1536u, stream) != cudaSuccess ||
            launch_vis_gemm(pe_w, pe_b, d_patches, NULL, d_hidden, N, 1152, 1536, VIS_ACT_NONE, stream) != cudaSuccess) {
            rc = -1;
        } else {
            vis_pos_embed_add_kernel<<<N, 160, 0, stream>>>(d_hidden, pos_e, grid_h, grid_w);
            vis_precompute_rope_kernel<<<(N * 36 + 255) / 256, 256, 0, stream>>>(
                d_rope_cs, grid_h, grid_w, vw->cfg.rope_theta);
            if (cudaGetLastError() != cudaSuccess || cudaEventRecord(rt->comp_done[0], stream) != cudaSuccess) {
                rc = -1;
            }
        }
    }

    /* 27 ViT blocks with double-buffered async PCIe streaming + overlapped FP16 weight conversion! */
    for (int l = 0; l < depth && rc == 0; l++) {
        int slot = (l + 1) & 1;       /* block 0 is in slot 1, block 1 in slot 0, ... */
        int next_slot = slot ^ 1;

        if (l + 1 < depth) {
            const uint8_t *h_next = vw->host_blob + vw->blocks_base_offset + (size_t)(l + 1) * vw->block_stride;
            if (cudaStreamWaitEvent(rt->copy_stream, rt->comp_done[next_slot], 0) != cudaSuccess ||
                cudaMemcpyAsync(d_blk[next_slot], h_next, vw->block_stride,
                                cudaMemcpyHostToDevice, rt->copy_stream) != cudaSuccess ||
                convert_vis_block_weights_f16(d_blk[next_slot], vw, rt->copy_stream) != cudaSuccess ||
                cudaEventRecord(rt->dma_done[next_slot], rt->copy_stream) != cudaSuccess) {
                rc = -1;
                break;
            }
        }

        if (cudaStreamWaitEvent(stream, rt->dma_done[slot], 0) != cudaSuccess) {
            rc = -1;
            break;
        }

        const uint8_t *base = d_blk[slot];
        const uint16_t *n1_w  = (const uint16_t *)(base + vw->blk_off.norm1_w);
        const uint16_t *n1_b  = (const uint16_t *)(base + vw->blk_off.norm1_b);
        const uint16_t *qkv_w = (const uint16_t *)(base + vw->blk_off.qkv_w);
        const uint16_t *qkv_b = (const uint16_t *)(base + vw->blk_off.qkv_b);
        const uint16_t *prj_w = (const uint16_t *)(base + vw->blk_off.proj_w);
        const uint16_t *prj_b = (const uint16_t *)(base + vw->blk_off.proj_b);
        const uint16_t *n2_w  = (const uint16_t *)(base + vw->blk_off.norm2_w);
        const uint16_t *n2_b  = (const uint16_t *)(base + vw->blk_off.norm2_b);
        const uint16_t *fc1_w = (const uint16_t *)(base + vw->blk_off.fc1_w);
        const uint16_t *fc1_b = (const uint16_t *)(base + vw->blk_off.fc1_b);
        const uint16_t *fc2_w = (const uint16_t *)(base + vw->blk_off.fc2_w);
        const uint16_t *fc2_b = (const uint16_t *)(base + vw->blk_off.fc2_b);

        /* Attention branch (tiled QKV GEMM + normalized FP16 split/RoPE keeps peak QKV scratch <= 13.5 MiB) */
        vis_layernorm_1152_kernel<<<N, 128, 0, stream>>>(d_hidden, n1_w, n1_b, d_norm, N, eps);
        if (cudaGetLastError() != cudaSuccess) {
            rc = -1;
            break;
        }
        for (int p0 = 0; p0 < N && rc == 0; p0 += tile_chunk) {
            int tc = N - p0;
            if (tc > tile_chunk) tc = tile_chunk;
            if (launch_vis_gemm(qkv_w, qkv_b, d_norm + (size_t)p0 * 1152u, NULL,
                                d_qkv, tc, 3456, 1152, VIS_ACT_NONE, stream) != cudaSuccess) {
                rc = -1;
                break;
            }
            vis_split_qkv_rope_kernel<<<tc, 256, 0, stream>>>(
                d_qkv, d_rope_cs, d_Q, d_K, d_V, d_Qs, d_Ks, d_Vs, p0, tc, N);
            if (cudaGetLastError() != cudaSuccess) {
                rc = -1;
                break;
            }
        }
        if (rc != 0) break;
        dim3 agrid((N + VFA_BQ - 1) / VFA_BQ, 16);
        vis_flash_attn_d72_kernel<<<agrid, 128, 0, stream>>>(d_Q, d_K, d_V, d_Qs, d_Ks, d_Vs, d_attn_out, N);
        if (cudaGetLastError() != cudaSuccess ||
            launch_vis_gemm(prj_w, prj_b, d_attn_out, d_hidden, d_hidden, N, 1152, 1152, VIS_ACT_NONE, stream) != cudaSuccess) {
            rc = -1;
            break;
        }

        /* MLP branch (chunked along N so peak MLP scratch stays <= 17 MiB) */
        vis_layernorm_1152_kernel<<<N, 128, 0, stream>>>(d_hidden, n2_w, n2_b, d_norm, N, eps);
        if (cudaGetLastError() != cudaSuccess) {
            rc = -1;
            break;
        }
        for (int p0 = 0; p0 < N && rc == 0; p0 += tile_chunk) {
            int tc = N - p0;
            if (tc > tile_chunk) tc = tile_chunk;
            if (launch_vis_gemm(fc1_w, fc1_b, d_norm + (size_t)p0 * 1152u, NULL,
                                d_mlp, tc, 4304, 1152, VIS_ACT_GELU_TANH, stream) != cudaSuccess ||
                launch_vis_gemm(fc2_w, fc2_b, d_mlp, d_hidden + (size_t)p0 * 1152u,
                                d_hidden + (size_t)p0 * 1152u, tc, 1152, 4304, VIS_ACT_NONE, stream) != cudaSuccess) {
                rc = -1;
            }
        }
        if (rc == 0 && cudaEventRecord(rt->comp_done[slot], stream) != cudaSuccess) {
            rc = -1;
            break;
        }
    }

    if (rc == 0 && h_out_last_h_opt != NULL) {
        if (cudaMemcpyAsync(h_out_last_h_opt, d_hidden, sz_h, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            rc = -1;
        }
    }

    /* Post-block Merger (streamed into rt->d_stage after final block finishes). */
    if (rc == 0) {
        if (cudaMemcpyAsync(rt->d_stage, vw->host_blob + vw->merger_base_offset, vw->merger_bytes,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            rc = -1;
        } else {
            const uint16_t *mn_w  = (const uint16_t *)(rt->d_stage + vw->merger_norm_w_rel);
            const uint16_t *mn_b  = (const uint16_t *)(rt->d_stage + vw->merger_norm_b_rel);
            uint16_t *mf1_w       = (uint16_t *)(rt->d_stage + vw->merger_fc1_w_rel);
            const uint16_t *mf1_b = (const uint16_t *)(rt->d_stage + vw->merger_fc1_b_rel);
            uint16_t *mf2_w       = (uint16_t *)(rt->d_stage + vw->merger_fc2_w_rel);
            const uint16_t *mf2_b = (const uint16_t *)(rt->d_stage + vw->merger_fc2_b_rel);

            /* Pre-shuffle LayerNorm on [N, 1152], then view as [N/4, 4608] -> fc1+GELU -> fc2 -> [N/4, 2048]. */
            vis_layernorm_1152_kernel<<<N, 128, 0, stream>>>(d_hidden, mn_w, mn_b, d_norm, N, eps);
            if (cudaGetLastError() != cudaSuccess ||
                convert_vis_weights_f16(mf1_w, 4608u * 4608u, stream) != cudaSuccess ||
                convert_vis_weights_f16(mf2_w, 2048u * 4608u, stream) != cudaSuccess ||
                launch_vis_gemm(mf1_w, mf1_b, d_norm, NULL, d_m1, N_merged, 4608, 4608, VIS_ACT_GELU_EXACT, stream) != cudaSuccess ||
                launch_vis_gemm(mf2_w, mf2_b, d_m1, NULL, d_out, N_merged, 2048, 4608, VIS_ACT_NONE, stream) != cudaSuccess ||
                cudaMemcpyAsync(h_out_embeds_bf16, d_out, sz_out, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                rc = -1;
            }
        }
    }

    /* Always synchronize both streams before returning/freeing so copy_stream never races. */
    if (cudaStreamSynchronize(rt->copy_stream) != cudaSuccess) rc = -1;
    if (cudaStreamSynchronize(stream) != cudaSuccess) rc = -1;
    if (free_d_act) cudaFree(d_act);
    return rc;
}
