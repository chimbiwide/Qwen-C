#include "gemm_internal.cuh"

#include <atomic>
#include <stdlib.h>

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
    float f0 = qw_bf16_lo(v.x);
    float f1 = qw_bf16_hi(v.x);
    float f2 = qw_bf16_lo(v.y);
    float f3 = qw_bf16_hi(v.y);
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
                    amax = fmaxf(amax, fabsf(qw_bf16_lo(u[j])));
                    amax = fmaxf(amax, fabsf(qw_bf16_hi(u[j])));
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
                    qw_bf16_lo(a.x) * inv_s, qw_bf16_hi(a.x) * inv_s,
                    qw_bf16_lo(a.y) * inv_s, qw_bf16_hi(a.y) * inv_s);
                uint32_t w1 = tc_pack4_s8(
                    qw_bf16_lo(a.z) * inv_s, qw_bf16_hi(a.z) * inv_s,
                    qw_bf16_lo(a.w) * inv_s, qw_bf16_hi(a.w) * inv_s);
                uint32_t w2 = tc_pack4_s8(
                    qw_bf16_lo(b.x) * inv_s, qw_bf16_hi(b.x) * inv_s,
                    qw_bf16_lo(b.y) * inv_s, qw_bf16_hi(b.y) * inv_s);
                uint32_t w3 = tc_pack4_s8(
                    qw_bf16_lo(b.z) * inv_s, qw_bf16_hi(b.z) * inv_s,
                    qw_bf16_lo(b.w) * inv_s, qw_bf16_hi(b.w) * inv_s);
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

int qw_tc_use_w8a8_env(void) {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char *env = getenv("QWEN_GEMM_W8A8");
        v = (env != NULL) ? atoi(env) : 1;
        cached.store(v, std::memory_order_relaxed);
    }
    return v;
}

static void tc_configure_preq64_carveout_once(int dev) {
    uint64_t dev_bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
    if (dev_bit == 0ULL || (g_i8_preq64_carveout_mask.load(std::memory_order_acquire) & dev_bit) == 0ULL) {
        cudaFuncSetAttribute(gemm_i8_tc_preq_64x64x128_kernel<1>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gemm_i8_tc_preq_64x64x128_kernel<4>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (dev_bit != 0ULL) g_i8_preq64_carveout_mask.fetch_or(dev_bit, std::memory_order_release);
    }
}

cudaError_t qw_tc_launch_i8_otf_64x128x128(
    const int8_t *W_q, const float *W_s, const uint16_t *X, uint16_t *Y,
    int T, int M, int K, cudaStream_t stream
) {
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

cudaError_t qw_tc_launch_i8_preq_64x64x128_splitk4(
    const int8_t *W_q, const float *W_s, const int8_t *X_q, const float *X_s, float *Y_part,
    int T, int M, int K, cudaStream_t stream
) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        tc_configure_preq64_carveout_once(dev);
    }
    dim3 md_grid((T + 63) / 64, (M + 63) / 64, 4);
    gemm_i8_tc_preq_64x64x128_kernel<4><<<md_grid, 128, 0, stream>>>(
        W_q, W_s, X_q, X_s, NULL, Y_part, T, M, K);
    return cudaGetLastError();
}

/* ======================= C EXPORTS ======================= */

extern "C" int qw_gemm_i8_tc_use_w8a8(void) {
    return qw_tc_use_w8a8_env() != 0;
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
        tc_configure_preq64_carveout_once(dev);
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
