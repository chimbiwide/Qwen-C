#include "gdn_wy.h"
#include "common.cuh"
#include "prefill_ops.h"

#include <atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>

#define WY_C QW_GDN_WY_CHUNK /* 64 */

__device__ __forceinline__ uint16_t wy_f32_to_f16(float f) {
    float c = fmaxf(-65500.0f, fminf(65500.0f, f));
    return __half_as_ushort(__float2half_rn(c));
}

__device__ __forceinline__ float wy_f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float wy_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void wy_mma_f16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void wy_ldm_x4(uint32_t r[4], const void *p) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void wy_ldm_x4_t(uint32_t r[4], const void *p) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void wy_cp16(void *smem, const void *gmem) {
    unsigned dst = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem));
}

__device__ __forceinline__ void wy_cp_commit(void) {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void wy_cp_wait(void) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

/* Bank-conflict-free XOR swizzles for sm_86 shared memory (ldmatrix.x4 & float4 safe). */
__device__ __forceinline__ int wy_swiz64_bf16(int row, int col) {
    int c8 = col >> 3;
    return (row << 6) + (((c8 ^ (row & 7)) << 3) | (col & 7));
}

__device__ __forceinline__ int wy_swiz128_bf16(int row, int col) {
    int c8 = col >> 3;
    return (row << 7) + (((c8 ^ (row & 7)) << 3) | (col & 7));
}

__device__ __forceinline__ int wy_swiz64_f32(int row, int col) {
    return (row << 6) + (col ^ ((row & 7) << 2));
}

static size_t align256(size_t n) {
    return (n + (size_t)255u) & ~(size_t)255u;
}

extern "C" size_t qw_gdn_wy_workspace_bytes(int max_T) {
    if (max_T <= 0) return 0;
    if (max_T > QW_GDN_WY_MAX_BATCH) max_T = QW_GDN_WY_MAX_BATCH;
    size_t nc = (size_t)((max_T + WY_C - 1) / WY_C);
    size_t mat128 = align256(nc * 32u * 64u * 128u * sizeof(uint16_t));
    size_t mat64  = align256(nc * 32u * 64u * 64u  * sizeof(uint16_t));
    size_t cdec   = align256(nc * 32u * sizeof(float));
    return 4u * mat128 + mat64 + cdec;
}

/* Vectorized 2D parallel causal conv1d (kernel=4, 4 channels/thread uint2, 32 tokens/CTA) + SiLU. */
__global__ void gdn_conv1d_2d_fast_kernel(
    const uint16_t * __restrict__ qkv_in,
    const uint16_t * __restrict__ conv_w,
    const uint16_t * __restrict__ conv_state,
    uint16_t * __restrict__ qkv_out,
    int T
) {
    int c4 = blockIdx.x * blockDim.x + threadIdx.x; /* 0..2047 -> 4 contiguous channels */
    int t0 = blockIdx.y * 32;
    if (c4 >= 2048 || t0 >= T) return;

    int c0 = c4 << 2;
    float w0[4], w1[4], w2[4], w3[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        uint2 wv = *(const uint2 *)(conv_w + (size_t)(c0 + j) * 4u);
        w0[j] = __uint_as_float(wv.x << 16);
        w1[j] = __uint_as_float(wv.x & 0xFFFF0000u);
        w2[j] = __uint_as_float(wv.y << 16);
        w3[j] = __uint_as_float(wv.y & 0xFFFF0000u);
    }

    uint16_t s0[4], s1[4], s2[4];
    if (t0 == 0) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint16_t *st = conv_state + (size_t)(c0 + j) * 3u;
            s0[j] = st[0];
            s1[j] = st[1];
            s2[j] = st[2];
        }
    } else {
        uint2 v0 = ((const uint2 *)(qkv_in + (size_t)(t0 - 3) * 8192u))[c4];
        uint2 v1 = ((const uint2 *)(qkv_in + (size_t)(t0 - 2) * 8192u))[c4];
        uint2 v2 = ((const uint2 *)(qkv_in + (size_t)(t0 - 1) * 8192u))[c4];
        s0[0] = (uint16_t)(v0.x & 0xFFFFu); s0[1] = (uint16_t)(v0.x >> 16);
        s0[2] = (uint16_t)(v0.y & 0xFFFFu); s0[3] = (uint16_t)(v0.y >> 16);
        s1[0] = (uint16_t)(v1.x & 0xFFFFu); s1[1] = (uint16_t)(v1.x >> 16);
        s1[2] = (uint16_t)(v1.y & 0xFFFFu); s1[3] = (uint16_t)(v1.y >> 16);
        s2[0] = (uint16_t)(v2.x & 0xFFFFu); s2[1] = (uint16_t)(v2.x >> 16);
        s2[2] = (uint16_t)(v2.y & 0xFFFFu); s2[3] = (uint16_t)(v2.y >> 16);
    }

    int t_end = t0 + 32;
    if (t_end > T) t_end = T;
    for (int t = t0; t < t_end; t++) {
        uint2 xv = ((const uint2 *)(qkv_in + (size_t)t * 8192u))[c4];
        uint16_t x[4] = {
            (uint16_t)(xv.x & 0xFFFFu), (uint16_t)(xv.x >> 16),
            (uint16_t)(xv.y & 0xFFFFu), (uint16_t)(xv.y >> 16)
        };
        uint16_t o[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float acc = fmaf(w0[j], qw_bf16_to_f32(s0[j]),
                        fmaf(w1[j], qw_bf16_to_f32(s1[j]),
                        fmaf(w2[j], qw_bf16_to_f32(s2[j]), w3[j] * qw_bf16_to_f32(x[j]))));
            s0[j] = s1[j];
            s1[j] = s2[j];
            s2[j] = x[j];
            o[j] = bf16_silu(qw_f32_to_bf16(acc));
        }
        ((uint2 *)(qkv_out + (size_t)t * 8192u))[c4] = make_uint2(
            (uint32_t)o[0] | ((uint32_t)o[1] << 16),
            (uint32_t)o[2] | ((uint32_t)o[3] << 16)
        );
    }
}

__global__ void gdn_conv1d_state_update_kernel(
    const uint16_t * __restrict__ qkv_in,
    uint16_t * __restrict__ conv_state,
    int T
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    uint16_t *st = conv_state + (size_t)c * 3u;
    uint16_t old1 = st[1], old2 = st[2];
    uint16_t n0, n1, n2;
    if (T >= 3) {
        n0 = qkv_in[(size_t)(T - 3) * 8192u + (size_t)c];
        n1 = qkv_in[(size_t)(T - 2) * 8192u + (size_t)c];
        n2 = qkv_in[(size_t)(T - 1) * 8192u + (size_t)c];
    } else if (T == 2) {
        n0 = old2;
        n1 = qkv_in[0u * 8192u + (size_t)c];
        n2 = qkv_in[1u * 8192u + (size_t)c];
    } else {
        n0 = old1;
        n1 = old2;
        n2 = qkv_in[0u * 8192u + (size_t)c];
    }
    st[0] = n0;
    st[1] = n1;
    st[2] = n2;
}

extern "C" cudaError_t qw_gdn_conv1d_chunk_fast(
    const uint16_t *qkv_in, const uint16_t *conv_w, uint16_t *conv_state, uint16_t *qkv_out,
    int T, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    dim3 grid(2048 / 256, (T + 31) / 32);
    gdn_conv1d_2d_fast_kernel<<<grid, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, T);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    gdn_conv1d_state_update_kernel<<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_state, T);
    return cudaGetLastError();
}

/*
 * Kernel 1: Intra-chunk WY preparation & block-triangular FP32 inversion on BF16 Tensor Cores.
 *   Grid = (num_chunks, 32), Block = 256 (8 warps), Dynamic smem = 49,664 B (2 CTAs/SM).
 *   Computes Q_norm, K_norm, M_qk, L in one pass, inverts two 32x32 diagonal blocks in parallel
 *   with zero __syncthreads() + Schur complement, then emits BF16 W & U via ldmatrix.x4.trans + MMA.
 */
__global__ void __launch_bounds__(256, 2) gdn_wy_prep_bf16_kernel(
    const uint16_t * __restrict__ qkv_conv,
    const uint16_t * __restrict__ b_in,
    const uint16_t * __restrict__ a_in,
    const uint16_t * __restrict__ a_log,
    const uint16_t * __restrict__ dt_bias,
    int T,
    int num_chunks,
    uint16_t * __restrict__ q_dec_out,
    uint16_t * __restrict__ k_dec_out,
    uint16_t * __restrict__ w_out,
    uint16_t * __restrict__ u_out,
    uint16_t * __restrict__ m_qk_out,
    float * __restrict__ c_dec_out
) {
    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t *s_K    = (uint16_t *)(smem);          /* 64*128 bf16 = 16 KB */
    uint16_t *s_Q    = s_K + 64 * 128;              /* 64*128 bf16 = 16 KB */
    float    *s_A    = (float *)(s_Q + 64 * 128);   /* 64*64  f32  = 16 KB */
    float    *s_beta = s_A + 64 * 64;               /* 64 f32 */
    float    *s_gcum = s_beta + 64;                 /* 64 f32 */

    int c = blockIdx.x;
    int vh = blockIdx.y;
    if (c >= num_chunks || vh >= 32) return;

    int kh = vh >> 1;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int lt = lane & 3;
    int t_base = c * WY_C;
    size_t ch_idx = (size_t)c * 32u + (size_t)vh;

    uint16_t *q_dec_c = q_dec_out + ch_idx * (64u * 128u);
    uint16_t *k_dec_c = k_dec_out + ch_idx * (64u * 128u);
    uint16_t *w_c     = w_out     + ch_idx * (64u * 128u);
    uint16_t *u_c     = u_out     + ch_idx * (64u * 128u);
    uint16_t *m_qk_c  = m_qk_out  + ch_idx * (64u * 64u);

    /* 1. Hoist a_log/dt_bias + compute beta & parallel 2-warp inclusive prefix sum for g_cum. */
    if (tid < WY_C) {
        float alog_exp = (lane == 0) ? expf(qw_bf16_to_f32(a_log[vh])) : 0.0f;
        float dt_b     = (lane == 0) ? qw_bf16_to_f32(dt_bias[vh]) : 0.0f;
        alog_exp = __shfl_sync(0xFFFFFFFFu, alog_exp, 0);
        dt_b     = __shfl_sync(0xFFFFFFFFu, dt_b, 0);
        int tok = t_base + tid;
        float g_val = 0.0f;
        if (tok < T) {
            s_beta[tid] = qw_bf16_to_f32(bf16_sigmoid(b_in[(size_t)tok * 32u + (size_t)vh]));
            float apd = qw_bf16_to_f32(a_in[(size_t)tok * 32u + (size_t)vh]) + dt_b;
            float sp = (apd > 20.0f) ? apd : log1pf(expf(apd));
            g_val = -alog_exp * sp;
        } else {
            s_beta[tid] = 0.0f;
        }
        /* Hillis-Steele inclusive warp scan across 32 lanes (2 warps cover 0..31 and 32..63). */
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float prev = __shfl_up_sync(0xFFFFFFFFu, g_val, off);
            if (lane >= off) g_val += prev;
        }
        s_gcum[tid] = g_val;
    }
    __syncthreads();
    if (warp == 1) {
        float g_val = s_gcum[tid] + s_gcum[31];
        s_gcum[tid] = g_val;
        if (lane == 31) c_dec_out[ch_idx] = expf(g_val);
    }
    __syncthreads();
    float g_last = s_gcum[WY_C - 1];
    const float q_head_scale = rsqrtf(128.0f);

    /* 2. Vectorized load & L2-normalize K and Q into s_K / s_Q and write decayed k_dec / q_dec. */
    for (int r = warp; r < WY_C; r += 8) {
        int tok = t_base + r;
        float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float k_sq = 0.0f, q_sq = 0.0f;
        if (tok < T) {
            uint2 kv2 = ((const uint2 *)(qkv_conv + (size_t)tok * 8192u + 2048u + (size_t)kh * 128u))[lane];
            uint2 qv2 = ((const uint2 *)(qkv_conv + (size_t)tok * 8192u + (size_t)kh * 128u))[lane];
            kv[0] = __uint_as_float(kv2.x << 16); kv[1] = __uint_as_float(kv2.x & 0xFFFF0000u);
            kv[2] = __uint_as_float(kv2.y << 16); kv[3] = __uint_as_float(kv2.y & 0xFFFF0000u);
            qv[0] = __uint_as_float(qv2.x << 16); qv[1] = __uint_as_float(qv2.x & 0xFFFF0000u);
            qv[2] = __uint_as_float(qv2.y << 16); qv[3] = __uint_as_float(qv2.y & 0xFFFF0000u);
            k_sq = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
            q_sq = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3];
        }
        k_sq = wy_warp_sum(k_sq);
        q_sq = wy_warp_sum(q_sq);
        float kinv = (tok < T) ? rsqrtf(k_sq + 1e-6f) : 0.0f;
        float qinv = (tok < T) ? (rsqrtf(q_sq + 1e-6f) * q_head_scale) : 0.0f;
        float ksc = (tok < T) ? (expf(g_last - s_gcum[r]) * 1024.0f) : 0.0f;
        float qsc = (tok < T) ? (expf(s_gcum[r]) * 1024.0f) : 0.0f;

        int dst_off = wy_swiz128_bf16(r, lane * 4);
        uint16_t kb[4], qb[4], kd[4], qd[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float kn = kv[j] * kinv;
            float qn = qv[j] * qinv;
            kb[j] = wy_f32_to_f16(kn);
            qb[j] = wy_f32_to_f16(qn);
            kd[j] = wy_f32_to_f16(kn * ksc);
            qd[j] = wy_f32_to_f16(qn * qsc);
        }
        *(uint2 *)(s_K + dst_off) = make_uint2((uint32_t)kb[0] | ((uint32_t)kb[1] << 16),
                                               (uint32_t)kb[2] | ((uint32_t)kb[3] << 16));
        *(uint2 *)(s_Q + dst_off) = make_uint2((uint32_t)qb[0] | ((uint32_t)qb[1] << 16),
                                               (uint32_t)qb[2] | ((uint32_t)qb[3] << 16));
        ((uint2 *)(k_dec_c + (size_t)r * 128u))[lane] = make_uint2((uint32_t)kd[0] | ((uint32_t)kd[1] << 16),
                                                                   (uint32_t)kd[2] | ((uint32_t)kd[3] << 16));
        ((uint2 *)(q_dec_c + (size_t)r * 128u))[lane] = make_uint2((uint32_t)qd[0] | ((uint32_t)qd[1] << 16),
                                                                   (uint32_t)qd[2] | ((uint32_t)qd[3] << 16));
    }
    __syncthreads();

    /* 3. Compute M_qk and strict-lower L in one BF16 Tensor Core pass (sharing B = s_K!). */
    {
        int wt = (warp >> 1) * 16;
        int wn = (warp & 1) * 32;
        float qk[4][4] = {{0.0f}};
        float kk[4][4] = {{0.0f}};
        int a_r = wt + (lane & 15);
        int a_c8 = lane >> 4;
        int b_r0 = wn + (lane >> 4) * 8 + (lane & 7);
        int b_r1 = b_r0 + 16;
        int b_c8 = (lane >> 3) & 1;

        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t aq[4], ak[4], b0[4], b1[4];
            wy_ldm_x4(aq, s_Q + wy_swiz128_bf16(a_r, k0 + (a_c8 << 3)));
            wy_ldm_x4(ak, s_K + wy_swiz128_bf16(a_r, k0 + (a_c8 << 3)));
            wy_ldm_x4(b0, s_K + wy_swiz128_bf16(b_r0, k0 + (b_c8 << 3)));
            wy_ldm_x4(b1, s_K + wy_swiz128_bf16(b_r1, k0 + (b_c8 << 3)));
            wy_mma_f16(qk[0], aq[0], aq[1], aq[2], aq[3], b0[0], b0[1]);
            wy_mma_f16(qk[1], aq[0], aq[1], aq[2], aq[3], b0[2], b0[3]);
            wy_mma_f16(qk[2], aq[0], aq[1], aq[2], aq[3], b1[0], b1[1]);
            wy_mma_f16(qk[3], aq[0], aq[1], aq[2], aq[3], b1[2], b1[3]);
            wy_mma_f16(kk[0], ak[0], ak[1], ak[2], ak[3], b0[0], b0[1]);
            wy_mma_f16(kk[1], ak[0], ak[1], ak[2], ak[3], b0[2], b0[3]);
            wy_mma_f16(kk[2], ak[0], ak[1], ak[2], ak[3], b1[0], b1[1]);
            wy_mma_f16(kk[3], ak[0], ak[1], ak[2], ak[3], b1[2], b1[3]);
        }
        int ri0 = wt + g;
        int ri1 = ri0 + 8;
        float g_r0 = s_gcum[ri0], g_r1 = s_gcum[ri1];
        float b_r0_val = s_beta[ri0], b_r1_val = s_beta[ri1];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int cj0 = wn + j * 8 + 2 * lt;
            int cj1 = cj0 + 1;
            float g_c0 = s_gcum[cj0], g_c1 = s_gcum[cj1];

            float d00 = (ri0 >= cj0) ? expf(g_r0 - g_c0) : 0.0f;
            float d01 = (ri0 >= cj1) ? expf(g_r0 - g_c1) : 0.0f;
            uint16_t m00 = wy_f32_to_f16((ri0 >= cj0) ? (qk[j][0] * d00 * 1024.0f) : 0.0f);
            uint16_t m01 = wy_f32_to_f16((ri0 >= cj1) ? (qk[j][1] * d01 * 1024.0f) : 0.0f);
            *(uint32_t *)(m_qk_c + (size_t)ri0 * 64u + (size_t)cj0) = (uint32_t)m00 | ((uint32_t)m01 << 16);
            s_A[wy_swiz64_f32(ri0, cj0)] = (ri0 == cj0) ? 1.0f : ((ri0 > cj0) ? (kk[j][0] * b_r0_val * d00) : 0.0f);
            s_A[wy_swiz64_f32(ri0, cj1)] = (ri0 == cj1) ? 1.0f : ((ri0 > cj1) ? (kk[j][1] * b_r0_val * d01) : 0.0f);

            float d10 = (ri1 >= cj0) ? expf(g_r1 - g_c0) : 0.0f;
            float d11 = (ri1 >= cj1) ? expf(g_r1 - g_c1) : 0.0f;
            uint16_t m10 = wy_f32_to_f16((ri1 >= cj0) ? (qk[j][2] * d10 * 1024.0f) : 0.0f);
            uint16_t m11 = wy_f32_to_f16((ri1 >= cj1) ? (qk[j][3] * d11 * 1024.0f) : 0.0f);
            *(uint32_t *)(m_qk_c + (size_t)ri1 * 64u + (size_t)cj0) = (uint32_t)m10 | ((uint32_t)m11 << 16);
            s_A[wy_swiz64_f32(ri1, cj0)] = (ri1 == cj0) ? 1.0f : ((ri1 > cj0) ? (kk[j][2] * b_r1_val * d10) : 0.0f);
            s_A[wy_swiz64_f32(ri1, cj1)] = (ri1 == cj1) ? 1.0f : ((ri1 > cj1) ? (kk[j][3] * b_r1_val * d11) : 0.0f);
        }
    }
    __syncthreads();

    /* 4. Exact FP32 block-triangular inversion: 2 warps invert 32x32 diagonal blocks in parallel
     *    (zero __syncthreads), followed by parallel Schur complement A_10 = -A_11^-1 * L_10 * A_00^-1. */
    if (warp < 2) {
        int base = warp * 32;
        for (int i = 1; i < 32; i++) {
            float l_ik = (lane < i) ? s_A[wy_swiz64_f32(base + i, base + lane)] : 0.0f;
            float sum = -l_ik;
            for (int k = 1; k < i; k++) {
                float lk = __shfl_sync(0xFFFFFFFFu, l_ik, k);
                if (lane < k) {
                    sum = fmaf(-lk, s_A[wy_swiz64_f32(base + k, base + lane)], sum);
                }
            }
            if (lane < i) s_A[wy_swiz64_f32(base + i, base + lane)] = sum;
            __syncwarp();
        }
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * 32; idx += 256) {
        int i = idx >> 5;
        int j = idx & 31;
        float sum = 0.0f;
        for (int k = j; k < 32; k++) {
            sum = fmaf(s_A[wy_swiz64_f32(32 + i, k)], s_A[wy_swiz64_f32(k, j)], sum);
        }
        s_A[wy_swiz64_f32(i, 32 + j)] = sum;
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * 32; idx += 256) {
        int i = idx >> 5;
        int j = idx & 31;
        float sum = 0.0f;
        for (int k = 0; k <= i; k++) {
            sum = fmaf(-s_A[wy_swiz64_f32(32 + i, 32 + k)], s_A[wy_swiz64_f32(k, 32 + j)], sum);
        }
        s_A[wy_swiz64_f32(32 + i, j)] = sum;
    }
    __syncthreads();

    /* Pack A_inv[64, 64] as FP16 into s_Q[0..64*64]. */
    for (int idx = tid; idx < 64 * 64; idx += 256) {
        int r = idx >> 6;
        int col = idx & 63;
        float val = (r >= col) ? s_A[wy_swiz64_f32(r, col)] : 0.0f;
        s_Q[wy_swiz64_bf16(r, col)] = wy_f32_to_f16(val);
    }

    /* 5. Scale s_K in-place to K_beta = K_norm * beta * exp(g_cum), then compute W = A_inv @ K_beta. */
    for (int r = warp; r < WY_C; r += 8) {
        float sc = s_beta[r] * expf(s_gcum[r]);
        int off = wy_swiz128_bf16(r, lane * 4);
        uint2 v = *(uint2 *)(s_K + off);
        uint16_t o[4] = {
            wy_f32_to_f16(wy_f16_to_f32((uint16_t)(v.x & 0xFFFFu)) * sc),
            wy_f32_to_f16(wy_f16_to_f32((uint16_t)(v.x >> 16)) * sc),
            wy_f32_to_f16(wy_f16_to_f32((uint16_t)(v.y & 0xFFFFu)) * sc),
            wy_f32_to_f16(wy_f16_to_f32((uint16_t)(v.y >> 16)) * sc)
        };
        *(uint2 *)(s_K + off) = make_uint2((uint32_t)o[0] | ((uint32_t)o[1] << 16),
                                           (uint32_t)o[2] | ((uint32_t)o[3] << 16));
    }
    __syncthreads();

    {
        int wt = (warp >> 1) * 16;
        int wn = (warp & 1) * 64;
        int a_r = wt + (lane & 15);
        int a_c8 = lane >> 4;
        for (int nb = 0; nb < 2; nb++) {
            int c_base = wn + nb * 32;
            float acc[4][4] = {{0.0f}};
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a[4], b0[4], b1[4];
                wy_ldm_x4(a, s_Q + wy_swiz64_bf16(a_r, k0 + (a_c8 << 3)));
                int br = k0 + ((lane >> 3) & 1) * 8 + (lane & 7);
                int bc_off = (lane >> 4) * 8;
                wy_ldm_x4_t(b0, s_K + wy_swiz128_bf16(br, c_base + bc_off));
                wy_ldm_x4_t(b1, s_K + wy_swiz128_bf16(br, c_base + 16 + bc_off));
                wy_mma_f16(acc[0], a[0], a[1], a[2], a[3], b0[0], b0[1]);
                wy_mma_f16(acc[1], a[0], a[1], a[2], a[3], b0[2], b0[3]);
                wy_mma_f16(acc[2], a[0], a[1], a[2], a[3], b1[0], b1[1]);
                wy_mma_f16(acc[3], a[0], a[1], a[2], a[3], b1[2], b1[3]);
            }
            int ri0 = wt + g;
            int ri1 = ri0 + 8;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int cj0 = c_base + j * 8 + 2 * lt;
                uint16_t w00 = wy_f32_to_f16(acc[j][0] * 256.0f);
                uint16_t w01 = wy_f32_to_f16(acc[j][1] * 256.0f);
                uint16_t w10 = wy_f32_to_f16(acc[j][2] * 256.0f);
                uint16_t w11 = wy_f32_to_f16(acc[j][3] * 256.0f);
                *(uint32_t *)(w_c + (size_t)ri0 * 128u + (size_t)cj0) = (uint32_t)w00 | ((uint32_t)w01 << 16);
                *(uint32_t *)(w_c + (size_t)ri1 * 128u + (size_t)cj0) = (uint32_t)w10 | ((uint32_t)w11 << 16);
            }
        }
    }
    __syncthreads();

    /* 6. Load V_beta = V * beta into s_K, then compute U = A_inv @ V_beta. */
    for (int r = warp; r < WY_C; r += 8) {
        int tok = t_base + r;
        float bt = s_beta[r];
        int off = wy_swiz128_bf16(r, lane * 4);
        if (tok < T) {
            uint2 v = ((const uint2 *)(qkv_conv + (size_t)tok * 8192u + 4096u + (size_t)vh * 128u))[lane];
            uint16_t o[4] = {
                wy_f32_to_f16(__uint_as_float(v.x << 16) * bt),
                wy_f32_to_f16(__uint_as_float(v.x & 0xFFFF0000u) * bt),
                wy_f32_to_f16(__uint_as_float(v.y << 16) * bt),
                wy_f32_to_f16(__uint_as_float(v.y & 0xFFFF0000u) * bt)
            };
            *(uint2 *)(s_K + off) = make_uint2((uint32_t)o[0] | ((uint32_t)o[1] << 16),
                                               (uint32_t)o[2] | ((uint32_t)o[3] << 16));
        } else {
            *(uint2 *)(s_K + off) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    {
        int wt = (warp >> 1) * 16;
        int wn = (warp & 1) * 64;
        int a_r = wt + (lane & 15);
        int a_c8 = lane >> 4;
        for (int nb = 0; nb < 2; nb++) {
            int c_base = wn + nb * 32;
            float acc[4][4] = {{0.0f}};
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a[4], b0[4], b1[4];
                wy_ldm_x4(a, s_Q + wy_swiz64_bf16(a_r, k0 + (a_c8 << 3)));
                int br = k0 + ((lane >> 3) & 1) * 8 + (lane & 7);
                int bc_off = (lane >> 4) * 8;
                wy_ldm_x4_t(b0, s_K + wy_swiz128_bf16(br, c_base + bc_off));
                wy_ldm_x4_t(b1, s_K + wy_swiz128_bf16(br, c_base + 16 + bc_off));
                wy_mma_f16(acc[0], a[0], a[1], a[2], a[3], b0[0], b0[1]);
                wy_mma_f16(acc[1], a[0], a[1], a[2], a[3], b0[2], b0[3]);
                wy_mma_f16(acc[2], a[0], a[1], a[2], a[3], b1[0], b1[1]);
                wy_mma_f16(acc[3], a[0], a[1], a[2], a[3], b1[2], b1[3]);
            }
            int ri0 = wt + g;
            int ri1 = ri0 + 8;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int cj0 = c_base + j * 8 + 2 * lt;
                uint16_t u00 = wy_f32_to_f16(acc[j][0]);
                uint16_t u01 = wy_f32_to_f16(acc[j][1]);
                uint16_t u10 = wy_f32_to_f16(acc[j][2]);
                uint16_t u11 = wy_f32_to_f16(acc[j][3]);
                *(uint32_t *)(u_c + (size_t)ri0 * 128u + (size_t)cj0) = (uint32_t)u00 | ((uint32_t)u01 << 16);
                *(uint32_t *)(u_c + (size_t)ri1 * 128u + (size_t)cj0) = (uint32_t)u10 | ((uint32_t)u11 << 16);
            }
        }
    }
}

/*
 * Kernel 2: Single-wave (64 CTAs = 2x32 on 82 SMs) Inter-chunk FP32-state scan on BF16 Tensor Cores.
 *   Each CTA owns S[vh, 128, vd0..vd0+63] in FP32 smem + BF16 mirror for ldmatrix.x4.trans,
 *   double-buffering W/Q/M/K via cp.async across 88 KB dynamic smem (4x less HBM than 4x32 TF32!).
 */
__global__ void __launch_bounds__(256, 1) gdn_wy_scan_bf16_kernel(
    const uint16_t * __restrict__ q_dec_all,
    const uint16_t * __restrict__ k_dec_all,
    const uint16_t * __restrict__ w_all,
    const uint16_t * __restrict__ u_all,
    const uint16_t * __restrict__ m_qk_all,
    const float * __restrict__ c_dec_all,
    float * __restrict__ state_all,
    uint16_t * __restrict__ core_out,
    int T,
    int num_chunks
) {
    extern __shared__ __align__(16) uint8_t smem[];
    float    *s_S    = (float *)(smem);              /* 128*64 f32  = 32 KB */
    uint16_t *s_Sb   = (uint16_t *)(s_S + 128 * 64); /* 128*64 bf16 = 16 KB */
    uint16_t *s_U    = s_Sb + 128 * 64;              /* 64*64  bf16 =  8 KB */
    uint16_t *s_buf0 = s_U + 64 * 64;                /* 64*128 bf16 = 16 KB */
    uint16_t *s_buf1 = s_buf0 + 64 * 128;            /* 64*128 bf16 = 16 KB */

    int v_blk = blockIdx.x;
    int vh = blockIdx.y;
    if (v_blk >= 2 || vh >= 32) return;

    int vd0 = v_blk * 64;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int lt = lane & 3;
    int wt = (warp >> 1) * 16;
    int wn = (warp & 1) * 32;

    float *S_glob = state_all + (size_t)vh * (128u * 128u);

    /* Load S[128, 64] ONCE in float4. */
    for (int i = tid; i < 128 * 16; i += 256) {
        int r = i >> 4;
        int c4 = (i & 15) << 2;
        float4 v = *(const float4 *)(S_glob + (size_t)r * 128u + (size_t)(vd0 + c4));
        int off = wy_swiz64_f32(r, c4);
        s_S[off + 0] = v.x; s_S[off + 1] = v.y; s_S[off + 2] = v.z; s_S[off + 3] = v.w;
        int boff = wy_swiz64_bf16(r, c4);
        uint16_t b0 = wy_f32_to_f16(v.x), b1 = wy_f32_to_f16(v.y);
        uint16_t b2 = wy_f32_to_f16(v.z), b3 = wy_f32_to_f16(v.w);
        *(uint2 *)(s_Sb + boff) = make_uint2((uint32_t)b0 | ((uint32_t)b1 << 16),
                                             (uint32_t)b2 | ((uint32_t)b3 << 16));
    }

    auto issue_64x128 = [&](uint16_t *dst, const uint16_t *src) {
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            int i = tid + p * 256;
            int r = i >> 4;
            int c8 = i & 15;
            wy_cp16(dst + wy_swiz128_bf16(r, c8 << 3), src + (size_t)r * 128u + (size_t)(c8 << 3));
        }
        wy_cp_commit();
    };
    auto issue_64x64 = [&](uint16_t *dst, const uint16_t *src) {
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            int i = tid + p * 256;
            int r = i >> 3;
            int c8 = i & 7;
            wy_cp16(dst + wy_swiz64_bf16(r, c8 << 3), src + (size_t)r * 64u + (size_t)(c8 << 3));
        }
        wy_cp_commit();
    };

    issue_64x128(s_buf0, w_all + (size_t)vh * (64u * 128u));
    __syncthreads();

    int a_r = wt + (lane & 15);
    int a_c8 = lane >> 4;

    for (int c = 0; c < num_chunks; c++) {
        size_t ch_idx = (size_t)c * 32u + (size_t)vh;
        const uint16_t *q_c = q_dec_all + ch_idx * (64u * 128u);
        const uint16_t *k_c = k_dec_all + ch_idx * (64u * 128u);
        const uint16_t *u_c = u_all     + ch_idx * (64u * 128u);
        const uint16_t *m_c = m_qk_all  + ch_idx * (64u * 64u);
        float c_decay = c_dec_all[ch_idx];
        int t_base = c * WY_C;

        issue_64x128(s_buf1, q_c);
        wy_cp_wait<1>();
        __syncthreads();

        /* (a) U_new[64, 64] = U[64, 64] - W[64, 128] @ S[128, 64] */
        float ws_acc[4][4] = {{0.0f}};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4], b0[4], b1[4];
            wy_ldm_x4(a, s_buf0 + wy_swiz128_bf16(a_r, k0 + (a_c8 << 3)));
            int br = k0 + ((lane >> 3) & 1) * 8 + (lane & 7);
            int bc_off = (lane >> 4) * 8;
            wy_ldm_x4_t(b0, s_Sb + wy_swiz64_bf16(br, wn + bc_off));
            wy_ldm_x4_t(b1, s_Sb + wy_swiz64_bf16(br, wn + 16 + bc_off));
            wy_mma_f16(ws_acc[0], a[0], a[1], a[2], a[3], b0[0], b0[1]);
            wy_mma_f16(ws_acc[1], a[0], a[1], a[2], a[3], b0[2], b0[3]);
            wy_mma_f16(ws_acc[2], a[0], a[1], a[2], a[3], b1[0], b1[1]);
            wy_mma_f16(ws_acc[3], a[0], a[1], a[2], a[3], b1[2], b1[3]);
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int ri = wt + g + (k >> 1) * 8;
                int cj = wn + j * 8 + 2 * lt + (k & 1);
                float u_val = wy_f16_to_f32(u_c[(size_t)ri * 128u + (size_t)(vd0 + cj)]);
                s_U[wy_swiz64_bf16(ri, cj)] = wy_f32_to_f16(u_val - ws_acc[j][k] * (1.0f / 256.0f));
            }
        }
        __syncthreads();

        issue_64x64(s_buf0, m_c);
        wy_cp_wait<1>();
        __syncthreads();

        /* (b) O[64, 64] = Q_dec[64, 128] @ S[128, 64] + M_qk[64, 64] @ U_new[64, 64] */
        float o_acc[4][4] = {{0.0f}};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4], b0[4], b1[4];
            wy_ldm_x4(a, s_buf1 + wy_swiz128_bf16(a_r, k0 + (a_c8 << 3)));
            int br = k0 + ((lane >> 3) & 1) * 8 + (lane & 7);
            int bc_off = (lane >> 4) * 8;
            wy_ldm_x4_t(b0, s_Sb + wy_swiz64_bf16(br, wn + bc_off));
            wy_ldm_x4_t(b1, s_Sb + wy_swiz64_bf16(br, wn + 16 + bc_off));
            wy_mma_f16(o_acc[0], a[0], a[1], a[2], a[3], b0[0], b0[1]);
            wy_mma_f16(o_acc[1], a[0], a[1], a[2], a[3], b0[2], b0[3]);
            wy_mma_f16(o_acc[2], a[0], a[1], a[2], a[3], b1[0], b1[1]);
            wy_mma_f16(o_acc[3], a[0], a[1], a[2], a[3], b1[2], b1[3]);
        }
        __syncthreads();

        issue_64x128(s_buf1, k_c);
        wy_cp_wait<1>();
        __syncthreads();

        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 16) {
            uint32_t a[4], b0[4], b1[4];
            wy_ldm_x4(a, s_buf0 + wy_swiz64_bf16(a_r, k0 + (a_c8 << 3)));
            int br = k0 + ((lane >> 3) & 1) * 8 + (lane & 7);
            int bc_off = (lane >> 4) * 8;
            wy_ldm_x4_t(b0, s_U + wy_swiz64_bf16(br, wn + bc_off));
            wy_ldm_x4_t(b1, s_U + wy_swiz64_bf16(br, wn + 16 + bc_off));
            wy_mma_f16(o_acc[0], a[0], a[1], a[2], a[3], b0[0], b0[1]);
            wy_mma_f16(o_acc[1], a[0], a[1], a[2], a[3], b0[2], b0[3]);
            wy_mma_f16(o_acc[2], a[0], a[1], a[2], a[3], b1[0], b1[1]);
            wy_mma_f16(o_acc[3], a[0], a[1], a[2], a[3], b1[2], b1[3]);
        }
        int tok0 = t_base + wt + g;
        int tok1 = tok0 + 8;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int cj0 = wn + j * 8 + 2 * lt;
            if (tok0 < T) {
                uint16_t b0 = qw_f32_to_bf16(o_acc[j][0] * (1.0f / 1024.0f));
                uint16_t b1 = qw_f32_to_bf16(o_acc[j][1] * (1.0f / 1024.0f));
                *(uint32_t *)(core_out + ((size_t)tok0 * 32u + (size_t)vh) * 128u + (size_t)(vd0 + cj0)) =
                    (uint32_t)b0 | ((uint32_t)b1 << 16);
            }
            if (tok1 < T) {
                uint16_t b0 = qw_f32_to_bf16(o_acc[j][2] * (1.0f / 1024.0f));
                uint16_t b1 = qw_f32_to_bf16(o_acc[j][3] * (1.0f / 1024.0f));
                *(uint32_t *)(core_out + ((size_t)tok1 * 32u + (size_t)vh) * 128u + (size_t)(vd0 + cj0)) =
                    (uint32_t)b0 | ((uint32_t)b1 << 16);
            }
        }
        __syncthreads();

        if (c + 1 < num_chunks) {
            issue_64x128(s_buf0, w_all + ((size_t)(c + 1) * 32u + (size_t)vh) * (64u * 128u));
            wy_cp_wait<1>();
        } else {
            wy_cp_wait<0>();
        }
        __syncthreads();

        /* (c) S[128, 64] = c_decay * S[128, 64] + K_dec^T[128, 64] @ U_new[64, 64] */
        for (int kd_half = 0; kd_half < 128; kd_half += 64) {
            float s_acc[4][4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    int ri = kd_half + wt + g + (k >> 1) * 8;
                    int cj = wn + j * 8 + 2 * lt + (k & 1);
                    s_acc[j][k] = s_S[wy_swiz64_f32(ri, cj)] * (c_decay * 1024.0f);
                }
            }
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a[4], b0[4], b1[4];
                int at = k0 + (lane >> 4) * 8 + (lane & 7);
                int akd = kd_half + wt + ((lane >> 3) & 1) * 8;
                wy_ldm_x4_t(a, s_buf1 + wy_swiz128_bf16(at, akd));
                int br = k0 + ((lane >> 3) & 1) * 8 + (lane & 7);
                int bc_off = (lane >> 4) * 8;
                wy_ldm_x4_t(b0, s_U + wy_swiz64_bf16(br, wn + bc_off));
                wy_ldm_x4_t(b1, s_U + wy_swiz64_bf16(br, wn + 16 + bc_off));
                wy_mma_f16(s_acc[0], a[0], a[1], a[2], a[3], b0[0], b0[1]);
                wy_mma_f16(s_acc[1], a[0], a[1], a[2], a[3], b0[2], b0[3]);
                wy_mma_f16(s_acc[2], a[0], a[1], a[2], a[3], b1[0], b1[1]);
                wy_mma_f16(s_acc[3], a[0], a[1], a[2], a[3], b1[2], b1[3]);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    int ri = kd_half + wt + g + (k >> 1) * 8;
                    int cj = wn + j * 8 + 2 * lt + (k & 1);
                    float nv = s_acc[j][k] * (1.0f / 1024.0f);
                    s_S[wy_swiz64_f32(ri, cj)] = nv;
                    s_Sb[wy_swiz64_bf16(ri, cj)] = wy_f32_to_f16(nv);
                }
            }
        }
        __syncthreads();
    }

    /* Store updated S[128, 64] ONCE in float4. */
    for (int i = tid; i < 128 * 16; i += 256) {
        int r = i >> 4;
        int c4 = (i & 15) << 2;
        int off = wy_swiz64_f32(r, c4);
        *(float4 *)(S_glob + (size_t)r * 128u + (size_t)(vd0 + c4)) =
            make_float4(s_S[off + 0], s_S[off + 1], s_S[off + 2], s_S[off + 3]);
    }
}

static std::atomic<uint64_t> g_wy_prep_smem_dev_mask{0};
static std::atomic<uint64_t> g_wy_scan_smem_dev_mask{0};

extern "C" cudaError_t qw_gdn_wy_chunk_tc(
    const uint16_t *qkv_conv, const uint16_t *b, const uint16_t *a,
    const uint16_t *a_log, const uint16_t *dt_bias,
    float *state, uint16_t *core_out, void *workspace,
    int T, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    if (T <= 8) {
        return qw_gdn_recurrent_chunk_naive(qkv_conv, b, a, a_log, dt_bias, state, core_out, T, stream);
    }
    if (!workspace) return cudaErrorInvalidValue;

    const int prep_smem = 48 * 1024 + 512; /* 49,664 B */
    const int scan_smem = 88 * 1024;       /* 90,112 B */
    int dev = 0;
    cudaError_t derr = cudaGetDevice(&dev);
    if (derr != cudaSuccess) return derr;
    uint64_t dev_bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
    if (dev_bit == 0ULL || (g_wy_prep_smem_dev_mask.load(std::memory_order_acquire) & dev_bit) == 0ULL) {
        cudaError_t serr = cudaFuncSetAttribute(
            gdn_wy_prep_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, prep_smem);
        if (serr != cudaSuccess) return serr;
        cudaFuncSetAttribute(
            gdn_wy_prep_bf16_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (dev_bit != 0ULL) g_wy_prep_smem_dev_mask.fetch_or(dev_bit, std::memory_order_release);
    }
    if (dev_bit == 0ULL || (g_wy_scan_smem_dev_mask.load(std::memory_order_acquire) & dev_bit) == 0ULL) {
        cudaError_t serr = cudaFuncSetAttribute(
            gdn_wy_scan_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, scan_smem);
        if (serr != cudaSuccess) return serr;
        cudaFuncSetAttribute(
            gdn_wy_scan_bf16_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (dev_bit != 0ULL) g_wy_scan_smem_dev_mask.fetch_or(dev_bit, std::memory_order_release);
    }

    for (int off = 0; off < T; off += QW_GDN_WY_MAX_BATCH) {
        int cur_T = T - off;
        if (cur_T > QW_GDN_WY_MAX_BATCH) cur_T = QW_GDN_WY_MAX_BATCH;
        int num_chunks = (cur_T + WY_C - 1) / WY_C;
        size_t nc = (size_t)num_chunks;
        size_t mat128 = align256(nc * 32u * 64u * 128u * sizeof(uint16_t));
        size_t mat64  = align256(nc * 32u * 64u * 64u  * sizeof(uint16_t));

        uint8_t *base = (uint8_t *)workspace;
        uint16_t *q_dec = (uint16_t *)(base + 0u * mat128);
        uint16_t *k_dec = (uint16_t *)(base + 1u * mat128);
        uint16_t *w_mat = (uint16_t *)(base + 2u * mat128);
        uint16_t *u_mat = (uint16_t *)(base + 3u * mat128);
        uint16_t *m_qk  = (uint16_t *)(base + 4u * mat128);
        float    *c_dec = (float *)(base + 4u * mat128 + mat64);

        dim3 prep_grid(num_chunks, 32);
        gdn_wy_prep_bf16_kernel<<<prep_grid, 256, prep_smem, stream>>>(
            qkv_conv + (size_t)off * 8192u,
            b + (size_t)off * 32u,
            a + (size_t)off * 32u,
            a_log, dt_bias, cur_T, num_chunks,
            q_dec, k_dec, w_mat, u_mat, m_qk, c_dec);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        dim3 scan_grid(2, 32);
        gdn_wy_scan_bf16_kernel<<<scan_grid, 256, scan_smem, stream>>>(
            q_dec, k_dec, w_mat, u_mat, m_qk, c_dec, state,
            core_out + (size_t)off * 4096u, cur_T, num_chunks);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}
