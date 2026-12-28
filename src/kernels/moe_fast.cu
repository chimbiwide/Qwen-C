#include "moe_fast.h"
#include "common.cuh"
#include <cuda_fp16.h>
#include <string.h>

__device__ __forceinline__ float moe_bf16_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float moe_bf16_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

/* Full-rate (ZERO I2F, ZERO loop!) bit-exact FP8-E4M3FN -> FP32. */
__device__ __forceinline__ float fp8_e4m3_fast(uint8_t code) {
    uint32_t s = ((uint32_t)code & 0x80u) << 24;
    uint32_t a = (uint32_t)code & 0x7Fu;
    float sub = (__uint_as_float(0x4B000000u | a) - 8388608.0f) * (1.0f / 512.0f);
    float norm = __uint_as_float((a + 960u) << 20);
    float v = (a < 8u) ? sub : norm;
    if (a == 0x7Fu) v = __uint_as_float(0x7FC00000u);
    return __uint_as_float(__float_as_uint(v) | s);
}

/*
 * Decode 4 packed FP4-E2M1 nibbles (bits 0..15 of q16) into two __half2 using 3 __byte_perm ops.
 * Exact FP16 high bytes for magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} are:
 *   {0x00, 0x38, 0x3C, 0x3E} and {0x40, 0x42, 0x44, 0x46}, with low byte always 0x00.
 */
__device__ __forceinline__ void fp4x4_to_half2x2(uint32_t q16, __half2 *h01, __half2 *h23) {
    uint32_t sel = q16 & 0x7777u;
    uint32_t mags = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    uint32_t p01 = __byte_perm(0u, mags, 0x5040u);
    uint32_t p23 = __byte_perm(0u, mags, 0x7060u);
    uint32_t s01 = ((q16 & 0x0008u) << 12) | ((q16 & 0x0080u) << 24);
    uint32_t s23 = ((q16 & 0x0800u) << 4)  | ((q16 & 0x8000u) << 16);
    uint32_t r01 = p01 | s01;
    uint32_t r23 = p23 | s23;
    memcpy(h01, &r01, sizeof(__half2));
    memcpy(h23, &r23, sizeof(__half2));
}

/* Dot 16 packed FP4-E2M1 nibbles (in q0, q1) against 8 normalized 16B-aligned __half2 activations. */
__device__ __forceinline__ float dot16_nvfp4_prmt_h2(uint32_t q0, uint32_t q1, const __half2 * __restrict__ xh) {
    uint4 x0 = *((const uint4 *)xh);
    uint4 x1 = *((const uint4 *)(xh + 4));
    __half2 xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7;
    memcpy(&xh0, &x0.x, sizeof(__half2));
    memcpy(&xh1, &x0.y, sizeof(__half2));
    memcpy(&xh2, &x0.z, sizeof(__half2));
    memcpy(&xh3, &x0.w, sizeof(__half2));
    memcpy(&xh4, &x1.x, sizeof(__half2));
    memcpy(&xh5, &x1.y, sizeof(__half2));
    memcpy(&xh6, &x1.z, sizeof(__half2));
    memcpy(&xh7, &x1.w, sizeof(__half2));

    __half2 w0, w1, w2, w3;
    fp4x4_to_half2x2(q0, &w0, &w1);
    fp4x4_to_half2x2(q0 >> 16, &w2, &w3);
    __half2 acc0 = __hmul2(w0, xh0);
    acc0 = __hfma2(w1, xh1, acc0);
    acc0 = __hfma2(w2, xh2, acc0);
    acc0 = __hfma2(w3, xh3, acc0);

    fp4x4_to_half2x2(q1, &w0, &w1);
    fp4x4_to_half2x2(q1 >> 16, &w2, &w3);
    __half2 acc1 = __hmul2(w0, xh4);
    acc1 = __hfma2(w1, xh5, acc1);
    acc1 = __hfma2(w2, xh6, acc1);
    acc1 = __hfma2(w3, xh7, acc1);

    float2 f0 = __half22float2(acc0);
    float2 f1 = __half22float2(acc1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ float dot8_bf16_u4(uint4 wv, uint4 xv) {
    float acc = 0.0f;
    acc = fmaf(moe_bf16_lo(wv.x), moe_bf16_lo(xv.x), acc);
    acc = fmaf(moe_bf16_hi(wv.x), moe_bf16_hi(xv.x), acc);
    acc = fmaf(moe_bf16_lo(wv.y), moe_bf16_lo(xv.y), acc);
    acc = fmaf(moe_bf16_hi(wv.y), moe_bf16_hi(xv.y), acc);
    acc = fmaf(moe_bf16_lo(wv.z), moe_bf16_lo(xv.z), acc);
    acc = fmaf(moe_bf16_hi(wv.z), moe_bf16_hi(xv.z), acc);
    acc = fmaf(moe_bf16_lo(wv.w), moe_bf16_lo(xv.w), acc);
    acc = fmaf(moe_bf16_hi(wv.w), moe_bf16_hi(xv.w), acc);
    return acc;
}

/*
 * Balanced zero-smem fused router_gate [256] + shared_gate/up [512] + shared_gate_inp [1]:
 *   grid = 641 blocks x 128 threads (4 warps/block, equal 2-row work per block across 0..639).
 */
__global__ void moe_router_shared_gate_up_kernel(
    const uint16_t * __restrict__ cur,
    const uint16_t * __restrict__ router_gate,
    const uint16_t * __restrict__ shared_gate,
    const uint16_t * __restrict__ shared_up,
    const uint16_t * __restrict__ shared_gate_inp,
    uint16_t * __restrict__ router_logits_out,
    uint16_t * __restrict__ sh_act_out,
    uint16_t * __restrict__ sh_scalar_out
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int bid = blockIdx.x;

    const uint4 *x8 = (const uint4 *)cur;
    uint4 xa = x8[tid];
    uint4 xb = x8[tid + 128];

    __shared__ float s_g[4];
    __shared__ float s_u[4];

    if (bid < 128) {
        int r0 = bid * 2;
        const uint4 *w0 = (const uint4 *)(router_gate + (size_t)r0 * 2048u);
        const uint4 *w1 = (const uint4 *)(router_gate + (size_t)(r0 + 1) * 2048u);
        float a0 = dot8_bf16_u4(__ldcs(w0 + tid), xa)
                 + dot8_bf16_u4(__ldcs(w0 + tid + 128), xb);
        float a1 = dot8_bf16_u4(__ldcs(w1 + tid), xa)
                 + dot8_bf16_u4(__ldcs(w1 + tid + 128), xb);
        a0 = warp_sum_f32(a0);
        a1 = warp_sum_f32(a1);
        if (lane == 0) {
            s_g[warp] = a0;
            s_u[warp] = a1;
        }
        __syncthreads();
        if (tid == 0) {
            router_logits_out[r0] = qw_f32_to_bf16(s_g[0] + s_g[1] + s_g[2] + s_g[3]);
            router_logits_out[r0 + 1] = qw_f32_to_bf16(s_u[0] + s_u[1] + s_u[2] + s_u[3]);
        }
    } else if (bid < 640) {
        int row = bid - 128;
        const uint4 *wg = (const uint4 *)(shared_gate + (size_t)row * 2048u);
        const uint4 *wu = (const uint4 *)(shared_up + (size_t)row * 2048u);
        float ga = dot8_bf16_u4(__ldcs(wg + tid), xa)
                 + dot8_bf16_u4(__ldcs(wg + tid + 128), xb);
        float ua = dot8_bf16_u4(__ldcs(wu + tid), xa)
                 + dot8_bf16_u4(__ldcs(wu + tid + 128), xb);
        ga = warp_sum_f32(ga);
        ua = warp_sum_f32(ua);
        if (lane == 0) {
            s_g[warp] = ga;
            s_u[warp] = ua;
        }
        __syncthreads();
        if (tid == 0) {
            float gf = qw_bf16_to_f32(qw_f32_to_bf16(s_g[0] + s_g[1] + s_g[2] + s_g[3]));
            float uf = qw_bf16_to_f32(qw_f32_to_bf16(s_u[0] + s_u[1] + s_u[2] + s_u[3]));
            sh_act_out[row] = qw_f32_to_bf16(f32_silu(gf) * uf);
        }
    } else if (bid == 640) {
        const uint4 *wr = (const uint4 *)shared_gate_inp;
        float acc = dot8_bf16_u4(__ldcs(wr + tid), xa)
                  + dot8_bf16_u4(__ldcs(wr + tid + 128), xb);
        acc = warp_sum_f32(acc);
        if (lane == 0) s_g[warp] = acc;
        __syncthreads();
        if (tid == 0) {
            sh_scalar_out[0] = qw_f32_to_bf16(s_g[0] + s_g[1] + s_g[2] + s_g[3]);
        }
    }
}

/* Shared 1-warp exact bitmask top-k helper over 256 BF16 router logits. */
__device__ __forceinline__ int32_t warp_router_topk(
    const uint16_t * __restrict__ router_logits,
    int lane,
    int n_iters,
    int write_out,
    int32_t * __restrict__ top_idx_out,
    uint16_t * __restrict__ top_w_out
) {
    uint4 lv = ((const uint4 *)router_logits)[lane];
    float raw[8] = {
        moe_bf16_lo(lv.x), moe_bf16_hi(lv.x),
        moe_bf16_lo(lv.y), moe_bf16_hi(lv.y),
        moe_bf16_lo(lv.z), moe_bf16_hi(lv.z),
        moe_bf16_lo(lv.w), moe_bf16_hi(lv.w)
    };
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        v[j] = isfinite(raw[j]) ? raw[j] : -INFINITY;
    }

    int base = lane << 3;
    uint32_t used = 0u;
    float my_top_v = -INFINITY;
    int32_t my_top_i = 0;
    float top0_v = -INFINITY;
    int32_t top0_i = 0;
    int32_t last_i = 0;

    for (int k = 0; k < n_iters; k++) {
        float bv = -INFINITY;
        int32_t bi = 256;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if ((used & (1u << j)) == 0u) {
                float val = v[j];
                int32_t idx = base + j;
                if (val > bv || (val == bv && idx < bi)) {
                    bv = val;
                    bi = idx;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
        int32_t win_i = __shfl_sync(0xFFFFFFFFu, bi, 0);
        if (k == 0) {
            top0_v = win_v;
            top0_i = win_i;
        }
        if (k == lane) {
            my_top_v = win_v;
            my_top_i = win_i;
        }
        last_i = win_i;
        int local_j = win_i - base;
        if (local_j >= 0 && local_j < 8) {
            used |= (1u << local_j);
        }
    }

    if (write_out && lane < 8) {
        float m = top0_v;
        float e = (isfinite(m) && isfinite(my_top_v)) ? expf(my_top_v - m) : 0.0f;
        float tot = e;
        tot += __shfl_xor_sync(0x000000FFu, tot, 1);
        tot += __shfl_xor_sync(0x000000FFu, tot, 2);
        tot += __shfl_xor_sync(0x000000FFu, tot, 4);
        float w = (tot > 0.0f && isfinite(tot)) ? (e / tot) : 0.125f;
        top_idx_out[lane] = my_top_i;
        top_w_out[lane] = qw_f32_to_bf16(w);
    }
    return write_out ? top0_i : last_i;
}

/*
 * Single-warp (32-thread, ZERO __syncthreads()) exact top-8 router.
 * Uses a per-lane used bitmask so -INFINITY and NaN logits never cause duplicate expert IDs.
 */
__global__ void moe_router_topk_fast_kernel(
    const uint16_t * __restrict__ router_logits,
    int32_t * __restrict__ top_idx_out,
    uint16_t * __restrict__ top_w_out
) {
    warp_router_topk(router_logits, threadIdx.x, 8, 1, top_idx_out, top_w_out);
}

/*
 * NVFP4 gate_up + SwiGLU for 8 active experts using 128-bit uint4 loads + 3-PRMT HFMA2.
 *   grid = (64, 8) = 512 CTAs x 128 threads (4 warps/CTA, 2 rows/warp = 8 rows/CTA -> 12 CTAs/SM
 *   = 984 resident CTAs/wave on 82 SMs, eliminating the 512-vs-492 Wave-2 tail!).
 *   s_x[64][20] (80B 16B-aligned stride) eliminates the 16-way smem bank conflict via LDS.128.
 */
template <int FUSED_TOPK>
__global__ void moe_gate_up_swiglu_nvfp4_fast_kernel(
    const uint16_t * __restrict__ x,
    const int32_t * __restrict__ top_idx_in,
    const uint16_t * __restrict__ router_logits,
    const uint8_t * __restrict__ gu_qdata,
    const uint8_t * __restrict__ gu_scales,
    const float * __restrict__ gu_tscale,
    int32_t * __restrict__ top_idx_out,
    uint16_t * __restrict__ top_w_out,
    uint16_t * __restrict__ exp_act
) {
    __shared__ __align__(16) __half2 s_x[64][20]; /* 5 KB, 16B-aligned bank-conflict-free */
    __shared__ float s_red[4];
    __shared__ float s_x_scale;
    __shared__ float s_x_inv;
    __shared__ int32_t s_exp_id;

    int tid = threadIdx.x; /* 0..127 */
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int slot = blockIdx.y;

    uint4 xv0 = ((const uint4 *)x)[tid * 2 + 0];
    uint4 xv1 = ((const uint4 *)x)[tid * 2 + 1];
    float xf0[8] = {
        moe_bf16_lo(xv0.x), moe_bf16_hi(xv0.x),
        moe_bf16_lo(xv0.y), moe_bf16_hi(xv0.y),
        moe_bf16_lo(xv0.z), moe_bf16_hi(xv0.z),
        moe_bf16_lo(xv0.w), moe_bf16_hi(xv0.w)
    };
    float xf1[8] = {
        moe_bf16_lo(xv1.x), moe_bf16_hi(xv1.x),
        moe_bf16_lo(xv1.y), moe_bf16_hi(xv1.y),
        moe_bf16_lo(xv1.z), moe_bf16_hi(xv1.z),
        moe_bf16_lo(xv1.w), moe_bf16_hi(xv1.w)
    };

    float m0 = fmaxf(fmaxf(fmaxf(fabsf(xf0[0]), fabsf(xf0[1])), fmaxf(fabsf(xf0[2]), fabsf(xf0[3]))),
                     fmaxf(fmaxf(fabsf(xf0[4]), fabsf(xf0[5])), fmaxf(fabsf(xf0[6]), fabsf(xf0[7]))));
    float m1 = fmaxf(fmaxf(fmaxf(fabsf(xf1[0]), fabsf(xf1[1])), fmaxf(fabsf(xf1[2]), fabsf(xf1[3]))),
                     fmaxf(fmaxf(fabsf(xf1[4]), fabsf(xf1[5])), fmaxf(fabsf(xf1[6]), fabsf(xf1[7]))));
    float lmax = warp_max_f32(fmaxf(m0, m1));
    if (lane == 0) s_red[warp_id] = lmax;
    __syncthreads();

    if (warp_id == 0) {
        float m = (lane < 4) ? s_red[lane] : 0.0f;
        m = warp_max_f32(m);
        if (lane == 0) {
            if (m >= 1e-35f && isfinite(m)) {
                s_x_scale = m;
                s_x_inv = 1.0f / m;
            } else {
                s_x_scale = 1.0f;
                s_x_inv = 0.0f;
            }
        }
        if (FUSED_TOPK) {
            int write_out = (blockIdx.x == 0 && slot == 0);
            int n_iters = write_out ? 8 : (slot + 1);
            int32_t chosen = warp_router_topk(
                router_logits, lane, n_iters, write_out, top_idx_out, top_w_out);
            if (lane == 0) s_exp_id = chosen;
        }
    }
    __syncthreads();

    float inv = s_x_inv;
    int chunk = tid >> 1;          /* 0..63 */
    int half_off = (tid & 1) << 3; /* 0 or 8 */
    s_x[chunk][half_off + 0] = __floats2half2_rn(xf0[0] * inv, xf0[1] * inv);
    s_x[chunk][half_off + 1] = __floats2half2_rn(xf0[2] * inv, xf0[3] * inv);
    s_x[chunk][half_off + 2] = __floats2half2_rn(xf0[4] * inv, xf0[5] * inv);
    s_x[chunk][half_off + 3] = __floats2half2_rn(xf0[6] * inv, xf0[7] * inv);
    s_x[chunk][half_off + 4] = __floats2half2_rn(xf1[0] * inv, xf1[1] * inv);
    s_x[chunk][half_off + 5] = __floats2half2_rn(xf1[2] * inv, xf1[3] * inv);
    s_x[chunk][half_off + 6] = __floats2half2_rn(xf1[4] * inv, xf1[5] * inv);
    s_x[chunk][half_off + 7] = __floats2half2_rn(xf1[6] * inv, xf1[7] * inv);
    __syncthreads();

    int e = FUSED_TOPK ? s_exp_id : top_idx_in[slot];
    float ts = gu_tscale[e] * s_x_scale;
    const size_t exp_q_stride = 1024u * 1024u;
    const size_t exp_s_stride = 1024u * 128u;
    int p0 = lane;
    int p1 = lane + 32;
    const __half2 *xh0 = s_x[p0];
    const __half2 *xh1 = s_x[p1];

    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int row = blockIdx.x * 8 + warp_id * 2 + r;
        if (row >= 512) break;

        const uint4 *gq = (const uint4 *)(gu_qdata + (size_t)e * exp_q_stride + (size_t)row * 1024u);
        const uint16_t *gs = (const uint16_t *)(gu_scales + (size_t)e * exp_s_stride + (size_t)row * 128u);
        const uint4 *uq = (const uint4 *)(gu_qdata + (size_t)e * exp_q_stride + (size_t)(row + 512) * 1024u);
        const uint16_t *us = (const uint16_t *)(gu_scales + (size_t)e * exp_s_stride + (size_t)(row + 512) * 128u);

        uint4 gq0 = __ldcs(gq + p0);
        uint16_t gs0_p = __ldcs(gs + p0);
        uint4 uq0 = __ldcs(uq + p0);
        uint16_t us0_p = __ldcs(us + p0);
        uint4 gq1 = __ldcs(gq + p1);
        uint16_t gs1_p = __ldcs(gs + p1);
        uint4 uq1 = __ldcs(uq + p1);
        uint16_t us1_p = __ldcs(us + p1);

        float g_acc = dot16_nvfp4_prmt_h2(gq0.x, gq0.y, xh0) * (fp8_e4m3_fast((uint8_t)(gs0_p & 0xFFu)) * ts);
        g_acc = fmaf(dot16_nvfp4_prmt_h2(gq0.z, gq0.w, xh0 + 8), fp8_e4m3_fast((uint8_t)(gs0_p >> 8)) * ts, g_acc);
        float u_acc = dot16_nvfp4_prmt_h2(uq0.x, uq0.y, xh0) * (fp8_e4m3_fast((uint8_t)(us0_p & 0xFFu)) * ts);
        u_acc = fmaf(dot16_nvfp4_prmt_h2(uq0.z, uq0.w, xh0 + 8), fp8_e4m3_fast((uint8_t)(us0_p >> 8)) * ts, u_acc);

        g_acc = fmaf(dot16_nvfp4_prmt_h2(gq1.x, gq1.y, xh1),     fp8_e4m3_fast((uint8_t)(gs1_p & 0xFFu)) * ts, g_acc);
        g_acc = fmaf(dot16_nvfp4_prmt_h2(gq1.z, gq1.w, xh1 + 8), fp8_e4m3_fast((uint8_t)(gs1_p >> 8)) * ts, g_acc);
        u_acc = fmaf(dot16_nvfp4_prmt_h2(uq1.x, uq1.y, xh1),     fp8_e4m3_fast((uint8_t)(us1_p & 0xFFu)) * ts, u_acc);
        u_acc = fmaf(dot16_nvfp4_prmt_h2(uq1.z, uq1.w, xh1 + 8), fp8_e4m3_fast((uint8_t)(us1_p >> 8)) * ts, u_acc);

        g_acc = warp_sum_f32(g_acc);
        u_acc = warp_sum_f32(u_acc);
        if (lane == 0) {
            exp_act[(size_t)slot * 512u + (size_t)row] = qw_f32_to_bf16(f32_silu(g_acc) * u_acc);
        }
    }
}

/*
 * Half-warp (16-lane) 128-bit uint4 fused NVFP4 down_proj (8 experts) + shared_down + combine:
 *   grid = 512 blocks x 64 threads (4 rows/block -> 7 blocks/SM = 574 resident blocks/wave across
 *   82 SMs, raising SM load balance from 78.0% to 89.3%).
 *   s_ea[8][16][20] & s_sh[64][12] (16B-aligned) eliminate 8-way/4-way LDS.128 bank conflicts.
 */
__global__ void moe_down_shared_combine_fast_kernel(
    const uint16_t * __restrict__ exp_act,
    const int32_t * __restrict__ top_idx,
    const uint16_t * __restrict__ top_w,
    const uint8_t * __restrict__ dn_qdata,
    const uint8_t * __restrict__ dn_scales,
    const float * __restrict__ dn_tscale,
    const uint16_t * __restrict__ sh_act,
    const uint16_t * __restrict__ shared_down,
    const uint16_t * __restrict__ sh_scalar,
    uint16_t * __restrict__ branch_out
) {
    __shared__ __align__(16) __half2 s_ea[8][16][20]; /* 10 KB, bank-conflict-free LDS.128 */
    __shared__ __align__(16) float s_sh[64][12];      /* 3 KB, 16B-aligned bank-conflict-free LDS.128 */
    __shared__ int32_t s_e[8];
    __shared__ float s_w[8];
    __shared__ float s_ts[8];
    __shared__ float s_sh_sig;

    int tid = threadIdx.x; /* 0..63 */
    int warp_id = tid >> 5; /* 0..1 -> each warp loads 4 active expert slots */
    int lane = tid & 31;
    int g_a = lane >> 2;          /* 0..7 */
    int g_b = g_a + 8;            /* 8..15 */
    int off_ab = (lane & 3) << 2; /* 0, 4, 8, 12 */

    #pragma unroll
    for (int sub = 0; sub < 4; sub++) {
        int slot = warp_id * 4 + sub;
        const uint4 *ea_slot = ((const uint4 *)exp_act) + (size_t)slot * 64u;
        uint4 va = ea_slot[lane];
        uint4 vb = ea_slot[lane + 32];
        float fa[8] = {
            moe_bf16_lo(va.x), moe_bf16_hi(va.x), moe_bf16_lo(va.y), moe_bf16_hi(va.y),
            moe_bf16_lo(va.z), moe_bf16_hi(va.z), moe_bf16_lo(va.w), moe_bf16_hi(va.w)
        };
        float fb[8] = {
            moe_bf16_lo(vb.x), moe_bf16_hi(vb.x), moe_bf16_lo(vb.y), moe_bf16_hi(vb.y),
            moe_bf16_lo(vb.z), moe_bf16_hi(vb.z), moe_bf16_lo(vb.w), moe_bf16_hi(vb.w)
        };

        float ma = fmaxf(fmaxf(fmaxf(fabsf(fa[0]), fabsf(fa[1])), fmaxf(fabsf(fa[2]), fabsf(fa[3]))),
                         fmaxf(fmaxf(fabsf(fa[4]), fabsf(fa[5])), fmaxf(fabsf(fa[6]), fabsf(fa[7]))));
        float mb = fmaxf(fmaxf(fmaxf(fabsf(fb[0]), fabsf(fb[1])), fmaxf(fabsf(fb[2]), fabsf(fb[3]))),
                         fmaxf(fmaxf(fabsf(fb[4]), fabsf(fb[5])), fmaxf(fabsf(fb[6]), fabsf(fb[7]))));
        float slot_max = warp_max_f32(fmaxf(ma, mb));
        slot_max = __shfl_sync(0xFFFFFFFFu, slot_max, 0);

        int sm_ok = (slot_max >= 1e-35f && isfinite(slot_max));
        float scale_m = sm_ok ? slot_max : 1.0f;
        float inv_m = sm_ok ? (1.0f / slot_max) : 0.0f;

        s_ea[slot][g_a][off_ab + 0] = __floats2half2_rn(fa[0] * inv_m, fa[1] * inv_m);
        s_ea[slot][g_a][off_ab + 1] = __floats2half2_rn(fa[2] * inv_m, fa[3] * inv_m);
        s_ea[slot][g_a][off_ab + 2] = __floats2half2_rn(fa[4] * inv_m, fa[5] * inv_m);
        s_ea[slot][g_a][off_ab + 3] = __floats2half2_rn(fa[6] * inv_m, fa[7] * inv_m);
        s_ea[slot][g_b][off_ab + 0] = __floats2half2_rn(fb[0] * inv_m, fb[1] * inv_m);
        s_ea[slot][g_b][off_ab + 1] = __floats2half2_rn(fb[2] * inv_m, fb[3] * inv_m);
        s_ea[slot][g_b][off_ab + 2] = __floats2half2_rn(fb[4] * inv_m, fb[5] * inv_m);
        s_ea[slot][g_b][off_ab + 3] = __floats2half2_rn(fb[6] * inv_m, fb[7] * inv_m);

        if (lane == 0) {
            int32_t e = top_idx[slot];
            s_e[slot] = e;
            s_w[slot] = qw_bf16_to_f32(top_w[slot]);
            s_ts[slot] = dn_tscale[e] * scale_m;
        }
    }
    {
        uint4 v = ((const uint4 *)sh_act)[tid];
        s_sh[tid][0] = moe_bf16_lo(v.x);
        s_sh[tid][1] = moe_bf16_hi(v.x);
        s_sh[tid][2] = moe_bf16_lo(v.y);
        s_sh[tid][3] = moe_bf16_hi(v.y);
        s_sh[tid][4] = moe_bf16_lo(v.z);
        s_sh[tid][5] = moe_bf16_hi(v.z);
        s_sh[tid][6] = moe_bf16_lo(v.w);
        s_sh[tid][7] = moe_bf16_hi(v.w);
    }
    if (tid == 0) {
        s_sh_sig = f32_sigmoid(qw_bf16_to_f32(sh_scalar[0]));
    }
    __syncthreads();

    int hw = tid >> 4; /* 0..3 -> 4 rows/block */
    int hl = tid & 15; /* 0..15 -> 16 uint4s = 256 bytes = 32 groups */
    uint32_t hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    int row = blockIdx.x * 4 + hw;
    if (row >= 2048) return;

    float routed_sum = 0.0f;
    #pragma unroll
    for (int slot = 0; slot < 8; slot += 2) {
        int e0 = s_e[slot];
        int e1 = s_e[slot + 1];
        const uint4 *dq0 = (const uint4 *)(dn_qdata + (size_t)e0 * (2048u * 256u) + (size_t)row * 256u);
        const uint16_t *ds0 = (const uint16_t *)(dn_scales + (size_t)e0 * (2048u * 32u) + (size_t)row * 32u);
        const uint4 *dq1 = (const uint4 *)(dn_qdata + (size_t)e1 * (2048u * 256u) + (size_t)row * 256u);
        const uint16_t *ds1 = (const uint16_t *)(dn_scales + (size_t)e1 * (2048u * 32u) + (size_t)row * 32u);

        uint4 q4_0 = __ldcs(dq0 + hl);
        uint16_t sc2_0 = __ldcs(ds0 + hl);
        uint4 q4_1 = __ldcs(dq1 + hl);
        uint16_t sc2_1 = __ldcs(ds1 + hl);

        float s0a = fp8_e4m3_fast((uint8_t)(sc2_0 & 0xFFu)) * s_ts[slot];
        float s0b = fp8_e4m3_fast((uint8_t)(sc2_0 >> 8)) * s_ts[slot];
        const __half2 *xh0 = s_ea[slot][hl];
        float part0 = dot16_nvfp4_prmt_h2(q4_0.x, q4_0.y, xh0) * s0a
                    + dot16_nvfp4_prmt_h2(q4_0.z, q4_0.w, xh0 + 8) * s0b;

        float s1a = fp8_e4m3_fast((uint8_t)(sc2_1 & 0xFFu)) * s_ts[slot + 1];
        float s1b = fp8_e4m3_fast((uint8_t)(sc2_1 >> 8)) * s_ts[slot + 1];
        const __half2 *xh1 = s_ea[slot + 1][hl];
        float part1 = dot16_nvfp4_prmt_h2(q4_1.x, q4_1.y, xh1) * s1a
                    + dot16_nvfp4_prmt_h2(q4_1.z, q4_1.w, xh1 + 8) * s1b;

        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            part0 += __shfl_down_sync(hmask, part0, off, 16);
            part1 += __shfl_down_sync(hmask, part1, off, 16);
        }
        if (hl == 0) {
            float eb0 = qw_bf16_to_f32(qw_f32_to_bf16(part0));
            routed_sum = fmaf(eb0, s_w[slot], routed_sum);
            float eb1 = qw_bf16_to_f32(qw_f32_to_bf16(part1));
            routed_sum = fmaf(eb1, s_w[slot + 1], routed_sum);
        }
    }

    const uint4 *sd = (const uint4 *)(shared_down + (size_t)row * 512u);
    uint4 sw0 = __ldcs(sd + hl);
    uint4 sw1 = __ldcs(sd + hl + 16);
    uint4 sw2 = __ldcs(sd + hl + 32);
    uint4 sw3 = __ldcs(sd + hl + 48);
    uint4 sw[4] = {sw0, sw1, sw2, sw3};

    float sh_part = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; it++) {
        int idx = hl + it * 16;
        uint4 wv = sw[it];
        const float *xp = s_sh[idx];
        float4 x0 = *((const float4 *)(xp));
        float4 x1 = *((const float4 *)(xp + 4));
        sh_part = fmaf(moe_bf16_lo(wv.x), x0.x, sh_part);
        sh_part = fmaf(moe_bf16_hi(wv.x), x0.y, sh_part);
        sh_part = fmaf(moe_bf16_lo(wv.y), x0.z, sh_part);
        sh_part = fmaf(moe_bf16_hi(wv.y), x0.w, sh_part);
        sh_part = fmaf(moe_bf16_lo(wv.z), x1.x, sh_part);
        sh_part = fmaf(moe_bf16_hi(wv.z), x1.y, sh_part);
        sh_part = fmaf(moe_bf16_lo(wv.w), x1.z, sh_part);
        sh_part = fmaf(moe_bf16_hi(wv.w), x1.w, sh_part);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sh_part += __shfl_down_sync(hmask, sh_part, off, 16);
    }

    if (hl == 0) {
        float routed_b = qw_bf16_to_f32(qw_f32_to_bf16(routed_sum));
        float sh_b = qw_bf16_to_f32(qw_f32_to_bf16(sh_part));
        branch_out[row] = qw_f32_to_bf16(routed_b + s_sh_sig * sh_b);
    }
}

extern "C" cudaError_t qw_moe_router_and_shared_gate_up_fast(
    const uint16_t *cur,
    const uint16_t *router_gate,
    const uint16_t *shared_gate,
    const uint16_t *shared_up,
    const uint16_t *shared_gate_inp,
    uint16_t *router_logits_out,
    uint16_t *sh_act_out,
    uint16_t *sh_scalar_out,
    cudaStream_t stream
) {
    moe_router_shared_gate_up_kernel<<<641, 128, 0, stream>>>(
        cur, router_gate, shared_gate, shared_up, shared_gate_inp,
        router_logits_out, sh_act_out, sh_scalar_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_router_topk_fast(
    const uint16_t *router_logits,
    int32_t *top_idx_out,
    uint16_t *top_w_out,
    cudaStream_t stream
) {
    moe_router_topk_fast_kernel<<<1, 32, 0, stream>>>(router_logits, top_idx_out, top_w_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_gate_up_swiglu_nvfp4_fast(
    const uint16_t *x,
    const int32_t *top_idx,
    const uint8_t *gu_qdata,
    const uint8_t *gu_scales,
    const float *gu_tscale,
    uint16_t *exp_act_out,
    cudaStream_t stream
) {
    dim3 grid(64, 8);
    moe_gate_up_swiglu_nvfp4_fast_kernel<0><<<grid, 128, 0, stream>>>(
        x, top_idx, NULL, gu_qdata, gu_scales, gu_tscale, NULL, NULL, exp_act_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_topk_and_gate_up_nvfp4_fast(
    const uint16_t *x,
    const uint16_t *router_logits,
    const uint8_t *gu_qdata,
    const uint8_t *gu_scales,
    const float *gu_tscale,
    int32_t *top_idx_out,
    uint16_t *top_w_out,
    uint16_t *exp_act_out,
    cudaStream_t stream
) {
    dim3 grid(64, 8);
    moe_gate_up_swiglu_nvfp4_fast_kernel<1><<<grid, 128, 0, stream>>>(
        x, NULL, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_down_shared_combine_fast(
    const uint16_t *exp_act,
    const int32_t *top_idx,
    const uint16_t *top_w,
    const uint8_t *dn_qdata,
    const uint8_t *dn_scales,
    const float *dn_tscale,
    const uint16_t *sh_act,
    const uint16_t *shared_down,
    const uint16_t *sh_scalar,
    uint16_t *branch_out,
    cudaStream_t stream
) {
    moe_down_shared_combine_fast_kernel<<<512, 64, 0, stream>>>(
        exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale,
        sh_act, shared_down, sh_scalar, branch_out);
    return cudaGetLastError();
}
