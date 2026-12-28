#include "dense_i8.h"
#include "common.cuh"
#include "dequant.h"
#include "hc_fast.h"
#include "norm.h"

#include <cuda_fp16.h>
#include <string.h>

__device__ __forceinline__ float i8_bf16_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float i8_bf16_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

/*
 * Bit-exact int8x4 -> fp32 dot using PRMT + magic float bias (ZERO I2F pipe!).
 * u = q32 ^ 0x80808080 maps signed [-128..127] -> unsigned [0..255].
 * 0x4B000000 | byte_k = 8388608.0f + (w + 128) = 8388736.0f + w (100% exact in fp32).
 */
__device__ __forceinline__ float dot4_i8_f32(uint32_t q32, float x0, float x1, float x2, float x3) {
    uint32_t u = q32 ^ 0x80808080u;
    float w0 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u)) - 8388736.0f;
    float w1 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7651u)) - 8388736.0f;
    float w2 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652u)) - 8388736.0f;
    float w3 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653u)) - 8388736.0f;
    float acc = w0 * x0;
    acc = fmaf(w1, x1, acc);
    acc = fmaf(w2, x2, acc);
    acc = fmaf(w3, x3, acc);
    return acc;
}

__device__ __forceinline__ float dot16_i8_smem(uint4 q4, const float *xp) {
    float4 x0 = *((const float4 *)(xp));
    float4 x1 = *((const float4 *)(xp + 4));
    float4 x2 = *((const float4 *)(xp + 8));
    float4 x3 = *((const float4 *)(xp + 12));
    float acc = dot4_i8_f32(q4.x, x0.x, x0.y, x0.z, x0.w);
    acc += dot4_i8_f32(q4.y, x1.x, x1.y, x1.z, x1.w);
    acc += dot4_i8_f32(q4.z, x2.x, x2.y, x2.z, x2.w);
    acc += dot4_i8_f32(q4.w, x3.x, x3.y, x3.z, x3.w);
    return acc;
}

__device__ __forceinline__ float dot16_i8_bf16u4(uint4 q4, uint4 xa, uint4 xb) {
    float acc = dot4_i8_f32(q4.x, i8_bf16_lo(xa.x), i8_bf16_hi(xa.x), i8_bf16_lo(xa.y), i8_bf16_hi(xa.y));
    acc += dot4_i8_f32(q4.y, i8_bf16_lo(xa.z), i8_bf16_hi(xa.z), i8_bf16_lo(xa.w), i8_bf16_hi(xa.w));
    acc += dot4_i8_f32(q4.z, i8_bf16_lo(xb.x), i8_bf16_hi(xb.x), i8_bf16_lo(xb.y), i8_bf16_hi(xb.y));
    acc += dot4_i8_f32(q4.w, i8_bf16_lo(xb.z), i8_bf16_hi(xb.z), i8_bf16_lo(xb.w), i8_bf16_hi(xb.w));
    return acc;
}

__device__ __forceinline__ void i8_unpack4(uint32_t q32, float &w0, float &w1, float &w2, float &w3) {
    uint32_t u = q32 ^ 0x80808080u;
    w0 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u)) - 8388736.0f;
    w1 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7651u)) - 8388736.0f;
    w2 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652u)) - 8388736.0f;
    w3 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653u)) - 8388736.0f;
}

__device__ __forceinline__ float i8_dot4_pre(
    float w0, float w1, float w2, float w3,
    float x0, float x1, float x2, float x3
) {
    float acc = w0 * x0;
    acc = fmaf(w1, x1, acc);
    acc = fmaf(w2, x2, acc);
    acc = fmaf(w3, x3, acc);
    return acc;
}

/* ======================= NAIVE TWINS & CHUNK PREFILL ======================= */

template <int OUT_F32>
__global__ void gemv_i8_naive_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ x,
    uint16_t * __restrict__ y_bf16,
    float * __restrict__ y_f32,
    int M,
    int K
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= M) return;

    const int8_t *w_row = W_q + (size_t)warp_global * (size_t)K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf((float)w_row[k], qw_bf16_to_f32(x[k]), acc);
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        float val = acc * W_s[warp_global];
        if (OUT_F32) y_f32[warp_global] = val;
        else y_bf16[warp_global] = qw_f32_to_bf16(val);
    }
}

__global__ void gemm_i8_naive_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y,
    int T,
    int M,
    int K
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (m >= M || t >= T) return;

    const int8_t *w_row = W_q + (size_t)m * (size_t)K;
    const uint16_t *x_row = X + (size_t)t * (size_t)K;
    float acc = 0.0f;
    if ((K & 15) == 0 && (((uintptr_t)w_row & 15u) == 0u) && (((uintptr_t)x_row & 15u) == 0u)) {
        const uint4 *w16 = (const uint4 *)w_row;
        const uint4 *x8 = (const uint4 *)x_row;
        int k16 = K >> 4;
        for (int i = 0; i < k16; i++) {
            acc += dot16_i8_bf16u4(w16[i], x8[i * 2], x8[i * 2 + 1]);
        }
    } else {
        for (int k = 0; k < K; k++) {
            acc = fmaf((float)w_row[k], qw_bf16_to_f32(x_row[k]), acc);
        }
    }
    Y[(size_t)t * (size_t)M + (size_t)m] = qw_f32_to_bf16(acc * W_s[m]);
}

/* Chunked HC helpers (mirroring prefill_ops.cu, using INT8 GEMM). */
__global__ void i8_hc_down_act_chunk_kernel(uint16_t *lo, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * 256) return;
    uint16_t sc = qw_f32_to_bf16(qw_bf16_to_f32(lo[i]) * 0.25f);
    lo[i] = bf16_silu(sc);
}

__global__ void i8_hc_inject_act_chunk_kernel(uint16_t *inj, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * 4) return;
    uint16_t sc = qw_f32_to_bf16(qw_bf16_to_f32(inj[i]) * 0.25f);
    uint16_t sig = bf16_sigmoid(sc);
    inj[i] = qw_f32_to_bf16(2.0f * qw_bf16_to_f32(sig));
}

__global__ void i8_hc_gate_mean_chunk_kernel(
    const uint16_t * __restrict__ up,
    const uint16_t * __restrict__ xn,
    uint16_t * __restrict__ mixed_out,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = idx / 2048;
    int d = idx % 2048;
    if (t >= T) return;
    const uint16_t *u = up + (size_t)t * 8192u;
    const uint16_t *x = xn + (size_t)t * 8192u;
    float sum = 0.0f;
    for (int s = 0; s < 4; s++) {
        uint16_t g = bf16_sigmoid(u[s * 2048 + d]);
        uint16_t p = qw_f32_to_bf16(qw_bf16_to_f32(g) * qw_bf16_to_f32(x[s * 2048 + d]));
        sum += qw_bf16_to_f32(p);
    }
    mixed_out[(size_t)t * 2048u + (size_t)d] = qw_f32_to_bf16(sum * 0.25f);
}

__global__ void i8_ple_gate_chunk_kernel(
    const uint16_t * __restrict__ key_normed,
    const uint16_t * __restrict__ query_normed,
    const uint16_t * __restrict__ val,
    uint16_t * __restrict__ gated_out,
    int T
) {
    int t = blockIdx.y;
    int s = blockIdx.x;
    int tid = threadIdx.x;
    if (t >= T || s >= 4) return;
    const uint16_t *kp = key_normed + (size_t)t * 8192u + (size_t)s * 2048u;
    const uint16_t *qp = query_normed + (size_t)t * 8192u + (size_t)s * 2048u;
    const uint16_t *vp = val + (size_t)t * 2048u;
    uint16_t *gp = gated_out + (size_t)t * 8192u + (size_t)s * 2048u;

    float dot = 0.0f;
    for (int d = tid; d < 2048; d += 256) {
        dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(kp[d]) * qw_bf16_to_f32(qp[d])));
    }
    __shared__ float smem[8];
    int lane = tid & 31, warp = tid >> 5;
    dot = warp_sum_f32(dot);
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

__global__ void i8_ple_dilated_conv_chunk_kernel(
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
        uint16_t cur = gated_normed[(size_t)t * 8192u + (size_t)c];
        float acc = w0 * qw_bf16_to_f32(s[0])
                  + w1 * qw_bf16_to_f32(s[3])
                  + w2 * qw_bf16_to_f32(s[6])
                  + w3 * qw_bf16_to_f32(cur);
        #pragma unroll
        for (int j = 0; j < 8; j++) s[j] = s[j + 1];
        s[8] = cur;
        uint16_t ca = bf16_silu(qw_f32_to_bf16(acc));
        ple_out[(size_t)t * 8192u + (size_t)c] =
            qw_f32_to_bf16(qw_bf16_to_f32(gated[(size_t)t * 8192u + (size_t)c]) + qw_bf16_to_f32(ca));
    }
    #pragma unroll
    for (int j = 0; j < 9; j++) st[j] = s[j];
}

__global__ void i8_swiglu_inplace_kernel(uint16_t *gate, const uint16_t *up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    gate[i] = qw_f32_to_bf16(f32_silu(qw_bf16_to_f32(gate[i])) * qw_bf16_to_f32(up[i]));
}

__global__ void i8_moe_add_shared_chunk_kernel(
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

/* ======================= FAST STAGE 5 INT8 DECODE KERNELS ======================= */

/*
 * Fast INT8 GEMV for K <= 4096, K % 16 == 0:
 * Caches x[K] in smem as FP32 (8 KB for K=2048, 16 KB for K=4096).
 * Each warp computes ROWS_PER_WARP output rows using __ldcs uint4 (16 INT8s/load) + PRMT magic bias.
 */
template <int WARPS, int ROWS_PER_WARP, int OUT_F32>
__global__ void gemv_i8_smem_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ x,
    uint16_t * __restrict__ y_bf16,
    float * __restrict__ y_f32,
    int M,
    int K
) {
    extern __shared__ float s_x[];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k8 = K >> 3;
    int k16 = K >> 4;

    const uint4 *x8 = (const uint4 *)x;
    for (int i = tid; i < k8; i += WARPS * 32) {
        uint4 xv = x8[i];
        int base = i << 3;
        s_x[base + 0] = i8_bf16_lo(xv.x);
        s_x[base + 1] = i8_bf16_hi(xv.x);
        s_x[base + 2] = i8_bf16_lo(xv.y);
        s_x[base + 3] = i8_bf16_hi(xv.y);
        s_x[base + 4] = i8_bf16_lo(xv.z);
        s_x[base + 5] = i8_bf16_hi(xv.z);
        s_x[base + 6] = i8_bf16_lo(xv.w);
        s_x[base + 7] = i8_bf16_hi(xv.w);
    }
    __syncthreads();

    int row_base = (blockIdx.x * WARPS + warp_id) * ROWS_PER_WARP;
    if (row_base >= M) return;

    if (ROWS_PER_WARP == 2 && row_base + 1 < M) {
        const uint4 *w0 = (const uint4 *)(W_q + (size_t)row_base * (size_t)K);
        const uint4 *w1 = (const uint4 *)(W_q + (size_t)(row_base + 1) * (size_t)K);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int i = lane; i < k16; i += 32) {
            const float *xp = s_x + (i << 4);
            uint4 q0 = __ldcs(w0 + i);
            uint4 q1 = __ldcs(w1 + i);
            float4 x0 = *((const float4 *)(xp));
            float4 x1 = *((const float4 *)(xp + 4));
            float4 x2 = *((const float4 *)(xp + 8));
            float4 x3 = *((const float4 *)(xp + 12));
            acc0 += dot4_i8_f32(q0.x, x0.x, x0.y, x0.z, x0.w)
                  + dot4_i8_f32(q0.y, x1.x, x1.y, x1.z, x1.w)
                  + dot4_i8_f32(q0.z, x2.x, x2.y, x2.z, x2.w)
                  + dot4_i8_f32(q0.w, x3.x, x3.y, x3.z, x3.w);
            acc1 += dot4_i8_f32(q1.x, x0.x, x0.y, x0.z, x0.w)
                  + dot4_i8_f32(q1.y, x1.x, x1.y, x1.z, x1.w)
                  + dot4_i8_f32(q1.z, x2.x, x2.y, x2.z, x2.w)
                  + dot4_i8_f32(q1.w, x3.x, x3.y, x3.z, x3.w);
        }
        acc0 = warp_sum_f32(acc0);
        acc1 = warp_sum_f32(acc1);
        if (lane == 0) {
            float v0 = acc0 * W_s[row_base];
            float v1 = acc1 * W_s[row_base + 1];
            if (OUT_F32) {
                y_f32[row_base] = v0;
                y_f32[row_base + 1] = v1;
            } else {
                y_bf16[row_base] = qw_f32_to_bf16(v0);
                y_bf16[row_base + 1] = qw_f32_to_bf16(v1);
            }
        }
    } else {
        for (int r = 0; r < ROWS_PER_WARP; r++) {
            int row = row_base + r;
            if (row >= M) break;
            const uint4 *wr = (const uint4 *)(W_q + (size_t)row * (size_t)K);
            float acc = 0.0f;
            for (int i = lane; i < k16; i += 32) {
                acc += dot16_i8_smem(__ldcs(wr + i), s_x + (i << 4));
            }
            acc = warp_sum_f32(acc);
            if (lane == 0) {
                float v = acc * W_s[row];
                if (OUT_F32) y_f32[row] = v;
                else y_bf16[row] = qw_f32_to_bf16(v);
            }
        }
    }
}

/* Zero-smem L1-cached INT8 GEMV for K=4096 (out_proj / o_proj, 4 warps/block = 512 blocks, 2x MLP). */
template <int WARPS>
__global__ void gemv_i8_l1_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ x,
    uint16_t * __restrict__ y_bf16,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS + warp_id;
    if (row >= M) return;

    int k16 = K >> 4;
    const uint4 *wr = (const uint4 *)(W_q + (size_t)row * (size_t)K);
    const uint4 *x8 = (const uint4 *)x;

    float acc = 0.0f;
    int i = lane;
    for (; i + 96 < k16; i += 128) {
        uint4 q0 = __ldcs(wr + i);
        uint4 q1 = __ldcs(wr + i + 32);
        uint4 q2 = __ldcs(wr + i + 64);
        uint4 q3 = __ldcs(wr + i + 96);
        uint4 xa0 = __ldg(x8 + i * 2),          xb0 = __ldg(x8 + i * 2 + 1);
        uint4 xa1 = __ldg(x8 + (i + 32) * 2),   xb1 = __ldg(x8 + (i + 32) * 2 + 1);
        uint4 xa2 = __ldg(x8 + (i + 64) * 2),   xb2 = __ldg(x8 + (i + 64) * 2 + 1);
        uint4 xa3 = __ldg(x8 + (i + 96) * 2),   xb3 = __ldg(x8 + (i + 96) * 2 + 1);
        acc += dot16_i8_bf16u4(q0, xa0, xb0);
        acc += dot16_i8_bf16u4(q1, xa1, xb1);
        acc += dot16_i8_bf16u4(q2, xa2, xb2);
        acc += dot16_i8_bf16u4(q3, xa3, xb3);
    }
    for (; i < k16; i += 32) {
        uint4 q0 = __ldcs(wr + i);
        acc += dot16_i8_bf16u4(q0, __ldg(x8 + i * 2), __ldg(x8 + i * 2 + 1));
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        y_bf16[row] = qw_f32_to_bf16(acc * W_s[row]);
    }
}

/*
 * Fused 2-way or 4-way INT8 GEMV sharing compact BF16 smem-cached x[K] (4 KB at K=2048 -> 100%
 * 48-warp/SM occupancy at WARPS=8) with ROWS_PER_WARP=2 (2x weight MLP, 2x fewer smem & unpack ops).
 */
template <int WARPS, int N_MATS>
__global__ void gemv_multi_i8_smem_kernel(
    const int8_t * __restrict__ W0_q, const float * __restrict__ W0_s, uint16_t * __restrict__ y0, int M0,
    const int8_t * __restrict__ W1_q, const float * __restrict__ W1_s, uint16_t * __restrict__ y1, int M1,
    const int8_t * __restrict__ W2_q, const float * __restrict__ W2_s, uint16_t * __restrict__ y2, int M2,
    const int8_t * __restrict__ W3_q, const float * __restrict__ W3_s, uint16_t * __restrict__ y3, int M3,
    const uint16_t * __restrict__ x,
    int K
) {
    extern __shared__ uint4 s_x8[];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k8 = K >> 3;
    int k16 = K >> 4;

    const uint4 *x8 = (const uint4 *)x;
    for (int i = tid; i < k8; i += WARPS * 32) {
        s_x8[i] = x8[i];
    }
    __syncthreads();

    int g0 = (blockIdx.x * WARPS + warp_id) * 2;
    int M01 = M0 + M1;
    int M012 = M01 + (N_MATS > 2 ? M2 : 0);
    int M_tot = M012 + (N_MATS > 3 ? M3 : 0);
    if (g0 >= M_tot) return;

    const int8_t *Wq = NULL;
    const float *Ws = NULL;
    uint16_t *y = NULL;
    int row = 0;
    int m_rem = 0;

    if (g0 < M0) {
        Wq = W0_q; Ws = W0_s; y = y0; row = g0; m_rem = M0 - g0;
    } else if (g0 < M01) {
        Wq = W1_q; Ws = W1_s; y = y1; row = g0 - M0; m_rem = M01 - g0;
    } else if (N_MATS > 2 && g0 < M012) {
        Wq = W2_q; Ws = W2_s; y = y2; row = g0 - M01; m_rem = M012 - g0;
    } else {
        Wq = W3_q; Ws = W3_s; y = y3; row = g0 - M012; m_rem = M_tot - g0;
    }

    if (m_rem >= 2) {
        const uint4 *w0 = (const uint4 *)(Wq + (size_t)row * (size_t)K);
        const uint4 *w1 = (const uint4 *)(Wq + (size_t)(row + 1) * (size_t)K);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int i = lane; i < k16; i += 32) {
            uint4 q0 = __ldcs(w0 + i);
            uint4 q1 = __ldcs(w1 + i);
            uint4 xa = s_x8[i * 2];
            uint4 xb = s_x8[i * 2 + 1];
            acc0 += dot16_i8_bf16u4(q0, xa, xb);
            acc1 += dot16_i8_bf16u4(q1, xa, xb);
        }
        acc0 = warp_sum_f32(acc0);
        acc1 = warp_sum_f32(acc1);
        if (lane == 0) {
            y[row] = qw_f32_to_bf16(acc0 * Ws[row]);
            y[row + 1] = qw_f32_to_bf16(acc1 * Ws[row + 1]);
        }
    } else {
        for (int r = 0; r < 2; r++) {
            int g = g0 + r;
            if (g >= M_tot) break;
            if (g < M0) { Wq = W0_q; Ws = W0_s; y = y0; row = g; }
            else if (g < M01) { Wq = W1_q; Ws = W1_s; y = y1; row = g - M0; }
            else if (N_MATS > 2 && g < M012) { Wq = W2_q; Ws = W2_s; y = y2; row = g - M01; }
            else { Wq = W3_q; Ws = W3_s; y = y3; row = g - M012; }
            const uint4 *wr = (const uint4 *)(Wq + (size_t)row * (size_t)K);
            float acc = 0.0f;
            for (int i = lane; i < k16; i += 32) {
                acc += dot16_i8_bf16u4(__ldcs(wr + i), s_x8[i * 2], s_x8[i * 2 + 1]);
            }
            acc = warp_sum_f32(acc);
            if (lane == 0) {
                y[row] = qw_f32_to_bf16(acc * Ws[row]);
            }
        }
    }
}

/*
 * B=1 fused 4-way GDN in_proj + depthwise causal conv1d (kernel=4, history=3) + SiLU:
 *   W0 (M0=8192) epilogue updates conv_state[row] and writes y0_conv[row] directly (0-ULP bit-exact),
 *   skipping the s->qkv HBM write+read round-trip and eliminating 30 kernel launches/tok.
 */
template <int WARPS>
__global__ void gemv4_i8_gdn_conv1d_smem_kernel(
    const int8_t * __restrict__ W0_q, const float * __restrict__ W0_s, uint16_t * __restrict__ y0_conv, int M0,
    const int8_t * __restrict__ W1_q, const float * __restrict__ W1_s, uint16_t * __restrict__ y1, int M1,
    const int8_t * __restrict__ W2_q, const float * __restrict__ W2_s, uint16_t * __restrict__ y2, int M2,
    const int8_t * __restrict__ W3_q, const float * __restrict__ W3_s, uint16_t * __restrict__ y3, int M3,
    const uint16_t * __restrict__ x,
    int K,
    const uint16_t * __restrict__ conv_w,
    uint16_t * __restrict__ conv_state
) {
    extern __shared__ uint4 s_x8[];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k8 = K >> 3;
    int k16 = K >> 4;

    const uint4 *x8 = (const uint4 *)x;
    for (int i = tid; i < k8; i += WARPS * 32) {
        s_x8[i] = x8[i];
    }
    __syncthreads();

    int g0 = (blockIdx.x * WARPS + warp_id) * 2;
    int M01 = M0 + M1;
    int M012 = M01 + M2;
    int M_tot = M012 + M3;
    if (g0 >= M_tot) return;

    const int8_t *Wq = NULL;
    const float *Ws = NULL;
    uint16_t *y = NULL;
    int row = 0;
    int m_rem = 0;
    int is_qkv = 0;

    if (g0 < M0) {
        Wq = W0_q; Ws = W0_s; y = y0_conv; row = g0; m_rem = M0 - g0; is_qkv = 1;
    } else if (g0 < M01) {
        Wq = W1_q; Ws = W1_s; y = y1; row = g0 - M0; m_rem = M01 - g0;
    } else if (g0 < M012) {
        Wq = W2_q; Ws = W2_s; y = y2; row = g0 - M01; m_rem = M012 - g0;
    } else {
        Wq = W3_q; Ws = W3_s; y = y3; row = g0 - M012; m_rem = M_tot - g0;
    }

    if (m_rem >= 2) {
        const uint4 *w0 = (const uint4 *)(Wq + (size_t)row * (size_t)K);
        const uint4 *w1 = (const uint4 *)(Wq + (size_t)(row + 1) * (size_t)K);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int i = lane; i < k16; i += 32) {
            uint4 q0 = __ldcs(w0 + i);
            uint4 q1 = __ldcs(w1 + i);
            uint4 xa = s_x8[i * 2];
            uint4 xb = s_x8[i * 2 + 1];
            acc0 += dot16_i8_bf16u4(q0, xa, xb);
            acc1 += dot16_i8_bf16u4(q1, xa, xb);
        }
        acc0 = warp_sum_f32(acc0);
        acc1 = warp_sum_f32(acc1);
        if (is_qkv) {
            float v1 = __shfl_sync(0xFFFFFFFFu, acc1, 0);
            if (lane < 2) {
                int c = row + lane;
                float av = (lane == 0) ? acc0 : v1;
                uint16_t x_cur = qw_f32_to_bf16(av * Ws[c]);
                uint16_t *st = conv_state + (size_t)c * 3u;
                uint2 wv = ((const uint2 *)conv_w)[c];
                uint16_t s0 = st[0];
                uint16_t s1 = st[1];
                uint16_t s2 = st[2];
                float cacc = i8_bf16_lo(wv.x) * qw_bf16_to_f32(s0);
                cacc = fmaf(i8_bf16_hi(wv.x), qw_bf16_to_f32(s1), cacc);
                cacc = fmaf(i8_bf16_lo(wv.y), qw_bf16_to_f32(s2), cacc);
                cacc = fmaf(i8_bf16_hi(wv.y), qw_bf16_to_f32(x_cur), cacc);
                st[0] = s1;
                st[1] = s2;
                st[2] = x_cur;
                y[c] = bf16_silu(qw_f32_to_bf16(cacc));
            }
        } else if (lane == 0) {
            y[row] = qw_f32_to_bf16(acc0 * Ws[row]);
            y[row + 1] = qw_f32_to_bf16(acc1 * Ws[row + 1]);
        }
    } else {
        for (int r = 0; r < 2; r++) {
            int g = g0 + r;
            if (g >= M_tot) break;
            int qkv_r = 0;
            if (g < M0) { Wq = W0_q; Ws = W0_s; y = y0_conv; row = g; qkv_r = 1; }
            else if (g < M01) { Wq = W1_q; Ws = W1_s; y = y1; row = g - M0; }
            else if (g < M012) { Wq = W2_q; Ws = W2_s; y = y2; row = g - M01; }
            else { Wq = W3_q; Ws = W3_s; y = y3; row = g - M012; }
            const uint4 *wr = (const uint4 *)(Wq + (size_t)row * (size_t)K);
            float acc = 0.0f;
            for (int i = lane; i < k16; i += 32) {
                acc += dot16_i8_bf16u4(__ldcs(wr + i), s_x8[i * 2], s_x8[i * 2 + 1]);
            }
            acc = warp_sum_f32(acc);
            if (lane == 0) {
                uint16_t x_cur = qw_f32_to_bf16(acc * Ws[row]);
                if (qkv_r) {
                    uint16_t *st = conv_state + (size_t)row * 3u;
                    uint2 wv = ((const uint2 *)conv_w)[row];
                    uint16_t s0 = st[0];
                    uint16_t s1 = st[1];
                    uint16_t s2 = st[2];
                    float cacc = i8_bf16_lo(wv.x) * qw_bf16_to_f32(s0);
                    cacc = fmaf(i8_bf16_hi(wv.x), qw_bf16_to_f32(s1), cacc);
                    cacc = fmaf(i8_bf16_lo(wv.y), qw_bf16_to_f32(s2), cacc);
                    cacc = fmaf(i8_bf16_hi(wv.y), qw_bf16_to_f32(x_cur), cacc);
                    st[0] = s1;
                    st[1] = s2;
                    st[2] = x_cur;
                    y[row] = bf16_silu(qw_f32_to_bf16(cacc));
                } else {
                    y[row] = x_cur;
                }
            }
        }
    }
}

typedef struct {
    uint16_t *p[4];
} qw_i8_conv_slots4_t;

/*
 * Batched single-unpack zero-smem L1-cached fused 4-way GDN in_proj + causal conv1d + SiLU:
 *   MODE == 1: speculative verify (B=1..8): updates conv_state to post-b=0 and saves b=1..B-1 raw qkv to spec_qkv_in.
 *   MODE == 2: continuous batching (B=1..4): updates each seq's independent conv_slots.p[d_seq_slots[b]].
 *   MODE == 3: ping-pong speculative verify (B=1..8): reads conv_state_in (read-only!), writes post-(B-1) to
 *              conv_state_out, and saves b=0..B-2 raw qkv inputs to spec_qkv_in for non-full-accept commit.
 *   Unpacks each INT8 weight byte ONCE across all B tokens with 128-bit LDG and 0-ULP bit-exact FP32 sum order!
 */
template <int B, int MODE>
__global__ void gemv4_i8_gdn_conv1d_batch_kernel(
    const int8_t * __restrict__ W0_q, const float * __restrict__ W0_s, uint16_t * __restrict__ Y0_conv, int M0,
    const int8_t * __restrict__ W1_q, const float * __restrict__ W1_s, uint16_t * __restrict__ Y1, int M1,
    const int8_t * __restrict__ W2_q, const float * __restrict__ W2_s, uint16_t * __restrict__ Y2, int M2,
    const int8_t * __restrict__ W3_q, const float * __restrict__ W3_s, uint16_t * __restrict__ Y3, int M3,
    const uint16_t * __restrict__ X,
    int K,
    const uint16_t * __restrict__ conv_w,
    uint16_t * __restrict__ conv_state,
    uint16_t * __restrict__ conv_state_out,
    uint16_t * __restrict__ spec_qkv_in,
    qw_i8_conv_slots4_t conv_slots,
    const int * __restrict__ d_seq_slots
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.x * 4 + warp_id;
    int M01 = M0 + M1;
    int M012 = M01 + M2;
    int M_tot = M012 + M3;
    if (g >= M_tot) return;

    const int8_t *Wq;
    const float *Ws;
    uint16_t *Y;
    int M_loc;
    int row;
    int is_qkv = 0;
    if (g < M0) {
        Wq = W0_q; Ws = W0_s; Y = Y0_conv; M_loc = M0; row = g; is_qkv = 1;
    } else if (g < M01) {
        Wq = W1_q; Ws = W1_s; Y = Y1; M_loc = M1; row = g - M0;
    } else if (g < M012) {
        Wq = W2_q; Ws = W2_s; Y = Y2; M_loc = M2; row = g - M01;
    } else {
        Wq = W3_q; Ws = W3_s; Y = Y3; M_loc = M3; row = g - M012;
    }

    int k16 = K >> 4;
    const uint4 *wr = (const uint4 *)(Wq + (size_t)row * (size_t)K);
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.0f;

    for (int i = lane; i < k16; i += 32) {
        uint4 q4 = __ldcs(wr + i);
        float p[B];
        float w0, w1, w2, w3, w4, w5, w6, w7;
        i8_unpack4(q4.x, w0, w1, w2, w3);
        i8_unpack4(q4.y, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
            uint4 xa = __ldg(x8 + i * 2);
            float d0 = i8_dot4_pre(w0, w1, w2, w3, i8_bf16_lo(xa.x), i8_bf16_hi(xa.x), i8_bf16_lo(xa.y), i8_bf16_hi(xa.y));
            float d1 = i8_dot4_pre(w4, w5, w6, w7, i8_bf16_lo(xa.z), i8_bf16_hi(xa.z), i8_bf16_lo(xa.w), i8_bf16_hi(xa.w));
            p[b] = d0 + d1;
        }
        i8_unpack4(q4.z, w0, w1, w2, w3);
        i8_unpack4(q4.w, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
            uint4 xb = __ldg(x8 + i * 2 + 1);
            p[b] += i8_dot4_pre(w0, w1, w2, w3, i8_bf16_lo(xb.x), i8_bf16_hi(xb.x), i8_bf16_lo(xb.y), i8_bf16_hi(xb.y));
            p[b] += i8_dot4_pre(w4, w5, w6, w7, i8_bf16_lo(xb.z), i8_bf16_hi(xb.z), i8_bf16_lo(xb.w), i8_bf16_hi(xb.w));
            acc[b] += p[b];
        }
    }

    float sc = Ws[row];
    #pragma unroll
    for (int b = 0; b < B; b++) {
        acc[b] = warp_sum_f32(acc[b]);
    }
    if (lane == 0) {
        if (!is_qkv) {
            #pragma unroll
            for (int b = 0; b < B; b++) {
                Y[(size_t)b * (size_t)M_loc + (size_t)row] = qw_f32_to_bf16(acc[b] * sc);
            }
        } else if (MODE == 1) {
            uint16_t *st = conv_state + (size_t)row * 3u;
            uint2 wv = ((const uint2 *)conv_w)[row];
            float cw0 = i8_bf16_lo(wv.x), cw1 = i8_bf16_hi(wv.x);
            float cw2 = i8_bf16_lo(wv.y), cw3 = i8_bf16_hi(wv.y);
            uint16_t s0 = st[0], s1 = st[1], s2 = st[2];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                uint16_t x_cur = qw_f32_to_bf16(acc[b] * sc);
                float cacc = cw0 * qw_bf16_to_f32(s0);
                cacc = fmaf(cw1, qw_bf16_to_f32(s1), cacc);
                cacc = fmaf(cw2, qw_bf16_to_f32(s2), cacc);
                cacc = fmaf(cw3, qw_bf16_to_f32(x_cur), cacc);
                s0 = s1; s1 = s2; s2 = x_cur;
                if (b == 0) {
                    st[0] = s0; st[1] = s1; st[2] = s2;
                } else if (spec_qkv_in) {
                    spec_qkv_in[(size_t)(b - 1) * (size_t)M0 + (size_t)row] = x_cur;
                }
                Y[(size_t)b * (size_t)M0 + (size_t)row] = bf16_silu(qw_f32_to_bf16(cacc));
            }
        } else if (MODE == 3) {
            const uint16_t *st_in = conv_state + (size_t)row * 3u;
            uint16_t *st_out = conv_state_out + (size_t)row * 3u;
            uint2 wv = ((const uint2 *)conv_w)[row];
            float cw0 = i8_bf16_lo(wv.x), cw1 = i8_bf16_hi(wv.x);
            float cw2 = i8_bf16_lo(wv.y), cw3 = i8_bf16_hi(wv.y);
            uint16_t s0 = st_in[0], s1 = st_in[1], s2 = st_in[2];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                uint16_t x_cur = qw_f32_to_bf16(acc[b] * sc);
                float cacc = cw0 * qw_bf16_to_f32(s0);
                cacc = fmaf(cw1, qw_bf16_to_f32(s1), cacc);
                cacc = fmaf(cw2, qw_bf16_to_f32(s2), cacc);
                cacc = fmaf(cw3, qw_bf16_to_f32(x_cur), cacc);
                s0 = s1; s1 = s2; s2 = x_cur;
                if (b < B - 1 && spec_qkv_in) {
                    spec_qkv_in[(size_t)b * (size_t)M0 + (size_t)row] = x_cur;
                }
                Y[(size_t)b * (size_t)M0 + (size_t)row] = bf16_silu(qw_f32_to_bf16(cacc));
            }
            st_out[0] = s0; st_out[1] = s1; st_out[2] = s2;
        } else {
            uint2 wv = ((const uint2 *)conv_w)[row];
            float cw0 = i8_bf16_lo(wv.x), cw1 = i8_bf16_hi(wv.x);
            float cw2 = i8_bf16_lo(wv.y), cw3 = i8_bf16_hi(wv.y);
            #pragma unroll
            for (int b = 0; b < B; b++) {
                int sid = d_seq_slots[b];
                uint16_t *base = (sid == 0) ? conv_slots.p[0]
                               : (sid == 1) ? conv_slots.p[1]
                               : (sid == 2) ? conv_slots.p[2]
                               : conv_slots.p[3];
                uint16_t *st = base + (size_t)row * 3u;
                uint16_t x_cur = qw_f32_to_bf16(acc[b] * sc);
                uint16_t s0 = st[0], s1 = st[1], s2 = st[2];
                float cacc = cw0 * qw_bf16_to_f32(s0);
                cacc = fmaf(cw1, qw_bf16_to_f32(s1), cacc);
                cacc = fmaf(cw2, qw_bf16_to_f32(s2), cacc);
                cacc = fmaf(cw3, qw_bf16_to_f32(x_cur), cacc);
                st[0] = s1; st[1] = s2; st[2] = x_cur;
                Y[(size_t)b * (size_t)M0 + (size_t)row] = bf16_silu(qw_f32_to_bf16(cacc));
            }
        }
    }
}

template <int B>
__device__ __forceinline__ void i8_dot16_bf16smem_pair(
    uint4 q0, uint4 q1,
    const uint4 * __restrict__ s_x8, int k8, int i,
    float *acc0, float *acc1
) {
    float p0[B], p1[B];
    float a0, a1, a2, a3, a4, a5, a6, a7;
    float b0, b1, b2, b3, b4, b5, b6, b7;

    i8_unpack4(q0.x, a0, a1, a2, a3);
    i8_unpack4(q0.y, a4, a5, a6, a7);
    i8_unpack4(q1.x, b0, b1, b2, b3);
    i8_unpack4(q1.y, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xa = s_x8[b * k8 + i * 2];
        float x0 = i8_bf16_lo(xa.x), x1 = i8_bf16_hi(xa.x);
        float x2 = i8_bf16_lo(xa.y), x3 = i8_bf16_hi(xa.y);
        float x4 = i8_bf16_lo(xa.z), x5 = i8_bf16_hi(xa.z);
        float x6 = i8_bf16_lo(xa.w), x7 = i8_bf16_hi(xa.w);
        p0[b] = i8_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3)
              + i8_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        p1[b] = i8_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3)
              + i8_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
    }

    i8_unpack4(q0.z, a0, a1, a2, a3);
    i8_unpack4(q0.w, a4, a5, a6, a7);
    i8_unpack4(q1.z, b0, b1, b2, b3);
    i8_unpack4(q1.w, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xb = s_x8[b * k8 + i * 2 + 1];
        float x0 = i8_bf16_lo(xb.x), x1 = i8_bf16_hi(xb.x);
        float x2 = i8_bf16_lo(xb.y), x3 = i8_bf16_hi(xb.y);
        float x4 = i8_bf16_lo(xb.z), x5 = i8_bf16_hi(xb.z);
        float x6 = i8_bf16_lo(xb.w), x7 = i8_bf16_hi(xb.w);
        p0[b] += i8_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3);
        p0[b] += i8_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        acc0[b] += p0[b];
        p1[b] += i8_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3);
        p1[b] += i8_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
        acc1[b] += p1[b];
    }
}

/*
 * High-bandwidth smem-cached 2-rows/warp fused 4-way GDN in_proj + causal conv1d + SiLU for B=2..4:
 *   8 warps/CTA (256t), __launch_bounds__(256, 4) -> <= 64 regs = 4 CTAs/SM = 32 warps/SM (matching 830 GB/s lm_head!).
 *   Requires even M0, M1, M2, M3 so every warp stays cleanly within 1 matrix with zero live output ptrs in the K-loop.
 */
template <int B, int MODE>
__global__ void __launch_bounds__(256, 4) gemv4_i8_gdn_conv1d_batch_smem_kernel(
    const int8_t * __restrict__ W0_q, const float * __restrict__ W0_s, uint16_t * __restrict__ Y0_conv, int M0,
    const int8_t * __restrict__ W1_q, const float * __restrict__ W1_s, uint16_t * __restrict__ Y1, int M1,
    const int8_t * __restrict__ W2_q, const float * __restrict__ W2_s, uint16_t * __restrict__ Y2, int M2,
    const int8_t * __restrict__ W3_q, const float * __restrict__ W3_s, uint16_t * __restrict__ Y3, int M3,
    const uint16_t * __restrict__ X,
    int K,
    const uint16_t * __restrict__ conv_w,
    uint16_t * __restrict__ conv_state,
    uint16_t * __restrict__ conv_state_out,
    uint16_t * __restrict__ spec_qkv_in,
    qw_i8_conv_slots4_t conv_slots,
    const int * __restrict__ d_seq_slots
) {
    extern __shared__ uint4 s_x8[];
    int tid = threadIdx.x; /* 0..255 */
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k8 = K >> 3;
    int k16 = K >> 4;
    int bk8 = B * k8;

    const uint4 *xg = (const uint4 *)X;
    for (int i = tid; i < bk8; i += 256) {
        s_x8[i] = xg[i];
    }
    __syncthreads();

    int g0 = (blockIdx.x * 8 + warp_id) * 2;
    int M01 = M0 + M1;
    int M012 = M01 + M2;
    int M_tot = M012 + M3;
    if (g0 >= M_tot) return;

    const int8_t *Wq;
    int row;
    if (g0 < M0) { Wq = W0_q; row = g0; }
    else if (g0 < M01) { Wq = W1_q; row = g0 - M0; }
    else if (g0 < M012) { Wq = W2_q; row = g0 - M01; }
    else { Wq = W3_q; row = g0 - M012; }

    const uint4 *w0 = (const uint4 *)(Wq + (size_t)row * (size_t)K);
    const uint4 *w1 = (const uint4 *)(Wq + (size_t)(row + 1) * (size_t)K);
    float acc0[B], acc1[B];
    #pragma unroll
    for (int b = 0; b < B; b++) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    for (int i = lane; i < k16; i += 32) {
        uint4 q0 = __ldcs(w0 + i);
        uint4 q1 = __ldcs(w1 + i);
        i8_dot16_bf16smem_pair<B>(q0, q1, s_x8, k8, i, acc0, acc1);
    }

    float my_acc[B];
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float t0 = warp_sum_f32(acc0[b]);
        float t1 = warp_sum_f32(acc1[b]);
        float t1_b = __shfl_sync(0xFFFFFFFFu, t1, 0);
        my_acc[b] = (lane == 0) ? t0 : t1_b;
    }

    if (lane < 2) {
        const float *Ws;
        uint16_t *Y;
        int M_loc;
        int is_qkv = 0;
        if (g0 < M0) { Ws = W0_s; Y = Y0_conv; M_loc = M0; is_qkv = 1; }
        else if (g0 < M01) { Ws = W1_s; Y = Y1; M_loc = M1; }
        else if (g0 < M012) { Ws = W2_s; Y = Y2; M_loc = M2; }
        else { Ws = W3_s; Y = Y3; M_loc = M3; }

        int c = row + lane;
        float sc = Ws[c];
        if (!is_qkv) {
            #pragma unroll
            for (int b = 0; b < B; b++) {
                Y[(size_t)b * (size_t)M_loc + (size_t)c] = qw_f32_to_bf16(my_acc[b] * sc);
            }
        } else if (MODE == 1) {
            uint16_t *st = conv_state + (size_t)c * 3u;
            uint2 wv = ((const uint2 *)conv_w)[c];
            float cw0 = i8_bf16_lo(wv.x), cw1 = i8_bf16_hi(wv.x);
            float cw2 = i8_bf16_lo(wv.y), cw3 = i8_bf16_hi(wv.y);
            uint16_t s0 = st[0], s1 = st[1], s2 = st[2];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                uint16_t x_cur = qw_f32_to_bf16(my_acc[b] * sc);
                float cacc = cw0 * qw_bf16_to_f32(s0);
                cacc = fmaf(cw1, qw_bf16_to_f32(s1), cacc);
                cacc = fmaf(cw2, qw_bf16_to_f32(s2), cacc);
                cacc = fmaf(cw3, qw_bf16_to_f32(x_cur), cacc);
                s0 = s1; s1 = s2; s2 = x_cur;
                if (b == 0) {
                    st[0] = s0; st[1] = s1; st[2] = s2;
                } else if (spec_qkv_in) {
                    spec_qkv_in[(size_t)(b - 1) * (size_t)M0 + (size_t)c] = x_cur;
                }
                Y[(size_t)b * (size_t)M0 + (size_t)c] = bf16_silu(qw_f32_to_bf16(cacc));
            }
        } else if (MODE == 3) {
            const uint16_t *st_in = conv_state + (size_t)c * 3u;
            uint16_t *st_out = conv_state_out + (size_t)c * 3u;
            uint2 wv = ((const uint2 *)conv_w)[c];
            float cw0 = i8_bf16_lo(wv.x), cw1 = i8_bf16_hi(wv.x);
            float cw2 = i8_bf16_lo(wv.y), cw3 = i8_bf16_hi(wv.y);
            uint16_t s0 = st_in[0], s1 = st_in[1], s2 = st_in[2];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                uint16_t x_cur = qw_f32_to_bf16(my_acc[b] * sc);
                float cacc = cw0 * qw_bf16_to_f32(s0);
                cacc = fmaf(cw1, qw_bf16_to_f32(s1), cacc);
                cacc = fmaf(cw2, qw_bf16_to_f32(s2), cacc);
                cacc = fmaf(cw3, qw_bf16_to_f32(x_cur), cacc);
                s0 = s1; s1 = s2; s2 = x_cur;
                if (b < B - 1 && spec_qkv_in) {
                    spec_qkv_in[(size_t)b * (size_t)M0 + (size_t)c] = x_cur;
                }
                Y[(size_t)b * (size_t)M0 + (size_t)c] = bf16_silu(qw_f32_to_bf16(cacc));
            }
            st_out[0] = s0; st_out[1] = s1; st_out[2] = s2;
        } else {
            uint2 wv = ((const uint2 *)conv_w)[c];
            float cw0 = i8_bf16_lo(wv.x), cw1 = i8_bf16_hi(wv.x);
            float cw2 = i8_bf16_lo(wv.y), cw3 = i8_bf16_hi(wv.y);
            #pragma unroll
            for (int b = 0; b < B; b++) {
                int sid = d_seq_slots[b];
                uint16_t *base = (sid == 0) ? conv_slots.p[0]
                               : (sid == 1) ? conv_slots.p[1]
                               : (sid == 2) ? conv_slots.p[2]
                               : conv_slots.p[3];
                uint16_t *st = base + (size_t)c * 3u;
                uint16_t x_cur = qw_f32_to_bf16(my_acc[b] * sc);
                uint16_t s0 = st[0], s1 = st[1], s2 = st[2];
                float cacc = cw0 * qw_bf16_to_f32(s0);
                cacc = fmaf(cw1, qw_bf16_to_f32(s1), cacc);
                cacc = fmaf(cw2, qw_bf16_to_f32(s2), cacc);
                cacc = fmaf(cw3, qw_bf16_to_f32(x_cur), cacc);
                st[0] = s1; st[1] = s2; st[2] = x_cur;
                Y[(size_t)b * (size_t)M0 + (size_t)c] = bf16_silu(qw_f32_to_bf16(cacc));
            }
        }
    }
}

/*
 * Wave-balanced B=1 INT8 GEMV (K=4096, M=2048 -> 410 CTAs x 160t = exact 5 CTAs/SM!) + HC scatter-add.
 */
template <int WARPS>
__global__ void gemv_i8_l1_hc_scatter_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ x,
    const uint16_t * __restrict__ inject,
    uint16_t * __restrict__ res_hc,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS + warp_id;
    if (row >= M) return;

    int k16 = K >> 4;
    const uint4 *wr = (const uint4 *)(W_q + (size_t)row * (size_t)K);
    const uint4 *x8 = (const uint4 *)x;

    float acc = 0.0f;
    int i = lane;
    for (; i + 96 < k16; i += 128) {
        uint4 q0 = __ldcs(wr + i);
        uint4 q1 = __ldcs(wr + i + 32);
        uint4 q2 = __ldcs(wr + i + 64);
        uint4 q3 = __ldcs(wr + i + 96);
        uint4 xa0 = __ldg(x8 + i * 2),          xb0 = __ldg(x8 + i * 2 + 1);
        uint4 xa1 = __ldg(x8 + (i + 32) * 2),   xb1 = __ldg(x8 + (i + 32) * 2 + 1);
        uint4 xa2 = __ldg(x8 + (i + 64) * 2),   xb2 = __ldg(x8 + (i + 64) * 2 + 1);
        uint4 xa3 = __ldg(x8 + (i + 96) * 2),   xb3 = __ldg(x8 + (i + 96) * 2 + 1);
        acc += dot16_i8_bf16u4(q0, xa0, xb0);
        acc += dot16_i8_bf16u4(q1, xa1, xb1);
        acc += dot16_i8_bf16u4(q2, xa2, xb2);
        acc += dot16_i8_bf16u4(q3, xa3, xb3);
    }
    for (; i < k16; i += 32) {
        uint4 q0 = __ldcs(wr + i);
        acc += dot16_i8_bf16u4(q0, __ldg(x8 + i * 2), __ldg(x8 + i * 2 + 1));
    }
    acc = warp_sum_f32(acc);
    float b_val = 0.0f;
    if (lane == 0) {
        b_val = qw_bf16_to_f32(qw_f32_to_bf16(acc * W_s[row]));
    }
    b_val = __shfl_sync(0xFFFFFFFFu, b_val, 0);
    if (lane < 4) {
        int s = lane;
        float inj = qw_bf16_to_f32(inject[s]);
        size_t off = (size_t)s * 2048u + (size_t)row;
        float v = qw_bf16_to_f32(res_hc[off]);
        uint16_t prod = qw_f32_to_bf16(b_val * inj);
        res_hc[off] = qw_f32_to_bf16(v + qw_bf16_to_f32(prod));
    }
}

/*
 * B=1 3-in-1 fused GDN rmsnorm_gated(32x128) + out_proj(2048x4096) + HC scatter-add:
 *   410 CTAs x 160 threads (5 warps/CTA = exact 5 CTAs/SM = 100% wave balance, 8 KB smem).
 *   0-ULP bit-exact to qw_rmsnorm_gated_bf16_fast + qw_gemv_i8_fast + qw_hc_scatter_add_and_norm_fast.
 */
__global__ void gdn_rmsnorm_gated_out_proj_hc_scatter_i8_kernel(
    const uint16_t * __restrict__ gdn_core,
    const uint16_t * __restrict__ z,
    const uint16_t * __restrict__ norm_w,
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ inject,
    uint16_t * __restrict__ res_hc,
    float eps
) {
    __shared__ __align__(16) uint2 s_x2[1024]; /* 8 KB BF16 [32 heads x 128 dim] */
    int warp_id = threadIdx.x >> 5; /* 0..4 */
    int lane = threadIdx.x & 31;    /* 0..31 */
    int row = blockIdx.x * 5 + warp_id;

    /* Prefetch first 512B of weight row while computing rmsnorm_gated prologue. */
    const uint4 *wr = (const uint4 *)(W_q + (size_t)((row < 2048) ? row : 0) * 4096u);
    uint4 q_pre = (row < 2048) ? __ldcs(wr + lane) : make_uint4(0u, 0u, 0u, 0u);

    uint2 wv = ((const uint2 *)norm_w)[lane];
    float wf0 = i8_bf16_lo(wv.x), wf1 = i8_bf16_hi(wv.x);
    float wf2 = i8_bf16_lo(wv.y), wf3 = i8_bf16_hi(wv.y);

    for (int h = warp_id; h < 32; h += 5) {
        size_t hoff = (size_t)h * 128u;
        uint2 xv = ((const uint2 *)(gdn_core + hoff))[lane];
        uint2 zv = ((const uint2 *)(z + hoff))[lane];
        float xf0 = i8_bf16_lo(xv.x), xf1 = i8_bf16_hi(xv.x);
        float xf2 = i8_bf16_lo(xv.y), xf3 = i8_bf16_hi(xv.y);
        float zf0 = i8_bf16_lo(zv.x), zf1 = i8_bf16_hi(zv.x);
        float zf2 = i8_bf16_lo(zv.y), zf3 = i8_bf16_hi(zv.y);

        float sum_sq = xf0 * xf0 + xf1 * xf1 + xf2 * xf2 + xf3 * xf3;
        sum_sq = warp_sum_f32(sum_sq);
        float inv_rms = __shfl_sync(0xFFFFFFFFu, rsqrtf(sum_sq * (1.0f / 128.0f) + eps), 0);

        uint16_t o0 = qw_f32_to_bf16(qw_bf16_to_f32(qw_f32_to_bf16(wf0 * qw_bf16_to_f32(qw_f32_to_bf16(xf0 * inv_rms)))) * f32_sigmoid(zf0));
        uint16_t o1 = qw_f32_to_bf16(qw_bf16_to_f32(qw_f32_to_bf16(wf1 * qw_bf16_to_f32(qw_f32_to_bf16(xf1 * inv_rms)))) * f32_sigmoid(zf1));
        uint16_t o2 = qw_f32_to_bf16(qw_bf16_to_f32(qw_f32_to_bf16(wf2 * qw_bf16_to_f32(qw_f32_to_bf16(xf2 * inv_rms)))) * f32_sigmoid(zf2));
        uint16_t o3 = qw_f32_to_bf16(qw_bf16_to_f32(qw_f32_to_bf16(wf3 * qw_bf16_to_f32(qw_f32_to_bf16(xf3 * inv_rms)))) * f32_sigmoid(zf3));

        uint2 ov;
        ov.x = (uint32_t)o0 | ((uint32_t)o1 << 16);
        ov.y = (uint32_t)o2 | ((uint32_t)o3 << 16);
        s_x2[h * 32 + lane] = ov;
    }
    __syncthreads();

    if (row >= 2048) return;

    const uint4 *x8 = (const uint4 *)s_x2;
    float acc = 0.0f;
    {
        uint4 q1 = __ldcs(wr + lane + 32);
        uint4 xa0 = x8[lane * 2],          xb0 = x8[lane * 2 + 1];
        uint4 xa1 = x8[(lane + 32) * 2],   xb1 = x8[(lane + 32) * 2 + 1];
        acc += dot16_i8_bf16u4(q_pre, xa0, xb0);
        acc += dot16_i8_bf16u4(q1, xa1, xb1);
    }
    #pragma unroll
    for (int step = 64; step < 256; step += 64) {
        int i = lane + step;
        uint4 q0 = __ldcs(wr + i);
        uint4 q1 = __ldcs(wr + i + 32);
        uint4 xa0 = x8[i * 2],          xb0 = x8[i * 2 + 1];
        uint4 xa1 = x8[(i + 32) * 2],   xb1 = x8[(i + 32) * 2 + 1];
        acc += dot16_i8_bf16u4(q0, xa0, xb0);
        acc += dot16_i8_bf16u4(q1, xa1, xb1);
    }

    acc = warp_sum_f32(acc);
    float b_val = 0.0f;
    if (lane == 0) {
        b_val = qw_bf16_to_f32(qw_f32_to_bf16(acc * W_s[row]));
    }
    b_val = __shfl_sync(0xFFFFFFFFu, b_val, 0);
    if (lane < 4) {
        int s = lane;
        float inj = qw_bf16_to_f32(inject[s]);
        size_t off = (size_t)s * 2048u + (size_t)row;
        float v = qw_bf16_to_f32(res_hc[off]);
        uint16_t prod = qw_f32_to_bf16(b_val * inj);
        res_hc[off] = qw_f32_to_bf16(v + qw_bf16_to_f32(prod));
    }
}

/*
 * Wave-balanced batched B=1..8 INT8 GEMV (M=2048, K=4096 -> 410 CTAs x 160t = exact 5 CTAs/SM!) + HC scatter-add:
 *   Single-unpack across all B tokens with 0-ULP (((d0+d1)+d2)+d3) accumulation order and zero branch_out traffic.
 */
template <int B>
__global__ void gemv_i8_hc_scatter_batch_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    const uint16_t * __restrict__ inject,
    uint16_t * __restrict__ res_hc,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 5 + warp_id;
    if (row >= M) return;

    int k16 = K >> 4;
    const uint4 *wr = (const uint4 *)(W_q + (size_t)row * (size_t)K);
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.0f;

    for (int i = lane; i < k16; i += 32) {
        uint4 q4 = __ldcs(wr + i);
        float p[B];
        float w0, w1, w2, w3, w4, w5, w6, w7;
        i8_unpack4(q4.x, w0, w1, w2, w3);
        i8_unpack4(q4.y, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
            uint4 xa = __ldg(x8 + i * 2);
            float d0 = i8_dot4_pre(w0, w1, w2, w3, i8_bf16_lo(xa.x), i8_bf16_hi(xa.x), i8_bf16_lo(xa.y), i8_bf16_hi(xa.y));
            float d1 = i8_dot4_pre(w4, w5, w6, w7, i8_bf16_lo(xa.z), i8_bf16_hi(xa.z), i8_bf16_lo(xa.w), i8_bf16_hi(xa.w));
            p[b] = d0 + d1;
        }
        i8_unpack4(q4.z, w0, w1, w2, w3);
        i8_unpack4(q4.w, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
            uint4 xb = __ldg(x8 + i * 2 + 1);
            p[b] += i8_dot4_pre(w0, w1, w2, w3, i8_bf16_lo(xb.x), i8_bf16_hi(xb.x), i8_bf16_lo(xb.y), i8_bf16_hi(xb.y));
            p[b] += i8_dot4_pre(w4, w5, w6, w7, i8_bf16_lo(xb.z), i8_bf16_hi(xb.z), i8_bf16_lo(xb.w), i8_bf16_hi(xb.w));
            acc[b] += p[b];
        }
    }

    float sc = W_s[row];
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float tot = warp_sum_f32(acc[b]);
        float b_val = 0.0f;
        if (lane == 0) {
            b_val = qw_bf16_to_f32(qw_f32_to_bf16(tot * sc));
        }
        b_val = __shfl_sync(0xFFFFFFFFu, b_val, 0);
        if (lane < 4) {
            int s = lane;
            float inj = qw_bf16_to_f32(inject[(size_t)b * 4u + (size_t)s]);
            size_t off = (size_t)b * 8192u + (size_t)s * 2048u + (size_t)row;
            float v = qw_bf16_to_f32(res_hc[off]);
            uint16_t prod = qw_f32_to_bf16(b_val * inj);
            res_hc[off] = qw_f32_to_bf16(v + qw_bf16_to_f32(prod));
        }
    }
}

__device__ __forceinline__ float hc_sq8_bf16u4(uint4 rv) {
    float sq = 0.0f;
    float v0 = i8_bf16_lo(rv.x), v1 = i8_bf16_hi(rv.x);
    float v2 = i8_bf16_lo(rv.y), v3 = i8_bf16_hi(rv.y);
    float v4 = i8_bf16_lo(rv.z), v5 = i8_bf16_hi(rv.z);
    float v6 = i8_bf16_lo(rv.w), v7 = i8_bf16_hi(rv.w);
    sq = fmaf(v0, v0, sq);
    sq = fmaf(v1, v1, sq);
    sq = fmaf(v2, v2, sq);
    sq = fmaf(v3, v3, sq);
    sq = fmaf(v4, v4, sq);
    sq = fmaf(v5, v5, sq);
    sq = fmaf(v6, v6, sq);
    sq = fmaf(v7, v7, sq);
    return sq;
}

__device__ __forceinline__ float hc_norm_elem_bf16(float v, float inv_rms, float wn) {
    return qw_bf16_to_f32(qw_f32_to_bf16((v * inv_rms) * wn));
}

/*
 * B=1 on-the-fly norm HC down_inject directly from res_hc (0-ULP bit-exact to hc_norm_scatter + hc_down_inject):
 *   Overlaps mix_down_q/block_inject_q HBM loads with exact half-warp sum_sq reduction, holds res_hc in registers,
 *   and writes inv_rms[0..3] from block 0 for hc_up_gate_mean_i8_from_res_kernel (zero hc_xn traffic!).
 */
__global__ void hc_down_inject_i8_from_res_kernel(
    const uint16_t * __restrict__ res_hc,
    const uint16_t * __restrict__ hc_norm,
    const int8_t * __restrict__ mix_down_q,
    const float * __restrict__ mix_down_s,
    const int8_t * __restrict__ block_inject_q,
    const float * __restrict__ block_inject_s,
    uint16_t * __restrict__ lo_out,
    uint16_t * __restrict__ inject_out,
    float * __restrict__ inv_rms_out,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    int lane = tid & 31;
    int warp = tid >> 5;

    const uint4 *w_row = (row < 256)
        ? (const uint4 *)(mix_down_q + (size_t)row * 8192u)
        : (const uint4 *)(block_inject_q + (size_t)(row - 256) * 8192u);
    uint4 q0 = __ldcs(w_row + tid);
    uint4 q1 = __ldcs(w_row + tid + 256);

    const uint4 *r8 = (const uint4 *)res_hc;
    uint4 ra0 = r8[tid * 2];
    uint4 rb0 = r8[tid * 2 + 1];
    uint4 ra1 = r8[(tid + 256) * 2];
    uint4 rb1 = r8[(tid + 256) * 2 + 1];

    int sA = tid >> 7;
    int sB = sA + 2;
    int hw = (tid & 127) >> 4;
    int hl = tid & 15;
    uint32_t hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    float sq0A = hc_sq8_bf16u4(ra0);
    float sq1A = hc_sq8_bf16u4(rb0);
    float sq0B = hc_sq8_bf16u4(ra1);
    float sq1B = hc_sq8_bf16u4(rb1);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sq0A += __shfl_down_sync(hmask, sq0A, off, 16);
        sq1A += __shfl_down_sync(hmask, sq1A, off, 16);
        sq0B += __shfl_down_sync(hmask, sq0B, off, 16);
        sq1B += __shfl_down_sync(hmask, sq1B, off, 16);
    }

    __shared__ float s_sq[4][8];
    __shared__ float s_inv_rms[4];
    __shared__ float smem[8];
    if (hl == 0) {
        s_sq[sA][hw] = sq0A + sq1A;
        s_sq[sB][hw] = sq0B + sq1B;
    }
    __syncthreads();

    if (warp < 4) {
        float tot = (lane < 8) ? s_sq[warp][lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
            float ir = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            s_inv_rms[warp] = ir;
            if (blockIdx.x == 0 && inv_rms_out) inv_rms_out[warp] = ir;
        }
    }
    __syncthreads();

    float irA = s_inv_rms[sA];
    float irB = s_inv_rms[sB];
    const uint4 *h8 = (const uint4 *)hc_norm;

    uint4 wa0 = h8[tid * 2];
    uint4 wb0 = h8[tid * 2 + 1];
    float acc0 = dot4_i8_f32(q0.x,
        hc_norm_elem_bf16(i8_bf16_lo(ra0.x), irA, 1.0f + i8_bf16_lo(wa0.x)),
        hc_norm_elem_bf16(i8_bf16_hi(ra0.x), irA, 1.0f + i8_bf16_hi(wa0.x)),
        hc_norm_elem_bf16(i8_bf16_lo(ra0.y), irA, 1.0f + i8_bf16_lo(wa0.y)),
        hc_norm_elem_bf16(i8_bf16_hi(ra0.y), irA, 1.0f + i8_bf16_hi(wa0.y)));
    acc0 += dot4_i8_f32(q0.y,
        hc_norm_elem_bf16(i8_bf16_lo(ra0.z), irA, 1.0f + i8_bf16_lo(wa0.z)),
        hc_norm_elem_bf16(i8_bf16_hi(ra0.z), irA, 1.0f + i8_bf16_hi(wa0.z)),
        hc_norm_elem_bf16(i8_bf16_lo(ra0.w), irA, 1.0f + i8_bf16_lo(wa0.w)),
        hc_norm_elem_bf16(i8_bf16_hi(ra0.w), irA, 1.0f + i8_bf16_hi(wa0.w)));
    acc0 += dot4_i8_f32(q0.z,
        hc_norm_elem_bf16(i8_bf16_lo(rb0.x), irA, 1.0f + i8_bf16_lo(wb0.x)),
        hc_norm_elem_bf16(i8_bf16_hi(rb0.x), irA, 1.0f + i8_bf16_hi(wb0.x)),
        hc_norm_elem_bf16(i8_bf16_lo(rb0.y), irA, 1.0f + i8_bf16_lo(wb0.y)),
        hc_norm_elem_bf16(i8_bf16_hi(rb0.y), irA, 1.0f + i8_bf16_hi(wb0.y)));
    acc0 += dot4_i8_f32(q0.w,
        hc_norm_elem_bf16(i8_bf16_lo(rb0.z), irA, 1.0f + i8_bf16_lo(wb0.z)),
        hc_norm_elem_bf16(i8_bf16_hi(rb0.z), irA, 1.0f + i8_bf16_hi(wb0.z)),
        hc_norm_elem_bf16(i8_bf16_lo(rb0.w), irA, 1.0f + i8_bf16_lo(wb0.w)),
        hc_norm_elem_bf16(i8_bf16_hi(rb0.w), irA, 1.0f + i8_bf16_hi(wb0.w)));

    uint4 wa1 = h8[(tid + 256) * 2];
    uint4 wb1 = h8[(tid + 256) * 2 + 1];
    float acc1 = dot4_i8_f32(q1.x,
        hc_norm_elem_bf16(i8_bf16_lo(ra1.x), irB, 1.0f + i8_bf16_lo(wa1.x)),
        hc_norm_elem_bf16(i8_bf16_hi(ra1.x), irB, 1.0f + i8_bf16_hi(wa1.x)),
        hc_norm_elem_bf16(i8_bf16_lo(ra1.y), irB, 1.0f + i8_bf16_lo(wa1.y)),
        hc_norm_elem_bf16(i8_bf16_hi(ra1.y), irB, 1.0f + i8_bf16_hi(wa1.y)));
    acc1 += dot4_i8_f32(q1.y,
        hc_norm_elem_bf16(i8_bf16_lo(ra1.z), irB, 1.0f + i8_bf16_lo(wa1.z)),
        hc_norm_elem_bf16(i8_bf16_hi(ra1.z), irB, 1.0f + i8_bf16_hi(wa1.z)),
        hc_norm_elem_bf16(i8_bf16_lo(ra1.w), irB, 1.0f + i8_bf16_lo(wa1.w)),
        hc_norm_elem_bf16(i8_bf16_hi(ra1.w), irB, 1.0f + i8_bf16_hi(wa1.w)));
    acc1 += dot4_i8_f32(q1.z,
        hc_norm_elem_bf16(i8_bf16_lo(rb1.x), irB, 1.0f + i8_bf16_lo(wb1.x)),
        hc_norm_elem_bf16(i8_bf16_hi(rb1.x), irB, 1.0f + i8_bf16_hi(wb1.x)),
        hc_norm_elem_bf16(i8_bf16_lo(rb1.y), irB, 1.0f + i8_bf16_lo(wb1.y)),
        hc_norm_elem_bf16(i8_bf16_hi(rb1.y), irB, 1.0f + i8_bf16_hi(wb1.y)));
    acc1 += dot4_i8_f32(q1.w,
        hc_norm_elem_bf16(i8_bf16_lo(rb1.z), irB, 1.0f + i8_bf16_lo(wb1.z)),
        hc_norm_elem_bf16(i8_bf16_hi(rb1.z), irB, 1.0f + i8_bf16_hi(wb1.z)),
        hc_norm_elem_bf16(i8_bf16_lo(rb1.w), irB, 1.0f + i8_bf16_lo(wb1.w)),
        hc_norm_elem_bf16(i8_bf16_hi(rb1.w), irB, 1.0f + i8_bf16_hi(wb1.w)));

    float acc = warp_sum_f32(acc0 + acc1);
    if (lane == 0) smem[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
            float sc = (row < 256) ? mix_down_s[row] : block_inject_s[row - 256];
            uint16_t raw = qw_f32_to_bf16(tot * sc);
            uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(raw) * 0.25f);
            if (row < 256) {
                lo_out[row] = bf16_silu(scaled);
            } else {
                uint16_t sig = bf16_sigmoid(scaled);
                inject_out[row - 256] = qw_f32_to_bf16(2.0f * qw_bf16_to_f32(sig));
            }
        }
    }
}

__global__ void hc_up_gate_mean_i8_from_res_kernel(
    const uint16_t * __restrict__ lo,
    const int8_t * __restrict__ mix_up_q,
    const float * __restrict__ mix_up_s,
    const uint16_t * __restrict__ res_hc,
    const uint16_t * __restrict__ hc_norm,
    const float * __restrict__ inv_rms,
    uint16_t * __restrict__ mixed_out
) {
    int tid = threadIdx.x; /* 0..63 */
    int warp = tid >> 5;   /* 0..1 */
    int lane = tid & 31;
    int s = lane >> 3;     /* 0..3 -> stream */
    int ql = lane & 7;     /* 0..7 -> 32 INT8s (2 uint4s) per lane */
    uint32_t qmask = 0xFFu << (s * 8);
    int d = blockIdx.x * 2 + warp;
    if (d >= 2048) return;

    const uint4 *lo8 = (const uint4 *)lo;
    uint4 la0 = lo8[ql * 2],         lb0 = lo8[ql * 2 + 1];
    uint4 la1 = lo8[(ql + 8) * 2],   lb1 = lo8[(ql + 8) * 2 + 1];

    size_t row = (size_t)s * 2048u + (size_t)d;
    const uint4 *wr = (const uint4 *)(mix_up_q + row * 256u);
    uint4 q0 = __ldcs(wr + ql);
    uint4 q1 = __ldcs(wr + ql + 8);

    float a = dot16_i8_bf16u4(q0, la0, lb0) + dot16_i8_bf16u4(q1, la1, lb1);
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        a += __shfl_down_sync(qmask, a, off, 8);
    }

    float pf = 0.0f;
    if (ql == 0) {
        uint16_t g = bf16_sigmoid(qw_f32_to_bf16(a * mix_up_s[row]));
        float rv = qw_bf16_to_f32(res_hc[row]);
        float wn = 1.0f + qw_bf16_to_f32(hc_norm[row]);
        uint16_t xn_b = qw_f32_to_bf16((rv * inv_rms[s]) * wn);
        uint16_t prod = qw_f32_to_bf16(qw_bf16_to_f32(g) * qw_bf16_to_f32(xn_b));
        pf = qw_bf16_to_f32(prod);
    }
    float p1 = __shfl_sync(0xFFFFFFFFu, pf, 8);
    float p2 = __shfl_sync(0xFFFFFFFFu, pf, 16);
    float p3 = __shfl_sync(0xFFFFFFFFu, pf, 24);
    if (lane == 0) {
        mixed_out[d] = qw_f32_to_bf16((((pf + p1) + p2) + p3) * 0.25f);
    }
}

/*
 * Batched B=1..8 on-the-fly norm HC down_inject directly from res_hc (single-unpack, 0-ULP bit-exact):
 *   Eliminates hc_norm_scatter_batch launches & hc_xn traffic for verify_graph[B] and batch.graph[B]!
 */
template <int B>
__global__ void hc_down_inject_i8_from_res_batch_kernel(
    const uint16_t * __restrict__ res_hc,
    const uint16_t * __restrict__ hc_norm,
    const int8_t * __restrict__ mix_down_q,
    const float * __restrict__ mix_down_s,
    const int8_t * __restrict__ block_inject_q,
    const float * __restrict__ block_inject_s,
    uint16_t * __restrict__ lo_out,
    uint16_t * __restrict__ inject_out,
    float * __restrict__ inv_rms_out,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    int lane = tid & 31;
    int warp = tid >> 5;

    const uint4 *w_row = (row < 256)
        ? (const uint4 *)(mix_down_q + (size_t)row * 8192u)
        : (const uint4 *)(block_inject_q + (size_t)(row - 256) * 8192u);
    uint4 q0 = __ldcs(w_row + tid);
    uint4 q1 = __ldcs(w_row + tid + 256);

    int sA = tid >> 7;
    int sB = sA + 2;
    int hw = (tid & 127) >> 4;
    int hl = tid & 15;
    uint32_t hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    __shared__ float s_sq[B][4][8];
    __shared__ float s_inv_rms[B][4];
    __shared__ float smem[B][8];

    #pragma unroll
    for (int b = 0; b < B; b++) {
        const uint4 *r8 = (const uint4 *)(res_hc + (size_t)b * 8192u);
        float sq0A = hc_sq8_bf16u4(__ldg(r8 + tid * 2));
        float sq1A = hc_sq8_bf16u4(__ldg(r8 + tid * 2 + 1));
        float sq0B = hc_sq8_bf16u4(__ldg(r8 + (tid + 256) * 2));
        float sq1B = hc_sq8_bf16u4(__ldg(r8 + (tid + 256) * 2 + 1));
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sq0A += __shfl_down_sync(hmask, sq0A, off, 16);
            sq1A += __shfl_down_sync(hmask, sq1A, off, 16);
            sq0B += __shfl_down_sync(hmask, sq0B, off, 16);
            sq1B += __shfl_down_sync(hmask, sq1B, off, 16);
        }
        if (hl == 0) {
            s_sq[b][sA][hw] = sq0A + sq1A;
            s_sq[b][sB][hw] = sq0B + sq1B;
        }
    }
    __syncthreads();

    for (int bs = warp; bs < 4 * B; bs += 8) {
        int b = bs >> 2;
        int s = bs & 3;
        float tot = (lane < 8) ? s_sq[b][s][lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
            float ir = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            s_inv_rms[b][s] = ir;
            if (blockIdx.x == 0 && inv_rms_out) inv_rms_out[bs] = ir;
        }
    }
    __syncthreads();

    const uint4 *h8 = (const uint4 *)hc_norm;
    float acc[B];
    float p[B];
    float w0, w1, w2, w3, w4, w5, w6, w7;

    /* Chunk 0: tid -> stream sA (first 16 INT8s) */
    {
        uint4 wa = __ldg(h8 + tid * 2);
        float wn0 = 1.0f + i8_bf16_lo(wa.x), wn1 = 1.0f + i8_bf16_hi(wa.x);
        float wn2 = 1.0f + i8_bf16_lo(wa.y), wn3 = 1.0f + i8_bf16_hi(wa.y);
        float wn4 = 1.0f + i8_bf16_lo(wa.z), wn5 = 1.0f + i8_bf16_hi(wa.z);
        float wn6 = 1.0f + i8_bf16_lo(wa.w), wn7 = 1.0f + i8_bf16_hi(wa.w);
        i8_unpack4(q0.x, w0, w1, w2, w3);
        i8_unpack4(q0.y, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *r8 = (const uint4 *)(res_hc + (size_t)b * 8192u);
            uint4 ra = __ldg(r8 + tid * 2);
            float ir = s_inv_rms[b][sA];
            float d0 = i8_dot4_pre(w0, w1, w2, w3,
                hc_norm_elem_bf16(i8_bf16_lo(ra.x), ir, wn0),
                hc_norm_elem_bf16(i8_bf16_hi(ra.x), ir, wn1),
                hc_norm_elem_bf16(i8_bf16_lo(ra.y), ir, wn2),
                hc_norm_elem_bf16(i8_bf16_hi(ra.y), ir, wn3));
            float d1 = i8_dot4_pre(w4, w5, w6, w7,
                hc_norm_elem_bf16(i8_bf16_lo(ra.z), ir, wn4),
                hc_norm_elem_bf16(i8_bf16_hi(ra.z), ir, wn5),
                hc_norm_elem_bf16(i8_bf16_lo(ra.w), ir, wn6),
                hc_norm_elem_bf16(i8_bf16_hi(ra.w), ir, wn7));
            p[b] = d0 + d1;
        }
        uint4 wb = __ldg(h8 + tid * 2 + 1);
        wn0 = 1.0f + i8_bf16_lo(wb.x); wn1 = 1.0f + i8_bf16_hi(wb.x);
        wn2 = 1.0f + i8_bf16_lo(wb.y); wn3 = 1.0f + i8_bf16_hi(wb.y);
        wn4 = 1.0f + i8_bf16_lo(wb.z); wn5 = 1.0f + i8_bf16_hi(wb.z);
        wn6 = 1.0f + i8_bf16_lo(wb.w); wn7 = 1.0f + i8_bf16_hi(wb.w);
        i8_unpack4(q0.z, w0, w1, w2, w3);
        i8_unpack4(q0.w, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *r8 = (const uint4 *)(res_hc + (size_t)b * 8192u);
            uint4 rb = __ldg(r8 + tid * 2 + 1);
            float ir = s_inv_rms[b][sA];
            p[b] += i8_dot4_pre(w0, w1, w2, w3,
                hc_norm_elem_bf16(i8_bf16_lo(rb.x), ir, wn0),
                hc_norm_elem_bf16(i8_bf16_hi(rb.x), ir, wn1),
                hc_norm_elem_bf16(i8_bf16_lo(rb.y), ir, wn2),
                hc_norm_elem_bf16(i8_bf16_hi(rb.y), ir, wn3));
            p[b] += i8_dot4_pre(w4, w5, w6, w7,
                hc_norm_elem_bf16(i8_bf16_lo(rb.z), ir, wn4),
                hc_norm_elem_bf16(i8_bf16_hi(rb.z), ir, wn5),
                hc_norm_elem_bf16(i8_bf16_lo(rb.w), ir, wn6),
                hc_norm_elem_bf16(i8_bf16_hi(rb.w), ir, wn7));
            acc[b] = p[b];
        }
    }

    /* Chunk 1: tid + 256 -> stream sB (second 16 INT8s) */
    {
        uint4 wa = __ldg(h8 + (tid + 256) * 2);
        float wn0 = 1.0f + i8_bf16_lo(wa.x), wn1 = 1.0f + i8_bf16_hi(wa.x);
        float wn2 = 1.0f + i8_bf16_lo(wa.y), wn3 = 1.0f + i8_bf16_hi(wa.y);
        float wn4 = 1.0f + i8_bf16_lo(wa.z), wn5 = 1.0f + i8_bf16_hi(wa.z);
        float wn6 = 1.0f + i8_bf16_lo(wa.w), wn7 = 1.0f + i8_bf16_hi(wa.w);
        i8_unpack4(q1.x, w0, w1, w2, w3);
        i8_unpack4(q1.y, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *r8 = (const uint4 *)(res_hc + (size_t)b * 8192u);
            uint4 ra = __ldg(r8 + (tid + 256) * 2);
            float ir = s_inv_rms[b][sB];
            float d0 = i8_dot4_pre(w0, w1, w2, w3,
                hc_norm_elem_bf16(i8_bf16_lo(ra.x), ir, wn0),
                hc_norm_elem_bf16(i8_bf16_hi(ra.x), ir, wn1),
                hc_norm_elem_bf16(i8_bf16_lo(ra.y), ir, wn2),
                hc_norm_elem_bf16(i8_bf16_hi(ra.y), ir, wn3));
            float d1 = i8_dot4_pre(w4, w5, w6, w7,
                hc_norm_elem_bf16(i8_bf16_lo(ra.z), ir, wn4),
                hc_norm_elem_bf16(i8_bf16_hi(ra.z), ir, wn5),
                hc_norm_elem_bf16(i8_bf16_lo(ra.w), ir, wn6),
                hc_norm_elem_bf16(i8_bf16_hi(ra.w), ir, wn7));
            p[b] = d0 + d1;
        }
        uint4 wb = __ldg(h8 + (tid + 256) * 2 + 1);
        wn0 = 1.0f + i8_bf16_lo(wb.x); wn1 = 1.0f + i8_bf16_hi(wb.x);
        wn2 = 1.0f + i8_bf16_lo(wb.y); wn3 = 1.0f + i8_bf16_hi(wb.y);
        wn4 = 1.0f + i8_bf16_lo(wb.z); wn5 = 1.0f + i8_bf16_hi(wb.z);
        wn6 = 1.0f + i8_bf16_lo(wb.w); wn7 = 1.0f + i8_bf16_hi(wb.w);
        i8_unpack4(q1.z, w0, w1, w2, w3);
        i8_unpack4(q1.w, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *r8 = (const uint4 *)(res_hc + (size_t)b * 8192u);
            uint4 rb = __ldg(r8 + (tid + 256) * 2 + 1);
            float ir = s_inv_rms[b][sB];
            p[b] += i8_dot4_pre(w0, w1, w2, w3,
                hc_norm_elem_bf16(i8_bf16_lo(rb.x), ir, wn0),
                hc_norm_elem_bf16(i8_bf16_hi(rb.x), ir, wn1),
                hc_norm_elem_bf16(i8_bf16_lo(rb.y), ir, wn2),
                hc_norm_elem_bf16(i8_bf16_hi(rb.y), ir, wn3));
            p[b] += i8_dot4_pre(w4, w5, w6, w7,
                hc_norm_elem_bf16(i8_bf16_lo(rb.z), ir, wn4),
                hc_norm_elem_bf16(i8_bf16_hi(rb.z), ir, wn5),
                hc_norm_elem_bf16(i8_bf16_lo(rb.w), ir, wn6),
                hc_norm_elem_bf16(i8_bf16_hi(rb.w), ir, wn7));
            acc[b] += p[b];
        }
    }

    #pragma unroll
    for (int b = 0; b < B; b++) {
        float t = warp_sum_f32(acc[b]);
        if (lane == 0) smem[b][warp] = t;
    }
    __syncthreads();

    if (warp < B) {
        float sc = (row < 256) ? mix_down_s[row] : block_inject_s[row - 256];
        int b = warp;
        float tot = (lane < 8) ? smem[b][lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
            uint16_t raw = qw_f32_to_bf16(tot * sc);
            uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(raw) * 0.25f);
            if (row < 256) {
                lo_out[(size_t)b * 256u + (size_t)row] = bf16_silu(scaled);
            } else {
                uint16_t sig = bf16_sigmoid(scaled);
                inject_out[(size_t)b * 4u + (size_t)(row - 256)] = qw_f32_to_bf16(2.0f * qw_bf16_to_f32(sig));
            }
        }
    }
}

template <int B>
__global__ void hc_up_gate_mean_i8_from_res_batch_kernel(
    const uint16_t * __restrict__ lo,
    const int8_t * __restrict__ mix_up_q,
    const float * __restrict__ mix_up_s,
    const uint16_t * __restrict__ res_hc,
    const uint16_t * __restrict__ hc_norm,
    const float * __restrict__ inv_rms,
    uint16_t * __restrict__ mixed_out
) {
    int tid = threadIdx.x; /* 0..63 */
    int warp = tid >> 5;   /* 0..1 */
    int lane = tid & 31;
    int s = lane >> 3;     /* 0..3 -> stream */
    int ql = lane & 7;     /* 0..7 -> 2 uint4s (32 INT8s) per lane */
    uint32_t qmask = 0xFFu << (s * 8);
    int d = blockIdx.x * 2 + warp;
    if (d >= 2048) return;

    size_t row = (size_t)s * 2048u + (size_t)d;
    const uint4 *wr = (const uint4 *)(mix_up_q + row * 256u);
    uint4 q0 = __ldcs(wr + ql);
    uint4 q1 = __ldcs(wr + ql + 8);

    float a0[B], a1[B];
    float w0, w1, w2, w3, w4, w5, w6, w7;
    {
        i8_unpack4(q0.x, w0, w1, w2, w3);
        i8_unpack4(q0.y, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *lo8 = (const uint4 *)(lo + (size_t)b * 256u);
            uint4 la = __ldg(lo8 + ql * 2);
            float d0 = i8_dot4_pre(w0, w1, w2, w3, i8_bf16_lo(la.x), i8_bf16_hi(la.x), i8_bf16_lo(la.y), i8_bf16_hi(la.y));
            float d1 = i8_dot4_pre(w4, w5, w6, w7, i8_bf16_lo(la.z), i8_bf16_hi(la.z), i8_bf16_lo(la.w), i8_bf16_hi(la.w));
            a0[b] = d0 + d1;
        }
        i8_unpack4(q0.z, w0, w1, w2, w3);
        i8_unpack4(q0.w, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *lo8 = (const uint4 *)(lo + (size_t)b * 256u);
            uint4 lb = __ldg(lo8 + ql * 2 + 1);
            a0[b] += i8_dot4_pre(w0, w1, w2, w3, i8_bf16_lo(lb.x), i8_bf16_hi(lb.x), i8_bf16_lo(lb.y), i8_bf16_hi(lb.y));
            a0[b] += i8_dot4_pre(w4, w5, w6, w7, i8_bf16_lo(lb.z), i8_bf16_hi(lb.z), i8_bf16_lo(lb.w), i8_bf16_hi(lb.w));
        }
    }
    {
        i8_unpack4(q1.x, w0, w1, w2, w3);
        i8_unpack4(q1.y, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *lo8 = (const uint4 *)(lo + (size_t)b * 256u);
            uint4 la = __ldg(lo8 + (ql + 8) * 2);
            float d0 = i8_dot4_pre(w0, w1, w2, w3, i8_bf16_lo(la.x), i8_bf16_hi(la.x), i8_bf16_lo(la.y), i8_bf16_hi(la.y));
            float d1 = i8_dot4_pre(w4, w5, w6, w7, i8_bf16_lo(la.z), i8_bf16_hi(la.z), i8_bf16_lo(la.w), i8_bf16_hi(la.w));
            a1[b] = d0 + d1;
        }
        i8_unpack4(q1.z, w0, w1, w2, w3);
        i8_unpack4(q1.w, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *lo8 = (const uint4 *)(lo + (size_t)b * 256u);
            uint4 lb = __ldg(lo8 + (ql + 8) * 2 + 1);
            a1[b] += i8_dot4_pre(w0, w1, w2, w3, i8_bf16_lo(lb.x), i8_bf16_hi(lb.x), i8_bf16_lo(lb.y), i8_bf16_hi(lb.y));
            a1[b] += i8_dot4_pre(w4, w5, w6, w7, i8_bf16_lo(lb.z), i8_bf16_hi(lb.z), i8_bf16_lo(lb.w), i8_bf16_hi(lb.w));
        }
    }

    float ms = (ql == 0) ? mix_up_s[row] : 0.0f;
    float wn = (ql == 0) ? (1.0f + qw_bf16_to_f32(hc_norm[row])) : 0.0f;
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float a = a0[b] + a1[b];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            a += __shfl_down_sync(qmask, a, off, 8);
        }
        float pf = 0.0f;
        if (ql == 0) {
            uint16_t g = bf16_sigmoid(qw_f32_to_bf16(a * ms));
            float rv = qw_bf16_to_f32(res_hc[(size_t)b * 8192u + row]);
            uint16_t xn_b = qw_f32_to_bf16((rv * inv_rms[b * 4 + s]) * wn);
            uint16_t prod = qw_f32_to_bf16(qw_bf16_to_f32(g) * qw_bf16_to_f32(xn_b));
            pf = qw_bf16_to_f32(prod);
        }
        float p1 = __shfl_sync(0xFFFFFFFFu, pf, 8);
        float p2 = __shfl_sync(0xFFFFFFFFu, pf, 16);
        float p3 = __shfl_sync(0xFFFFFFFFu, pf, 24);
        if (lane == 0) {
            mixed_out[(size_t)b * 2048u + (size_t)d] = qw_f32_to_bf16((((pf + p1) + p2) + p3) * 0.25f);
        }
    }
}

typedef struct {
    int32_t tok[8];
} qw_presence_ids8_t;

__global__ void set_presence_batch_kernel(
    uint8_t * __restrict__ d_presence,
    qw_presence_ids8_t ids,
    int n_tokens,
    int vocab_size
) {
    int i = threadIdx.x;
    if (i < n_tokens) {
        int32_t t = ids.tok[i];
        if (t >= 0 && t < vocab_size) d_presence[t] = 1u;
    }
}

__global__ void kv_vram_slot_clear_layers_kernel(
    int32_t *const * __restrict__ d_vram_slot_ptrs,
    int num_layers,
    int first_clear,
    int n_clear
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = num_layers * n_clear;
    if (idx < tot) {
        int l = idx / n_clear;
        int off = idx - l * n_clear;
        d_vram_slot_ptrs[l][first_clear + off] = -1;
    }
}

/* Fused INT8 HC down_inject [256, 8192] + [4, 8192]: 260 blocks x 256 threads (2 uint4/thread). */
__global__ void hc_down_inject_i8_kernel(
    const uint16_t * __restrict__ xn,
    const int8_t * __restrict__ mix_down_q,
    const float * __restrict__ mix_down_s,
    const int8_t * __restrict__ block_inject_q,
    const float * __restrict__ block_inject_s,
    uint16_t * __restrict__ lo_out,
    uint16_t * __restrict__ inject_out
) {
    int row = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */

    const uint4 *w_row = (row < 256)
        ? (const uint4 *)(mix_down_q + (size_t)row * 8192u)
        : (const uint4 *)(block_inject_q + (size_t)(row - 256) * 8192u);
    const uint4 *x8 = (const uint4 *)xn;

    /* 8192 / 16 = 512 uint4s -> 2 uint4s per thread across 256 threads. */
    uint4 q0 = __ldcs(w_row + tid);
    uint4 q1 = __ldcs(w_row + tid + 256);
    float acc = dot16_i8_bf16u4(q0, x8[tid * 2], x8[tid * 2 + 1])
              + dot16_i8_bf16u4(q1, x8[(tid + 256) * 2], x8[(tid + 256) * 2 + 1]);

    __shared__ float smem[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    acc = warp_sum_f32(acc);
    if (lane == 0) smem[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
            float sc = (row < 256) ? mix_down_s[row] : block_inject_s[row - 256];
            uint16_t raw = qw_f32_to_bf16(tot * sc);
            uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(raw) * 0.25f);
            if (row < 256) {
                lo_out[row] = bf16_silu(scaled);
            } else {
                uint16_t sig = bf16_sigmoid(scaled);
                inject_out[row - 256] = qw_f32_to_bf16(2.0f * qw_bf16_to_f32(sig));
            }
        }
    }
}

/*
 * Zero-smem wave-balanced fused INT8 HC mix_up [8192, 256] + sigmoid * xn + mean:
 *   1 warp (4 quarter-warps of 8 lanes, 1 per stream s=0..3) per channel d, 2 warps (64 threads)
 *   per CTA -> 1,024 CTAs across 82 SMs (96.1% SM wave balance in 1 wave at 24-26 warps/SM).
 */
__global__ void hc_up_gate_mean_i8_kernel(
    const uint16_t * __restrict__ lo,
    const int8_t * __restrict__ mix_up_q,
    const float * __restrict__ mix_up_s,
    const uint16_t * __restrict__ xn,
    uint16_t * __restrict__ mixed_out
) {
    int tid = threadIdx.x; /* 0..63 */
    int warp = tid >> 5;   /* 0..1 */
    int lane = tid & 31;
    int s = lane >> 3;     /* 0..3 -> stream */
    int ql = lane & 7;     /* 0..7 -> 32 INT8s (2 uint4s) per lane */
    uint32_t qmask = 0xFFu << (s * 8);
    int d = blockIdx.x * 2 + warp;
    if (d >= 2048) return;

    const uint4 *lo8 = (const uint4 *)lo;
    uint4 la0 = lo8[ql * 2],         lb0 = lo8[ql * 2 + 1];
    uint4 la1 = lo8[(ql + 8) * 2],   lb1 = lo8[(ql + 8) * 2 + 1];

    size_t row = (size_t)s * 2048u + (size_t)d;
    const uint4 *wr = (const uint4 *)(mix_up_q + row * 256u);
    uint4 q0 = __ldcs(wr + ql);
    uint4 q1 = __ldcs(wr + ql + 8);

    float a = dot16_i8_bf16u4(q0, la0, lb0) + dot16_i8_bf16u4(q1, la1, lb1);
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        a += __shfl_down_sync(qmask, a, off, 8);
    }

    float pf = 0.0f;
    if (ql == 0) {
        uint16_t g = bf16_sigmoid(qw_f32_to_bf16(a * mix_up_s[row]));
        uint16_t prod = qw_f32_to_bf16(qw_bf16_to_f32(g) * qw_bf16_to_f32(xn[row]));
        pf = qw_bf16_to_f32(prod);
    }
    float p1 = __shfl_sync(0xFFFFFFFFu, pf, 8);
    float p2 = __shfl_sync(0xFFFFFFFFu, pf, 16);
    float p3 = __shfl_sync(0xFFFFFFFFu, pf, 24);
    if (lane == 0) {
        mixed_out[d] = qw_f32_to_bf16((((pf + p1) + p2) + p3) * 0.25f);
    }
}

/*
 * Balanced zero-smem fused INT8 router_gate [256] + shared_gate/up [512] + shared_gate_inp [1]:
 *   grid = 641 blocks x 128 threads (1 uint4 = 16 INT8s/thread across 128 threads = 2048!).
 */
__global__ void moe_router_shared_gate_up_i8_kernel(
    const uint16_t * __restrict__ cur,
    const int8_t * __restrict__ router_gate_q, const float * __restrict__ router_gate_s,
    const int8_t * __restrict__ shared_gate_q, const float * __restrict__ shared_gate_s,
    const int8_t * __restrict__ shared_up_q, const float * __restrict__ shared_up_s,
    const int8_t * __restrict__ shared_gate_inp_q, const float * __restrict__ shared_gate_inp_s,
    uint16_t * __restrict__ router_logits_out,
    uint16_t * __restrict__ sh_act_out,
    uint16_t * __restrict__ sh_scalar_out
) {
    int tid = threadIdx.x; /* 0..127 -> 128 * 16 = 2048 */
    int warp = tid >> 5;
    int lane = tid & 31;
    int bid = blockIdx.x;

    const uint4 *x8 = (const uint4 *)cur;
    uint4 xa = x8[tid * 2];
    uint4 xb = x8[tid * 2 + 1];

    __shared__ float s_g[4];
    __shared__ float s_u[4];

    if (bid < 128) {
        int r0 = bid * 2;
        const uint4 *w0 = (const uint4 *)(router_gate_q + (size_t)r0 * 2048u);
        const uint4 *w1 = (const uint4 *)(router_gate_q + (size_t)(r0 + 1) * 2048u);
        float a0 = dot16_i8_bf16u4(__ldcs(w0 + tid), xa, xb);
        float a1 = dot16_i8_bf16u4(__ldcs(w1 + tid), xa, xb);
        a0 = warp_sum_f32(a0);
        a1 = warp_sum_f32(a1);
        if (lane == 0) {
            s_g[warp] = a0;
            s_u[warp] = a1;
        }
        __syncthreads();
        if (tid == 0) {
            router_logits_out[r0] = qw_f32_to_bf16((s_g[0] + s_g[1] + s_g[2] + s_g[3]) * router_gate_s[r0]);
            router_logits_out[r0 + 1] = qw_f32_to_bf16((s_u[0] + s_u[1] + s_u[2] + s_u[3]) * router_gate_s[r0 + 1]);
        }
    } else if (bid < 640) {
        int row = bid - 128;
        const uint4 *wg = (const uint4 *)(shared_gate_q + (size_t)row * 2048u);
        const uint4 *wu = (const uint4 *)(shared_up_q + (size_t)row * 2048u);
        float ga = dot16_i8_bf16u4(__ldcs(wg + tid), xa, xb);
        float ua = dot16_i8_bf16u4(__ldcs(wu + tid), xa, xb);
        ga = warp_sum_f32(ga);
        ua = warp_sum_f32(ua);
        if (lane == 0) {
            s_g[warp] = ga;
            s_u[warp] = ua;
        }
        __syncthreads();
        if (tid == 0) {
            float gf = qw_bf16_to_f32(qw_f32_to_bf16((s_g[0] + s_g[1] + s_g[2] + s_g[3]) * shared_gate_s[row]));
            float uf = qw_bf16_to_f32(qw_f32_to_bf16((s_u[0] + s_u[1] + s_u[2] + s_u[3]) * shared_up_s[row]));
            sh_act_out[row] = qw_f32_to_bf16(f32_silu(gf) * uf);
        }
    } else if (bid == 640) {
        const uint4 *wr = (const uint4 *)shared_gate_inp_q;
        float acc = dot16_i8_bf16u4(__ldcs(wr + tid), xa, xb);
        acc = warp_sum_f32(acc);
        if (lane == 0) s_g[warp] = acc;
        __syncthreads();
        if (tid == 0) {
            sh_scalar_out[0] = qw_f32_to_bf16((s_g[0] + s_g[1] + s_g[2] + s_g[3]) * shared_gate_inp_s[0]);
        }
    }
}

/* NVFP4 helpers for fused down_proj + INT8 shared_down combine. */
__device__ __forceinline__ float i8_fp8_e4m3_fast(uint8_t code) {
    uint32_t s = ((uint32_t)code & 0x80u) << 24;
    uint32_t a = (uint32_t)code & 0x7Fu;
    float sub = (__uint_as_float(0x4B000000u | a) - 8388608.0f) * (1.0f / 512.0f);
    float norm = __uint_as_float((a + 960u) << 20);
    float v = (a < 8u) ? sub : norm;
    if (a == 0x7Fu) v = __uint_as_float(0x7FC00000u);
    return __uint_as_float(__float_as_uint(v) | s);
}

__device__ __forceinline__ void i8_fp4x4_to_half2x2(uint32_t q16, __half2 *h01, __half2 *h23) {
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

__device__ __forceinline__ void i8_decode_fp4x16_h2(
    uint32_t q0, uint32_t q1,
    __half2 &w0, __half2 &w1, __half2 &w2, __half2 &w3,
    __half2 &w4, __half2 &w5, __half2 &w6, __half2 &w7
) {
    i8_fp4x4_to_half2x2(q0, &w0, &w1);
    i8_fp4x4_to_half2x2(q0 >> 16, &w2, &w3);
    i8_fp4x4_to_half2x2(q1, &w4, &w5);
    i8_fp4x4_to_half2x2(q1 >> 16, &w6, &w7);
}

__device__ __forceinline__ float i8_dot16_nvfp4_u4(uint32_t q0, uint32_t q1, uint4 x0, uint4 x1) {
    __half2 xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7;
    memcpy(&xh0, &x0.x, sizeof(__half2));
    memcpy(&xh1, &x0.y, sizeof(__half2));
    memcpy(&xh2, &x0.z, sizeof(__half2));
    memcpy(&xh3, &x0.w, sizeof(__half2));
    memcpy(&xh4, &x1.x, sizeof(__half2));
    memcpy(&xh5, &x1.y, sizeof(__half2));
    memcpy(&xh6, &x1.z, sizeof(__half2));
    memcpy(&xh7, &x1.w, sizeof(__half2));

    __half2 w0, w1, w2, w3, w4, w5, w6, w7;
    i8_decode_fp4x16_h2(q0, q1, w0, w1, w2, w3, w4, w5, w6, w7);

    __half2 acc0 = __hmul2(w0, xh0);
    acc0 = __hfma2(w1, xh1, acc0);
    acc0 = __hfma2(w2, xh2, acc0);
    acc0 = __hfma2(w3, xh3, acc0);

    __half2 acc1 = __hmul2(w4, xh4);
    acc1 = __hfma2(w5, xh5, acc1);
    acc1 = __hfma2(w6, xh6, acc1);
    acc1 = __hfma2(w7, xh7, acc1);

    float2 f0 = __half22float2(acc0);
    float2 f1 = __half22float2(acc1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ void i8_moe_down_accum_expert_w32(
    uint2 q2, uint8_t sc_code,
    const uint4 * __restrict__ s_ea_slot,
    float ts, float w_slot,
    float &routed_sum,
    int lane
) {
    float d0 = i8_dot16_nvfp4_u4(q2.x, q2.y, s_ea_slot[lane], s_ea_slot[32 + lane]);
    float s0 = i8_fp8_e4m3_fast(sc_code);
    float d1 = __shfl_down_sync(0xFFFFFFFFu, d0, 1);
    float s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    /* Exact 0-ULP FMUL + FFMA matching original 16-lane dot0*s0a + dot1*s0b AND mtp_fast/batch_decode w32! */
    float part = fmaf(d1, s1 * ts, d0 * (s0 * ts));
    part += __shfl_down_sync(0xFFFFFFFFu, part, 16);
    part += __shfl_down_sync(0xFFFFFFFFu, part, 8);
    part += __shfl_down_sync(0xFFFFFFFFu, part, 4);
    part += __shfl_down_sync(0xFFFFFFFFu, part, 2);
    if (lane == 0) {
        routed_sum = fmaf(qw_bf16_to_f32(qw_f32_to_bf16(part)), w_slot, routed_sum);
    }
}

/*
 * Wave-balanced 32-lane + 4x-expert-ILP B=1 NVFP4 down_proj + INT8 shared_down + combine:
 *   410 CTAs x 160 threads (5 warps/CTA = exact 5 CTAs/SM = 25 warps/SM = 100% SM wave balance!).
 *   Bank-conflict-free uint4 s_ea[8][2][32] (8 KB) + s_sh[2][32] (1 KB) = 9.1 KB smem/CTA.
 *   4x expert ILP (100 expert rows in flight/SM) + 0-ULP bit-exact FMUL+FFMA parity with mtp_fast/batch_decode!
 */
template <int DO_SCATTER>
__global__ void moe_down_shared_i8_combine_fast_kernel(
    const uint16_t * __restrict__ exp_act,
    const int32_t * __restrict__ top_idx,
    const uint16_t * __restrict__ top_w,
    const uint8_t * __restrict__ dn_qdata,
    const uint8_t * __restrict__ dn_scales,
    const float * __restrict__ dn_tscale,
    const uint16_t * __restrict__ sh_act,
    const int8_t * __restrict__ shared_down_q,
    const float * __restrict__ shared_down_s,
    const uint16_t * __restrict__ sh_scalar,
    uint16_t * __restrict__ branch_out,
    const uint16_t * __restrict__ inject,
    uint16_t * __restrict__ res_hc
) {
    __shared__ __align__(16) uint4 s_ea[8 * 64]; /* [8][2][32] uint4 = 8 KB, 0 bank conflicts */
    __shared__ __align__(16) uint4 s_sh[64];     /* [2][32] uint4 = 1 KB, 0 bank conflicts */
    __shared__ int32_t s_e[8];
    __shared__ float s_w[8];
    __shared__ float s_ts[8];
    __shared__ float s_sh_sig;
    __shared__ float s_inj[4];

    int tid = threadIdx.x;  /* 0..159 */
    int warp_id = tid >> 5; /* 0..4 */
    int lane = tid & 31;    /* 0..31 */

    int g_a = lane >> 1;      /* 0..15 */
    int g_b = g_a + 16;       /* 16..31 */
    int half_off = (lane & 1) * 32;
    for (int slot = warp_id; slot < 8; slot += 5) {
        const uint4 *ea_slot = ((const uint4 *)exp_act) + (size_t)slot * 64u;
        uint4 va = ea_slot[lane];
        uint4 vb = ea_slot[lane + 32];
        float fa[8] = {
            i8_bf16_lo(va.x), i8_bf16_hi(va.x), i8_bf16_lo(va.y), i8_bf16_hi(va.y),
            i8_bf16_lo(va.z), i8_bf16_hi(va.z), i8_bf16_lo(va.w), i8_bf16_hi(va.w)
        };
        float fb[8] = {
            i8_bf16_lo(vb.x), i8_bf16_hi(vb.x), i8_bf16_lo(vb.y), i8_bf16_hi(vb.y),
            i8_bf16_lo(vb.z), i8_bf16_hi(vb.z), i8_bf16_lo(vb.w), i8_bf16_hi(vb.w)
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

        __half2 ha0 = __floats2half2_rn(fa[0] * inv_m, fa[1] * inv_m);
        __half2 ha1 = __floats2half2_rn(fa[2] * inv_m, fa[3] * inv_m);
        __half2 ha2 = __floats2half2_rn(fa[4] * inv_m, fa[5] * inv_m);
        __half2 ha3 = __floats2half2_rn(fa[6] * inv_m, fa[7] * inv_m);
        __half2 hb0 = __floats2half2_rn(fb[0] * inv_m, fb[1] * inv_m);
        __half2 hb1 = __floats2half2_rn(fb[2] * inv_m, fb[3] * inv_m);
        __half2 hb2 = __floats2half2_rn(fb[4] * inv_m, fb[5] * inv_m);
        __half2 hb3 = __floats2half2_rn(fb[6] * inv_m, fb[7] * inv_m);

        uint4 ua, ub;
        memcpy(&ua.x, &ha0, 4); memcpy(&ua.y, &ha1, 4); memcpy(&ua.z, &ha2, 4); memcpy(&ua.w, &ha3, 4);
        memcpy(&ub.x, &hb0, 4); memcpy(&ub.y, &hb1, 4); memcpy(&ub.z, &hb2, 4); memcpy(&ub.w, &hb3, 4);
        s_ea[slot * 64 + half_off + g_a] = ua;
        s_ea[slot * 64 + half_off + g_b] = ub;

        if (lane == 0) {
            int32_t e = top_idx[slot];
            s_e[slot] = e;
            s_w[slot] = qw_bf16_to_f32(top_w[slot]);
            s_ts[slot] = dn_tscale[e] * scale_m;
        }
    }
    if (tid < 64) {
        int g = tid >> 1;
        int h = tid & 1;
        s_sh[h * 32 + g] = ((const uint4 *)sh_act)[tid];
    }
    if (tid == 0) {
        s_sh_sig = f32_sigmoid(qw_bf16_to_f32(sh_scalar[0]));
    }
    if (DO_SCATTER && tid < 4) {
        s_inj[tid] = qw_bf16_to_f32(inject[tid]);
    }
    __syncthreads();

    int row = blockIdx.x * 5 + warp_id;
    if (row >= 2048) return;

    float routed_sum = 0.0f;
    #pragma unroll
    for (int base = 0; base < 8; base += 4) {
        int e0 = s_e[base + 0], e1 = s_e[base + 1], e2 = s_e[base + 2], e3 = s_e[base + 3];
        uint2 q0 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e0 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t sc0 = __ldcs((dn_scales + (size_t)e0 * (2048u * 32u) + (size_t)row * 32u) + lane);
        uint2 q1 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e1 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t sc1 = __ldcs((dn_scales + (size_t)e1 * (2048u * 32u) + (size_t)row * 32u) + lane);
        uint2 q2 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e2 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t sc2 = __ldcs((dn_scales + (size_t)e2 * (2048u * 32u) + (size_t)row * 32u) + lane);
        uint2 q3 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e3 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t sc3 = __ldcs((dn_scales + (size_t)e3 * (2048u * 32u) + (size_t)row * 32u) + lane);

        i8_moe_down_accum_expert_w32(q0, sc0, s_ea + (base + 0) * 64, s_ts[base + 0], s_w[base + 0], routed_sum, lane);
        i8_moe_down_accum_expert_w32(q1, sc1, s_ea + (base + 1) * 64, s_ts[base + 1], s_w[base + 1], routed_sum, lane);
        i8_moe_down_accum_expert_w32(q2, sc2, s_ea + (base + 2) * 64, s_ts[base + 2], s_w[base + 2], routed_sum, lane);
        i8_moe_down_accum_expert_w32(q3, sc3, s_ea + (base + 3) * 64, s_ts[base + 3], s_w[base + 3], routed_sum, lane);
    }

    /* Single-read INT8 shared_down [2048, 512]: 1 uint4 (16 INT8s) per lane! */
    uint4 sq = __ldcs(((const uint4 *)(shared_down_q + (size_t)row * 512u)) + lane);
    float sp = dot16_i8_bf16u4(sq, s_sh[lane], s_sh[32 + lane]);
    sp += __shfl_down_sync(0xFFFFFFFFu, sp, 16);
    sp += __shfl_down_sync(0xFFFFFFFFu, sp, 8);
    sp += __shfl_down_sync(0xFFFFFFFFu, sp, 4);
    sp += __shfl_down_sync(0xFFFFFFFFu, sp, 2);
    sp += __shfl_down_sync(0xFFFFFFFFu, sp, 1);

    if (DO_SCATTER) {
        float b_val = 0.0f;
        if (lane == 0) {
            float routed_b = qw_bf16_to_f32(qw_f32_to_bf16(routed_sum));
            float sh_b = qw_bf16_to_f32(qw_f32_to_bf16(sp * shared_down_s[row]));
            b_val = qw_bf16_to_f32(qw_f32_to_bf16(routed_b + s_sh_sig * sh_b));
        }
        b_val = __shfl_sync(0xFFFFFFFFu, b_val, 0);
        if (lane < 4) {
            int s = lane;
            size_t off = (size_t)s * 2048u + (size_t)row;
            float v = qw_bf16_to_f32(res_hc[off]);
            uint16_t prod = qw_f32_to_bf16(b_val * s_inj[s]);
            res_hc[off] = qw_f32_to_bf16(v + qw_bf16_to_f32(prod));
        }
    } else if (lane == 0) {
        float routed_b = qw_bf16_to_f32(qw_f32_to_bf16(routed_sum));
        float sh_b = qw_bf16_to_f32(qw_f32_to_bf16(sp * shared_down_s[row]));
        branch_out[row] = qw_f32_to_bf16(routed_b + s_sh_sig * sh_b);
    }
}

/* PLE fast step helpers (shared with ple_fast.cu). */
__global__ void i8_ple_gate_step_kernel(
    const uint16_t * __restrict__ key_normed,
    const uint16_t * __restrict__ query_normed,
    const uint16_t * __restrict__ val,
    uint16_t * __restrict__ gated_out
) {
    int s = blockIdx.x;
    int tid = threadIdx.x;
    if (s >= 4) return;
    uint4 kv = ((const uint4 *)(key_normed + (size_t)s * 2048u))[tid];
    uint4 qv = ((const uint4 *)(query_normed + (size_t)s * 2048u))[tid];
    float dot = 0.0f;
    dot += qw_bf16_to_f32(qw_f32_to_bf16(i8_bf16_lo(kv.x) * i8_bf16_lo(qv.x)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(i8_bf16_hi(kv.x) * i8_bf16_hi(qv.x)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(i8_bf16_lo(kv.y) * i8_bf16_lo(qv.y)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(i8_bf16_hi(kv.y) * i8_bf16_hi(qv.y)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(i8_bf16_lo(kv.z) * i8_bf16_lo(qv.z)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(i8_bf16_hi(kv.z) * i8_bf16_hi(qv.z)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(i8_bf16_lo(kv.w) * i8_bf16_lo(qv.w)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(i8_bf16_hi(kv.w) * i8_bf16_hi(qv.w)));
    __shared__ float smem[8];
    int lane = tid & 31, warp = tid >> 5;
    dot = warp_sum_f32(dot);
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
    uint4 vv = ((const uint4 *)val)[tid];
    uint4 gv;
    gv.x = (uint32_t)qw_f32_to_bf16(sig * i8_bf16_lo(vv.x)) | ((uint32_t)qw_f32_to_bf16(sig * i8_bf16_hi(vv.x)) << 16);
    gv.y = (uint32_t)qw_f32_to_bf16(sig * i8_bf16_lo(vv.y)) | ((uint32_t)qw_f32_to_bf16(sig * i8_bf16_hi(vv.y)) << 16);
    gv.z = (uint32_t)qw_f32_to_bf16(sig * i8_bf16_lo(vv.z)) | ((uint32_t)qw_f32_to_bf16(sig * i8_bf16_hi(vv.z)) << 16);
    gv.w = (uint32_t)qw_f32_to_bf16(sig * i8_bf16_lo(vv.w)) | ((uint32_t)qw_f32_to_bf16(sig * i8_bf16_hi(vv.w)) << 16);
    ((uint4 *)(gated_out + (size_t)s * 2048u))[tid] = gv;
}

__global__ void i8_ple_dilated_conv_add_kernel(
    const uint16_t * __restrict__ gated,
    const uint16_t * __restrict__ gated_normed,
    const uint16_t * __restrict__ conv_w,
    uint16_t * __restrict__ conv_state,
    uint16_t * __restrict__ ple_out,
    uint16_t * __restrict__ res_hc,
    int add_to_res_hc
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    uint16_t *st = conv_state + (size_t)c * 9u;
    uint2 wv = ((const uint2 *)conv_w)[c];
    uint16_t cur = gated_normed[c];
    float acc = i8_bf16_lo(wv.x) * qw_bf16_to_f32(st[0]);
    acc = fmaf(i8_bf16_hi(wv.x), qw_bf16_to_f32(st[3]), acc);
    acc = fmaf(i8_bf16_lo(wv.y), qw_bf16_to_f32(st[6]), acc);
    acc = fmaf(i8_bf16_hi(wv.y), qw_bf16_to_f32(cur), acc);
    #pragma unroll
    for (int j = 0; j < 8; j++) st[j] = st[j + 1];
    st[8] = cur;
    uint16_t conv_act = bf16_silu(qw_f32_to_bf16(acc));
    uint16_t out_v = qw_f32_to_bf16(qw_bf16_to_f32(gated[c]) + qw_bf16_to_f32(conv_act));
    if (ple_out) ple_out[c] = out_v;
    if (add_to_res_hc) res_hc[c] = qw_f32_to_bf16(qw_bf16_to_f32(res_hc[c]) + qw_bf16_to_f32(out_v));
}

/* ======================= C EXPORTS ======================= */

extern "C" cudaError_t qw_gemv_i8_naive(
    const int8_t *W_q, const float *W_scale, const uint16_t *x, uint16_t *y,
    int M, int K, cudaStream_t stream
) {
    int warps_per_block = 4;
    int blocks = (M + warps_per_block - 1) / warps_per_block;
    gemv_i8_naive_kernel<0><<<blocks, warps_per_block * 32, 0, stream>>>(W_q, W_scale, x, y, NULL, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_i8_to_f32_naive(
    const int8_t *W_q, const float *W_scale, const uint16_t *x, float *y,
    int M, int K, cudaStream_t stream
) {
    int warps_per_block = 4;
    int blocks = (M + warps_per_block - 1) / warps_per_block;
    gemv_i8_naive_kernel<1><<<blocks, warps_per_block * 32, 0, stream>>>(W_q, W_scale, x, NULL, y, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemm_i8_naive(
    const int8_t *W_q, const float *W_scale, const uint16_t *X, uint16_t *Y,
    int T, int M, int K, cudaStream_t stream
) {
    if (T == 1) {
        return qw_gemv_i8_naive(W_q, W_scale, X, Y, M, K, stream);
    }
    dim3 block(256);
    dim3 grid((M + 255) / 256, T);
    gemm_i8_naive_kernel<<<grid, block, 0, stream>>>(W_q, W_scale, X, Y, T, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_mix_chunk_i8_naive(
    const uint16_t *res_hc, const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out,
    uint16_t *xn_buf, uint16_t *lo_buf, uint16_t *up_buf,
    int T, float eps, cudaStream_t stream
) {
    cudaError_t err;
    for (int t = 0; t < T; t++) {
        err = qw_rmsnorm_bf16_naive(
            res_hc + (size_t)t * 8192u, hc_norm, xn_buf + (size_t)t * 8192u, 4, 2048, 0, eps, stream);
        if (err != cudaSuccess) return err;
    }
    err = qw_gemm_i8_naive(mix_down_q, mix_down_s, xn_buf, lo_buf, T, 256, 8192, stream);
    if (err != cudaSuccess) return err;
    i8_hc_down_act_chunk_kernel<<<(T * 256 + 255) / 256, 256, 0, stream>>>(lo_buf, T);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (block_inject_q != NULL && block_inject_s != NULL && inject_out != NULL) {
        err = qw_gemm_i8_naive(block_inject_q, block_inject_s, xn_buf, inject_out, T, 4, 8192, stream);
        if (err != cudaSuccess) return err;
        i8_hc_inject_act_chunk_kernel<<<(T * 4 + 31) / 32, 32, 0, stream>>>(inject_out, T);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    err = qw_gemm_i8_naive(mix_up_q, mix_up_s, lo_buf, up_buf, T, 8192, 256, stream);
    if (err != cudaSuccess) return err;
    i8_hc_gate_mean_chunk_kernel<<<(T * 2048 + 255) / 256, 256, 0, stream>>>(up_buf, xn_buf, mixed_out, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_ple_chunk_i8_naive(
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
    cudaError_t err;
    err = qw_gemm_i8_naive(key_proj_q, key_proj_s, ple_emb, buf_key, T, 8192, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_i8_naive(value_proj_q, value_proj_s, ple_emb, buf_val, T, 2048, 2048, stream);
    if (err != cudaSuccess) return err;
    for (int t = 0; t < T; t++) {
        err = qw_rmsnorm_bf16_naive(buf_key + (size_t)t * 8192u, norm_key, buf_key + (size_t)t * 8192u, 4, 2048, 0, eps, stream);
        if (err != cudaSuccess) return err;
        err = qw_rmsnorm_bf16_naive(res_hc + (size_t)t * 8192u, norm_query, buf_query + (size_t)t * 8192u, 4, 2048, 0, eps, stream);
        if (err != cudaSuccess) return err;
    }
    dim3 ggrid(4, T);
    i8_ple_gate_chunk_kernel<<<ggrid, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated, T);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    for (int t = 0; t < T; t++) {
        err = qw_rmsnorm_bf16_naive(buf_gated + (size_t)t * 8192u, norm_conv, buf_norm_conv + (size_t)t * 8192u, 4, 2048, 0, eps, stream);
        if (err != cudaSuccess) return err;
    }
    i8_ple_dilated_conv_chunk_kernel<<<32, 256, 0, stream>>>(
        buf_gated, buf_norm_conv, conv1d_w, conv_state, ple_out, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_shared_and_add_chunk_i8_naive(
    const uint16_t *cur, const uint16_t *moe_out,
    const int8_t *shared_gate_q, const float *shared_gate_s,
    const int8_t *shared_up_q, const float *shared_up_s,
    const int8_t *shared_down_q, const float *shared_down_s,
    const int8_t *shared_gate_inp_q, const float *shared_gate_inp_s,
    uint16_t *sh_gate, uint16_t *sh_up, uint16_t *sh_down, uint16_t *sh_scalar,
    uint16_t *branch_out, int T, cudaStream_t stream
) {
    cudaError_t err;
    err = qw_gemm_i8_naive(shared_gate_q, shared_gate_s, cur, sh_gate, T, 512, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_i8_naive(shared_up_q, shared_up_s, cur, sh_up, T, 512, 2048, stream);
    if (err != cudaSuccess) return err;
    i8_swiglu_inplace_kernel<<<(T * 512 + 255) / 256, 256, 0, stream>>>(sh_gate, sh_up, T * 512);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_gemm_i8_naive(shared_down_q, shared_down_s, sh_gate, sh_down, T, 2048, 512, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_i8_naive(shared_gate_inp_q, shared_gate_inp_s, cur, sh_scalar, T, 1, 2048, stream);
    if (err != cudaSuccess) return err;
    i8_moe_add_shared_chunk_kernel<<<(T * 2048 + 255) / 256, 256, 0, stream>>>(
        moe_out, sh_down, sh_scalar, branch_out, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_i8_fast(
    const int8_t *W_q, const float *W_scale, const uint16_t *x, uint16_t *y,
    int M, int K, cudaStream_t stream
) {
    if ((K & 15) != 0 || (((uintptr_t)W_q & 15u) != 0u) || (((uintptr_t)x & 15u) != 0u)) {
        return qw_gemv_i8_naive(W_q, W_scale, x, y, M, K, stream);
    }
    if (K == 4096) {
        int blocks = (M + 4) / 5; /* M=2048 -> 410 = 5 * 82 SMs (100% SM wave balance, 25 warps/SM!) */
        gemv_i8_l1_kernel<5><<<blocks, 160, 0, stream>>>(W_q, W_scale, x, y, M, K);
        return cudaGetLastError();
    }
    if (K <= 4096) {
        size_t smem = (size_t)K * sizeof(float);
        if (M >= 4096) {
            int blocks = (M + 15) / 16;
            gemv_i8_smem_kernel<8, 2, 0><<<blocks, 256, smem, stream>>>(W_q, W_scale, x, y, NULL, M, K);
        } else {
            int blocks = (M + 3) / 4;
            gemv_i8_smem_kernel<4, 1, 0><<<blocks, 128, smem, stream>>>(W_q, W_scale, x, y, NULL, M, K);
        }
        return cudaGetLastError();
    }
    return qw_gemv_i8_naive(W_q, W_scale, x, y, M, K, stream);
}

extern "C" cudaError_t qw_gemv_i8_to_f32_fast(
    const int8_t *W_q, const float *W_scale, const uint16_t *x, float *y,
    int M, int K, cudaStream_t stream
) {
    if ((K & 15) != 0 || K > 4096 || (((uintptr_t)W_q & 15u) != 0u) || (((uintptr_t)x & 15u) != 0u)) {
        return qw_gemv_i8_to_f32_naive(W_q, W_scale, x, y, M, K, stream);
    }
    size_t smem = (size_t)K * sizeof(float);
    int blocks = (M + 15) / 16;
    gemv_i8_smem_kernel<8, 2, 1><<<blocks, 256, smem, stream>>>(W_q, W_scale, x, NULL, y, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv2_i8_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *y0, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *y1, int M1,
    const uint16_t *x, int K, cudaStream_t stream
) {
    if ((K & 15) != 0 || K > 4096 || (((uintptr_t)x & 15u) != 0u) ||
        (((uintptr_t)W0_q & 15u) != 0u) || (((uintptr_t)W1_q & 15u) != 0u)) {
        cudaError_t e = qw_gemv_i8_naive(W0_q, W0_s, x, y0, M0, K, stream);
        if (e != cudaSuccess) return e;
        return qw_gemv_i8_naive(W1_q, W1_s, x, y1, M1, K, stream);
    }
    int tot = M0 + M1;
    int blocks = (tot + 15) / 16;
    size_t smem = (size_t)K * sizeof(uint16_t);
    gemv_multi_i8_smem_kernel<8, 2><<<blocks, 256, smem, stream>>>(
        W0_q, W0_s, y0, M0, W1_q, W1_s, y1, M1, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, x, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv4_i8_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *y0, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *y3, int M3,
    const uint16_t *x, int K, cudaStream_t stream
) {
    if ((K & 15) != 0 || K > 4096 || (((uintptr_t)x & 15u) != 0u) ||
        (((uintptr_t)W0_q & 15u) != 0u) || (((uintptr_t)W1_q & 15u) != 0u) ||
        (((uintptr_t)W2_q & 15u) != 0u) || (((uintptr_t)W3_q & 15u) != 0u)) {
        cudaError_t e = qw_gemv_i8_naive(W0_q, W0_s, x, y0, M0, K, stream);
        if (e != cudaSuccess) return e;
        e = qw_gemv_i8_naive(W1_q, W1_s, x, y1, M1, K, stream);
        if (e != cudaSuccess) return e;
        e = qw_gemv_i8_naive(W2_q, W2_s, x, y2, M2, K, stream);
        if (e != cudaSuccess) return e;
        return qw_gemv_i8_naive(W3_q, W3_s, x, y3, M3, K, stream);
    }
    int tot = M0 + M1 + M2 + M3;
    int blocks = (tot + 15) / 16;
    size_t smem = (size_t)K * sizeof(uint16_t);
    gemv_multi_i8_smem_kernel<8, 4><<<blocks, 256, smem, stream>>>(
        W0_q, W0_s, y0, M0, W1_q, W1_s, y1, M1, W2_q, W2_s, y2, M2, W3_q, W3_s, y3, M3, x, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv4_i8_gdn_conv1d_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *y0_conv, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *y3, int M3,
    const uint16_t *x, int K,
    const uint16_t *conv_w,
    uint16_t *conv_state,
    cudaStream_t stream
) {
    if ((K & 15) != 0 || K <= 0 || K > 4096 || (((uintptr_t)x & 15u) != 0u) ||
        (((uintptr_t)W0_q & 15u) != 0u) || (((uintptr_t)W1_q & 15u) != 0u) ||
        (((uintptr_t)W2_q & 15u) != 0u) || (((uintptr_t)W3_q & 15u) != 0u) ||
        !conv_w || !conv_state) {
        return cudaErrorInvalidValue;
    }
    int tot = M0 + M1 + M2 + M3;
    int blocks = (tot + 15) / 16;
    size_t smem = (size_t)K * sizeof(uint16_t);
    gemv4_i8_gdn_conv1d_smem_kernel<8><<<blocks, 256, smem, stream>>>(
        W0_q, W0_s, y0_conv, M0, W1_q, W1_s, y1, M1, W2_q, W2_s, y2, M2, W3_q, W3_s, y3, M3,
        x, K, conv_w, conv_state);
    return cudaGetLastError();
}

static void dense_i8_configure_smem_carveout_once(void) {
    static uint64_t configured_mask = 0u;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    uint64_t bit = 1ULL << (unsigned)dev;
    if (__atomic_load_n(&configured_mask, __ATOMIC_ACQUIRE) & bit) return;
    if (__atomic_fetch_or(&configured_mask, bit, __ATOMIC_ACQ_REL) & bit) return;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
    cudaFuncSetAttribute(gemv4_i8_gdn_conv1d_batch_smem_kernel<3, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv4_i8_gdn_conv1d_batch_smem_kernel<3, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv4_i8_gdn_conv1d_batch_smem_kernel<3, 3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv4_i8_gdn_conv1d_batch_smem_kernel<4, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv4_i8_gdn_conv1d_batch_smem_kernel<4, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv4_i8_gdn_conv1d_batch_smem_kernel<4, 3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
}

extern "C" cudaError_t qw_gemv4_i8_gdn_conv1d_verify_batch_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *Y0_conv, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *Y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *Y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *Y3, int M3,
    const uint16_t *X, int B, int K,
    const uint16_t *conv_w,
    uint16_t *conv_state,
    uint16_t *spec_qkv_in,
    cudaStream_t stream
) {
    if (B <= 0 || B > 8 || K <= 0 || K > 4096 || (K & 15) != 0 || !conv_w || !conv_state) {
        return cudaErrorInvalidValue;
    }
    int M_tot = M0 + M1 + M2 + M3;
    qw_i8_conv_slots4_t empty_slots = {{NULL, NULL, NULL, NULL}};
    if (B >= 2 && B <= 4 && K <= 2048 && (((M0 | M1 | M2 | M3) & 1) == 0)) {
        if (B >= 3) dense_i8_configure_smem_carveout_once();
        int sblocks = (M_tot + 15) / 16;
        size_t smem = (size_t)B * (size_t)K * sizeof(uint16_t);
        switch (B) {
            case 2: gemv4_i8_gdn_conv1d_batch_smem_kernel<2, 1><<<sblocks, 256, smem, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, conv_state, NULL, spec_qkv_in, empty_slots, NULL); break;
            case 3: gemv4_i8_gdn_conv1d_batch_smem_kernel<3, 1><<<sblocks, 256, smem, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, conv_state, NULL, spec_qkv_in, empty_slots, NULL); break;
            case 4: gemv4_i8_gdn_conv1d_batch_smem_kernel<4, 1><<<sblocks, 256, smem, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, conv_state, NULL, spec_qkv_in, empty_slots, NULL); break;
            default: break;
        }
        return cudaGetLastError();
    }
    int blocks = (M_tot + 3) / 4;
    switch (B) {
        case 1: gemv4_i8_gdn_conv1d_batch_kernel<1, 1><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, conv_state, NULL, spec_qkv_in, empty_slots, NULL); break;
        case 2: gemv4_i8_gdn_conv1d_batch_kernel<2, 1><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, conv_state, NULL, spec_qkv_in, empty_slots, NULL); break;
        case 3: gemv4_i8_gdn_conv1d_batch_kernel<3, 1><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, conv_state, NULL, spec_qkv_in, empty_slots, NULL); break;
        case 4: gemv4_i8_gdn_conv1d_batch_kernel<4, 1><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, conv_state, NULL, spec_qkv_in, empty_slots, NULL); break;
        case 5: gemv4_i8_gdn_conv1d_batch_kernel<5, 1><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, conv_state, NULL, spec_qkv_in, empty_slots, NULL); break;
        case 6: gemv4_i8_gdn_conv1d_batch_kernel<6, 1><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, conv_state, NULL, spec_qkv_in, empty_slots, NULL); break;
        case 7: gemv4_i8_gdn_conv1d_batch_kernel<7, 1><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, conv_state, NULL, spec_qkv_in, empty_slots, NULL); break;
        case 8: gemv4_i8_gdn_conv1d_batch_kernel<8, 1><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, conv_state, NULL, spec_qkv_in, empty_slots, NULL); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv4_i8_gdn_conv1d_verify_pingpong_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *Y0_conv, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *Y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *Y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *Y3, int M3,
    const uint16_t *X, int B, int K,
    const uint16_t *conv_w,
    const uint16_t *conv_state_in,
    uint16_t *conv_state_out,
    uint16_t *spec_qkv_in,
    cudaStream_t stream
) {
    if (B <= 0 || B > 8 || K <= 0 || K > 4096 || (K & 15) != 0 ||
        !conv_w || !conv_state_in || !conv_state_out) {
        return cudaErrorInvalidValue;
    }
    int M_tot = M0 + M1 + M2 + M3;
    qw_i8_conv_slots4_t empty_slots = {{NULL, NULL, NULL, NULL}};
    uint16_t *st_in = (uint16_t *)conv_state_in;
    if (B >= 2 && B <= 4 && K <= 2048 && (((M0 | M1 | M2 | M3) & 1) == 0)) {
        if (B >= 3) dense_i8_configure_smem_carveout_once();
        int sblocks = (M_tot + 15) / 16;
        size_t smem = (size_t)B * (size_t)K * sizeof(uint16_t);
        switch (B) {
            case 2: gemv4_i8_gdn_conv1d_batch_smem_kernel<2, 3><<<sblocks, 256, smem, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, st_in, conv_state_out, spec_qkv_in, empty_slots, NULL); break;
            case 3: gemv4_i8_gdn_conv1d_batch_smem_kernel<3, 3><<<sblocks, 256, smem, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, st_in, conv_state_out, spec_qkv_in, empty_slots, NULL); break;
            case 4: gemv4_i8_gdn_conv1d_batch_smem_kernel<4, 3><<<sblocks, 256, smem, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, st_in, conv_state_out, spec_qkv_in, empty_slots, NULL); break;
            default: break;
        }
        return cudaGetLastError();
    }
    int blocks = (M_tot + 3) / 4;
    switch (B) {
        case 1: gemv4_i8_gdn_conv1d_batch_kernel<1, 3><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, st_in, conv_state_out, spec_qkv_in, empty_slots, NULL); break;
        case 2: gemv4_i8_gdn_conv1d_batch_kernel<2, 3><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, st_in, conv_state_out, spec_qkv_in, empty_slots, NULL); break;
        case 3: gemv4_i8_gdn_conv1d_batch_kernel<3, 3><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, st_in, conv_state_out, spec_qkv_in, empty_slots, NULL); break;
        case 4: gemv4_i8_gdn_conv1d_batch_kernel<4, 3><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, st_in, conv_state_out, spec_qkv_in, empty_slots, NULL); break;
        case 5: gemv4_i8_gdn_conv1d_batch_kernel<5, 3><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, st_in, conv_state_out, spec_qkv_in, empty_slots, NULL); break;
        case 6: gemv4_i8_gdn_conv1d_batch_kernel<6, 3><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, st_in, conv_state_out, spec_qkv_in, empty_slots, NULL); break;
        case 7: gemv4_i8_gdn_conv1d_batch_kernel<7, 3><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, st_in, conv_state_out, spec_qkv_in, empty_slots, NULL); break;
        case 8: gemv4_i8_gdn_conv1d_batch_kernel<8, 3><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, st_in, conv_state_out, spec_qkv_in, empty_slots, NULL); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv4_i8_gdn_conv1d_batch_desc_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *Y0_conv, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *Y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *Y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *Y3, int M3,
    const uint16_t *X, int B, int K,
    const uint16_t *conv_w,
    uint16_t *const conv_state_slots[4],
    const int *d_seq_slots,
    cudaStream_t stream
) {
    if (B <= 0 || B > 4 || K <= 0 || K > 4096 || (K & 15) != 0 ||
        !conv_w || !conv_state_slots || !d_seq_slots) {
        return cudaErrorInvalidValue;
    }
    int M_tot = M0 + M1 + M2 + M3;
    qw_i8_conv_slots4_t slots;
    for (int i = 0; i < 4; i++) slots.p[i] = conv_state_slots[i];
    if (B >= 2 && B <= 4 && K <= 2048 && (((M0 | M1 | M2 | M3) & 1) == 0)) {
        if (B >= 3) dense_i8_configure_smem_carveout_once();
        int sblocks = (M_tot + 15) / 16;
        size_t smem = (size_t)B * (size_t)K * sizeof(uint16_t);
        switch (B) {
            case 2: gemv4_i8_gdn_conv1d_batch_smem_kernel<2, 2><<<sblocks, 256, smem, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, NULL, NULL, NULL, slots, d_seq_slots); break;
            case 3: gemv4_i8_gdn_conv1d_batch_smem_kernel<3, 2><<<sblocks, 256, smem, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, NULL, NULL, NULL, slots, d_seq_slots); break;
            case 4: gemv4_i8_gdn_conv1d_batch_smem_kernel<4, 2><<<sblocks, 256, smem, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, NULL, NULL, NULL, slots, d_seq_slots); break;
            default: break;
        }
        return cudaGetLastError();
    }
    int blocks = (M_tot + 3) / 4;
    switch (B) {
        case 1: gemv4_i8_gdn_conv1d_batch_kernel<1, 2><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, NULL, NULL, NULL, slots, d_seq_slots); break;
        case 2: gemv4_i8_gdn_conv1d_batch_kernel<2, 2><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, NULL, NULL, NULL, slots, d_seq_slots); break;
        case 3: gemv4_i8_gdn_conv1d_batch_kernel<3, 2><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, NULL, NULL, NULL, slots, d_seq_slots); break;
        case 4: gemv4_i8_gdn_conv1d_batch_kernel<4, 2><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0_conv, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K, conv_w, NULL, NULL, NULL, slots, d_seq_slots); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_i8_hc_scatter_fast(
    const int8_t *W_q, const float *W_scale, const uint16_t *x,
    const uint16_t *inject, uint16_t *res_hc,
    int M, int K, cudaStream_t stream
) {
    if (M <= 0 || K <= 0 || (K & 15) != 0 || !W_q || !W_scale || !x || !inject || !res_hc) {
        return cudaErrorInvalidValue;
    }
    int blocks = (M + 4) / 5; /* M=2048 -> 410 = 5 * 82 SMs (100% wave balance) */
    gemv_i8_l1_hc_scatter_kernel<5><<<blocks, 160, 0, stream>>>(W_q, W_scale, x, inject, res_hc, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gdn_rmsnorm_gated_out_proj_hc_scatter_i8_fast(
    const uint16_t *gdn_core, const uint16_t *z, const uint16_t *norm_w,
    const int8_t *W_q, const float *W_scale,
    const uint16_t *inject, uint16_t *res_hc,
    float eps, cudaStream_t stream
) {
    if (!gdn_core || !z || !norm_w || !W_q || !W_scale || !inject || !res_hc) {
        return cudaErrorInvalidValue;
    }
    gdn_rmsnorm_gated_out_proj_hc_scatter_i8_kernel<<<410, 160, 0, stream>>>(
        gdn_core, z, norm_w, W_q, W_scale, inject, res_hc, eps);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_i8_hc_scatter_batch_fast(
    const int8_t *W_q, const float *W_scale, const uint16_t *X,
    const uint16_t *inject, uint16_t *res_hc,
    int B, int M, int K, cudaStream_t stream
) {
    if (B <= 0 || B > 8 || M <= 0 || K <= 0 || (K & 15) != 0 ||
        !W_q || !W_scale || !X || !inject || !res_hc) {
        return cudaErrorInvalidValue;
    }
    if (B == 1) {
        return qw_gemv_i8_hc_scatter_fast(W_q, W_scale, X, inject, res_hc, M, K, stream);
    }
    int blocks = (M + 4) / 5;
    switch (B) {
        case 2: gemv_i8_hc_scatter_batch_kernel<2><<<blocks, 160, 0, stream>>>(W_q, W_scale, X, inject, res_hc, M, K); break;
        case 3: gemv_i8_hc_scatter_batch_kernel<3><<<blocks, 160, 0, stream>>>(W_q, W_scale, X, inject, res_hc, M, K); break;
        case 4: gemv_i8_hc_scatter_batch_kernel<4><<<blocks, 160, 0, stream>>>(W_q, W_scale, X, inject, res_hc, M, K); break;
        case 5: gemv_i8_hc_scatter_batch_kernel<5><<<blocks, 160, 0, stream>>>(W_q, W_scale, X, inject, res_hc, M, K); break;
        case 6: gemv_i8_hc_scatter_batch_kernel<6><<<blocks, 160, 0, stream>>>(W_q, W_scale, X, inject, res_hc, M, K); break;
        case 7: gemv_i8_hc_scatter_batch_kernel<7><<<blocks, 160, 0, stream>>>(W_q, W_scale, X, inject, res_hc, M, K); break;
        case 8: gemv_i8_hc_scatter_batch_kernel<8><<<blocks, 160, 0, stream>>>(W_q, W_scale, X, inject, res_hc, M, K); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_mix_from_res_i8_fast(
    const uint16_t *res_hc, const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out,
    float *inv_rms_buf, uint16_t *lo_buf,
    float eps, cudaStream_t stream
) {
    if (!res_hc || !hc_norm || !inv_rms_buf) return cudaErrorInvalidValue;
    int n_down = (block_inject_q != NULL && block_inject_s != NULL && inject_out != NULL) ? 260 : 256;
    hc_down_inject_i8_from_res_kernel<<<n_down, 256, 0, stream>>>(
        res_hc, hc_norm, mix_down_q, mix_down_s, block_inject_q, block_inject_s,
        lo_buf, inject_out, inv_rms_buf, eps);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    hc_up_gate_mean_i8_from_res_kernel<<<1024, 64, 0, stream>>>(
        lo_buf, mix_up_q, mix_up_s, res_hc, hc_norm, inv_rms_buf, mixed_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_mix_from_res_i8_batch_fast(
    const uint16_t *res_hc, const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out,
    float *inv_rms_buf, uint16_t *lo_buf,
    int B, float eps, cudaStream_t stream
) {
    if (B <= 0 || B > 8 || !res_hc || !hc_norm || !inv_rms_buf) return cudaErrorInvalidValue;
    if (B == 1) {
        return qw_hc_mix_from_res_i8_fast(
            res_hc, hc_norm, mix_down_q, mix_down_s, mix_up_q, mix_up_s,
            block_inject_q, block_inject_s, mixed_out, inject_out, inv_rms_buf, lo_buf, eps, stream);
    }
    int n_down = (block_inject_q != NULL && block_inject_s != NULL && inject_out != NULL) ? 260 : 256;
    cudaError_t err;
    switch (B) {
        case 2:
            hc_down_inject_i8_from_res_batch_kernel<2><<<n_down, 256, 0, stream>>>(res_hc, hc_norm, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out, inv_rms_buf, eps);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_from_res_batch_kernel<2><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, res_hc, hc_norm, inv_rms_buf, mixed_out);
            break;
        case 3:
            hc_down_inject_i8_from_res_batch_kernel<3><<<n_down, 256, 0, stream>>>(res_hc, hc_norm, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out, inv_rms_buf, eps);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_from_res_batch_kernel<3><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, res_hc, hc_norm, inv_rms_buf, mixed_out);
            break;
        case 4:
            hc_down_inject_i8_from_res_batch_kernel<4><<<n_down, 256, 0, stream>>>(res_hc, hc_norm, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out, inv_rms_buf, eps);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_from_res_batch_kernel<4><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, res_hc, hc_norm, inv_rms_buf, mixed_out);
            break;
        case 5:
            hc_down_inject_i8_from_res_batch_kernel<5><<<n_down, 256, 0, stream>>>(res_hc, hc_norm, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out, inv_rms_buf, eps);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_from_res_batch_kernel<5><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, res_hc, hc_norm, inv_rms_buf, mixed_out);
            break;
        case 6:
            hc_down_inject_i8_from_res_batch_kernel<6><<<n_down, 256, 0, stream>>>(res_hc, hc_norm, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out, inv_rms_buf, eps);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_from_res_batch_kernel<6><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, res_hc, hc_norm, inv_rms_buf, mixed_out);
            break;
        case 7:
            hc_down_inject_i8_from_res_batch_kernel<7><<<n_down, 256, 0, stream>>>(res_hc, hc_norm, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out, inv_rms_buf, eps);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_from_res_batch_kernel<7><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, res_hc, hc_norm, inv_rms_buf, mixed_out);
            break;
        case 8:
            hc_down_inject_i8_from_res_batch_kernel<8><<<n_down, 256, 0, stream>>>(res_hc, hc_norm, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out, inv_rms_buf, eps);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_from_res_batch_kernel<8><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, res_hc, hc_norm, inv_rms_buf, mixed_out);
            break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_set_presence_batch_fast(
    uint8_t *d_presence,
    const int32_t *h_tokens,
    int n_tokens,
    int vocab_size,
    cudaStream_t stream
) {
    if (!d_presence || !h_tokens || n_tokens < 0 || n_tokens > 8 || vocab_size <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_tokens == 0) return cudaSuccess;
    qw_presence_ids8_t ids;
    for (int i = 0; i < 8; i++) ids.tok[i] = (i < n_tokens) ? h_tokens[i] : -1;
    set_presence_batch_kernel<<<1, 8, 0, stream>>>(d_presence, ids, n_tokens, vocab_size);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_kv_vram_slot_clear_layers_fast(
    int32_t *const *d_vram_slot_ptrs,
    int num_layers,
    int first_clear,
    int n_clear,
    cudaStream_t stream
) {
    if (!d_vram_slot_ptrs || num_layers <= 0 || first_clear < 0 || n_clear < 0) {
        return cudaErrorInvalidValue;
    }
    if (n_clear == 0) return cudaSuccess;
    int tot = num_layers * n_clear;
    int blocks = (tot + 63) / 64;
    kv_vram_slot_clear_layers_kernel<<<blocks, 64, 0, stream>>>(
        d_vram_slot_ptrs, num_layers, first_clear, n_clear);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_mix_from_xn_i8_fast(
    const uint16_t *xn_buf,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out, uint16_t *lo_buf,
    cudaStream_t stream
) {
    int n_down = (block_inject_q != NULL && block_inject_s != NULL && inject_out != NULL) ? 260 : 256;
    hc_down_inject_i8_kernel<<<n_down, 256, 0, stream>>>(
        xn_buf, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    hc_up_gate_mean_i8_kernel<<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn_buf, mixed_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_mix_i8_fast(
    const uint16_t *res_hc, const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out,
    uint16_t *xn_buf, uint16_t *lo_buf,
    float eps, cudaStream_t stream
) {
    cudaError_t err = qw_hc_norm_fast(res_hc, hc_norm, xn_buf, eps, stream);
    if (err != cudaSuccess) return err;
    return qw_hc_mix_from_xn_i8_fast(
        xn_buf, mix_down_q, mix_down_s, mix_up_q, mix_up_s, block_inject_q, block_inject_s,
        mixed_out, inject_out, lo_buf, stream);
}

extern "C" cudaError_t qw_moe_router_and_shared_gate_up_i8_fast(
    const uint16_t *cur,
    const int8_t *router_gate_q, const float *router_gate_s,
    const int8_t *shared_gate_q, const float *shared_gate_s,
    const int8_t *shared_up_q, const float *shared_up_s,
    const int8_t *shared_gate_inp_q, const float *shared_gate_inp_s,
    uint16_t *router_logits_out, uint16_t *sh_act_out, uint16_t *sh_scalar_out,
    cudaStream_t stream
) {
    moe_router_shared_gate_up_i8_kernel<<<641, 128, 0, stream>>>(
        cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s,
        shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s,
        router_logits_out, sh_act_out, sh_scalar_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_down_shared_i8_combine_fast(
    const uint16_t *exp_act, const int32_t *top_idx, const uint16_t *top_w,
    const uint8_t *dn_qdata, const uint8_t *dn_scales, const float *dn_tscale,
    const uint16_t *sh_act, const int8_t *shared_down_q, const float *shared_down_s,
    const uint16_t *sh_scalar, uint16_t *branch_out, cudaStream_t stream
) {
    moe_down_shared_i8_combine_fast_kernel<0><<<410, 160, 0, stream>>>(
        exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale,
        sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_down_shared_i8_combine_hc_scatter_fast(
    const uint16_t *exp_act, const int32_t *top_idx, const uint16_t *top_w,
    const uint8_t *dn_qdata, const uint8_t *dn_scales, const float *dn_tscale,
    const uint16_t *sh_act, const int8_t *shared_down_q, const float *shared_down_s,
    const uint16_t *sh_scalar, const uint16_t *inject, uint16_t *res_hc,
    cudaStream_t stream
) {
    if (!inject || !res_hc) return cudaErrorInvalidValue;
    moe_down_shared_i8_combine_fast_kernel<1><<<410, 160, 0, stream>>>(
        exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale,
        sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, inject, res_hc);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_ple_step_i8_fast(
    const uint8_t *ple_fp8, uint16_t *res_hc,
    const int8_t *key_proj_q, const float *key_proj_s,
    const int8_t *value_proj_q, const float *value_proj_s,
    const uint16_t *norm_key, const uint16_t *norm_query,
    const uint16_t *norm_conv, const uint16_t *conv1d_w,
    uint16_t *conv_state, uint16_t *ple_out,
    uint16_t *buf_emb, uint16_t *buf_key, uint16_t *buf_query,
    uint16_t *buf_val, uint16_t *buf_gated, uint16_t *buf_norm_conv,
    int add_to_res_hc, float eps, cudaStream_t stream
) {
    cudaError_t err;
    err = qw_dequant_fp8_to_bf16_naive(ple_fp8, buf_emb, 2048u, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemv2_i8_fast(key_proj_q, key_proj_s, buf_key, 8192, value_proj_q, value_proj_s, buf_val, 2048, buf_emb, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_hc_norm_fast(buf_key, norm_key, buf_key, eps, stream);
    if (err != cudaSuccess) return err;
    err = qw_hc_norm_fast(res_hc, norm_query, buf_query, eps, stream);
    if (err != cudaSuccess) return err;
    i8_ple_gate_step_kernel<<<4, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_hc_norm_fast(buf_gated, norm_conv, buf_norm_conv, eps, stream);
    if (err != cudaSuccess) return err;
    i8_ple_dilated_conv_add_kernel<<<32, 256, 0, stream>>>(
        buf_gated, buf_norm_conv, conv1d_w, conv_state, ple_out, res_hc, add_to_res_hc);
    return cudaGetLastError();
}
