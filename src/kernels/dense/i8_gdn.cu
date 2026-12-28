#include "dense_internal.cuh"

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
            acc0 += qw_dot16_i8_bf16u4(q0, xa, xb);
            acc1 += qw_dot16_i8_bf16u4(q1, xa, xb);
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
                float cacc = qw_bf16_lo(wv.x) * qw_bf16_to_f32(s0);
                cacc = fmaf(qw_bf16_hi(wv.x), qw_bf16_to_f32(s1), cacc);
                cacc = fmaf(qw_bf16_lo(wv.y), qw_bf16_to_f32(s2), cacc);
                cacc = fmaf(qw_bf16_hi(wv.y), qw_bf16_to_f32(x_cur), cacc);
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
                acc += qw_dot16_i8_bf16u4(__ldcs(wr + i), s_x8[i * 2], s_x8[i * 2 + 1]);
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
                    float cacc = qw_bf16_lo(wv.x) * qw_bf16_to_f32(s0);
                    cacc = fmaf(qw_bf16_hi(wv.x), qw_bf16_to_f32(s1), cacc);
                    cacc = fmaf(qw_bf16_lo(wv.y), qw_bf16_to_f32(s2), cacc);
                    cacc = fmaf(qw_bf16_hi(wv.y), qw_bf16_to_f32(x_cur), cacc);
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
        qw_unpack4_i8(q4.x, w0, w1, w2, w3);
        qw_unpack4_i8(q4.y, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
            uint4 xa = __ldg(x8 + i * 2);
            float d0 = qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(xa.x), qw_bf16_hi(xa.x), qw_bf16_lo(xa.y), qw_bf16_hi(xa.y));
            float d1 = qw_dot4_pre(w4, w5, w6, w7, qw_bf16_lo(xa.z), qw_bf16_hi(xa.z), qw_bf16_lo(xa.w), qw_bf16_hi(xa.w));
            p[b] = d0 + d1;
        }
        qw_unpack4_i8(q4.z, w0, w1, w2, w3);
        qw_unpack4_i8(q4.w, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
            uint4 xb = __ldg(x8 + i * 2 + 1);
            p[b] += qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(xb.x), qw_bf16_hi(xb.x), qw_bf16_lo(xb.y), qw_bf16_hi(xb.y));
            p[b] += qw_dot4_pre(w4, w5, w6, w7, qw_bf16_lo(xb.z), qw_bf16_hi(xb.z), qw_bf16_lo(xb.w), qw_bf16_hi(xb.w));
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
            float cw0 = qw_bf16_lo(wv.x), cw1 = qw_bf16_hi(wv.x);
            float cw2 = qw_bf16_lo(wv.y), cw3 = qw_bf16_hi(wv.y);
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
            float cw0 = qw_bf16_lo(wv.x), cw1 = qw_bf16_hi(wv.x);
            float cw2 = qw_bf16_lo(wv.y), cw3 = qw_bf16_hi(wv.y);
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
            float cw0 = qw_bf16_lo(wv.x), cw1 = qw_bf16_hi(wv.x);
            float cw2 = qw_bf16_lo(wv.y), cw3 = qw_bf16_hi(wv.y);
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

    qw_unpack4_i8(q0.x, a0, a1, a2, a3);
    qw_unpack4_i8(q0.y, a4, a5, a6, a7);
    qw_unpack4_i8(q1.x, b0, b1, b2, b3);
    qw_unpack4_i8(q1.y, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xa = s_x8[b * k8 + i * 2];
        float x0 = qw_bf16_lo(xa.x), x1 = qw_bf16_hi(xa.x);
        float x2 = qw_bf16_lo(xa.y), x3 = qw_bf16_hi(xa.y);
        float x4 = qw_bf16_lo(xa.z), x5 = qw_bf16_hi(xa.z);
        float x6 = qw_bf16_lo(xa.w), x7 = qw_bf16_hi(xa.w);
        p0[b] = qw_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3)
              + qw_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        p1[b] = qw_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3)
              + qw_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
    }

    qw_unpack4_i8(q0.z, a0, a1, a2, a3);
    qw_unpack4_i8(q0.w, a4, a5, a6, a7);
    qw_unpack4_i8(q1.z, b0, b1, b2, b3);
    qw_unpack4_i8(q1.w, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xb = s_x8[b * k8 + i * 2 + 1];
        float x0 = qw_bf16_lo(xb.x), x1 = qw_bf16_hi(xb.x);
        float x2 = qw_bf16_lo(xb.y), x3 = qw_bf16_hi(xb.y);
        float x4 = qw_bf16_lo(xb.z), x5 = qw_bf16_hi(xb.z);
        float x6 = qw_bf16_lo(xb.w), x7 = qw_bf16_hi(xb.w);
        p0[b] += qw_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3);
        p0[b] += qw_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        acc0[b] += p0[b];
        p1[b] += qw_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3);
        p1[b] += qw_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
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
            float cw0 = qw_bf16_lo(wv.x), cw1 = qw_bf16_hi(wv.x);
            float cw2 = qw_bf16_lo(wv.y), cw3 = qw_bf16_hi(wv.y);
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
            float cw0 = qw_bf16_lo(wv.x), cw1 = qw_bf16_hi(wv.x);
            float cw2 = qw_bf16_lo(wv.y), cw3 = qw_bf16_hi(wv.y);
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
            float cw0 = qw_bf16_lo(wv.x), cw1 = qw_bf16_hi(wv.x);
            float cw2 = qw_bf16_lo(wv.y), cw3 = qw_bf16_hi(wv.y);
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
    float wf0 = qw_bf16_lo(wv.x), wf1 = qw_bf16_hi(wv.x);
    float wf2 = qw_bf16_lo(wv.y), wf3 = qw_bf16_hi(wv.y);

    for (int h = warp_id; h < 32; h += 5) {
        size_t hoff = (size_t)h * 128u;
        uint2 xv = ((const uint2 *)(gdn_core + hoff))[lane];
        uint2 zv = ((const uint2 *)(z + hoff))[lane];
        float xf0 = qw_bf16_lo(xv.x), xf1 = qw_bf16_hi(xv.x);
        float xf2 = qw_bf16_lo(xv.y), xf3 = qw_bf16_hi(xv.y);
        float zf0 = qw_bf16_lo(zv.x), zf1 = qw_bf16_hi(zv.x);
        float zf2 = qw_bf16_lo(zv.y), zf3 = qw_bf16_hi(zv.y);

        float sum_sq = xf0 * xf0 + xf1 * xf1 + xf2 * xf2 + xf3 * xf3;
        sum_sq = warp_sum_f32(sum_sq);
        float inv_rms = __shfl_sync(0xFFFFFFFFu, rsqrtf(sum_sq * (1.0f / 128.0f) + eps), 0);

        uint16_t o0 = qw_f32_to_bf16(qw_bf16_to_f32(qw_f32_to_bf16(wf0 * qw_bf16_to_f32(qw_f32_to_bf16(xf0 * inv_rms)))) * f32_sigmoid(zf0));
        uint16_t o1 = qw_f32_to_bf16(qw_bf16_to_f32(qw_f32_to_bf16(wf1 * qw_bf16_to_f32(qw_f32_to_bf16(xf1 * inv_rms)))) * f32_sigmoid(zf1));
        uint16_t o2 = qw_f32_to_bf16(qw_bf16_to_f32(qw_f32_to_bf16(wf2 * qw_bf16_to_f32(qw_f32_to_bf16(xf2 * inv_rms)))) * f32_sigmoid(zf2));
        uint16_t o3 = qw_f32_to_bf16(qw_bf16_to_f32(qw_f32_to_bf16(wf3 * qw_bf16_to_f32(qw_f32_to_bf16(xf3 * inv_rms)))) * f32_sigmoid(zf3));

        uint2 ov;
        ov.x = qw_pack_bf16x2(o0, o1);
        ov.y = qw_pack_bf16x2(o2, o3);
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
        acc += qw_dot16_i8_bf16u4(q_pre, xa0, xb0);
        acc += qw_dot16_i8_bf16u4(q1, xa1, xb1);
    }
    #pragma unroll
    for (int step = 64; step < 256; step += 64) {
        int i = lane + step;
        uint4 q0 = __ldcs(wr + i);
        uint4 q1 = __ldcs(wr + i + 32);
        uint4 xa0 = x8[i * 2],          xb0 = x8[i * 2 + 1];
        uint4 xa1 = x8[(i + 32) * 2],   xb1 = x8[(i + 32) * 2 + 1];
        acc += qw_dot16_i8_bf16u4(q0, xa0, xb0);
        acc += qw_dot16_i8_bf16u4(q1, xa1, xb1);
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

/* ======================= C EXPORTS ======================= */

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
