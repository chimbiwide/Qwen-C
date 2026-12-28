#include "mtp_internal.cuh"

/* ======================= 2. MTP INPUT FUSION (MtpLayerHC) ======================= */

/*
 * Computes out_res_hc[t, s, row] = bf16(bf16(fc_hidden[row] @ hn[t, s]) + ep[t, row])
 * reading & unpacking fc_hidden ONCE across all 4*B streams (1 <= B <= 4 -> 4..16 vectors)!
 */
template <int B>
__global__ void mtp_fc_hidden_add_batch_kernel(
    const int8_t * __restrict__ fc_hid_q,
    const float * __restrict__ fc_hid_s,
    const uint16_t * __restrict__ hn,      /* [B, 4, 2048] */
    const uint16_t * __restrict__ ep,      /* [B, 2048] */
    uint16_t * __restrict__ out_res_hc     /* [B, 4, 2048] */
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= 2048) return;

    const uint4 *wr = (const uint4 *)(fc_hid_q + (size_t)row * 2048u);
    float acc[B * 4];
    #pragma unroll
    for (int v = 0; v < B * 4; v++) acc[v] = 0.0f;

    for (int i = lane; i < 128; i += 32) {
        uint4 q4 = __ldcs(wr + i);
        uint4 xa[B * 4], xb[B * 4];
        #pragma unroll
        for (int v = 0; v < B * 4; v++) {
            const uint4 *x8 = (const uint4 *)(hn + (size_t)v * 2048u);
            xa[v] = x8[i * 2];
            xb[v] = x8[i * 2 + 1];
        }
        mtp_dot16_i8_bf16u4_multi<B * 4>(q4, xa, xb, acc);
    }

    float sc = fc_hid_s[row];
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float ep_f = qw_bf16_to_f32(ep[(size_t)b * 2048u + (size_t)row]);
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            float tot = warp_sum_f32(acc[b * 4 + s]);
            if (lane == 0) {
                float hf = qw_bf16_to_f32(qw_f32_to_bf16(tot * sc));
                out_res_hc[((size_t)b * 4u + (size_t)s) * 2048u + (size_t)row] = qw_f32_to_bf16(hf + ep_f);
            }
        }
    }
}

template <int B>
__global__ void mtp_fc_hidden_add_batch_large_kernel(
    const int8_t * __restrict__ fc_hid_q,
    const float * __restrict__ fc_hid_s,
    const uint16_t * __restrict__ hn,      /* [B, 4, 2048] */
    const uint16_t * __restrict__ ep,      /* [B, 2048] */
    uint16_t * __restrict__ out_res_hc     /* [B, 4, 2048] */
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= 2048) return;

    const uint4 *wr = (const uint4 *)(fc_hid_q + (size_t)row * 2048u);
    float acc[B * 4];
    #pragma unroll
    for (int v = 0; v < B * 4; v++) acc[v] = 0.0f;

    for (int i = lane; i < 128; i += 32) {
        uint4 q4 = __ldcs(wr + i);
        float w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15;
        qw_unpack4_i8(q4.x, w0, w1, w2, w3);
        qw_unpack4_i8(q4.y, w4, w5, w6, w7);
        qw_unpack4_i8(q4.z, w8, w9, w10, w11);
        qw_unpack4_i8(q4.w, w12, w13, w14, w15);
        #pragma unroll
        for (int v = 0; v < B * 4; v++) {
            const uint4 *x8 = (const uint4 *)(hn + (size_t)v * 2048u);
            uint4 xa = __ldg(x8 + i * 2);
            uint4 xb = __ldg(x8 + i * 2 + 1);
            float p = qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(xa.x), qw_bf16_hi(xa.x), qw_bf16_lo(xa.y), qw_bf16_hi(xa.y))
                    + qw_dot4_pre(w4, w5, w6, w7, qw_bf16_lo(xa.z), qw_bf16_hi(xa.z), qw_bf16_lo(xa.w), qw_bf16_hi(xa.w));
            p += qw_dot4_pre(w8, w9, w10, w11, qw_bf16_lo(xb.x), qw_bf16_hi(xb.x), qw_bf16_lo(xb.y), qw_bf16_hi(xb.y));
            p += qw_dot4_pre(w12, w13, w14, w15, qw_bf16_lo(xb.z), qw_bf16_hi(xb.z), qw_bf16_lo(xb.w), qw_bf16_hi(xb.w));
            acc[v] += p;
        }
    }

    float sc = fc_hid_s[row];
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float ep_f = qw_bf16_to_f32(ep[(size_t)b * 2048u + (size_t)row]);
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            float tot = warp_sum_f32(acc[b * 4 + s]);
            if (lane == 0) {
                float hf = qw_bf16_to_f32(qw_f32_to_bf16(tot * sc));
                out_res_hc[((size_t)b * 4u + (size_t)s) * 2048u + (size_t)row] = qw_f32_to_bf16(hf + ep_f);
            }
        }
    }
}

__global__ void mtp_add_ep_chunk_kernel(
    uint16_t * __restrict__ out_res_hc, /* [T, 4, 2048] */
    const uint16_t * __restrict__ ep,   /* [T, 2048] */
    int T
) {
    int t = blockIdx.y;
    int i8 = blockIdx.x * blockDim.x + threadIdx.x; /* 0..1023 */
    if (t >= T || i8 >= 1024) return;
    int d8 = i8 & 255;
    uint4 *hp = (uint4 *)(out_res_hc + (size_t)t * 8192u) + i8;
    const uint4 *ep_p = (const uint4 *)(ep + (size_t)t * 2048u) + d8;
    uint4 hv = *hp;
    uint4 ev = *ep_p;
    uint32_t harr[4] = {hv.x, hv.y, hv.z, hv.w};
    uint32_t earr[4] = {ev.x, ev.y, ev.z, ev.w};
    uint32_t oarr[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        uint16_t o0 = qw_f32_to_bf16(qw_bf16_lo(harr[j]) + qw_bf16_lo(earr[j]));
        uint16_t o1 = qw_f32_to_bf16(qw_bf16_hi(harr[j]) + qw_bf16_hi(earr[j]));
        oarr[j] = qw_pack_bf16x2(o0, o1);
    }
    *hp = make_uint4(oarr[0], oarr[1], oarr[2], oarr[3]);
}

/* ======================= 3. BIT-EXACT BATCHED HYPER-CONNECTIONS ======================= */

template <int DO_SCATTER>
__global__ void hc_norm_scatter_batch_kernel(
    uint16_t *res_hc,
    const uint16_t * __restrict__ branch,
    const uint16_t * __restrict__ inject,
    const uint16_t * __restrict__ hc_norm,
    uint16_t *xn_out,
    float eps
) {
    int s = blockIdx.x; /* 0..3 */
    int b = blockIdx.y; /* 0..B-1 */
    int tid = threadIdx.x; /* 0..255 */
    if (s >= 4) return;

    /* Hoist hc_norm HBM load to line 1 to overlap latency with scatter-add + sum_sq barriers! */
    uint4 wv = __ldcs(((const uint4 *)(hc_norm + (size_t)s * 2048u)) + tid);
    uint4 *res4 = (uint4 *)(res_hc + (size_t)b * 8192u + (size_t)s * 2048u);
    uint4 rv = res4[tid];

    float v[8] = {
        qw_bf16_lo(rv.x), qw_bf16_hi(rv.x),
        qw_bf16_lo(rv.y), qw_bf16_hi(rv.y),
        qw_bf16_lo(rv.z), qw_bf16_hi(rv.z),
        qw_bf16_lo(rv.w), qw_bf16_hi(rv.w)
    };

    if (DO_SCATTER) {
        float inj = qw_bf16_to_f32(inject[(size_t)b * 4u + (size_t)s]);
        uint4 bv = ((const uint4 *)(branch + (size_t)b * 2048u))[tid];
        float bv_f[8] = {
            qw_bf16_lo(bv.x), qw_bf16_hi(bv.x),
            qw_bf16_lo(bv.y), qw_bf16_hi(bv.y),
            qw_bf16_lo(bv.z), qw_bf16_hi(bv.z),
            qw_bf16_lo(bv.w), qw_bf16_hi(bv.w)
        };
        uint16_t r16[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            uint16_t prod = qw_f32_to_bf16(bv_f[j] * inj);
            r16[j] = qw_f32_to_bf16(v[j] + qw_bf16_to_f32(prod));
            v[j] = qw_bf16_to_f32(r16[j]);
        }
        res4[tid] = make_uint4(
            qw_pack_bf16x2(r16[0], r16[1]), qw_pack_bf16x2(r16[2], r16[3]),
            qw_pack_bf16x2(r16[4], r16[5]), qw_pack_bf16x2(r16[6], r16[7]));
    }

    float sum_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) sum_sq = fmaf(v[j], v[j], sum_sq);

    __shared__ float smem[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sum_sq = warp_sum_f32(sum_sq);
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) smem[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    float inv_rms = smem[0];
    float w[8] = {
        qw_bf16_lo(wv.x), qw_bf16_hi(wv.x),
        qw_bf16_lo(wv.y), qw_bf16_hi(wv.y),
        qw_bf16_lo(wv.z), qw_bf16_hi(wv.z),
        qw_bf16_lo(wv.w), qw_bf16_hi(wv.w)
    };
    uint16_t o16[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        o16[j] = qw_f32_to_bf16((v[j] * inv_rms) * (1.0f + w[j]));
    }
    ((uint4 *)(xn_out + (size_t)b * 8192u + (size_t)s * 2048u))[tid] = make_uint4(
        qw_pack_bf16x2(o16[0], o16[1]), qw_pack_bf16x2(o16[2], o16[3]),
        qw_pack_bf16x2(o16[4], o16[5]), qw_pack_bf16x2(o16[6], o16[7]));
}

template <int B>
__global__ void hc_down_inject_i8_batch_kernel(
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
    int lane = tid & 31;
    int warp = tid >> 5;

    const uint4 *w_row = (row < 256)
        ? (const uint4 *)(mix_down_q + (size_t)row * 8192u)
        : (const uint4 *)(block_inject_q + (size_t)(row - 256) * 8192u);
    uint4 q0 = __ldcs(w_row + tid);
    uint4 q1 = __ldcs(w_row + tid + 256);

    __shared__ float smem[B][8];
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.0f;
    mtp_dot16_i8_bf16ldg_single<B>(q0, xn, 8192, tid, acc);
    mtp_dot16_i8_bf16ldg_single<B>(q1, xn, 8192, tid + 256, acc);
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
__global__ void hc_down_inject_i8_batch_large_kernel(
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
    int lane = tid & 31;
    int warp = tid >> 5;

    const uint4 *w_row = (row < 256)
        ? (const uint4 *)(mix_down_q + (size_t)row * 8192u)
        : (const uint4 *)(block_inject_q + (size_t)(row - 256) * 8192u);
    uint4 q0 = __ldcs(w_row + tid);
    uint4 q1 = __ldcs(w_row + tid + 256);

    __shared__ float smem[B][8];
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.0f;
    mtp_dot16_i8_bf16ldg_single<B>(q0, xn, 8192, tid, acc);
    mtp_dot16_i8_bf16ldg_single<B>(q1, xn, 8192, tid + 256, acc);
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

/*
 * Wave-balanced batched INT8 HC mix_up [8192, 256] + sigmoid * xn + mean:
 *   1 warp (4 quarter-warps of 8 lanes, 1 per stream s=0..3) per channel d, 2 warps (64 threads)
 *   per CTA -> 1,024 CTAs across 82 SMs (96.1% SM wave balance in 1 wave at 24-26 warps/SM).
 */
template <int B>
__global__ void hc_up_gate_mean_i8_batch_kernel(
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
    int ql = lane & 7;     /* 0..7 -> 2 uint4s (32 INT8s) per lane */
    uint32_t qmask = 0xFFu << (s * 8);
    int d = blockIdx.x * 2 + warp;
    if (d >= 2048) return;

    size_t row = (size_t)s * 2048u + (size_t)d;
    const uint4 *wr = (const uint4 *)(mix_up_q + row * 256u);
    uint4 q0 = __ldcs(wr + ql);
    uint4 q1 = __ldcs(wr + ql + 8);

    float a0[B], a1[B];
    #pragma unroll
    for (int b = 0; b < B; b++) { a0[b] = 0.0f; a1[b] = 0.0f; }
    mtp_dot16_i8_bf16ldg_single<B>(q0, lo, 256, ql, a0);
    mtp_dot16_i8_bf16ldg_single<B>(q1, lo, 256, ql + 8, a1);

    float ms = (ql == 0) ? mix_up_s[row] : 0.0f;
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
            uint16_t prod = qw_f32_to_bf16(qw_bf16_to_f32(g) * qw_bf16_to_f32(xn[(size_t)b * 8192u + row]));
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

template <int B>
__global__ void hc_up_gate_mean_i8_batch_large_kernel(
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
    int ql = lane & 7;     /* 0..7 -> 2 uint4s (32 INT8s) per lane */
    uint32_t qmask = 0xFFu << (s * 8);
    int d = blockIdx.x * 2 + warp;
    if (d >= 2048) return;

    size_t row = (size_t)s * 2048u + (size_t)d;
    const uint4 *wr = (const uint4 *)(mix_up_q + row * 256u);
    uint4 q0 = __ldcs(wr + ql);
    uint4 q1 = __ldcs(wr + ql + 8);
    float ms = (ql == 0) ? mix_up_s[row] : 0.0f;

    float a0[B], a1[B];
    #pragma unroll
    for (int b = 0; b < B; b++) { a0[b] = 0.0f; a1[b] = 0.0f; }
    mtp_dot16_i8_bf16ldg_single<B>(q0, lo, 256, ql, a0);
    mtp_dot16_i8_bf16ldg_single<B>(q1, lo, 256, ql + 8, a1);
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
            uint16_t prod = qw_f32_to_bf16(qw_bf16_to_f32(g) * qw_bf16_to_f32(xn[(size_t)b * 8192u + row]));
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

/* ======================= 4. BIT-EXACT BATCHED PLE VERIFY & COMMIT ======================= */

__global__ void ple_gate_batch_kernel(
    const uint16_t * __restrict__ key_normed,
    const uint16_t * __restrict__ query_normed,
    const uint16_t * __restrict__ val,
    uint16_t * __restrict__ gated_out
) {
    int s = blockIdx.x; /* 0..3 */
    int b = blockIdx.y; /* 0..B-1 */
    int tid = threadIdx.x; /* 0..255 */
    if (s >= 4) return;

    uint4 kv = ((const uint4 *)(key_normed + (size_t)b * 8192u + (size_t)s * 2048u))[tid];
    uint4 qv = ((const uint4 *)(query_normed + (size_t)b * 8192u + (size_t)s * 2048u))[tid];
    float dot = 0.0f;
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_lo(kv.x) * qw_bf16_lo(qv.x)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_hi(kv.x) * qw_bf16_hi(qv.x)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_lo(kv.y) * qw_bf16_lo(qv.y)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_hi(kv.y) * qw_bf16_hi(qv.y)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_lo(kv.z) * qw_bf16_lo(qv.z)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_hi(kv.z) * qw_bf16_hi(qv.z)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_lo(kv.w) * qw_bf16_lo(qv.w)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_hi(kv.w) * qw_bf16_hi(qv.w)));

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
    uint4 vv = ((const uint4 *)(val + (size_t)b * 2048u))[tid];
    uint4 gv;
    gv.x = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.x)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.x)));
    gv.y = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.y)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.y)));
    gv.z = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.z)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.z)));
    gv.w = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.w)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.w)));
    ((uint4 *)(gated_out + (size_t)b * 8192u + (size_t)s * 2048u))[tid] = gv;
}

template <int B>
__global__ void ple_dilated_conv_verify_batch_kernel(
    const uint16_t * __restrict__ gated,
    const uint16_t * __restrict__ gated_normed,
    const uint16_t * __restrict__ conv_w,
    uint16_t * __restrict__ conv_state,
    uint16_t * __restrict__ spec_norm_conv,
    uint16_t * __restrict__ res_hc
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    uint16_t *st = conv_state + (size_t)c * 9u;
    uint2 wv = ((const uint2 *)conv_w)[c];
    float w0 = qw_bf16_lo(wv.x), w1 = qw_bf16_hi(wv.x);
    float w2 = qw_bf16_lo(wv.y), w3 = qw_bf16_hi(wv.y);

    uint16_t s[9];
    #pragma unroll
    for (int j = 0; j < 9; j++) s[j] = st[j];

    #pragma unroll
    for (int b = 0; b < B; b++) {
        size_t off = (size_t)b * 8192u + (size_t)c;
        uint16_t cur = gated_normed[off];
        float acc = w0 * qw_bf16_to_f32(s[0]);
        acc = fmaf(w1, qw_bf16_to_f32(s[3]), acc);
        acc = fmaf(w2, qw_bf16_to_f32(s[6]), acc);
        acc = fmaf(w3, qw_bf16_to_f32(cur), acc);
        #pragma unroll
        for (int j = 0; j < 8; j++) s[j] = s[j + 1];
        s[8] = cur;
        if (b == 0) {
            #pragma unroll
            for (int j = 0; j < 9; j++) st[j] = s[j];
        } else if (spec_norm_conv) {
            spec_norm_conv[(size_t)(b - 1) * 8192u + (size_t)c] = cur;
        }
        uint16_t conv_act = bf16_silu(qw_f32_to_bf16(acc));
        uint16_t out_v = qw_f32_to_bf16(qw_bf16_to_f32(gated[off]) + qw_bf16_to_f32(conv_act));
        res_hc[off] = qw_f32_to_bf16(qw_bf16_to_f32(res_hc[off]) + qw_bf16_to_f32(out_v));
    }
}

__global__ void ple_commit_conv_kernel(
    const uint16_t * __restrict__ spec_norm_conv,
    uint16_t * __restrict__ conv_state,
    int n_extra
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    uint16_t *st = conv_state + (size_t)c * 9u;
    uint16_t s[9];
    #pragma unroll
    for (int j = 0; j < 9; j++) s[j] = st[j];
    for (int t = 0; t < n_extra; t++) {
        #pragma unroll
        for (int j = 0; j < 8; j++) s[j] = s[j + 1];
        s[8] = spec_norm_conv[(size_t)t * 8192u + (size_t)c];
    }
    #pragma unroll
    for (int j = 0; j < 9; j++) st[j] = s[j];
}

__global__ void embed_repeat_hc_batch_kernel(
    const uint16_t * __restrict__ embed_batch,
    uint16_t * __restrict__ res_hc_out,
    int B
) {
    int b = blockIdx.y;
    int i8 = blockIdx.x * blockDim.x + threadIdx.x; /* 0..255 -> 2048 bf16s */
    if (b >= B || i8 >= 256) return;
    uint4 ev = ((const uint4 *)(embed_batch + (size_t)b * 2048u))[i8];
    uint4 *dst = (uint4 *)(res_hc_out + (size_t)b * 8192u);
    dst[0 * 256 + i8] = ev;
    dst[1 * 256 + i8] = ev;
    dst[2 * 256 + i8] = ev;
    dst[3 * 256 + i8] = ev;
}

extern "C" cudaError_t qw_mtp_prep_input_i8_fast(
    const uint16_t *embed_in, const uint16_t *prev_res_hc,
    const uint16_t *pre_fc_norm_embed, const uint16_t *pre_fc_norm_hidden,
    const int8_t *fc_embed_q, const float *fc_embed_s,
    const int8_t *fc_hidden_q, const float *fc_hidden_s,
    uint16_t *out_res_hc, uint16_t *scratch_en, uint16_t *scratch_hn, uint16_t *scratch_ep,
    int T, float eps, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    err = qw_rmsnorm_bf16_chunk_fast(embed_in, pre_fc_norm_embed, scratch_en, T, 1, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;
    err = qw_rmsnorm_bf16_chunk_fast(prev_res_hc, pre_fc_norm_hidden, scratch_hn, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;

    if (T <= QW_MTP_MAX_VERIFY) {
        err = qw_gemv_i8_batch_fast(fc_embed_q, fc_embed_s, scratch_en, scratch_ep, T, 2048, 2048, stream);
        if (err != cudaSuccess) return err;
        int blocks = 2048 / 4;
        switch (T) {
            case 1: mtp_fc_hidden_add_batch_kernel<1><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            case 2: mtp_fc_hidden_add_batch_kernel<2><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            case 3: mtp_fc_hidden_add_batch_kernel<3><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            case 4: mtp_fc_hidden_add_batch_kernel<4><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            case 5: mtp_fc_hidden_add_batch_large_kernel<5><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            case 6: mtp_fc_hidden_add_batch_large_kernel<6><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            case 7: mtp_fc_hidden_add_batch_large_kernel<7><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            case 8: mtp_fc_hidden_add_batch_large_kernel<8><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            default: return cudaErrorInvalidValue;
        }
        return cudaGetLastError();
    }

    err = qw_gemm_i8_tc(fc_embed_q, fc_embed_s, scratch_en, scratch_ep, T, 2048, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_i8_tc(fc_hidden_q, fc_hidden_s, scratch_hn, out_res_hc, T * 4, 2048, 2048, stream);
    if (err != cudaSuccess) return err;
    dim3 agrid(4, T);
    mtp_add_ep_chunk_kernel<<<agrid, 256, 0, stream>>>(out_res_hc, scratch_ep, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_norm_scatter_batch_fast(
    uint16_t *res_hc, const uint16_t *branch, const uint16_t *inject,
    const uint16_t *hc_norm, uint16_t *xn_out,
    int B, int do_scatter, float eps, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    dim3 grid(4, B);
    if (do_scatter) {
        hc_norm_scatter_batch_kernel<1><<<grid, 256, 0, stream>>>(res_hc, branch, inject, hc_norm, xn_out, eps);
    } else {
        hc_norm_scatter_batch_kernel<0><<<grid, 256, 0, stream>>>(res_hc, NULL, NULL, hc_norm, xn_out, eps);
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_mix_from_xn_i8_batch_fast(
    const uint16_t *xn,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out, uint16_t *lo_buf,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    int blocks_dn = (block_inject_q != NULL && block_inject_s != NULL && inject_out != NULL) ? 260 : 256;
    cudaError_t err;
    switch (B) {
        case 1:
            hc_down_inject_i8_batch_kernel<1><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_kernel<1><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 2:
            hc_down_inject_i8_batch_kernel<2><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_kernel<2><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 3:
            hc_down_inject_i8_batch_kernel<3><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_kernel<3><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 4:
            hc_down_inject_i8_batch_kernel<4><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_kernel<4><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 5:
            hc_down_inject_i8_batch_large_kernel<5><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_large_kernel<5><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 6:
            hc_down_inject_i8_batch_large_kernel<6><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_large_kernel<6><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 7:
            hc_down_inject_i8_batch_large_kernel<7><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_large_kernel<7><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 8:
            hc_down_inject_i8_batch_large_kernel<8><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_large_kernel<8><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_mix_i8_batch_fast(
    const uint16_t *res_hc, const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out, uint16_t *xn_buf, uint16_t *lo_buf,
    int B, float eps, cudaStream_t stream
) {
    cudaError_t err = qw_hc_norm_scatter_batch_fast((uint16_t *)res_hc, NULL, NULL, hc_norm, xn_buf, B, 0, eps, stream);
    if (err != cudaSuccess) return err;
    return qw_hc_mix_from_xn_i8_batch_fast(
        xn_buf, mix_down_q, mix_down_s, mix_up_q, mix_up_s, block_inject_q, block_inject_s,
        mixed_out, inject_out, lo_buf, B, stream);
}

extern "C" cudaError_t qw_ple_verify_i8_batch_fast(
    const uint8_t *ple_fp8, uint16_t *res_hc,
    const int8_t *key_proj_q, const float *key_proj_s,
    const int8_t *value_proj_q, const float *value_proj_s,
    const uint16_t *norm_key, const uint16_t *norm_query,
    const uint16_t *norm_conv, const uint16_t *conv1d_w,
    uint16_t *conv_state, uint16_t *spec_norm_conv,
    uint16_t *buf_emb, uint16_t *buf_key, uint16_t *buf_query,
    uint16_t *buf_val, uint16_t *buf_gated, uint16_t *buf_norm_conv,
    int B, float eps, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    cudaError_t err;
    err = qw_dequant_fp8_to_bf16_naive(ple_fp8, buf_emb, (size_t)B * 2048u, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemv4_i8_batch_fast(
        key_proj_q, key_proj_s, buf_key, 8192,
        value_proj_q, value_proj_s, buf_val, 2048,
        NULL, NULL, NULL, 0,
        NULL, NULL, NULL, 0,
        buf_emb, B, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_hc_norm_scatter_batch_fast(buf_key, NULL, NULL, norm_key, buf_key, B, 0, eps, stream);
    if (err != cudaSuccess) return err;
    err = qw_hc_norm_scatter_batch_fast(res_hc, NULL, NULL, norm_query, buf_query, B, 0, eps, stream);
    if (err != cudaSuccess) return err;
    dim3 ggrid(4, B);
    ple_gate_batch_kernel<<<ggrid, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_hc_norm_scatter_batch_fast(buf_gated, NULL, NULL, norm_conv, buf_norm_conv, B, 0, eps, stream);
    if (err != cudaSuccess) return err;
    switch (B) {
        case 1: ple_dilated_conv_verify_batch_kernel<1><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        case 2: ple_dilated_conv_verify_batch_kernel<2><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        case 3: ple_dilated_conv_verify_batch_kernel<3><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        case 4: ple_dilated_conv_verify_batch_kernel<4><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        case 5: ple_dilated_conv_verify_batch_kernel<5><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        case 6: ple_dilated_conv_verify_batch_kernel<6><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        case 7: ple_dilated_conv_verify_batch_kernel<7><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        case 8: ple_dilated_conv_verify_batch_kernel<8><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_ple_commit_conv_fast(
    const uint16_t *spec_norm_conv, uint16_t *conv_state, int n_extra, cudaStream_t stream
) {
    if (n_extra <= 0) return cudaSuccess;
    if (n_extra >= QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    ple_commit_conv_kernel<<<8192 / 256, 256, 0, stream>>>(spec_norm_conv, conv_state, n_extra);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_embed_repeat_hc_batch_fast(
    const uint16_t *embed_batch, uint16_t *res_hc_out, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    dim3 grid(1, B);
    embed_repeat_hc_batch_kernel<<<grid, 256, 0, stream>>>(embed_batch, res_hc_out, B);
    return cudaGetLastError();
}
