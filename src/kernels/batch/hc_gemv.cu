#include "batch_internal.cuh"

/* ======================= 1. EMBED, SLOT GATHER/SCATTER & HYPER-CONNECTIONS ======================= */

__global__ void bd_embed_repeat_hc_kernel(
    const uint16_t * __restrict__ embed_batch,
    uint16_t * __restrict__ res_hc_out,
    int B
) {
    int b = blockIdx.y;
    int i8 = threadIdx.x; /* 0..255 -> 2048 bf16s */
    if (b >= B) return;
    uint4 ev = ((const uint4 *)(embed_batch + (size_t)b * 2048u))[i8];
    uint4 *dst = (uint4 *)(res_hc_out + (size_t)b * 8192u);
    dst[0 * 256 + i8] = ev;
    dst[1 * 256 + i8] = ev;
    dst[2 * 256 + i8] = ev;
    dst[3 * 256 + i8] = ev;
}

__global__ void bd_gather_res_hc_kernel(
    bd_ptr4_u16 src_slots,
    const qw_batch_step_desc * __restrict__ d_desc,
    uint16_t * __restrict__ dst_batch,
    int B
) {
    int b = blockIdx.y;
    int i8 = blockIdx.x * 256 + threadIdx.x; /* 0..1023 -> 8192 bf16s */
    if (b >= B || i8 >= 1024) return;
    int slot = d_desc->seq_slot[b];
    const uint16_t *src = (slot >= 0 && slot < QW_BATCH_MAX) ? src_slots.p[slot] : NULL;
    uint4 v = src ? ((const uint4 *)src)[i8] : make_uint4(0u, 0u, 0u, 0u);
    ((uint4 *)(dst_batch + (size_t)b * 8192u))[i8] = v;
}

__global__ void bd_scatter_res_hc_kernel(
    const uint16_t * __restrict__ src_batch,
    bd_ptr4_u16 dst_slots,
    const qw_batch_step_desc * __restrict__ d_desc,
    int B
) {
    int b = blockIdx.y;
    int i8 = blockIdx.x * 256 + threadIdx.x; /* 0..1023 -> 8192 bf16s */
    if (b >= B || i8 >= 1024) return;
    int slot = d_desc->seq_slot[b];
    uint16_t *dst = (slot >= 0 && slot < QW_BATCH_MAX) ? dst_slots.p[slot] : NULL;
    if (!dst) return;
    ((uint4 *)dst)[i8] = ((const uint4 *)(src_batch + (size_t)b * 8192u))[i8];
}

__global__ void bd_scatter_final_hidden_kernel(
    const uint16_t * __restrict__ src_batch,
    bd_ptr4_u16 dst_slots,
    const qw_batch_step_desc * __restrict__ d_desc,
    int B
) {
    int b = blockIdx.y;
    int i8 = threadIdx.x; /* 0..255 -> 2048 bf16s */
    if (b >= B) return;
    int slot = d_desc->seq_slot[b];
    uint16_t *dst = (slot >= 0 && slot < QW_BATCH_MAX) ? dst_slots.p[slot] : NULL;
    if (!dst) return;
    ((uint4 *)dst)[i8] = ((const uint4 *)(src_batch + (size_t)b * 2048u))[i8];
}

template <int DO_SCATTER>
__global__ void bd_hc_norm_scatter_kernel(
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
__global__ void bd_hc_down_inject_i8_kernel(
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
    bd_dot16_i8_bf16ldg_single<B>(q0, xn, 8192, tid, acc);
    bd_dot16_i8_bf16ldg_single<B>(q1, xn, 8192, tid + 256, acc);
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
__global__ void bd_hc_up_gate_mean_i8_kernel(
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
    bd_dot16_i8_bf16ldg_single<B>(q0, lo, 256, ql, a0);
    bd_dot16_i8_bf16ldg_single<B>(q1, lo, 256, ql + 8, a1);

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

/* ======================= 2. BATCHED INT8 LINEAR OPS (B = 1..4) ======================= */

template <int B, int OUT_F32>
__global__ void __launch_bounds__(256, 4) bd_gemv_i8_smem_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y_bf16,
    float * __restrict__ Y_f32,
    int M,
    int K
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

    size_t total_pairs = ((size_t)M + 1u) >> 1;
    size_t rp_start = ((size_t)blockIdx.x * total_pairs) / (size_t)gridDim.x;
    size_t rp_end = ((size_t)(blockIdx.x + 1) * total_pairs) / (size_t)gridDim.x;

    for (size_t rp = rp_start + (size_t)warp_id; rp < rp_end; rp += 8u) {
        int row0 = (int)(rp << 1);
        if (row0 + 1 < M) {
            const uint4 *w0 = (const uint4 *)(W_q + (size_t)row0 * (size_t)K);
            const uint4 *w1 = (const uint4 *)(W_q + (size_t)(row0 + 1) * (size_t)K);
            float acc0[B], acc1[B];
            #pragma unroll
            for (int b = 0; b < B; b++) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

            for (int i = lane; i < k16; i += 32) {
                uint4 q0 = __ldcs(w0 + i);
                uint4 q1 = __ldcs(w1 + i);
                bd_dot16_i8_bf16smem_pair<B>(q0, q1, s_x8, k8, i, acc0, acc1);
            }

            float sc0 = W_s[row0];
            float sc1 = W_s[row0 + 1];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                float t0 = warp_sum_f32(acc0[b]);
                float t1 = warp_sum_f32(acc1[b]);
                if (lane == 0) {
                    float v0 = t0 * sc0;
                    float v1 = t1 * sc1;
                    size_t base = (size_t)b * (size_t)M + (size_t)row0;
                    if (OUT_F32) { Y_f32[base] = v0; Y_f32[base + 1] = v1; }
                    else { Y_bf16[base] = qw_f32_to_bf16(v0); Y_bf16[base + 1] = qw_f32_to_bf16(v1); }
                }
            }
        } else {
            const uint4 *wr = (const uint4 *)(W_q + (size_t)row0 * (size_t)K);
            float acc[B];
            #pragma unroll
            for (int b = 0; b < B; b++) acc[b] = 0.0f;
            for (int i = lane; i < k16; i += 32) {
                uint4 q4 = __ldcs(wr + i);
                bd_dot16_i8_bf16smem_single<B>(q4, s_x8, k8, i, acc);
            }
            float sc = W_s[row0];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                float tot = warp_sum_f32(acc[b]);
                if (lane == 0) {
                    float v = tot * sc;
                    if (OUT_F32) Y_f32[(size_t)b * (size_t)M + (size_t)row0] = v;
                    else Y_bf16[(size_t)b * (size_t)M + (size_t)row0] = qw_f32_to_bf16(v);
                }
            }
        }
    }
}

/* Wave-balanced L1-cached batched INT8 GEMV: 5 warps/CTA (160t -> 410 CTAs = exact 5 CTAs/SM = 25 warps/SM), 2x prefetch! */
template <int B, int OUT_F32>
__global__ void bd_gemv_i8_l1_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y_bf16,
    float * __restrict__ Y_f32,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5; /* 0..4 */
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 5 + warp_id;
    if (row >= M) return;

    int k16 = K >> 4;
    const uint4 *wr = (const uint4 *)(W_q + (size_t)row * (size_t)K);
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.0f;

    int i = lane;
    for (; i + 32 < k16; i += 64) {
        uint4 q0 = __ldcs(wr + i);
        uint4 q1 = __ldcs(wr + i + 32);
        bd_dot16_i8_bf16ldg_single<B>(q0, X, K, i, acc);
        bd_dot16_i8_bf16ldg_single<B>(q1, X, K, i + 32, acc);
    }
    if (i < k16) {
        uint4 q0 = __ldcs(wr + i);
        bd_dot16_i8_bf16ldg_single<B>(q0, X, K, i, acc);
    }

    float sc = W_s[row];
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float tot = warp_sum_f32(acc[b]);
        if (lane == 0) {
            float v = tot * sc;
            if (OUT_F32) Y_f32[(size_t)b * (size_t)M + (size_t)row] = v;
            else Y_bf16[(size_t)b * (size_t)M + (size_t)row] = qw_f32_to_bf16(v);
        }
    }
}

/* Wave-exact persistent smem-cached fused 2-way or 4-way batched INT8 GEMV (<=64 regs -> 4 CTAs/SM = 32 warps/SM at B=4!). */
template <int B, int N_MATS>
__global__ void __launch_bounds__(256, 4) bd_gemv_multi_i8_smem_kernel(
    const int8_t * __restrict__ W0_q, const float * __restrict__ W0_s, uint16_t * __restrict__ Y0, int M0,
    const int8_t * __restrict__ W1_q, const float * __restrict__ W1_s, uint16_t * __restrict__ Y1, int M1,
    const int8_t * __restrict__ W2_q, const float * __restrict__ W2_s, uint16_t * __restrict__ Y2, int M2,
    const int8_t * __restrict__ W3_q, const float * __restrict__ W3_s, uint16_t * __restrict__ Y3, int M3,
    const uint16_t * __restrict__ X,
    int K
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

    int M01 = M0 + M1;
    int M012 = M01 + (N_MATS > 2 ? M2 : 0);
    int M_tot = M012 + (N_MATS > 3 ? M3 : 0);
    size_t total_pairs = ((size_t)M_tot + 1u) >> 1;
    size_t rp_start = ((size_t)blockIdx.x * total_pairs) / (size_t)gridDim.x;
    size_t rp_end = ((size_t)(blockIdx.x + 1) * total_pairs) / (size_t)gridDim.x;

    for (size_t rp = rp_start + (size_t)warp_id; rp < rp_end; rp += 8u) {
        int g0 = (int)(rp << 1);
        int g1 = g0 + 1;
        const int8_t *Wq0;
        int row0;
        if (g0 < M0) { Wq0 = W0_q; row0 = g0; }
        else if (g0 < M01) { Wq0 = W1_q; row0 = g0 - M0; }
        else if (N_MATS > 2 && g0 < M012) { Wq0 = W2_q; row0 = g0 - M01; }
        else { Wq0 = W3_q; row0 = g0 - M012; }

        if (g1 < M_tot) {
            const int8_t *Wq1;
            int row1;
            if (g1 < M0) { Wq1 = W0_q; row1 = g1; }
            else if (g1 < M01) { Wq1 = W1_q; row1 = g1 - M0; }
            else if (N_MATS > 2 && g1 < M012) { Wq1 = W2_q; row1 = g1 - M01; }
            else { Wq1 = W3_q; row1 = g1 - M012; }

            const uint4 *w0 = (const uint4 *)(Wq0 + (size_t)row0 * (size_t)K);
            const uint4 *w1 = (const uint4 *)(Wq1 + (size_t)row1 * (size_t)K);
            float acc0[B], acc1[B];
            #pragma unroll
            for (int b = 0; b < B; b++) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

            for (int i = lane; i < k16; i += 32) {
                uint4 q0 = __ldcs(w0 + i);
                uint4 q1 = __ldcs(w1 + i);
                bd_dot16_i8_bf16smem_pair<B>(q0, q1, s_x8, k8, i, acc0, acc1);
            }

            /* Resolve scales & outputs AFTER K-loop -> drops B=4 from 72 -> <=64 regs (4 CTAs/SM = 32 warps/SM!). */
            const float *Ws0, *Ws1;
            uint16_t *Y0p, *Y1p;
            int M_loc0, M_loc1;
            if (g0 < M0) { Ws0 = W0_s; Y0p = Y0; M_loc0 = M0; row0 = g0; }
            else if (g0 < M01) { Ws0 = W1_s; Y0p = Y1; M_loc0 = M1; row0 = g0 - M0; }
            else if (N_MATS > 2 && g0 < M012) { Ws0 = W2_s; Y0p = Y2; M_loc0 = M2; row0 = g0 - M01; }
            else { Ws0 = W3_s; Y0p = Y3; M_loc0 = M3; row0 = g0 - M012; }

            if (g1 < M0) { Ws1 = W0_s; Y1p = Y0; M_loc1 = M0; row1 = g1; }
            else if (g1 < M01) { Ws1 = W1_s; Y1p = Y1; M_loc1 = M1; row1 = g1 - M0; }
            else if (N_MATS > 2 && g1 < M012) { Ws1 = W2_s; Y1p = Y2; M_loc1 = M2; row1 = g1 - M01; }
            else { Ws1 = W3_s; Y1p = Y3; M_loc1 = M3; row1 = g1 - M012; }

            float sc0 = Ws0[row0];
            float sc1 = Ws1[row1];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                float t0 = warp_sum_f32(acc0[b]);
                float t1 = warp_sum_f32(acc1[b]);
                if (lane == 0) {
                    Y0p[(size_t)b * (size_t)M_loc0 + (size_t)row0] = qw_f32_to_bf16(t0 * sc0);
                    Y1p[(size_t)b * (size_t)M_loc1 + (size_t)row1] = qw_f32_to_bf16(t1 * sc1);
                }
            }
        } else {
            const uint4 *wr = (const uint4 *)(Wq0 + (size_t)row0 * (size_t)K);
            float acc[B];
            #pragma unroll
            for (int b = 0; b < B; b++) acc[b] = 0.0f;
            for (int i = lane; i < k16; i += 32) {
                uint4 q4 = __ldcs(wr + i);
                bd_dot16_i8_bf16smem_single<B>(q4, s_x8, k8, i, acc);
            }
            const float *Ws0;
            uint16_t *Y0p;
            int M_loc0;
            if (g0 < M0) { Ws0 = W0_s; Y0p = Y0; M_loc0 = M0; row0 = g0; }
            else if (g0 < M01) { Ws0 = W1_s; Y0p = Y1; M_loc0 = M1; row0 = g0 - M0; }
            else if (N_MATS > 2 && g0 < M012) { Ws0 = W2_s; Y0p = Y2; M_loc0 = M2; row0 = g0 - M01; }
            else { Ws0 = W3_s; Y0p = Y3; M_loc0 = M3; row0 = g0 - M012; }
            float sc = Ws0[row0];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                float tot = warp_sum_f32(acc[b]);
                if (lane == 0) {
                    Y0p[(size_t)b * (size_t)M_loc0 + (size_t)row0] = qw_f32_to_bf16(tot * sc);
                }
            }
        }
    }
}

extern "C" cudaError_t qw_batch_embed_repeat_hc(
    const uint16_t *embed_batch, uint16_t *res_hc_out, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX) return cudaErrorInvalidValue;
    dim3 grid(1, B);
    bd_embed_repeat_hc_kernel<<<grid, 256, 0, stream>>>(embed_batch, res_hc_out, B);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_gather_res_hc(
    uint16_t *const src_slots[QW_BATCH_MAX], const qw_batch_step_desc *d_desc,
    uint16_t *dst_batch, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !src_slots || !d_desc || !dst_batch) return cudaErrorInvalidValue;
    bd_ptr4_u16 ps;
    for (int i = 0; i < QW_BATCH_MAX; i++) ps.p[i] = src_slots[i];
    dim3 grid(4, B);
    bd_gather_res_hc_kernel<<<grid, 256, 0, stream>>>(ps, d_desc, dst_batch, B);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_scatter_res_hc(
    const uint16_t *src_batch, uint16_t *const dst_slots[QW_BATCH_MAX],
    const qw_batch_step_desc *d_desc, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !src_batch || !dst_slots || !d_desc) return cudaErrorInvalidValue;
    bd_ptr4_u16 ps;
    for (int i = 0; i < QW_BATCH_MAX; i++) ps.p[i] = dst_slots[i];
    dim3 grid(4, B);
    bd_scatter_res_hc_kernel<<<grid, 256, 0, stream>>>(src_batch, ps, d_desc, B);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_scatter_final_hidden(
    const uint16_t *src_batch, uint16_t *const dst_slots[QW_BATCH_MAX],
    const qw_batch_step_desc *d_desc, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !src_batch || !dst_slots || !d_desc) return cudaErrorInvalidValue;
    bd_ptr4_u16 ps;
    for (int i = 0; i < QW_BATCH_MAX; i++) ps.p[i] = dst_slots[i];
    dim3 grid(1, B);
    bd_scatter_final_hidden_kernel<<<grid, 256, 0, stream>>>(src_batch, ps, d_desc, B);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_hc_norm_scatter(
    uint16_t *res_hc, const uint16_t *branch, const uint16_t *inject,
    const uint16_t *hc_norm, uint16_t *xn_out,
    int B, int do_scatter, float eps, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX) return cudaErrorInvalidValue;
    dim3 grid(4, B);
    if (do_scatter) {
        bd_hc_norm_scatter_kernel<1><<<grid, 256, 0, stream>>>(res_hc, branch, inject, hc_norm, xn_out, eps);
    } else {
        bd_hc_norm_scatter_kernel<0><<<grid, 256, 0, stream>>>(res_hc, NULL, NULL, hc_norm, xn_out, eps);
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_hc_mix_from_xn_i8(
    const uint16_t *xn,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out, uint16_t *lo_buf,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX) return cudaErrorInvalidValue;
    int blocks_dn = (block_inject_q != NULL && block_inject_s != NULL && inject_out != NULL) ? 260 : 256;
    cudaError_t err;
    switch (B) {
        case 1:
            bd_hc_down_inject_i8_kernel<1><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            bd_hc_up_gate_mean_i8_kernel<1><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 2:
            bd_hc_down_inject_i8_kernel<2><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            bd_hc_up_gate_mean_i8_kernel<2><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 3:
            bd_hc_down_inject_i8_kernel<3><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            bd_hc_up_gate_mean_i8_kernel<3><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 4:
            bd_hc_down_inject_i8_kernel<4><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            bd_hc_up_gate_mean_i8_kernel<4><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_hc_mix_i8(
    const uint16_t *res_hc, const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out, uint16_t *xn_buf, uint16_t *lo_buf,
    int B, float eps, cudaStream_t stream
) {
    cudaError_t err = qw_batch_hc_norm_scatter((uint16_t *)res_hc, NULL, NULL, hc_norm, xn_buf, B, 0, eps, stream);
    if (err != cudaSuccess) return err;
    return qw_batch_hc_mix_from_xn_i8(
        xn_buf, mix_down_q, mix_down_s, mix_up_q, mix_up_s, block_inject_q, block_inject_s,
        mixed_out, inject_out, lo_buf, B, stream);
}

static void bd_gemv_configure_smem_carveout_once(void) {
    static int configured = 0;
    if (configured) return;
    configured = 1;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
    cudaFuncSetAttribute(bd_gemv_i8_smem_kernel<3, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_gemv_i8_smem_kernel<4, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_gemv_i8_smem_kernel<3, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_gemv_i8_smem_kernel<4, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_gemv_multi_i8_smem_kernel<3, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_gemv_multi_i8_smem_kernel<4, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_gemv_multi_i8_smem_kernel<3, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_gemv_multi_i8_smem_kernel<4, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
}

extern "C" cudaError_t qw_batch_gemv_i8(
    const int8_t *W_q, const float *W_s, const uint16_t *X, uint16_t *Y_bf16,
    int B, int M, int K, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || M <= 0 || K <= 0 || (K & 15) != 0) return cudaErrorInvalidValue;
    if (M >= 4096 && K <= 2048 && (((uintptr_t)W_q & 15u) == 0u) && (((uintptr_t)X & 15u) == 0u)) {
        int blocks = (M + 15) / 16;
        if (M < 32768 && blocks > 328) blocks = 328;
        size_t smem = (size_t)B * (size_t)K * sizeof(uint16_t);
        if (B >= 3) bd_gemv_configure_smem_carveout_once();
        switch (B) {
            case 1: bd_gemv_i8_smem_kernel<1, 0><<<blocks, 256, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            case 2: bd_gemv_i8_smem_kernel<2, 0><<<blocks, 256, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            case 3: bd_gemv_i8_smem_kernel<3, 0><<<blocks, 256, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            case 4: bd_gemv_i8_smem_kernel<4, 0><<<blocks, 256, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            default: return cudaErrorInvalidValue;
        }
        return cudaGetLastError();
    }
    int blocks = (M + 4) / 5;
    switch (B) {
        case 1: bd_gemv_i8_l1_kernel<1, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        case 2: bd_gemv_i8_l1_kernel<2, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        case 3: bd_gemv_i8_l1_kernel<3, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        case 4: bd_gemv_i8_l1_kernel<4, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_gemv_i8_to_f32(
    const int8_t *W_q, const float *W_s, const uint16_t *X, float *Y_f32,
    int B, int M, int K, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || M <= 0 || K <= 0 || (K & 15) != 0) return cudaErrorInvalidValue;
    if (M >= 4096 && K <= 2048 && (((uintptr_t)W_q & 15u) == 0u) && (((uintptr_t)X & 15u) == 0u)) {
        int blocks = (M + 15) / 16;
        if (M < 32768 && blocks > 328) blocks = 328;
        size_t smem = (size_t)B * (size_t)K * sizeof(uint16_t);
        if (B >= 3) bd_gemv_configure_smem_carveout_once();
        switch (B) {
            case 1: bd_gemv_i8_smem_kernel<1, 1><<<blocks, 256, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            case 2: bd_gemv_i8_smem_kernel<2, 1><<<blocks, 256, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            case 3: bd_gemv_i8_smem_kernel<3, 1><<<blocks, 256, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            case 4: bd_gemv_i8_smem_kernel<4, 1><<<blocks, 256, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            default: return cudaErrorInvalidValue;
        }
        return cudaGetLastError();
    }
    int blocks = (M + 4) / 5;
    switch (B) {
        case 1: bd_gemv_i8_l1_kernel<1, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        case 2: bd_gemv_i8_l1_kernel<2, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        case 3: bd_gemv_i8_l1_kernel<3, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        case 4: bd_gemv_i8_l1_kernel<4, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_gemv2_i8(
    const int8_t *W0_q, const float *W0_s, uint16_t *Y0, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *Y1, int M1,
    const uint16_t *X, int B, int K, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || K <= 0 || K > 2048 || (K & 15) != 0) return cudaErrorInvalidValue;
    int M_tot = M0 + M1;
    if (M_tot <= 0) return cudaErrorInvalidValue;
    int blocks = (M_tot + 15) / 16;
    if (M_tot < 32768 && blocks > 328) blocks = 328;
    size_t smem = (size_t)B * (size_t)K * sizeof(uint16_t);
    if (B >= 3) bd_gemv_configure_smem_carveout_once();
    switch (B) {
        case 1: bd_gemv_multi_i8_smem_kernel<1, 2><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, X, K); break;
        case 2: bd_gemv_multi_i8_smem_kernel<2, 2><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, X, K); break;
        case 3: bd_gemv_multi_i8_smem_kernel<3, 2><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, X, K); break;
        case 4: bd_gemv_multi_i8_smem_kernel<4, 2><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, X, K); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_gemv4_i8(
    const int8_t *W0_q, const float *W0_s, uint16_t *Y0, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *Y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *Y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *Y3, int M3,
    const uint16_t *X, int B, int K, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || K <= 0 || K > 2048 || (K & 15) != 0) return cudaErrorInvalidValue;
    int M_tot = M0 + M1 + M2 + M3;
    if (M_tot <= 0) return cudaErrorInvalidValue;
    int blocks = (M_tot + 15) / 16;
    if (M_tot < 32768 && blocks > 328) blocks = 328;
    size_t smem = (size_t)B * (size_t)K * sizeof(uint16_t);
    if (B >= 3) bd_gemv_configure_smem_carveout_once();
    switch (B) {
        case 1: bd_gemv_multi_i8_smem_kernel<1, 4><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        case 2: bd_gemv_multi_i8_smem_kernel<2, 4><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        case 3: bd_gemv_multi_i8_smem_kernel<3, 4><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        case 4: bd_gemv_multi_i8_smem_kernel<4, 4><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
