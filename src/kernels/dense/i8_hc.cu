#include "dense_internal.cuh"

/* ======================= CHUNKED HC NAIVE HELPERS ======================= */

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

/* ======================= FAST INT8 HYPER-CONNECTIONS ======================= */

__device__ __forceinline__ float hc_sq8_bf16u4(uint4 rv) {
    float sq = 0.0f;
    float v0 = qw_bf16_lo(rv.x), v1 = qw_bf16_hi(rv.x);
    float v2 = qw_bf16_lo(rv.y), v3 = qw_bf16_hi(rv.y);
    float v4 = qw_bf16_lo(rv.z), v5 = qw_bf16_hi(rv.z);
    float v6 = qw_bf16_lo(rv.w), v7 = qw_bf16_hi(rv.w);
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
    float acc0 = qw_dot4_i8_f32(q0.x,
        hc_norm_elem_bf16(qw_bf16_lo(ra0.x), irA, 1.0f + qw_bf16_lo(wa0.x)),
        hc_norm_elem_bf16(qw_bf16_hi(ra0.x), irA, 1.0f + qw_bf16_hi(wa0.x)),
        hc_norm_elem_bf16(qw_bf16_lo(ra0.y), irA, 1.0f + qw_bf16_lo(wa0.y)),
        hc_norm_elem_bf16(qw_bf16_hi(ra0.y), irA, 1.0f + qw_bf16_hi(wa0.y)));
    acc0 += qw_dot4_i8_f32(q0.y,
        hc_norm_elem_bf16(qw_bf16_lo(ra0.z), irA, 1.0f + qw_bf16_lo(wa0.z)),
        hc_norm_elem_bf16(qw_bf16_hi(ra0.z), irA, 1.0f + qw_bf16_hi(wa0.z)),
        hc_norm_elem_bf16(qw_bf16_lo(ra0.w), irA, 1.0f + qw_bf16_lo(wa0.w)),
        hc_norm_elem_bf16(qw_bf16_hi(ra0.w), irA, 1.0f + qw_bf16_hi(wa0.w)));
    acc0 += qw_dot4_i8_f32(q0.z,
        hc_norm_elem_bf16(qw_bf16_lo(rb0.x), irA, 1.0f + qw_bf16_lo(wb0.x)),
        hc_norm_elem_bf16(qw_bf16_hi(rb0.x), irA, 1.0f + qw_bf16_hi(wb0.x)),
        hc_norm_elem_bf16(qw_bf16_lo(rb0.y), irA, 1.0f + qw_bf16_lo(wb0.y)),
        hc_norm_elem_bf16(qw_bf16_hi(rb0.y), irA, 1.0f + qw_bf16_hi(wb0.y)));
    acc0 += qw_dot4_i8_f32(q0.w,
        hc_norm_elem_bf16(qw_bf16_lo(rb0.z), irA, 1.0f + qw_bf16_lo(wb0.z)),
        hc_norm_elem_bf16(qw_bf16_hi(rb0.z), irA, 1.0f + qw_bf16_hi(wb0.z)),
        hc_norm_elem_bf16(qw_bf16_lo(rb0.w), irA, 1.0f + qw_bf16_lo(wb0.w)),
        hc_norm_elem_bf16(qw_bf16_hi(rb0.w), irA, 1.0f + qw_bf16_hi(wb0.w)));

    uint4 wa1 = h8[(tid + 256) * 2];
    uint4 wb1 = h8[(tid + 256) * 2 + 1];
    float acc1 = qw_dot4_i8_f32(q1.x,
        hc_norm_elem_bf16(qw_bf16_lo(ra1.x), irB, 1.0f + qw_bf16_lo(wa1.x)),
        hc_norm_elem_bf16(qw_bf16_hi(ra1.x), irB, 1.0f + qw_bf16_hi(wa1.x)),
        hc_norm_elem_bf16(qw_bf16_lo(ra1.y), irB, 1.0f + qw_bf16_lo(wa1.y)),
        hc_norm_elem_bf16(qw_bf16_hi(ra1.y), irB, 1.0f + qw_bf16_hi(wa1.y)));
    acc1 += qw_dot4_i8_f32(q1.y,
        hc_norm_elem_bf16(qw_bf16_lo(ra1.z), irB, 1.0f + qw_bf16_lo(wa1.z)),
        hc_norm_elem_bf16(qw_bf16_hi(ra1.z), irB, 1.0f + qw_bf16_hi(wa1.z)),
        hc_norm_elem_bf16(qw_bf16_lo(ra1.w), irB, 1.0f + qw_bf16_lo(wa1.w)),
        hc_norm_elem_bf16(qw_bf16_hi(ra1.w), irB, 1.0f + qw_bf16_hi(wa1.w)));
    acc1 += qw_dot4_i8_f32(q1.z,
        hc_norm_elem_bf16(qw_bf16_lo(rb1.x), irB, 1.0f + qw_bf16_lo(wb1.x)),
        hc_norm_elem_bf16(qw_bf16_hi(rb1.x), irB, 1.0f + qw_bf16_hi(wb1.x)),
        hc_norm_elem_bf16(qw_bf16_lo(rb1.y), irB, 1.0f + qw_bf16_lo(wb1.y)),
        hc_norm_elem_bf16(qw_bf16_hi(rb1.y), irB, 1.0f + qw_bf16_hi(wb1.y)));
    acc1 += qw_dot4_i8_f32(q1.w,
        hc_norm_elem_bf16(qw_bf16_lo(rb1.z), irB, 1.0f + qw_bf16_lo(wb1.z)),
        hc_norm_elem_bf16(qw_bf16_hi(rb1.z), irB, 1.0f + qw_bf16_hi(wb1.z)),
        hc_norm_elem_bf16(qw_bf16_lo(rb1.w), irB, 1.0f + qw_bf16_lo(wb1.w)),
        hc_norm_elem_bf16(qw_bf16_hi(rb1.w), irB, 1.0f + qw_bf16_hi(wb1.w)));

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

    float a = qw_dot16_i8_bf16u4(q0, la0, lb0) + qw_dot16_i8_bf16u4(q1, la1, lb1);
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
        float wn0 = 1.0f + qw_bf16_lo(wa.x), wn1 = 1.0f + qw_bf16_hi(wa.x);
        float wn2 = 1.0f + qw_bf16_lo(wa.y), wn3 = 1.0f + qw_bf16_hi(wa.y);
        float wn4 = 1.0f + qw_bf16_lo(wa.z), wn5 = 1.0f + qw_bf16_hi(wa.z);
        float wn6 = 1.0f + qw_bf16_lo(wa.w), wn7 = 1.0f + qw_bf16_hi(wa.w);
        qw_unpack4_i8(q0.x, w0, w1, w2, w3);
        qw_unpack4_i8(q0.y, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *r8 = (const uint4 *)(res_hc + (size_t)b * 8192u);
            uint4 ra = __ldg(r8 + tid * 2);
            float ir = s_inv_rms[b][sA];
            float d0 = qw_dot4_pre(w0, w1, w2, w3,
                hc_norm_elem_bf16(qw_bf16_lo(ra.x), ir, wn0),
                hc_norm_elem_bf16(qw_bf16_hi(ra.x), ir, wn1),
                hc_norm_elem_bf16(qw_bf16_lo(ra.y), ir, wn2),
                hc_norm_elem_bf16(qw_bf16_hi(ra.y), ir, wn3));
            float d1 = qw_dot4_pre(w4, w5, w6, w7,
                hc_norm_elem_bf16(qw_bf16_lo(ra.z), ir, wn4),
                hc_norm_elem_bf16(qw_bf16_hi(ra.z), ir, wn5),
                hc_norm_elem_bf16(qw_bf16_lo(ra.w), ir, wn6),
                hc_norm_elem_bf16(qw_bf16_hi(ra.w), ir, wn7));
            p[b] = d0 + d1;
        }
        uint4 wb = __ldg(h8 + tid * 2 + 1);
        wn0 = 1.0f + qw_bf16_lo(wb.x); wn1 = 1.0f + qw_bf16_hi(wb.x);
        wn2 = 1.0f + qw_bf16_lo(wb.y); wn3 = 1.0f + qw_bf16_hi(wb.y);
        wn4 = 1.0f + qw_bf16_lo(wb.z); wn5 = 1.0f + qw_bf16_hi(wb.z);
        wn6 = 1.0f + qw_bf16_lo(wb.w); wn7 = 1.0f + qw_bf16_hi(wb.w);
        qw_unpack4_i8(q0.z, w0, w1, w2, w3);
        qw_unpack4_i8(q0.w, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *r8 = (const uint4 *)(res_hc + (size_t)b * 8192u);
            uint4 rb = __ldg(r8 + tid * 2 + 1);
            float ir = s_inv_rms[b][sA];
            p[b] += qw_dot4_pre(w0, w1, w2, w3,
                hc_norm_elem_bf16(qw_bf16_lo(rb.x), ir, wn0),
                hc_norm_elem_bf16(qw_bf16_hi(rb.x), ir, wn1),
                hc_norm_elem_bf16(qw_bf16_lo(rb.y), ir, wn2),
                hc_norm_elem_bf16(qw_bf16_hi(rb.y), ir, wn3));
            p[b] += qw_dot4_pre(w4, w5, w6, w7,
                hc_norm_elem_bf16(qw_bf16_lo(rb.z), ir, wn4),
                hc_norm_elem_bf16(qw_bf16_hi(rb.z), ir, wn5),
                hc_norm_elem_bf16(qw_bf16_lo(rb.w), ir, wn6),
                hc_norm_elem_bf16(qw_bf16_hi(rb.w), ir, wn7));
            acc[b] = p[b];
        }
    }

    /* Chunk 1: tid + 256 -> stream sB (second 16 INT8s) */
    {
        uint4 wa = __ldg(h8 + (tid + 256) * 2);
        float wn0 = 1.0f + qw_bf16_lo(wa.x), wn1 = 1.0f + qw_bf16_hi(wa.x);
        float wn2 = 1.0f + qw_bf16_lo(wa.y), wn3 = 1.0f + qw_bf16_hi(wa.y);
        float wn4 = 1.0f + qw_bf16_lo(wa.z), wn5 = 1.0f + qw_bf16_hi(wa.z);
        float wn6 = 1.0f + qw_bf16_lo(wa.w), wn7 = 1.0f + qw_bf16_hi(wa.w);
        qw_unpack4_i8(q1.x, w0, w1, w2, w3);
        qw_unpack4_i8(q1.y, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *r8 = (const uint4 *)(res_hc + (size_t)b * 8192u);
            uint4 ra = __ldg(r8 + (tid + 256) * 2);
            float ir = s_inv_rms[b][sB];
            float d0 = qw_dot4_pre(w0, w1, w2, w3,
                hc_norm_elem_bf16(qw_bf16_lo(ra.x), ir, wn0),
                hc_norm_elem_bf16(qw_bf16_hi(ra.x), ir, wn1),
                hc_norm_elem_bf16(qw_bf16_lo(ra.y), ir, wn2),
                hc_norm_elem_bf16(qw_bf16_hi(ra.y), ir, wn3));
            float d1 = qw_dot4_pre(w4, w5, w6, w7,
                hc_norm_elem_bf16(qw_bf16_lo(ra.z), ir, wn4),
                hc_norm_elem_bf16(qw_bf16_hi(ra.z), ir, wn5),
                hc_norm_elem_bf16(qw_bf16_lo(ra.w), ir, wn6),
                hc_norm_elem_bf16(qw_bf16_hi(ra.w), ir, wn7));
            p[b] = d0 + d1;
        }
        uint4 wb = __ldg(h8 + (tid + 256) * 2 + 1);
        wn0 = 1.0f + qw_bf16_lo(wb.x); wn1 = 1.0f + qw_bf16_hi(wb.x);
        wn2 = 1.0f + qw_bf16_lo(wb.y); wn3 = 1.0f + qw_bf16_hi(wb.y);
        wn4 = 1.0f + qw_bf16_lo(wb.z); wn5 = 1.0f + qw_bf16_hi(wb.z);
        wn6 = 1.0f + qw_bf16_lo(wb.w); wn7 = 1.0f + qw_bf16_hi(wb.w);
        qw_unpack4_i8(q1.z, w0, w1, w2, w3);
        qw_unpack4_i8(q1.w, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *r8 = (const uint4 *)(res_hc + (size_t)b * 8192u);
            uint4 rb = __ldg(r8 + (tid + 256) * 2 + 1);
            float ir = s_inv_rms[b][sB];
            p[b] += qw_dot4_pre(w0, w1, w2, w3,
                hc_norm_elem_bf16(qw_bf16_lo(rb.x), ir, wn0),
                hc_norm_elem_bf16(qw_bf16_hi(rb.x), ir, wn1),
                hc_norm_elem_bf16(qw_bf16_lo(rb.y), ir, wn2),
                hc_norm_elem_bf16(qw_bf16_hi(rb.y), ir, wn3));
            p[b] += qw_dot4_pre(w4, w5, w6, w7,
                hc_norm_elem_bf16(qw_bf16_lo(rb.z), ir, wn4),
                hc_norm_elem_bf16(qw_bf16_hi(rb.z), ir, wn5),
                hc_norm_elem_bf16(qw_bf16_lo(rb.w), ir, wn6),
                hc_norm_elem_bf16(qw_bf16_hi(rb.w), ir, wn7));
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
        qw_unpack4_i8(q0.x, w0, w1, w2, w3);
        qw_unpack4_i8(q0.y, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *lo8 = (const uint4 *)(lo + (size_t)b * 256u);
            uint4 la = __ldg(lo8 + ql * 2);
            float d0 = qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(la.x), qw_bf16_hi(la.x), qw_bf16_lo(la.y), qw_bf16_hi(la.y));
            float d1 = qw_dot4_pre(w4, w5, w6, w7, qw_bf16_lo(la.z), qw_bf16_hi(la.z), qw_bf16_lo(la.w), qw_bf16_hi(la.w));
            a0[b] = d0 + d1;
        }
        qw_unpack4_i8(q0.z, w0, w1, w2, w3);
        qw_unpack4_i8(q0.w, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *lo8 = (const uint4 *)(lo + (size_t)b * 256u);
            uint4 lb = __ldg(lo8 + ql * 2 + 1);
            a0[b] += qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(lb.x), qw_bf16_hi(lb.x), qw_bf16_lo(lb.y), qw_bf16_hi(lb.y));
            a0[b] += qw_dot4_pre(w4, w5, w6, w7, qw_bf16_lo(lb.z), qw_bf16_hi(lb.z), qw_bf16_lo(lb.w), qw_bf16_hi(lb.w));
        }
    }
    {
        qw_unpack4_i8(q1.x, w0, w1, w2, w3);
        qw_unpack4_i8(q1.y, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *lo8 = (const uint4 *)(lo + (size_t)b * 256u);
            uint4 la = __ldg(lo8 + (ql + 8) * 2);
            float d0 = qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(la.x), qw_bf16_hi(la.x), qw_bf16_lo(la.y), qw_bf16_hi(la.y));
            float d1 = qw_dot4_pre(w4, w5, w6, w7, qw_bf16_lo(la.z), qw_bf16_hi(la.z), qw_bf16_lo(la.w), qw_bf16_hi(la.w));
            a1[b] = d0 + d1;
        }
        qw_unpack4_i8(q1.z, w0, w1, w2, w3);
        qw_unpack4_i8(q1.w, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *lo8 = (const uint4 *)(lo + (size_t)b * 256u);
            uint4 lb = __ldg(lo8 + (ql + 8) * 2 + 1);
            a1[b] += qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(lb.x), qw_bf16_hi(lb.x), qw_bf16_lo(lb.y), qw_bf16_hi(lb.y));
            a1[b] += qw_dot4_pre(w4, w5, w6, w7, qw_bf16_lo(lb.z), qw_bf16_hi(lb.z), qw_bf16_lo(lb.w), qw_bf16_hi(lb.w));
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
    float acc = qw_dot16_i8_bf16u4(q0, x8[tid * 2], x8[tid * 2 + 1])
              + qw_dot16_i8_bf16u4(q1, x8[(tid + 256) * 2], x8[(tid + 256) * 2 + 1]);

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

    float a = qw_dot16_i8_bf16u4(q0, la0, lb0) + qw_dot16_i8_bf16u4(q1, la1, lb1);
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

/* ======================= C EXPORTS ======================= */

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
