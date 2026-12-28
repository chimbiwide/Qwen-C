#include "qsa_internal.cuh"

/* ======================= FAST STAGE 5 SPLIT / COMBINE QSA ATTENTION ======================= */

/*
 * Software-pipelined, double-buffered 8:1 GQA FlashDecoding Split-KV for tiered block-major INT8 KV:
 *   - Supports B >= 1 tokens concurrently via blockIdx.z (128 CTAs at B=2 -> 100% SM utilization & L2 PCIe sharing!).
 *   - Prefetches next 4-token KV tile over PCIe/HBM into registers while computing current online softmax,
 *     committing into double-buffered s_k[2]/s_v[2] (4 KB smem, 1 barrier/tile instead of 3!).
 */
__global__ void qsa_attn_split_i8_kernel(
    const uint16_t * __restrict__ q_all,
    const qw_kv_block_i8 * __restrict__ vram_kv,
    const qw_kv_block_i8 * __restrict__ host_kv_dev,
    const int32_t * __restrict__ vram_slot,
    const int32_t * __restrict__ topk_all,
    float * __restrict__ m_part_all,
    float * __restrict__ l_part_all,
    float * __restrict__ o_part_all
) {
    int split = blockIdx.x;
    int kvh = blockIdx.y;
    int tok_b = blockIdx.z;
    int tid = threadIdx.x; /* 0..255 */
    int warp = tid >> 5;   /* 0..7 -> Q head offset */
    int lane = tid & 31;   /* 0..31 -> 8 dims per lane */
    int qh = kvh * 8 + warp;

    const uint16_t *q = q_all + (size_t)tok_b * 4096u;
    const int32_t *topk_indices = topk_all + (size_t)tok_b * (size_t)QW_QSA_TOPK_LEN;
    float *m_part = m_part_all + (size_t)tok_b * (16u * (size_t)QW_QSA_ATTN_SPLITS);
    float *l_part = l_part_all + (size_t)tok_b * (16u * (size_t)QW_QSA_ATTN_SPLITS);
    float *o_part = o_part_all + (size_t)tok_b * (16u * (size_t)QW_QSA_ATTN_SPLITS * 256u);

    const int block_stride = QW_QSA_ATTN_SPLITS * 4;
    if (split * 4 < 2048 && topk_indices[split * 4] < 0 &&
        (split != 0 || topk_indices[2048] < 0)) {
        if (lane == 0) {
            int slot = qh * QW_QSA_ATTN_SPLITS + split;
            m_part[slot] = -INFINITY;
            l_part[slot] = 0.0f;
        }
        return;
    }

    uint4 qv = ((const uint4 *)(q + (size_t)qh * 256u))[lane];
    float rq[8] = {
        qw_bf16_lo(qv.x), qw_bf16_hi(qv.x),
        qw_bf16_lo(qv.y), qw_bf16_hi(qv.y),
        qw_bf16_lo(qv.z), qw_bf16_hi(qv.z),
        qw_bf16_lo(qv.w), qw_bf16_hi(qv.w)
    };

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float ro[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    /* Double-buffered 4 tokens x 256 int8s = 2 x (1 KB K + 1 KB V) = 4 KB smem. */
    __shared__ __align__(16) union {
        uint4 u4[4][16];
        uint2 u2[4][32];
    } s_k[2], s_v[2];
    __shared__ float s_ks[2][4];
    __shared__ float s_vs[2][4];
    __shared__ int32_t s_tok[2][4];

    int start_base = split * 4;
    int end_limit = (split == 0) ? QW_QSA_TOPK_LEN : 2048;
    int j_w = warp & 3;
    int is_v = (warp >= 4);

    int32_t pf_tk = -1;
    uint4 pf_kv = make_uint4(0u, 0u, 0u, 0u);
    float pf_sc = 0.0f;
    if (start_base < end_limit) {
        int idx0 = start_base + j_w;
        pf_tk = (idx0 < QW_QSA_TOPK_LEN) ? __ldg(topk_indices + idx0) : -1;
        if (pf_tk >= 0 && lane < 16) {
            int blk_id = pf_tk >> 2;
            int off = pf_tk & 3;
            int32_t sl = __ldg(vram_slot + blk_id);
            const qw_kv_block_i8 *blk = (sl >= 0) ? (vram_kv + (size_t)sl) : (host_kv_dev + (size_t)blk_id);
            if (!is_v) {
                const uint4 *kp = (const uint4 *)blk->k[off][kvh];
                pf_kv = (sl >= 0) ? __ldcs(kp + lane) : kp[lane];
                if (lane == 0) pf_sc = blk->k_scale[off][kvh];
            } else {
                const uint4 *vp = (const uint4 *)blk->v[off][kvh];
                pf_kv = (sl >= 0) ? __ldcs(vp + lane) : vp[lane];
                if (lane == 0) pf_sc = blk->v_scale[off][kvh];
            }
        }
    }

    int buf = 0;
    for (int base = start_base; base < end_limit; base += block_stride, buf ^= 1) {
        if (!is_v && lane == 0) s_tok[buf][j_w] = pf_tk;
        if (pf_tk >= 0 && lane < 16) {
            if (!is_v) {
                s_k[buf].u4[j_w][lane] = pf_kv;
                if (lane == 0) s_ks[buf][j_w] = pf_sc;
            } else {
                s_v[buf].u4[j_w][lane] = pf_kv;
                if (lane == 0) s_vs[buf][j_w] = pf_sc;
            }
        }
        __syncthreads();

        int next_base = base + block_stride;
        pf_tk = -1;
        if (next_base < end_limit) {
            int idxn = next_base + j_w;
            pf_tk = (idxn < QW_QSA_TOPK_LEN) ? __ldg(topk_indices + idxn) : -1;
            if (pf_tk >= 0 && lane < 16) {
                int blk_id = pf_tk >> 2;
                int off = pf_tk & 3;
                int32_t sl = __ldg(vram_slot + blk_id);
                const qw_kv_block_i8 *blk = (sl >= 0) ? (vram_kv + (size_t)sl) : (host_kv_dev + (size_t)blk_id);
                if (!is_v) {
                    const uint4 *kp = (const uint4 *)blk->k[off][kvh];
                    pf_kv = (sl >= 0) ? __ldcs(kp + lane) : kp[lane];
                    if (lane == 0) pf_sc = blk->k_scale[off][kvh];
                } else {
                    const uint4 *vp = (const uint4 *)blk->v[off][kvh];
                    pf_kv = (sl >= 0) ? __ldcs(vp + lane) : vp[lane];
                    if (lane == 0) pf_sc = blk->v_scale[off][kvh];
                }
            }
        }

        if ((s_tok[buf][0] & s_tok[buf][1] & s_tok[buf][2] & s_tok[buf][3]) >= 0) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (s_tok[buf][j] < 0) continue;

                uint2 k2 = s_k[buf].u2[j][lane];
                float k0, k1, k2f, k3, k4, k5, k6, k7;
                qw_unpack4_i8(k2.x, k0, k1, k2f, k3);
                qw_unpack4_i8(k2.y, k4, k5, k6, k7);

                float dot = fmaf(rq[0], k0, fmaf(rq[1], k1, fmaf(rq[2], k2f, rq[3] * k3)))
                          + fmaf(rq[4], k4, fmaf(rq[5], k5, fmaf(rq[6], k6, rq[7] * k7)));
                dot = warp_sum_f32(dot);
                dot = __shfl_sync(0xFFFFFFFFu, dot, 0);

                float sc = qw_bf16_to_f32(qw_f32_to_bf16(dot * s_ks[buf][j])) * 0.0625f;
                if (!isfinite(sc)) continue;

                float m_new = fmaxf(m_i, sc);
                float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
                float p = expf(sc - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;

                float pv = p * s_vs[buf][j];
                uint2 v2 = s_v[buf].u2[j][lane];
                float v0, v1, v2f, v3, v4, v5, v6, v7;
                qw_unpack4_i8(v2.x, v0, v1, v2f, v3);
                qw_unpack4_i8(v2.y, v4, v5, v6, v7);
                ro[0] = fmaf(pv, v0, ro[0] * alpha);
                ro[1] = fmaf(pv, v1, ro[1] * alpha);
                ro[2] = fmaf(pv, v2f, ro[2] * alpha);
                ro[3] = fmaf(pv, v3, ro[3] * alpha);
                ro[4] = fmaf(pv, v4, ro[4] * alpha);
                ro[5] = fmaf(pv, v5, ro[5] * alpha);
                ro[6] = fmaf(pv, v6, ro[6] * alpha);
                ro[7] = fmaf(pv, v7, ro[7] * alpha);
            }
        }
    }

    int slot = qh * QW_QSA_ATTN_SPLITS + split;
    if (lane == 0) {
        m_part[slot] = m_i;
        l_part[slot] = l_i;
    }
    float *op = o_part + (size_t)slot * 256u + (size_t)(lane << 3);
    *((float4 *)(op)) = make_float4(ro[0], ro[1], ro[2], ro[3]);
    *((float4 *)(op + 4)) = make_float4(ro[4], ro[5], ro[6], ro[7]);
}

__global__ void qsa_attn_combine_i8_kernel(
    const float * __restrict__ m_part_all,
    const float * __restrict__ l_part_all,
    const float * __restrict__ o_part_all,
    const uint16_t * __restrict__ gate_all,
    uint16_t * __restrict__ attn_gated_out_all
) {
    int qh = blockIdx.x;
    int tok_b = blockIdx.y;
    int tid = threadIdx.x;
    if (qh >= 16) return;

    const float *m_part = m_part_all + (size_t)tok_b * (16u * (size_t)QW_QSA_ATTN_SPLITS);
    const float *l_part = l_part_all + (size_t)tok_b * (16u * (size_t)QW_QSA_ATTN_SPLITS);
    const float *o_part = o_part_all + (size_t)tok_b * (16u * (size_t)QW_QSA_ATTN_SPLITS * 256u);
    const uint16_t *gate = gate_all + (size_t)tok_b * 4096u;
    uint16_t *attn_gated_out = attn_gated_out_all + (size_t)tok_b * 4096u;

    __shared__ float s_m[QW_QSA_ATTN_SPLITS];
    __shared__ float s_l[QW_QSA_ATTN_SPLITS];
    __shared__ float s_w[QW_QSA_ATTN_SPLITS];
    __shared__ float s_inv_l;

    if (tid < QW_QSA_ATTN_SPLITS) {
        int slot = qh * QW_QSA_ATTN_SPLITS + tid;
        float mv = m_part[slot];
        float lv = l_part[slot];
        s_m[tid] = (lv > 0.0f) ? mv : -INFINITY;
        s_l[tid] = lv;
    }
    __syncthreads();

    if (tid < 32) {
        float m_val = (tid < QW_QSA_ATTN_SPLITS) ? s_m[tid] : -INFINITY;
        float m_glob = warp_max_f32(m_val);
        m_glob = __shfl_sync(0xFFFFFFFFu, m_glob, 0);

        float w = 0.0f, lw = 0.0f;
        if (tid < QW_QSA_ATTN_SPLITS && s_l[tid] > 0.0f && isfinite(m_glob)) {
            w = expf(s_m[tid] - m_glob);
            lw = s_l[tid] * w;
        }
        if (tid < QW_QSA_ATTN_SPLITS) s_w[tid] = w;
        float l_glob = warp_sum_f32(lw);
        if (tid == 0) s_inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;
    const float *o_base = o_part + (size_t)qh * (size_t)QW_QSA_ATTN_SPLITS * 256u + (size_t)tid;
    #pragma unroll
    for (int s = 0; s < QW_QSA_ATTN_SPLITS; s++) {
        float ws = s_w[s];
        if (ws != 0.0f) acc = fmaf(o_base[(size_t)s * 256u], ws, acc);
    }

    uint16_t out_b = qw_f32_to_bf16(acc * s_inv_l);
    uint16_t g_b = bf16_sigmoid(gate[(size_t)qh * 256u + (size_t)tid]);
    attn_gated_out[(size_t)qh * 256u + (size_t)tid] =
        qw_f32_to_bf16(qw_bf16_to_f32(out_b) * qw_bf16_to_f32(g_b));
}

/* ======================= C EXPORTS ======================= */

extern "C" cudaError_t qw_qsa_attn_step_i8_batch_fast(
    const uint16_t *q, const uint16_t *gate,
    const qw_kv_block_i8 *vram_kv, const qw_kv_block_i8 *host_kv_dev,
    const int32_t *vram_slot, const int32_t *topk_indices,
    float *m_part, float *l_part, float *o_part,
    uint16_t *attn_gated_out, int B, cudaStream_t stream
) {
    if (B <= 0) return cudaErrorInvalidValue;
    dim3 split_grid(QW_QSA_ATTN_SPLITS, 2, (unsigned int)B);
    qsa_attn_split_i8_kernel<<<split_grid, 256, 0, stream>>>(
        q, vram_kv, host_kv_dev, vram_slot, topk_indices, m_part, l_part, o_part);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    dim3 comb_grid(16, (unsigned int)B);
    qsa_attn_combine_i8_kernel<<<comb_grid, 256, 0, stream>>>(
        m_part, l_part, o_part, gate, attn_gated_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_attn_step_i8_fast(
    const uint16_t *q, const uint16_t *gate,
    const qw_kv_block_i8 *vram_kv, const qw_kv_block_i8 *host_kv_dev,
    const int32_t *vram_slot, const int32_t *topk_indices,
    float *m_part, float *l_part, float *o_part,
    uint16_t *attn_gated_out, cudaStream_t stream
) {
    return qw_qsa_attn_step_i8_batch_fast(
        q, gate, vram_kv, host_kv_dev, vram_slot, topk_indices,
        m_part, l_part, o_part, attn_gated_out, 1, stream);
}
