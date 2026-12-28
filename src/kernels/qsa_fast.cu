#include "qsa_fast.h"
#include "common.cuh"
#include "qsa.h"

__device__ __forceinline__ float qsa_bf16_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float qsa_bf16_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t qsa_nonneg_f32_to_key(float x) {
    return (x > 0.0f) ? qw_f32_to_bits(x) : 0u;
}

__device__ __forceinline__ void apply_rope_pair_bf16(
    uint16_t x0_b,
    uint16_t x1_b,
    int j,
    int pos,
    float rope_theta,
    uint16_t *out0,
    uint16_t *out1
) {
    double inv_freq = 1.0 / pow((double)rope_theta, (double)(2 * j) / 64.0);
    double angle = (double)pos * inv_freq;
    float cf = qw_bf16_to_f32(qw_f32_to_bf16((float)cos(angle)));
    float sf = qw_bf16_to_f32(qw_f32_to_bf16((float)sin(angle)));
    float x0 = qw_bf16_to_f32(x0_b);
    float x1 = qw_bf16_to_f32(x1_b);

    float p0 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * cf));
    float p1 = qw_bf16_to_f32(qw_f32_to_bf16((-x1) * sf));
    float q0 = qw_bf16_to_f32(qw_f32_to_bf16(x1 * cf));
    float q1 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * sf));
    *out0 = qw_f32_to_bf16(p0 + p1);
    *out1 = qw_f32_to_bf16(q0 + q1);
}

/*
 * Grid = 23 blocks, 256 threads per block:
 *   bid  0..15: Q[h] split + q_norm + RoPE(pos) + gate[h] copy
 *   bid 16..17: K[kvh] k_norm + RoPE(pos) -> k_cache[pos]; V[kvh] -> v_cache[pos]
 *   bid 18..21: iq[ih] idx_q_norm + RoPE(pos) -> iq_out[ih]
 *   bid     22: tail_buf[pos & 3] update; if (pos & 3) == 3, mean + idx_k_norm + RoPE(pos - 3) -> pooled_k
 */
__global__ void qsa_prep_all_fast_kernel(
    const uint16_t * __restrict__ qg,
    const uint16_t * __restrict__ k_raw,
    const uint16_t * __restrict__ v_raw,
    const uint16_t * __restrict__ idx_qk,
    const uint16_t * __restrict__ q_norm,
    const uint16_t * __restrict__ k_norm,
    const uint16_t * __restrict__ idx_q_norm,
    const uint16_t * __restrict__ idx_k_norm,
    const int * __restrict__ d_pos,
    float eps,
    float rope_theta,
    uint16_t * __restrict__ q_out,
    uint16_t * __restrict__ gate_out,
    uint16_t * __restrict__ k_cache,
    uint16_t * __restrict__ v_cache,
    uint16_t * __restrict__ iq_out,
    uint16_t * __restrict__ tail_buf,
    uint16_t * __restrict__ pooled_k_cache
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    int lane = tid & 31;
    int warp = tid >> 5;
    int pos = *d_pos;

    __shared__ float s_red[8];
    __shared__ uint16_t s_vec[256];

    if (bid < 16) {
        /* Q head bid: qg[bid*512 + tid] = q, qg[bid*512 + 256 + tid] = gate */
        int h = bid;
        uint16_t q_raw = qg[(size_t)h * 512u + (size_t)tid];
        gate_out[(size_t)h * 256u + (size_t)tid] = qg[(size_t)h * 512u + 256u + (size_t)tid];

        float vf = qw_bf16_to_f32(q_raw);
        float wsum = warp_sum_f32(vf * vf);
        if (lane == 0) s_red[warp] = wsum;
        __syncthreads();

        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_f32(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
        }
        __syncthreads();

        float inv_rms = s_red[0];
        s_vec[tid] = qw_f32_to_bf16((vf * inv_rms) * (1.0f + qw_bf16_to_f32(q_norm[tid])));
        __syncthreads();

        uint16_t *dst = q_out + (size_t)h * 256u;
        if (tid < 32) {
            apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, pos, rope_theta,
                                 dst + tid, dst + tid + 32);
        } else if (tid >= 64) {
            dst[tid] = s_vec[tid];
        }
    } else if (bid < 18) {
        /* KV head kvh = bid - 16 */
        int kvh = bid - 16;
        size_t kv_off = (size_t)pos * 512u + (size_t)kvh * 256u;
        v_cache[kv_off + (size_t)tid] = v_raw[(size_t)kvh * 256u + (size_t)tid];

        float vf = qw_bf16_to_f32(k_raw[(size_t)kvh * 256u + (size_t)tid]);
        float wsum = warp_sum_f32(vf * vf);
        if (lane == 0) s_red[warp] = wsum;
        __syncthreads();

        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_f32(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
        }
        __syncthreads();

        float inv_rms = s_red[0];
        s_vec[tid] = qw_f32_to_bf16((vf * inv_rms) * (1.0f + qw_bf16_to_f32(k_norm[tid])));
        __syncthreads();

        uint16_t *dst = k_cache + kv_off;
        if (tid < 32) {
            apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, pos, rope_theta,
                                 dst + tid, dst + tid + 32);
        } else if (tid >= 64) {
            dst[tid] = s_vec[tid];
        }
    } else if (bid < 22) {
        /* Indexer Q head ih = bid - 18 (dim = 128) */
        int ih = bid - 18;
        float vf = (tid < 128) ? qw_bf16_to_f32(idx_qk[(size_t)ih * 128u + (size_t)tid]) : 0.0f;
        float wsum = warp_sum_f32(vf * vf);
        if (lane == 0) s_red[warp] = wsum;
        __syncthreads();

        if (tid == 0) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
        }
        __syncthreads();

        if (tid < 128) {
            float inv_rms = s_red[0];
            s_vec[tid] = qw_f32_to_bf16((vf * inv_rms) * (1.0f + qw_bf16_to_f32(idx_q_norm[tid])));
        }
        __syncthreads();

        uint16_t *dst = iq_out + (size_t)ih * 128u;
        if (tid < 32) {
            apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, pos, rope_theta,
                                 dst + tid, dst + tid + 32);
        } else if (tid >= 64 && tid < 128) {
            dst[tid] = s_vec[tid];
        }
    } else if (bid == 22) {
        /* Indexer K tail update + block close when (pos & 3) == 3 */
        int slot = pos & 3;
        if (tid < 128) {
            tail_buf[(size_t)slot * 128u + (size_t)tid] = idx_qk[512u + (size_t)tid];
        }
        if (slot != 3) return;
        __syncthreads();

        float mf = 0.0f;
        if (tid < 128) {
            float m = 0.25f * (
                qw_bf16_to_f32(tail_buf[0u * 128u + (size_t)tid]) +
                qw_bf16_to_f32(tail_buf[1u * 128u + (size_t)tid]) +
                qw_bf16_to_f32(tail_buf[2u * 128u + (size_t)tid]) +
                qw_bf16_to_f32(tail_buf[3u * 128u + (size_t)tid])
            );
            mf = qw_bf16_to_f32(qw_f32_to_bf16(m));
        }
        float wsum = warp_sum_f32(mf * mf);
        if (lane == 0) s_red[warp] = wsum;
        __syncthreads();

        if (tid == 0) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
        }
        __syncthreads();

        if (tid < 128) {
            float inv_rms = s_red[0];
            s_vec[tid] = qw_f32_to_bf16((mf * inv_rms) * (1.0f + qw_bf16_to_f32(idx_k_norm[tid])));
        }
        __syncthreads();

        uint16_t *dst = pooled_k_cache + (size_t)(pos >> 2) * 128u;
        if (tid < 32) {
            apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, pos - 3, rope_theta,
                                 dst + tid, dst + tid + 32);
        } else if (tid >= 64 && tid < 128) {
            dst[tid] = s_vec[tid];
        }
    }
}

/*
 * Persistent CUDA-Graph-safe indexer block scorer:
 *   grid = 256, block = 256 -> 16 half-warps per CTA (4096 half-warps total).
 *   Each half-warp (16 lanes x 8 BF16s = 128 dims via 1 uint4 load) scores one block across all 4 iq heads.
 */
__global__ void indexer_score_blocks_fast_kernel(
    const uint16_t * __restrict__ iq,
    const uint16_t * __restrict__ pooled_k,
    const int * __restrict__ d_pos,
    float * __restrict__ scores_out
) {
    int pos = *d_pos;
    int num_complete = (pos + 1) >> 2;
    if (num_complete <= QW_QSA_BUDGET_BLOCKS) return;

    __shared__ __align__(16) float s_iq[4][128];
    int tid = threadIdx.x;
    /* 4 * 128 = 512 BF16s = 64 uint4s. */
    if (tid < 64) {
        int h = tid >> 4;          /* 16 uint4s per 128-dim head */
        int base = (tid & 15) << 3;
        uint4 qv = ((const uint4 *)iq)[tid];
        s_iq[h][base + 0] = qsa_bf16_lo(qv.x);
        s_iq[h][base + 1] = qsa_bf16_hi(qv.x);
        s_iq[h][base + 2] = qsa_bf16_lo(qv.y);
        s_iq[h][base + 3] = qsa_bf16_hi(qv.y);
        s_iq[h][base + 4] = qsa_bf16_lo(qv.z);
        s_iq[h][base + 5] = qsa_bf16_hi(qv.z);
        s_iq[h][base + 6] = qsa_bf16_lo(qv.w);
        s_iq[h][base + 7] = qsa_bf16_hi(qv.w);
    }
    __syncthreads();

    int hw_in_block = tid >> 4; /* 0..15 */
    int hlane = tid & 15;       /* 0..15 -> 16 * 8 = 128 */
    uint32_t hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    int hw_global = blockIdx.x * 16 + hw_in_block;
    int hw_stride = gridDim.x * 16;

    const float scale = rsqrtf(128.0f);
    int d_base = hlane << 3;

    float4 q0a = *((const float4 *)(s_iq[0] + d_base));
    float4 q0b = *((const float4 *)(s_iq[0] + d_base + 4));
    float4 q1a = *((const float4 *)(s_iq[1] + d_base));
    float4 q1b = *((const float4 *)(s_iq[1] + d_base + 4));
    float4 q2a = *((const float4 *)(s_iq[2] + d_base));
    float4 q2b = *((const float4 *)(s_iq[2] + d_base + 4));
    float4 q3a = *((const float4 *)(s_iq[3] + d_base));
    float4 q3b = *((const float4 *)(s_iq[3] + d_base + 4));

    for (int b = hw_global; b < num_complete; b += hw_stride) {
        uint4 kv = __ldcs(((const uint4 *)(pooled_k + (size_t)b * 128u)) + hlane);
        float k0 = qsa_bf16_lo(kv.x), k1 = qsa_bf16_hi(kv.x);
        float k2 = qsa_bf16_lo(kv.y), k3 = qsa_bf16_hi(kv.y);
        float k4 = qsa_bf16_lo(kv.z), k5 = qsa_bf16_hi(kv.z);
        float k6 = qsa_bf16_lo(kv.w), k7 = qsa_bf16_hi(kv.w);

        float d0 = q0a.x*k0 + q0a.y*k1 + q0a.z*k2 + q0a.w*k3 + q0b.x*k4 + q0b.y*k5 + q0b.z*k6 + q0b.w*k7;
        float d1 = q1a.x*k0 + q1a.y*k1 + q1a.z*k2 + q1a.w*k3 + q1b.x*k4 + q1b.y*k5 + q1b.z*k6 + q1b.w*k7;
        float d2 = q2a.x*k0 + q2a.y*k1 + q2a.z*k2 + q2a.w*k3 + q2b.x*k4 + q2b.y*k5 + q2b.z*k6 + q2b.w*k7;
        float d3 = q3a.x*k0 + q3a.y*k1 + q3a.z*k2 + q3a.w*k3 + q3b.x*k4 + q3b.y*k5 + q3b.z*k6 + q3b.w*k7;

        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            d0 += __shfl_down_sync(hmask, d0, off, 16);
            d1 += __shfl_down_sync(hmask, d1, off, 16);
            d2 += __shfl_down_sync(hmask, d2, off, 16);
            d3 += __shfl_down_sync(hmask, d3, off, 16);
        }

        if (hlane == 0) {
            float total = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            scores_out[b] = total * scale;
        }
    }
}

/* CUDA-Graph-safe exact 4-pass 8-bit radix top-512 selector reading *d_pos on device. */
__global__ void indexer_select_topk_fast_kernel(
    const float * __restrict__ scores,
    const int * __restrict__ d_pos,
    int32_t * __restrict__ topk_indices_out
) {
    int tid = threadIdx.x;
    int pos = *d_pos;
    int num_complete = (pos + 1) >> 2;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rem;
    __shared__ int s_strict_count;
    __shared__ int32_t s_blocks[QW_QSA_BUDGET_BLOCKS];

    if (num_complete <= QW_QSA_BUDGET_BLOCKS) {
        for (int s = tid; s < 2048; s += blockDim.x) {
            int b = s >> 2;
            topk_indices_out[s] = (b < num_complete) ? s : -1;
        }
        if (tid < 3) {
            int tail_pos = num_complete * 4 + tid;
            topk_indices_out[2048 + tid] = (tail_pos <= pos) ? tail_pos : -1;
        }
        return;
    }

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem = QW_QSA_BUDGET_BLOCKS;
        s_strict_count = 0;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();

        uint32_t pfx = s_prefix;
        uint32_t msk = s_mask;
        for (int b = tid; b < num_complete; b += blockDim.x) {
            uint32_t key = qsa_nonneg_f32_to_key(scores[b]);
            if ((key & msk) == pfx) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0;
            int rem = s_rem;
            uint32_t chosen = 0u;
            for (int bin = 255; bin >= 0; bin--) {
                int c = (int)s_hist[bin];
                if (acc + c >= rem) {
                    chosen = (uint32_t)bin;
                    s_rem = rem - acc;
                    break;
                }
                acc += c;
            }
            s_prefix = pfx | (chosen << shift);
            s_mask = msk | (0xFFu << shift);
        }
        __syncthreads();
    }

    uint32_t thresh = s_prefix;

    for (int b = tid; b < num_complete; b += blockDim.x) {
        if (qsa_nonneg_f32_to_key(scores[b]) > thresh) {
            int slot = atomicAdd(&s_strict_count, 1);
            if (slot < QW_QSA_BUDGET_BLOCKS) {
                s_blocks[slot] = b;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int slot = s_strict_count;
        for (int b = 0; b < num_complete && slot < QW_QSA_BUDGET_BLOCKS; b++) {
            if (qsa_nonneg_f32_to_key(scores[b]) == thresh) {
                s_blocks[slot++] = b;
            }
        }
    }
    __syncthreads();

    /* Bitonic sort 512 selected block IDs ascending for deterministic order and KV locality. */
    for (int k = 2; k <= QW_QSA_BUDGET_BLOCKS; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            int ixj = i | j;
            int32_t a = s_blocks[i];
            int32_t b = s_blocks[ixj];
            int asc = ((i & k) == 0);
            if ((asc && a > b) || (!asc && a < b)) {
                s_blocks[i] = b;
                s_blocks[ixj] = a;
            }
            __syncthreads();
        }
    }

    for (int s = tid; s < 2048; s += blockDim.x) {
        int bi = s >> 2;
        int off = s & 3;
        topk_indices_out[s] = s_blocks[bi] * 4 + off;
    }
    if (tid < 3) {
        int tail_pos = num_complete * 4 + tid;
        topk_indices_out[2048 + tid] = (tail_pos <= pos) ? tail_pos : -1;
    }
}

/*
 * 8:1 GQA FlashDecoding Split-KV kernel:
 *   grid = (QW_QSA_ATTN_SPLITS, 2), block = 256 (8 warps = all 8 Q heads of this KV head).
 *   Each lane owns 8 of the 256 head dims (1 uint4).
 *   Batches 4 tokens per __syncthreads(): warps 0..3 load K, warps 4..7 load V once for all 8 Q heads.
 */
__global__ void qsa_attn_split_kernel(
    const uint16_t * __restrict__ q,
    const uint16_t * __restrict__ k_cache,
    const uint16_t * __restrict__ v_cache,
    const int32_t * __restrict__ topk_indices,
    float * __restrict__ m_part,
    float * __restrict__ l_part,
    float * __restrict__ o_part
) {
    int split = blockIdx.x; /* 0..QW_QSA_ATTN_SPLITS-1 */
    int kvh = blockIdx.y;   /* 0..1 */
    int tid = threadIdx.x;  /* 0..255 */
    int warp = tid >> 5;    /* 0..7 -> Q head offset within KV group */
    int lane = tid & 31;    /* 0..31 -> 8 dims per lane */
    int qh = kvh * 8 + warp;

    /* Stride across 4-token blocks so ALL 64 blocks stay active even at short context (pos < 2048). */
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

    /* Load Q[qh, lane*8..lane*8+7] into registers once. */
    uint4 qv = ((const uint4 *)(q + (size_t)qh * 256u))[lane];
    float rq[8] = {
        qsa_bf16_lo(qv.x), qsa_bf16_hi(qv.x),
        qsa_bf16_lo(qv.y), qsa_bf16_hi(qv.y),
        qsa_bf16_lo(qv.z), qsa_bf16_hi(qv.z),
        qsa_bf16_lo(qv.w), qsa_bf16_hi(qv.w)
    };

    float ro[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i = -INFINITY;
    float l_i = 0.0f;

    __shared__ int32_t s_tok[4];
    __shared__ uint4 s_k[4][32];
    __shared__ uint4 s_v[4][32];

    const uint4 *k4 = (const uint4 *)k_cache;
    const uint4 *v4 = (const uint4 *)v_cache;

    /* Split 0 also processes the 3-token tail at indices 2048..2050. */
    int total_iters = (2048 - split * 4 + block_stride - 1) / block_stride;
    if (split == 0) total_iters += 1;

    for (int iter = 0; iter < total_iters; iter++) {
        int s0 = split * 4 + iter * block_stride;
        int n_batch = 4;
        if (s0 >= 2048) {
            s0 = 2048;
            n_batch = 3;
        }

        if (tid < 4) {
            s_tok[tid] = (tid < n_batch) ? topk_indices[s0 + tid] : -1;
        }
        __syncthreads();

        /* Skip empty 4-token batches. */
        if (s_tok[0] < 0 && s_tok[1] < 0 && s_tok[2] < 0 && s_tok[3] < 0) {
            __syncthreads();
            continue;
        }

        if (warp < 4) {
            int32_t t = s_tok[warp];
            if (t >= 0) {
                s_k[warp][lane] = __ldcs(k4 + ((size_t)t * 2u + (size_t)kvh) * 32u + (size_t)lane);
            }
        } else {
            int j = warp - 4;
            int32_t t = s_tok[j];
            if (t >= 0) {
                s_v[j][lane] = __ldcs(v4 + ((size_t)t * 2u + (size_t)kvh) * 32u + (size_t)lane);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (s_tok[j] < 0) continue;

            uint4 kv = s_k[j][lane];
            float dot = rq[0] * qsa_bf16_lo(kv.x);
            dot = fmaf(rq[1], qsa_bf16_hi(kv.x), dot);
            dot = fmaf(rq[2], qsa_bf16_lo(kv.y), dot);
            dot = fmaf(rq[3], qsa_bf16_hi(kv.y), dot);
            dot = fmaf(rq[4], qsa_bf16_lo(kv.z), dot);
            dot = fmaf(rq[5], qsa_bf16_hi(kv.z), dot);
            dot = fmaf(rq[6], qsa_bf16_lo(kv.w), dot);
            dot = fmaf(rq[7], qsa_bf16_hi(kv.w), dot);

            dot = warp_sum_f32(dot);
            dot = __shfl_sync(0xFFFFFFFFu, dot, 0);

            float sc = qw_bf16_to_f32(qw_f32_to_bf16(dot)) * 0.0625f;
            if (!isfinite(sc)) continue;

            float m_new = fmaxf(m_i, sc);
            float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            float p = expf(sc - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            uint4 vv = s_v[j][lane];
            ro[0] = fmaf(p, qsa_bf16_lo(vv.x), ro[0] * alpha);
            ro[1] = fmaf(p, qsa_bf16_hi(vv.x), ro[1] * alpha);
            ro[2] = fmaf(p, qsa_bf16_lo(vv.y), ro[2] * alpha);
            ro[3] = fmaf(p, qsa_bf16_hi(vv.y), ro[3] * alpha);
            ro[4] = fmaf(p, qsa_bf16_lo(vv.z), ro[4] * alpha);
            ro[5] = fmaf(p, qsa_bf16_hi(vv.z), ro[5] * alpha);
            ro[6] = fmaf(p, qsa_bf16_lo(vv.w), ro[6] * alpha);
            ro[7] = fmaf(p, qsa_bf16_hi(vv.w), ro[7] * alpha);
        }
        __syncthreads();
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

/* Combine QW_QSA_ATTN_SPLITS partial results per Q head + multiply by sigmoid(gate). */
__global__ void qsa_attn_combine_kernel(
    const float * __restrict__ m_part,
    const float * __restrict__ l_part,
    const float * __restrict__ o_part,
    const uint16_t * __restrict__ gate,
    uint16_t * __restrict__ attn_gated_out
) {
    int qh = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    if (qh >= 16) return;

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

        float w = 0.0f;
        float lw = 0.0f;
        if (tid < QW_QSA_ATTN_SPLITS && s_l[tid] > 0.0f && isfinite(m_glob)) {
            w = expf(s_m[tid] - m_glob);
            lw = s_l[tid] * w;
        }
        if (tid < QW_QSA_ATTN_SPLITS) {
            s_w[tid] = w;
        }
        float l_glob = warp_sum_f32(lw);
        if (tid == 0) {
            s_inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
        }
    }
    __syncthreads();

    float acc = 0.0f;
    const float *o_base = o_part + (size_t)qh * (size_t)QW_QSA_ATTN_SPLITS * 256u + (size_t)tid;
    #pragma unroll
    for (int s = 0; s < QW_QSA_ATTN_SPLITS; s++) {
        float ws = s_w[s];
        if (ws != 0.0f) {
            acc = fmaf(o_base[(size_t)s * 256u], ws, acc);
        }
    }

    uint16_t out_b = qw_f32_to_bf16(acc * s_inv_l);
    uint16_t g_b = bf16_sigmoid(gate[(size_t)qh * 256u + (size_t)tid]);
    attn_gated_out[(size_t)qh * 256u + (size_t)tid] =
        qw_f32_to_bf16(qw_bf16_to_f32(out_b) * qw_bf16_to_f32(g_b));
}

extern "C" cudaError_t qw_qsa_prep_all_fast(
    const uint16_t *qg_interleaved,
    const uint16_t *k_raw,
    const uint16_t *v_raw,
    const uint16_t *idx_qk,
    const uint16_t *q_norm,
    const uint16_t *k_norm,
    const uint16_t *idx_q_norm,
    const uint16_t *idx_k_norm,
    const int *d_pos,
    float eps,
    float rope_theta,
    uint16_t *q_out,
    uint16_t *gate_out,
    uint16_t *k_cache,
    uint16_t *v_cache,
    uint16_t *iq_out,
    uint16_t *tail_buf,
    uint16_t *pooled_k_cache,
    cudaStream_t stream
) {
    qsa_prep_all_fast_kernel<<<23, 256, 0, stream>>>(
        qg_interleaved, k_raw, v_raw, idx_qk,
        q_norm, k_norm, idx_q_norm, idx_k_norm,
        d_pos, eps, rope_theta,
        q_out, gate_out, k_cache, v_cache, iq_out, tail_buf, pooled_k_cache);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_indexer_score_and_topk_fast(
    const uint16_t *iq,
    const uint16_t *pooled_k_cache,
    const int *d_pos,
    float *scores_buf,
    int32_t *topk_indices_out,
    cudaStream_t stream
) {
    indexer_score_blocks_fast_kernel<<<256, 256, 0, stream>>>(
        iq, pooled_k_cache, d_pos, scores_buf);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    indexer_select_topk_fast_kernel<<<1, 256, 0, stream>>>(
        scores_buf, d_pos, topk_indices_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_attn_step_fast(
    const uint16_t *q,
    const uint16_t *gate,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    const int32_t *topk_indices,
    float *m_part,
    float *l_part,
    float *o_part,
    uint16_t *attn_gated_out,
    cudaStream_t stream
) {
    dim3 split_grid(QW_QSA_ATTN_SPLITS, 2);
    qsa_attn_split_kernel<<<split_grid, 256, 0, stream>>>(
        q, k_cache, v_cache, topk_indices, m_part, l_part, o_part);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    qsa_attn_combine_kernel<<<16, 256, 0, stream>>>(
        m_part, l_part, o_part, gate, attn_gated_out);
    return cudaGetLastError();
}
