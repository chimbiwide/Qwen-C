#include "qsa.h"
#include "common.cuh"
#include "norm.h"

/* Apply split-half partial RoPE (first 64 dims) in place to [n_heads, head_dim] BF16. */
__global__ void apply_partial_rope_kernel(
    uint16_t * __restrict__ x,
    int n_heads,
    int head_dim,
    int pos,
    float rope_theta
) {
    int h = blockIdx.x;
    int j = threadIdx.x;
    if (h >= n_heads || j >= 32) return;

    double inv_freq = 1.0 / pow((double)rope_theta, (double)(2 * j) / 64.0);
    double angle = (double)pos * inv_freq;
    uint16_t cos_b = qw_f32_to_bf16((float)cos(angle));
    uint16_t sin_b = qw_f32_to_bf16((float)sin(angle));
    float cf = qw_bf16_to_f32(cos_b);
    float sf = qw_bf16_to_f32(sin_b);

    uint16_t *xh = x + (size_t)h * (size_t)head_dim;
    float x0 = qw_bf16_to_f32(xh[j]);
    float x1 = qw_bf16_to_f32(xh[j + 32]);

    /* Match apply_rotary_pos_emb (modeling_qwen4_moe.py:1279): (x*cos) + (rotate_half(x)*sin) in BF16. */
    float p0 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * cf));
    float p1 = qw_bf16_to_f32(qw_f32_to_bf16((-x1) * sf));
    float q0 = qw_bf16_to_f32(qw_f32_to_bf16(x1 * cf));
    float q1 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * sf));
    xh[j] = qw_f32_to_bf16(p0 + p1);
    xh[j + 32] = qw_f32_to_bf16(q0 + q1);
}

__global__ void indexer_update_tail_and_pool_kernel(
    const uint16_t * __restrict__ ik_raw,
    const uint16_t * __restrict__ idx_k_norm,
    int pos,
    float eps,
    float rope_theta,
    uint16_t * __restrict__ tail_buf,
    uint16_t * __restrict__ pooled_k_cache
) {
    int i = threadIdx.x;
    if (i >= 128) return;

    int slot = pos & 3;
    tail_buf[slot * 128 + i] = ik_raw[i];
    if (slot != 3) return;
    __syncthreads();

    /* Block closes: mean in fp32 -> bf16 -> k_layernorm (1+w) -> RoPE at block start (pos - 3). */
    float m = 0.25f * (
        qw_bf16_to_f32(tail_buf[0 * 128 + i]) +
        qw_bf16_to_f32(tail_buf[1 * 128 + i]) +
        qw_bf16_to_f32(tail_buf[2 * 128 + i]) +
        qw_bf16_to_f32(tail_buf[3 * 128 + i])
    );
    uint16_t mean_b = qw_f32_to_bf16(m);
    float mf = qw_bf16_to_f32(mean_b);

    __shared__ float s_red[4];
    __shared__ uint16_t s_knorm[128];
    float sq = warp_sum_f32(mf * mf);
    if ((i & 31) == 0) s_red[i >> 5] = sq;
    __syncthreads();

    if (i == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();

    float norm_v = mf * s_red[0] * (1.0f + qw_bf16_to_f32(idx_k_norm[i]));
    s_knorm[i] = qw_f32_to_bf16(norm_v);
    __syncthreads();

    uint16_t *dst = pooled_k_cache + (size_t)(pos >> 2) * 128;
    if (i < 32) {
        double inv_freq = 1.0 / pow((double)rope_theta, (double)(2 * i) / 64.0);
        double angle = (double)(pos - 3) * inv_freq;
        float cf = qw_bf16_to_f32(qw_f32_to_bf16((float)cos(angle)));
        float sf = qw_bf16_to_f32(qw_f32_to_bf16((float)sin(angle)));
        float x0 = qw_bf16_to_f32(s_knorm[i]);
        float x1 = qw_bf16_to_f32(s_knorm[i + 32]);
        float p0 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * cf));
        float p1 = qw_bf16_to_f32(qw_f32_to_bf16((-x1) * sf));
        float q0 = qw_bf16_to_f32(qw_f32_to_bf16(x1 * cf));
        float q1 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * sf));
        dst[i] = qw_f32_to_bf16(p0 + p1);
        dst[i + 32] = qw_f32_to_bf16(q0 + q1);
    } else if (i >= 64) {
        dst[i] = s_knorm[i];
    }
}

__global__ void indexer_score_blocks_kernel(
    const uint16_t * __restrict__ iq,           /* [4, 128] bf16 */
    const uint16_t * __restrict__ pooled_k,     /* [num_complete, 128] bf16 */
    int num_complete,
    float * __restrict__ scores_out
) {
    /* 1 warp per block, 8 warps per CTA. */
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.x * 8 + warp_id;
    if (b >= num_complete) return;

    const uint16_t *kb = pooled_k + (size_t)b * 128;
    float k0 = qw_bf16_to_f32(kb[lane]);
    float k1 = qw_bf16_to_f32(kb[lane + 32]);
    float k2 = qw_bf16_to_f32(kb[lane + 64]);
    float k3 = qw_bf16_to_f32(kb[lane + 96]);

    float total = 0.0f;
    for (int h = 0; h < 4; h++) {
        const uint16_t *qh = iq + (size_t)h * 128;
        float dot = qw_bf16_to_f32(qh[lane])      * k0
                  + qw_bf16_to_f32(qh[lane + 32]) * k1
                  + qw_bf16_to_f32(qh[lane + 64]) * k2
                  + qw_bf16_to_f32(qh[lane + 96]) * k3;
        dot = warp_sum_f32(dot);
        if (lane == 0 && dot > 0.0f) {
            total += dot;
        }
    }
    if (lane == 0) {
        scores_out[b] = total * rsqrtf(128.0f);
    }
}

__device__ __forceinline__ uint32_t nonneg_f32_to_key(float x) {
    return (x > 0.0f) ? qw_f32_to_bits(x) : 0u;
}

/*
 * Selects top min(512, num_complete) blocks via exact 4-pass 8-bit radix threshold selection
 * on non-negative IEEE-754 float scores, then expands blocks + incomplete tail into topk_indices[2051].
 */
__global__ void indexer_select_topk_kernel(
    const float * __restrict__ scores,
    int pos,
    int num_complete,
    int32_t * __restrict__ topk_indices_out
) {
    int tid = threadIdx.x;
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
            uint32_t key = nonneg_f32_to_key(scores[b]);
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

    /* Collect all blocks strictly greater than thresh. */
    for (int b = tid; b < num_complete; b += blockDim.x) {
        if (nonneg_f32_to_key(scores[b]) > thresh) {
            int slot = atomicAdd(&s_strict_count, 1);
            if (slot < QW_QSA_BUDGET_BLOCKS) {
                s_blocks[slot] = b;
            }
        }
    }
    __syncthreads();

    /* Fill remaining slots up to 512 with blocks equal to thresh (lowest index first). */
    if (tid == 0) {
        int slot = s_strict_count;
        for (int b = 0; b < num_complete && slot < QW_QSA_BUDGET_BLOCKS; b++) {
            if (nonneg_f32_to_key(scores[b]) == thresh) {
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

__global__ void qsa_split_qg_kernel(
    const uint16_t * __restrict__ qg,
    uint16_t * __restrict__ q_out,
    uint16_t * __restrict__ gate_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4096) return;
    int h = idx >> 8;
    int d = idx & 255;
    q_out[idx] = qg[h * 512 + d];
    gate_out[idx] = qg[h * 512 + 256 + d];
}

__global__ void qsa_attn_step_kernel(
    const uint16_t * __restrict__ q,
    const uint16_t * __restrict__ gate,
    const uint16_t * __restrict__ k_cache,
    const uint16_t * __restrict__ v_cache,
    const int32_t * __restrict__ topk_indices,
    uint16_t * __restrict__ attn_gated_out
) {
    int qh = blockIdx.x;
    int tid = threadIdx.x;
    if (qh >= 16) return;
    int kvh = qh >> 3;

    __shared__ float s_q[256];
    __shared__ float s_scores[QW_QSA_TOPK_LEN];
    __shared__ uint16_t s_probs[QW_QSA_TOPK_LEN];
    __shared__ float s_red[8];
    __shared__ float s_max;
    __shared__ float s_inv_sum;

    s_q[tid] = qw_bf16_to_f32(q[(size_t)qh * 256 + tid]);
    __syncthreads();

    /* Phase 1: Q @ K^T * (256^-0.5) over selected indices (8 warps in parallel). */
    int warp_id = tid >> 5;
    int lane = tid & 31;
    for (int s = warp_id; s < QW_QSA_TOPK_LEN; s += 8) {
        int32_t t = topk_indices[s];
        if (t < 0) {
            if (lane == 0) s_scores[s] = -INFINITY;
            continue;
        }
        const uint16_t *kt = k_cache + ((size_t)t * 2u + (size_t)kvh) * 256u;
        float dot = 0.0f;
        for (int d = lane; d < 256; d += 32) {
            dot += s_q[d] * qw_bf16_to_f32(kt[d]);
        }
        dot = warp_sum_f32(dot);
        if (lane == 0) {
            /* Match eager_attention_forward: BF16 matmul output * (256^-0.5 = 0.0625). */
            s_scores[s] = qw_bf16_to_f32(qw_f32_to_bf16(dot)) * 0.0625f;
        }
    }
    __syncthreads();

    /* Phase 2: fp32 softmax across valid entries -> BF16 weights. */
    float local_max = -INFINITY;
    for (int s = tid; s < QW_QSA_TOPK_LEN; s += blockDim.x) {
        local_max = fmaxf(local_max, s_scores[s]);
    }
    local_max = warp_max_f32(local_max);
    if (lane == 0) s_red[warp_id] = local_max;
    __syncthreads();

    if (warp_id == 0) {
        float m = (lane < 8) ? s_red[lane] : -INFINITY;
        m = warp_max_f32(m);
        if (lane == 0) s_max = m;
    }
    __syncthreads();
    float max_val = s_max;

    float local_sum = 0.0f;
    for (int s = tid; s < QW_QSA_TOPK_LEN; s += blockDim.x) {
        float sc = s_scores[s];
        float e = isfinite(sc) ? expf(sc - max_val) : 0.0f;
        s_scores[s] = e;
        local_sum += e;
    }
    local_sum = warp_sum_f32(local_sum);
    if (lane == 0) s_red[warp_id] = local_sum;
    __syncthreads();

    if (warp_id == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) s_inv_sum = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    __syncthreads();
    float inv_sum = s_inv_sum;

    for (int s = tid; s < QW_QSA_TOPK_LEN; s += blockDim.x) {
        s_probs[s] = qw_f32_to_bf16(s_scores[s] * inv_sum);
    }
    __syncthreads();

    /* Phase 3: weighted sum of V_cache[t, kvh, d] + * sigmoid(gate[qh, d]). */
    float acc = 0.0f;
    for (int s = 0; s < QW_QSA_TOPK_LEN; s++) {
        int32_t t = topk_indices[s];
        if (t < 0) continue;
        float w = qw_bf16_to_f32(s_probs[s]);
        if (w == 0.0f) continue;
        const uint16_t *vt = v_cache + ((size_t)t * 2u + (size_t)kvh) * 256u;
        acc += w * qw_bf16_to_f32(vt[tid]);
    }

    uint16_t out_b = qw_f32_to_bf16(acc);
    uint16_t g_b = bf16_sigmoid(gate[(size_t)qh * 256 + tid]);
    attn_gated_out[(size_t)qh * 256 + tid] = qw_f32_to_bf16(qw_bf16_to_f32(out_b) * qw_bf16_to_f32(g_b));
}

extern "C" cudaError_t qw_qsa_indexer_step_naive(
    const uint16_t *idx_qk,
    const uint16_t *idx_q_norm,
    const uint16_t *idx_k_norm,
    int pos,
    int max_blocks,
    float eps,
    float rope_theta,
    uint16_t *tail_buf,
    uint16_t *pooled_k_cache,
    uint16_t *iq_scratch,
    float *scores_buf,
    int32_t *topk_indices_out,
    cudaStream_t stream
) {
    int num_complete = (pos + 1) >> 2;
    if (pos < 0 || num_complete > max_blocks) return cudaErrorInvalidValue;

    cudaError_t err;
    /* 1. iq [4, 128]: q_layernorm (1+w) + partial RoPE (64 dims) at pos. */
    err = qw_rmsnorm_bf16_naive(idx_qk, idx_q_norm, iq_scratch, 4, 128, 1, eps, stream);
    if (err != cudaSuccess) return err;
    apply_partial_rope_kernel<<<4, 32, 0, stream>>>(iq_scratch, 4, 128, pos, rope_theta);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* 2. Update 4-token tail and close block if (pos & 3) == 3. */
    indexer_update_tail_and_pool_kernel<<<1, 128, 0, stream>>>(
        idx_qk + 512, idx_k_norm, pos, eps, rope_theta, tail_buf, pooled_k_cache);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* 3. Score complete blocks when > 512, then select top-512 + tail. */
    if (num_complete > QW_QSA_BUDGET_BLOCKS) {
        int blocks = (num_complete + 7) / 8;
        indexer_score_blocks_kernel<<<blocks, 256, 0, stream>>>(
            iq_scratch, pooled_k_cache, num_complete, scores_buf);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    indexer_select_topk_kernel<<<1, 256, 0, stream>>>(scores_buf, pos, num_complete, topk_indices_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_prep_kv_step_naive(
    const uint16_t *qg_interleaved,
    const uint16_t *k_raw,
    const uint16_t *v_raw,
    const uint16_t *q_norm,
    const uint16_t *k_norm,
    int pos,
    float eps,
    float rope_theta,
    uint16_t *q_out,
    uint16_t *gate_out,
    uint16_t *k_cache,
    uint16_t *v_cache,
    cudaStream_t stream
) {
    if (pos < 0) return cudaErrorInvalidValue;
    cudaError_t err;

    qsa_split_qg_kernel<<<16, 256, 0, stream>>>(qg_interleaved, q_out, gate_out);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    err = qw_rmsnorm_bf16_naive(q_out, q_norm, q_out, 16, 256, 1, eps, stream);
    if (err != cudaSuccess) return err;
    apply_partial_rope_kernel<<<16, 32, 0, stream>>>(q_out, 16, 256, pos, rope_theta);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    uint16_t *k_dst = k_cache + (size_t)pos * 512u;
    uint16_t *v_dst = v_cache + (size_t)pos * 512u;
    err = qw_rmsnorm_bf16_naive(k_raw, k_norm, k_dst, 2, 256, 1, eps, stream);
    if (err != cudaSuccess) return err;
    apply_partial_rope_kernel<<<2, 32, 0, stream>>>(k_dst, 2, 256, pos, rope_theta);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    return cudaMemcpyAsync(v_dst, v_raw, 512u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream);
}

extern "C" cudaError_t qw_qsa_attn_step_naive(
    const uint16_t *q,
    const uint16_t *gate,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    const int32_t *topk_indices,
    uint16_t *attn_gated_out,
    cudaStream_t stream
) {
    qsa_attn_step_kernel<<<16, 256, 0, stream>>>(q, gate, k_cache, v_cache, topk_indices, attn_gated_out);
    return cudaGetLastError();
}
