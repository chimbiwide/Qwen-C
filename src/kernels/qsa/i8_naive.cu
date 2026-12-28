#include "qsa_internal.cuh"

/* ======================= NAIVE / CHUNKED QSA INT8 PREFILL KERNELS ======================= */

__global__ void qsa_i8_prep_iq_chunk_kernel(
    const uint16_t * __restrict__ idx_qk,
    const uint16_t * __restrict__ idx_q_norm,
    int start_pos,
    int rope_offset,
    int T,
    float eps,
    float rope_theta,
    uint16_t * __restrict__ iq_out
) {
    int t = blockIdx.y;
    int ih = blockIdx.x; /* 0..3 */
    int tid = threadIdx.x; /* 0..127 */
    if (t >= T || ih >= 4) return;

    __shared__ float s_red[4];
    __shared__ uint16_t s_vec[128];

    float vf = qw_bf16_to_f32(idx_qk[(size_t)t * 640u + (size_t)ih * 128u + (size_t)tid]);
    float wsum = warp_sum_f32(vf * vf);
    if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    s_vec[tid] = qw_f32_to_bf16((vf * s_red[0]) * (1.0f + qw_bf16_to_f32(idx_q_norm[tid])));
    __syncthreads();

    uint16_t *dst = iq_out + (size_t)t * 512u + (size_t)ih * 128u;
    if (tid < 32) {
        qw_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, start_pos + t + rope_offset, rope_theta,
                                dst + tid, dst + tid + 32);
    } else if (tid >= 64) {
        dst[tid] = s_vec[tid];
    }
}

__global__ void qsa_i8_pool_k_chunk_kernel(
    const uint16_t * __restrict__ idx_qk,
    const uint16_t * __restrict__ idx_k_norm,
    int start_pos,
    int rope_offset,
    int T,
    float eps,
    float rope_theta,
    uint16_t * __restrict__ tail_buf,
    int32_t * __restrict__ d_tail_pos3d,
    int8_t * __restrict__ pooled_k_q,
    float * __restrict__ pooled_k_s
) {
    int tid = threadIdx.x; /* 0..127 */
    __shared__ float s_red[4];
    __shared__ uint16_t s_vec[128];
    __shared__ float s_rot[128];

    for (int t = 0; t < T; t++) {
        int pos = start_pos + t;
        int slot = pos & 3;
        if (slot == 0 && tid == 0 && d_tail_pos3d != NULL) {
            int rp = pos + rope_offset;
            d_tail_pos3d[0] = rp;
            d_tail_pos3d[1] = rp;
            d_tail_pos3d[2] = rp;
        }
        tail_buf[(size_t)slot * 128u + (size_t)tid] = idx_qk[(size_t)t * 640u + 512u + (size_t)tid];
        __syncthreads();
        if (slot != 3) continue;

        float m = 0.25f * (
            qw_bf16_to_f32(tail_buf[0u * 128u + (size_t)tid]) +
            qw_bf16_to_f32(tail_buf[1u * 128u + (size_t)tid]) +
            qw_bf16_to_f32(tail_buf[2u * 128u + (size_t)tid]) +
            qw_bf16_to_f32(tail_buf[3u * 128u + (size_t)tid])
        );
        float mf = qw_bf16_to_f32(qw_f32_to_bf16(m));
        float wsum = warp_sum_f32(mf * mf);
        if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
        __syncthreads();
        if (tid == 0) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
        }
        __syncthreads();
        s_vec[tid] = qw_f32_to_bf16((mf * s_red[0]) * (1.0f + qw_bf16_to_f32(idx_k_norm[tid])));
        __syncthreads();

        if (tid < 32) {
            uint16_t r0, r1;
            int p_pool = (d_tail_pos3d != NULL)
                ? qw_mrope_pick(tid, d_tail_pos3d[0], d_tail_pos3d[1], d_tail_pos3d[2])
                : (pos - 3 + rope_offset);
            qw_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, p_pool, rope_theta, &r0, &r1);
            s_rot[tid] = qw_bf16_to_f32(r0);
            s_rot[tid + 32] = qw_bf16_to_f32(r1);
        } else if (tid >= 64) {
            s_rot[tid] = qw_bf16_to_f32(s_vec[tid]);
        }
        __syncthreads();

        float v = s_rot[tid];
        float amax = warp_max_f32(fabsf(v));
        if ((tid & 31) == 0) s_red[tid >> 5] = amax;
        __syncthreads();
        if (tid == 0) {
            float gm = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
            int ok = (gm >= 1e-35f && isfinite(gm));
            float sc = ok ? (gm * (1.0f / 127.0f)) : 1.0f;
            s_red[0] = sc;
            s_red[1] = ok ? (127.0f / gm) : 0.0f;
            pooled_k_s[pos >> 2] = sc;
        }
        __syncthreads();

        pooled_k_q[(size_t)(pos >> 2) * 128u + (size_t)tid] = qw_quant_i8_scalar(v, s_red[1]);
        __syncthreads();
    }
}

__global__ void qsa_i8_score_chunk_naive_kernel(
    const uint16_t * __restrict__ iq,
    const int8_t * __restrict__ pooled_k_q,
    const float * __restrict__ pooled_k_s,
    int start_pos,
    int T,
    int max_blocks,
    float * __restrict__ scores_out
) {
    int t = blockIdx.y;
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    int pos = start_pos + t;
    int num_complete = (pos + 1) >> 2;
    if (num_complete <= QW_QSA_BUDGET_BLOCKS || b >= num_complete) return;

    const int8_t *kb = pooled_k_q + (size_t)b * 128u;
    float ks = pooled_k_s[b];
    const uint16_t *q_t = iq + (size_t)t * 512u;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int d = 0; d < 128; d++) {
        float kv = (float)kb[d];
        d0 = fmaf(qw_bf16_to_f32(q_t[0 * 128 + d]), kv, d0);
        d1 = fmaf(qw_bf16_to_f32(q_t[1 * 128 + d]), kv, d1);
        d2 = fmaf(qw_bf16_to_f32(q_t[2 * 128 + d]), kv, d2);
        d3 = fmaf(qw_bf16_to_f32(q_t[3 * 128 + d]), kv, d3);
    }
    float total = fmaxf(d0 * ks, 0.0f) + fmaxf(d1 * ks, 0.0f)
                + fmaxf(d2 * ks, 0.0f) + fmaxf(d3 * ks, 0.0f);
    scores_out[(size_t)t * (size_t)max_blocks + (size_t)b] = total * rsqrtf(128.0f);
}

__global__ void qsa_i8_select_topk_chunk_naive_kernel(
    const float * __restrict__ scores,
    int start_pos,
    int T,
    int max_blocks,
    int32_t * __restrict__ topk_indices_out
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    if (t >= T) return;

    int pos = start_pos + t;
    int num_complete = (pos + 1) >> 2;
    int32_t *out = topk_indices_out + (size_t)t * (size_t)QW_QSA_TOPK_LEN;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rem;
    __shared__ int s_strict_count;
    __shared__ int32_t s_blocks[QW_QSA_BUDGET_BLOCKS];

    if (num_complete <= QW_QSA_BUDGET_BLOCKS) {
        for (int s = tid; s < 2048; s += blockDim.x) {
            int b = s >> 2;
            out[s] = (b < num_complete) ? s : -1;
        }
        if (tid < 3) {
            int tail_pos = num_complete * 4 + tid;
            out[2048 + tid] = (tail_pos <= pos) ? tail_pos : -1;
        }
        return;
    }

    const float *sc = scores + (size_t)t * (size_t)max_blocks;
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
            uint32_t key = qw_nonneg_f32_to_key(sc[b]);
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
        if (qw_nonneg_f32_to_key(sc[b]) > thresh) {
            int slot = atomicAdd(&s_strict_count, 1);
            if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int slot = s_strict_count;
        for (int b = 0; b < num_complete && slot < QW_QSA_BUDGET_BLOCKS; b++) {
            if (qw_nonneg_f32_to_key(sc[b]) == thresh) s_blocks[slot++] = b;
        }
    }
    __syncthreads();

    for (int k = 2; k <= QW_QSA_BUDGET_BLOCKS; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            int ixj = i | j;
            int32_t a = s_blocks[i], b = s_blocks[ixj];
            int asc = ((i & k) == 0);
            if ((asc && a > b) || (!asc && a < b)) {
                s_blocks[i] = b;
                s_blocks[ixj] = a;
            }
            __syncthreads();
        }
    }

    for (int s = tid; s < 2048; s += blockDim.x) {
        out[s] = s_blocks[s >> 2] * 4 + (s & 3);
    }
    if (tid < 3) {
        int tail_pos = num_complete * 4 + tid;
        out[2048 + tid] = (tail_pos <= pos) ? tail_pos : -1;
    }
}

__global__ void qsa_i8_prep_q_chunk_kernel(
    const uint16_t * __restrict__ qg,
    const uint16_t * __restrict__ q_norm,
    int start_pos,
    int rope_offset,
    int T,
    float eps,
    float rope_theta,
    uint16_t * __restrict__ q_out,
    uint16_t * __restrict__ gate_out
) {
    int t = blockIdx.y;
    int h = blockIdx.x; /* 0..15 */
    int tid = threadIdx.x; /* 0..255 */
    if (t >= T || h >= 16) return;

    __shared__ float s_red[8];
    __shared__ uint16_t s_vec[256];

    const uint16_t *qg_h = qg + (size_t)t * 8192u + (size_t)h * 512u;
    gate_out[(size_t)t * 4096u + (size_t)h * 256u + (size_t)tid] = qg_h[256u + (size_t)tid];

    float vf = qw_bf16_to_f32(qg_h[tid]);
    float wsum = warp_sum_f32(vf * vf);
    if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
    __syncthreads();
    if ((tid >> 5) == 0) {
        float tot = (tid < 8) ? s_red[tid] : 0.0f;
        tot = warp_sum_f32(tot);
        if (tid == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    s_vec[tid] = qw_f32_to_bf16((vf * s_red[0]) * (1.0f + qw_bf16_to_f32(q_norm[tid])));
    __syncthreads();

    uint16_t *dst = q_out + (size_t)t * 4096u + (size_t)h * 256u;
    if (tid < 32) {
        qw_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, start_pos + t + rope_offset, rope_theta,
                                dst + tid, dst + tid + 32);
    } else if (tid >= 64) {
        dst[tid] = s_vec[tid];
    }
}

/* Sequential over t in chunk so vram_slot evictions and writes stay strictly ordered. */
__global__ void qsa_i8_prep_kv_chunk_kernel(
    const uint16_t * __restrict__ k_raw,
    const uint16_t * __restrict__ v_raw,
    const uint16_t * __restrict__ k_norm,
    int start_pos,
    int rope_offset,
    int T,
    int hot_blocks,
    float eps,
    float rope_theta,
    qw_kv_block_i8 * __restrict__ vram_kv,
    qw_kv_block_i8 * __restrict__ host_kv_dev,
    int32_t * __restrict__ vram_slot
) {
    int tid = threadIdx.x; /* 0..255 */
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ float s_red[8];
    __shared__ uint16_t s_vec[256];
    __shared__ float s_rot[256];

    for (int t = 0; t < T; t++) {
        int pos = start_pos + t;
        int b = pos >> 2;
        int off = pos & 3;
        int slot = b % hot_blocks;

        if (tid == 0 && off == 0) {
            if (b >= hot_blocks) vram_slot[b - hot_blocks] = -1;
            vram_slot[b] = slot;
        }
        __syncthreads();
        int write_vram = (off == 0) || (vram_slot[b] == slot);

        for (int kvh = 0; kvh < 2; kvh++) {
            /* K: k_norm + RoPE + symmetric per-(token, head) INT8 */
            float kf = qw_bf16_to_f32(k_raw[(size_t)t * 512u + (size_t)kvh * 256u + (size_t)tid]);
            float wsum = warp_sum_f32(kf * kf);
            if (lane == 0) s_red[warp] = wsum;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 8) ? s_red[lane] : 0.0f;
                tot = warp_sum_f32(tot);
                if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
            }
            __syncthreads();
            s_vec[tid] = qw_f32_to_bf16((kf * s_red[0]) * (1.0f + qw_bf16_to_f32(k_norm[tid])));
            __syncthreads();
            if (tid < 32) {
                uint16_t r0, r1;
                qw_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, pos + rope_offset, rope_theta, &r0, &r1);
                s_rot[tid] = qw_bf16_to_f32(r0);
                s_rot[tid + 32] = qw_bf16_to_f32(r1);
            } else if (tid >= 64) {
                s_rot[tid] = qw_bf16_to_f32(s_vec[tid]);
            }
            __syncthreads();

            float kv_f = s_rot[tid];
            float km = warp_max_f32(fabsf(kv_f));
            if (lane == 0) s_red[warp] = km;
            __syncthreads();
            if (warp == 0) {
                float gm = (lane < 8) ? s_red[lane] : 0.0f;
                gm = warp_max_f32(gm);
                if (lane == 0) {
                    int ok = (gm >= 1e-35f && isfinite(gm));
                    s_red[0] = ok ? (gm * (1.0f / 127.0f)) : 1.0f;
                    s_red[1] = ok ? (127.0f / gm) : 0.0f;
                }
            }
            __syncthreads();
            int8_t kq = qw_quant_i8_scalar(kv_f, s_red[1]);
            if (write_vram) {
                vram_kv[slot].k[off][kvh][tid] = kq;
                if (tid == 0) vram_kv[slot].k_scale[off][kvh] = s_red[0];
            }
            if (host_kv_dev != NULL) {
                host_kv_dev[b].k[off][kvh][tid] = kq;
                if (tid == 0) host_kv_dev[b].k_scale[off][kvh] = s_red[0];
            }
            __syncthreads();

            /* V: symmetric per-(token, head) INT8 */
            float vf = qw_bf16_to_f32(v_raw[(size_t)t * 512u + (size_t)kvh * 256u + (size_t)tid]);
            float vm = warp_max_f32(fabsf(vf));
            if (lane == 0) s_red[warp] = vm;
            __syncthreads();
            if (warp == 0) {
                float gm = (lane < 8) ? s_red[lane] : 0.0f;
                gm = warp_max_f32(gm);
                if (lane == 0) {
                    int ok = (gm >= 1e-35f && isfinite(gm));
                    s_red[0] = ok ? (gm * (1.0f / 127.0f)) : 1.0f;
                    s_red[1] = ok ? (127.0f / gm) : 0.0f;
                }
            }
            __syncthreads();
            int8_t vq = qw_quant_i8_scalar(vf, s_red[1]);
            if (write_vram) {
                vram_kv[slot].v[off][kvh][tid] = vq;
                if (tid == 0) vram_kv[slot].v_scale[off][kvh] = s_red[0];
            }
            if (host_kv_dev != NULL) {
                host_kv_dev[b].v[off][kvh][tid] = vq;
                if (tid == 0) host_kv_dev[b].v_scale[off][kvh] = s_red[0];
            }
            __syncthreads();
        }
    }
}

__global__ void qsa_i8_attn_chunk_naive_kernel(
    const uint16_t * __restrict__ q,
    const uint16_t * __restrict__ gate,
    const qw_kv_block_i8 * __restrict__ vram_kv,
    const qw_kv_block_i8 * __restrict__ host_kv_dev,
    const int32_t * __restrict__ vram_slot,
    const int32_t * __restrict__ topk_indices,
    uint16_t * __restrict__ attn_gated_out,
    int T
) {
    int t = blockIdx.y;
    int qh = blockIdx.x; /* 0..15 */
    int tid = threadIdx.x; /* 0..255 */
    if (t >= T || qh >= 16) return;

    int kvh = qh >> 3;
    const uint16_t *q_head = q + (size_t)t * 4096u + (size_t)qh * 256u;
    const int32_t *idx_t = topk_indices + (size_t)t * (size_t)QW_QSA_TOPK_LEN;

    __shared__ float s_q[256];
    __shared__ float s_scores[QW_QSA_TOPK_LEN];
    __shared__ float s_red[8];
    __shared__ float s_max;
    __shared__ float s_inv_sum;

    s_q[tid] = qw_bf16_to_f32(q_head[tid]);
    __syncthreads();

    int lane = tid & 31, warp = tid >> 5;
    float local_max = -INFINITY;
    for (int s = 0; s < QW_QSA_TOPK_LEN; s++) {
        int32_t tk = idx_t[s];
        if (tk < 0) {
            if (tid == 0) s_scores[s] = -INFINITY;
            continue;
        }
        int b = tk >> 2;
        int off = tk & 3;
        int32_t slot = vram_slot[b];
        const qw_kv_block_i8 *blk = (slot >= 0) ? (vram_kv + (size_t)slot) : (host_kv_dev + (size_t)b);
        float kv = (float)blk->k[off][kvh][tid] * blk->k_scale[off][kvh];
        float prod = s_q[tid] * kv;
        float wsum = warp_sum_f32(prod);
        if (lane == 0) s_red[warp] = wsum;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_f32(tot);
            if (lane == 0) {
                float sc = qw_bf16_to_f32(qw_f32_to_bf16(tot)) * 0.0625f;
                s_scores[s] = sc;
                if (sc > local_max) local_max = sc;
            }
        }
        __syncthreads();
    }
    if (tid == 0) s_max = local_max;
    __syncthreads();

    float m = s_max;
    float psum = 0.0f;
    for (int s = tid; s < QW_QSA_TOPK_LEN; s += 256) {
        float sc = s_scores[s];
        float e = (isfinite(sc) && isfinite(m)) ? expf(sc - m) : 0.0f;
        s_scores[s] = e;
        psum += e;
    }
    float wsum = warp_sum_f32(psum);
    if (lane == 0) s_red[warp] = wsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) s_inv_sum = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    __syncthreads();

    float inv = s_inv_sum;
    float out_v = 0.0f;
    for (int s = 0; s < QW_QSA_TOPK_LEN; s++) {
        int32_t tk = idx_t[s];
        if (tk < 0) continue;
        float prob = qw_bf16_to_f32(qw_f32_to_bf16(s_scores[s] * inv));
        if (prob == 0.0f) continue;
        int b = tk >> 2;
        int off = tk & 3;
        int32_t slot = vram_slot[b];
        const qw_kv_block_i8 *blk = (slot >= 0) ? (vram_kv + (size_t)slot) : (host_kv_dev + (size_t)b);
        float vv = (float)blk->v[off][kvh][tid] * blk->v_scale[off][kvh];
        out_v = fmaf(prob, vv, out_v);
    }

    uint16_t ob = qw_f32_to_bf16(out_v);
    uint16_t gb = bf16_sigmoid(gate[(size_t)t * 4096u + (size_t)qh * 256u + (size_t)tid]);
    attn_gated_out[(size_t)t * 4096u + (size_t)qh * 256u + (size_t)tid] =
        qw_f32_to_bf16(qw_bf16_to_f32(ob) * qw_bf16_to_f32(gb));
}

/* ======================= C EXPORTS ======================= */

extern "C" cudaError_t qw_qsa_indexer_chunk_i8_naive_ex(
    const uint16_t *idx_qk, const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    int start_pos, int rope_offset, int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int32_t *d_tail_pos3d, int8_t *pooled_k_q, float *pooled_k_s,
    uint16_t *iq_buf, float *scores_buf, int32_t *topk_indices_out, cudaStream_t stream
) {
    cudaError_t err;
    dim3 iq_grid(4, T);
    qsa_i8_prep_iq_chunk_kernel<<<iq_grid, 128, 0, stream>>>(
        idx_qk, idx_q_norm, start_pos, rope_offset, T, eps, rope_theta, iq_buf);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    qsa_i8_pool_k_chunk_kernel<<<1, 128, 0, stream>>>(
        idx_qk, idx_k_norm, start_pos, rope_offset, T, eps, rope_theta,
        tail_buf, d_tail_pos3d, pooled_k_q, pooled_k_s);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    int max_complete = (start_pos + T) >> 2;
    if (max_complete > QW_QSA_BUDGET_BLOCKS) {
        dim3 sc_grid((max_complete + 255) / 256, T);
        qsa_i8_score_chunk_naive_kernel<<<sc_grid, 256, 0, stream>>>(
            iq_buf, pooled_k_q, pooled_k_s, start_pos, T, max_blocks, scores_buf);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    qsa_i8_select_topk_chunk_naive_kernel<<<T, 256, 0, stream>>>(
        scores_buf, start_pos, T, max_blocks, topk_indices_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_indexer_chunk_i8_naive(
    const uint16_t *idx_qk, const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    int start_pos, int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s,
    uint16_t *iq_buf, float *scores_buf, int32_t *topk_indices_out, cudaStream_t stream
) {
    return qw_qsa_indexer_chunk_i8_naive_ex(
        idx_qk, idx_q_norm, idx_k_norm, start_pos, 0, T, max_blocks, eps, rope_theta,
        tail_buf, NULL, pooled_k_q, pooled_k_s, iq_buf, scores_buf, topk_indices_out, stream);
}

extern "C" cudaError_t qw_qsa_prep_kv_chunk_i8_naive_ex(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *q_norm, const uint16_t *k_norm,
    int start_pos, int rope_offset, int T, int hot_blocks, float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, int32_t *vram_slot,
    cudaStream_t stream
) {
    dim3 q_grid(16, T);
    qsa_i8_prep_q_chunk_kernel<<<q_grid, 256, 0, stream>>>(
        qg_interleaved, q_norm, start_pos, rope_offset, T, eps, rope_theta, q_out, gate_out);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    qsa_i8_prep_kv_chunk_kernel<<<1, 256, 0, stream>>>(
        k_raw, v_raw, k_norm, start_pos, rope_offset, T, hot_blocks, eps, rope_theta,
        vram_kv, host_kv_dev, vram_slot);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_prep_kv_chunk_i8_naive(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *q_norm, const uint16_t *k_norm,
    int start_pos, int T, int hot_blocks, float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, int32_t *vram_slot,
    cudaStream_t stream
) {
    return qw_qsa_prep_kv_chunk_i8_naive_ex(
        qg_interleaved, k_raw, v_raw, q_norm, k_norm, start_pos, 0, T, hot_blocks, eps, rope_theta,
        q_out, gate_out, vram_kv, host_kv_dev, vram_slot, stream);
}

extern "C" cudaError_t qw_qsa_attn_chunk_i8_naive(
    const uint16_t *q, const uint16_t *gate,
    const qw_kv_block_i8 *vram_kv, const qw_kv_block_i8 *host_kv_dev,
    const int32_t *vram_slot, const int32_t *topk_indices,
    uint16_t *attn_gated_out, int T, cudaStream_t stream
) {
    dim3 grid(16, T);
    qsa_i8_attn_chunk_naive_kernel<<<grid, 256, 0, stream>>>(
        q, gate, vram_kv, host_kv_dev, vram_slot, topk_indices, attn_gated_out, T);
    return cudaGetLastError();
}
