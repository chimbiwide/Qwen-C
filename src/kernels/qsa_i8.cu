#include "qsa_i8.h"
#include "common.cuh"
#include "qsa.h"
#include "qsa_fast.h"

#define QSA_I8_EQ_CAP 65536

enum {
    QIDX_WIN_BIN = 0,
    QIDX_STRICT_CNT = 1,
    QIDX_REM_CNT = 2,
    QIDX_EQ_CNT = 3,
    QIDX_STRICT_WR = 4
};

__device__ __forceinline__ float qi8_bf16_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float qi8_bf16_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t qi8_nonneg_f32_to_key(float x) {
    return (x > 0.0f) ? qw_f32_to_bits(x) : 0u;
}

/* Bit-exact int8x4 -> fp32 via PRMT + magic bias (ZERO I2F pipe). */
__device__ __forceinline__ void qi8_unpack4(uint32_t q32, float &w0, float &w1, float &w2, float &w3) {
    uint32_t u = q32 ^ 0x80808080u;
    w0 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u)) - 8388736.0f;
    w1 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7651u)) - 8388736.0f;
    w2 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652u)) - 8388736.0f;
    w3 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653u)) - 8388736.0f;
}

__device__ __forceinline__ int8_t qi8_quant_scalar(float v, float inv_scale) {
    if (!isfinite(v) || inv_scale == 0.0f) return (int8_t)0;
    float qf = rintf(v * inv_scale);
    if (qf > 127.0f) qf = 127.0f;
    if (qf < -127.0f) qf = -127.0f;
    return (int8_t)((int)qf);
}

__device__ __forceinline__ int qi8_mrope_pick(int j, int pt, int ph, int pw) {
    int r = j % 3;
    return (r == 1) ? ph : ((r == 2) ? pw : pt);
}

__device__ __forceinline__ void qi8_apply_rope_pair_bf16(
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

/* ======================= NAIVE / CHUNKED PREFILL KERNELS ======================= */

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
        qi8_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, start_pos + t + rope_offset, rope_theta,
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
                ? qi8_mrope_pick(tid, d_tail_pos3d[0], d_tail_pos3d[1], d_tail_pos3d[2])
                : (pos - 3 + rope_offset);
            qi8_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, p_pool, rope_theta, &r0, &r1);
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

        pooled_k_q[(size_t)(pos >> 2) * 128u + (size_t)tid] = qi8_quant_scalar(v, s_red[1]);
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
            uint32_t key = qi8_nonneg_f32_to_key(sc[b]);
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
        if (qi8_nonneg_f32_to_key(sc[b]) > thresh) {
            int slot = atomicAdd(&s_strict_count, 1);
            if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int slot = s_strict_count;
        for (int b = 0; b < num_complete && slot < QW_QSA_BUDGET_BLOCKS; b++) {
            if (qi8_nonneg_f32_to_key(sc[b]) == thresh) s_blocks[slot++] = b;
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
        qi8_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, start_pos + t + rope_offset, rope_theta,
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
                qi8_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, pos + rope_offset, rope_theta, &r0, &r1);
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
            int8_t kq = qi8_quant_scalar(kv_f, s_red[1]);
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
            int8_t vq = qi8_quant_scalar(vf, s_red[1]);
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

/* ======================= FAST CUDA-GRAPH-SAFE STAGE 5 KERNELS ======================= */

/*
 * Grid = 23 blocks x 256 threads:
 *   bid  0..15: Q split + q_norm + RoPE(pos) + gate copy
 *   bid 16..17: K k_norm + RoPE(pos) + INT8 quant, V INT8 quant -> tiered vram_kv + host_kv_dev
 *   bid 18..21: iq idx_q_norm + RoPE(pos)
 *   bid     22: tail_buf update; on (pos & 3) == 3, mean + idx_k_norm + RoPE(pos-3) + INT8 pooled_k
 */
__global__ void qsa_prep_all_i8_fast_kernel(
    const uint16_t * __restrict__ qg,
    const uint16_t * __restrict__ k_raw,
    const uint16_t * __restrict__ v_raw,
    const uint16_t * __restrict__ idx_qk,
    const uint16_t * __restrict__ q_norm,
    const uint16_t * __restrict__ k_norm,
    const uint16_t * __restrict__ idx_q_norm,
    const uint16_t * __restrict__ idx_k_norm,
    const int * __restrict__ d_pos,
    const int * __restrict__ d_rope_delta,
    int rope_offset,
    int hot_blocks,
    float eps,
    float rope_theta,
    uint16_t * __restrict__ q_out,
    uint16_t * __restrict__ gate_out,
    qw_kv_block_i8 * __restrict__ vram_kv,
    qw_kv_block_i8 * __restrict__ host_kv_dev,
    int32_t * __restrict__ vram_slot,
    uint16_t * __restrict__ iq_out,
    uint16_t * __restrict__ tail_buf,
    int32_t * __restrict__ d_tail_pos3d,
    int8_t * __restrict__ pooled_k_q,
    float * __restrict__ pooled_k_s
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int pos = *d_pos;
    int rpos = pos + (d_rope_delta != NULL ? *d_rope_delta : 0) + rope_offset;

    __shared__ float s_red[8];
    __shared__ uint16_t s_vec[256];
    __shared__ float s_rot[256];

    if (bid < 16) {
        if (qg == NULL || q_out == NULL || gate_out == NULL) return;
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
        s_vec[tid] = qw_f32_to_bf16((vf * s_red[0]) * (1.0f + qw_bf16_to_f32(q_norm[tid])));
        __syncthreads();

        uint16_t *dst = q_out + (size_t)h * 256u;
        if (tid < 32) {
            qi8_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta,
                                     dst + tid, dst + tid + 32);
        } else if (tid >= 64) {
            dst[tid] = s_vec[tid];
        }
    } else if (bid < 18) {
        int kvh = bid - 16;
        int b = pos >> 2;
        int off = pos & 3;
        int slot = b % hot_blocks;
        /* Race-free page table rule: off == 0 always opens fresh VRAM slot; off > 0 only reads slot. */
        if (kvh == 0 && tid == 0 && off == 0) {
            if (b >= hot_blocks) vram_slot[b - hot_blocks] = -1;
            vram_slot[b] = slot;
        }
        int write_vram = (off == 0) || (vram_slot[b] == slot);

        /* V symmetric per-(token, head) INT8 */
        float vf = qw_bf16_to_f32(v_raw[(size_t)kvh * 256u + (size_t)tid]);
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
        int8_t vq = qi8_quant_scalar(vf, s_red[1]);
        if (write_vram) {
            vram_kv[slot].v[off][kvh][tid] = vq;
            if (tid == 0) vram_kv[slot].v_scale[off][kvh] = s_red[0];
        }
        if (host_kv_dev != NULL) {
            host_kv_dev[b].v[off][kvh][tid] = vq;
            if (tid == 0) host_kv_dev[b].v_scale[off][kvh] = s_red[0];
        }
        __syncthreads();

        /* K: k_norm + RoPE + symmetric per-(token, head) INT8 */
        float kf = qw_bf16_to_f32(k_raw[(size_t)kvh * 256u + (size_t)tid]);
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
            qi8_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta, &r0, &r1);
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
        int8_t kq = qi8_quant_scalar(kv_f, s_red[1]);
        if (write_vram) {
            vram_kv[slot].k[off][kvh][tid] = kq;
            if (tid == 0) vram_kv[slot].k_scale[off][kvh] = s_red[0];
        }
        if (host_kv_dev != NULL) {
            host_kv_dev[b].k[off][kvh][tid] = kq;
            if (tid == 0) host_kv_dev[b].k_scale[off][kvh] = s_red[0];
        }
    } else if (bid < 22) {
        if (iq_out == NULL) return;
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
            s_vec[tid] = qw_f32_to_bf16((vf * s_red[0]) * (1.0f + qw_bf16_to_f32(idx_q_norm[tid])));
        }
        __syncthreads();
        uint16_t *dst = iq_out + (size_t)ih * 128u;
        if (tid < 32) {
            qi8_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta,
                                     dst + tid, dst + tid + 32);
        } else if (tid >= 64 && tid < 128) {
            dst[tid] = s_vec[tid];
        }
    } else if (bid == 22) {
        int slot = pos & 3;
        if (slot == 0 && tid == 0 && d_tail_pos3d != NULL) {
            d_tail_pos3d[0] = rpos;
            d_tail_pos3d[1] = rpos;
            d_tail_pos3d[2] = rpos;
        }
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
            s_vec[tid] = qw_f32_to_bf16((mf * s_red[0]) * (1.0f + qw_bf16_to_f32(idx_k_norm[tid])));
        }
        __syncthreads();
        if (tid < 32) {
            uint16_t r0, r1;
            int p_pool = (d_tail_pos3d != NULL)
                ? qi8_mrope_pick(tid, d_tail_pos3d[0], d_tail_pos3d[1], d_tail_pos3d[2])
                : (rpos - 3);
            qi8_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, p_pool, rope_theta, &r0, &r1);
            s_rot[tid] = qw_bf16_to_f32(r0);
            s_rot[tid + 32] = qw_bf16_to_f32(r1);
        } else if (tid >= 64 && tid < 128) {
            s_rot[tid] = qw_bf16_to_f32(s_vec[tid]);
        }
        __syncthreads();

        float v = (tid < 128) ? s_rot[tid] : 0.0f;
        float km = warp_max_f32(fabsf(v));
        if (lane == 0) s_red[warp] = km;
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
        if (tid < 128) {
            pooled_k_q[(size_t)(pos >> 2) * 128u + (size_t)tid] = qi8_quant_scalar(v, s_red[1]);
        }
    }
}

/*
 * Batched B-token consecutive prep (1 <= B <= 8) in a single launch:
 *   KV_ONLY == 0: grid = 22*B + 1 blocks (0..16B-1 Q, 16B..18B-1 K/V, 18B..22B-1 iq, 22B tail_buf)
 *   KV_ONLY == 1: grid = 2*B + 1 blocks  (0..2B-1 K/V, 2B tail_buf)
 * 0-ULP bit-exact to B sequential calls to qsa_prep_all_i8_fast_kernel!
 */
template <int KV_ONLY>
__global__ void qsa_prep_all_i8_batch_fast_kernel(
    const uint16_t * __restrict__ qg_all,
    const uint16_t * __restrict__ k_raw_all,
    const uint16_t * __restrict__ v_raw_all,
    const uint16_t * __restrict__ idx_qk_all,
    const uint16_t * __restrict__ q_norm,
    const uint16_t * __restrict__ k_norm,
    const uint16_t * __restrict__ idx_q_norm,
    const uint16_t * __restrict__ idx_k_norm,
    const int * __restrict__ d_pos_start,
    const int * __restrict__ d_rope_delta,
    int rope_offset,
    int hot_blocks,
    float eps,
    float rope_theta,
    uint16_t * __restrict__ q_out_all,
    uint16_t * __restrict__ gate_out_all,
    qw_kv_block_i8 * __restrict__ vram_kv,
    qw_kv_block_i8 * __restrict__ host_kv_dev,
    int32_t * __restrict__ vram_slot,
    uint16_t * __restrict__ iq_out_all,
    uint16_t * __restrict__ tail_buf,
    int32_t * __restrict__ d_tail_pos3d,
    int8_t * __restrict__ pooled_k_q,
    float * __restrict__ pooled_k_s,
    int B
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    int lane = tid & 31;
    int warp = tid >> 5;
    int start_pos = *d_pos_start;
    int delta = (d_rope_delta != NULL) ? *d_rope_delta : 0;

    __shared__ float s_red[8];
    __shared__ uint16_t s_vec[256];
    __shared__ float s_rot[256];

    const int q_end = KV_ONLY ? 0 : (16 * B);
    const int kv_end = q_end + 2 * B;
    const int iq_end = KV_ONLY ? kv_end : (kv_end + 4 * B);

    if (!KV_ONLY && bid < q_end) {
        if (qg_all == NULL || q_out_all == NULL || gate_out_all == NULL) return;
        int tok_b = bid >> 4;
        int h = bid & 15;
        int rpos = start_pos + tok_b + delta + rope_offset;

        const uint16_t *qg = qg_all + (size_t)tok_b * 8192u;
        uint16_t *q_out = q_out_all + (size_t)tok_b * 4096u;
        uint16_t *gate_out = gate_out_all + (size_t)tok_b * 4096u;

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
        s_vec[tid] = qw_f32_to_bf16((vf * s_red[0]) * (1.0f + qw_bf16_to_f32(q_norm[tid])));
        __syncthreads();

        uint16_t *dst = q_out + (size_t)h * 256u;
        if (tid < 32) {
            qi8_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta,
                                     dst + tid, dst + tid + 32);
        } else if (tid >= 64) {
            dst[tid] = s_vec[tid];
        }
    } else if (bid < kv_end) {
        int kv_idx = bid - q_end;
        if (hot_blocks < 3) {
            /* Degenerate tiny hot_blocks fallback: single block processes all B tokens x 2 heads sequentially. */
            if (kv_idx != 0) return;
            for (int tok_b = 0; tok_b < B; tok_b++) {
                int pos = start_pos + tok_b;
                int rpos = pos + delta + rope_offset;
                int blk = pos >> 2;
                int off = pos & 3;
                int slot = blk % hot_blocks;
                if (tid == 0 && off == 0) {
                    if (blk >= hot_blocks) vram_slot[blk - hot_blocks] = -1;
                    vram_slot[blk] = slot;
                }
                __syncthreads();
                int write_vram = (off == 0) || (vram_slot[blk] == slot);
                const uint16_t *k_raw = k_raw_all + (size_t)tok_b * 512u;
                const uint16_t *v_raw = v_raw_all + (size_t)tok_b * 512u;
                for (int kvh = 0; kvh < 2; kvh++) {
                    float vf = qw_bf16_to_f32(v_raw[(size_t)kvh * 256u + (size_t)tid]);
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
                    int8_t vq = qi8_quant_scalar(vf, s_red[1]);
                    if (write_vram) {
                        vram_kv[slot].v[off][kvh][tid] = vq;
                        if (tid == 0) vram_kv[slot].v_scale[off][kvh] = s_red[0];
                    }
                    if (host_kv_dev != NULL) {
                        host_kv_dev[blk].v[off][kvh][tid] = vq;
                        if (tid == 0) host_kv_dev[blk].v_scale[off][kvh] = s_red[0];
                    }
                    __syncthreads();

                    float kf = qw_bf16_to_f32(k_raw[(size_t)kvh * 256u + (size_t)tid]);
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
                        qi8_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta, &r0, &r1);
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
                    int8_t kq = qi8_quant_scalar(kv_f, s_red[1]);
                    if (write_vram) {
                        vram_kv[slot].k[off][kvh][tid] = kq;
                        if (tid == 0) vram_kv[slot].k_scale[off][kvh] = s_red[0];
                    }
                    if (host_kv_dev != NULL) {
                        host_kv_dev[blk].k[off][kvh][tid] = kq;
                        if (tid == 0) host_kv_dev[blk].k_scale[off][kvh] = s_red[0];
                    }
                    __syncthreads();
                }
            }
            return;
        }

        int tok_b = kv_idx >> 1;
        int kvh = kv_idx & 1;
        int pos = start_pos + tok_b;
        int rpos = pos + delta + rope_offset;
        int start_blk = start_pos >> 2;
        int start_off = start_pos & 3;
        int blk = pos >> 2;
        int off = pos & 3;
        int slot = blk % hot_blocks;

        /* Race-free for B <= 8 and hot_blocks >= 3:
         * any block opened inside this batch (blk > start_blk or start_off == 0) always writes VRAM;
         * if blk == start_blk && start_off > 0, no token in this batch mutates or evicts vram_slot[start_blk]. */
        if (kvh == 0 && tid == 0 && off == 0) {
            if (blk >= hot_blocks) vram_slot[blk - hot_blocks] = -1;
            vram_slot[blk] = slot;
        }
        int write_vram = (off == 0) || (blk > start_blk) || (start_off == 0) || (vram_slot[blk] == slot);

        const uint16_t *k_raw = k_raw_all + (size_t)tok_b * 512u;
        const uint16_t *v_raw = v_raw_all + (size_t)tok_b * 512u;

        /* V symmetric per-(token, head) INT8 */
        float vf = qw_bf16_to_f32(v_raw[(size_t)kvh * 256u + (size_t)tid]);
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
        int8_t vq = qi8_quant_scalar(vf, s_red[1]);
        if (write_vram) {
            vram_kv[slot].v[off][kvh][tid] = vq;
            if (tid == 0) vram_kv[slot].v_scale[off][kvh] = s_red[0];
        }
        if (host_kv_dev != NULL) {
            host_kv_dev[blk].v[off][kvh][tid] = vq;
            if (tid == 0) host_kv_dev[blk].v_scale[off][kvh] = s_red[0];
        }
        __syncthreads();

        /* K: k_norm + RoPE + symmetric per-(token, head) INT8 */
        float kf = qw_bf16_to_f32(k_raw[(size_t)kvh * 256u + (size_t)tid]);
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
            qi8_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta, &r0, &r1);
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
        int8_t kq = qi8_quant_scalar(kv_f, s_red[1]);
        if (write_vram) {
            vram_kv[slot].k[off][kvh][tid] = kq;
            if (tid == 0) vram_kv[slot].k_scale[off][kvh] = s_red[0];
        }
        if (host_kv_dev != NULL) {
            host_kv_dev[blk].k[off][kvh][tid] = kq;
            if (tid == 0) host_kv_dev[blk].k_scale[off][kvh] = s_red[0];
        }
    } else if (!KV_ONLY && bid < iq_end) {
        if (iq_out_all == NULL) return;
        int iq_idx = bid - kv_end;
        int tok_b = iq_idx >> 2;
        int ih = iq_idx & 3;
        int rpos = start_pos + tok_b + delta + rope_offset;
        const uint16_t *idx_qk = idx_qk_all + (size_t)tok_b * 640u;
        uint16_t *iq_out = iq_out_all + (size_t)tok_b * 512u;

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
            s_vec[tid] = qw_f32_to_bf16((vf * s_red[0]) * (1.0f + qw_bf16_to_f32(idx_q_norm[tid])));
        }
        __syncthreads();
        uint16_t *dst = iq_out + (size_t)ih * 128u;
        if (tid < 32) {
            qi8_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta,
                                     dst + tid, dst + tid + 32);
        } else if (tid >= 64 && tid < 128) {
            dst[tid] = s_vec[tid];
        }
    } else if (bid == iq_end) {
        /* Sequential over tok_b = 0..B-1 with tail_buf[4][128] cached in smem. */
        __shared__ uint16_t s_tail[4][128];
        __shared__ int32_t s_tp3[3];
        if (tid < 128) {
            s_tail[0][tid] = tail_buf[0u * 128u + (size_t)tid];
            s_tail[1][tid] = tail_buf[1u * 128u + (size_t)tid];
            s_tail[2][tid] = tail_buf[2u * 128u + (size_t)tid];
            s_tail[3][tid] = tail_buf[3u * 128u + (size_t)tid];
        }
        if (tid < 3 && d_tail_pos3d != NULL) {
            s_tp3[tid] = d_tail_pos3d[tid];
        }
        __syncthreads();

        for (int tok_b = 0; tok_b < B; tok_b++) {
            int pos = start_pos + tok_b;
            int rpos = pos + delta + rope_offset;
            int slot = pos & 3;
            if (slot == 0 && tid == 0 && d_tail_pos3d != NULL) {
                s_tp3[0] = rpos;
                s_tp3[1] = rpos;
                s_tp3[2] = rpos;
            }
            if (tid < 128) {
                s_tail[slot][tid] = idx_qk_all[(size_t)tok_b * 640u + 512u + (size_t)tid];
            }
            __syncthreads();
            if (slot != 3) continue;

            float mf = 0.0f;
            if (tid < 128) {
                float m = 0.25f * (
                    qw_bf16_to_f32(s_tail[0][tid]) +
                    qw_bf16_to_f32(s_tail[1][tid]) +
                    qw_bf16_to_f32(s_tail[2][tid]) +
                    qw_bf16_to_f32(s_tail[3][tid])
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
                s_vec[tid] = qw_f32_to_bf16((mf * s_red[0]) * (1.0f + qw_bf16_to_f32(idx_k_norm[tid])));
            }
            __syncthreads();
            if (tid < 32) {
                uint16_t r0, r1;
                int p_pool = (d_tail_pos3d != NULL)
                    ? qi8_mrope_pick(tid, s_tp3[0], s_tp3[1], s_tp3[2])
                    : (rpos - 3);
                qi8_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, p_pool, rope_theta, &r0, &r1);
                s_rot[tid] = qw_bf16_to_f32(r0);
                s_rot[tid + 32] = qw_bf16_to_f32(r1);
            } else if (tid >= 64 && tid < 128) {
                s_rot[tid] = qw_bf16_to_f32(s_vec[tid]);
            }
            __syncthreads();

            float v = (tid < 128) ? s_rot[tid] : 0.0f;
            float km = warp_max_f32(fabsf(v));
            if (lane == 0) s_red[warp] = km;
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
            if (tid < 128) {
                pooled_k_q[(size_t)(pos >> 2) * 128u + (size_t)tid] = qi8_quant_scalar(v, s_red[1]);
            }
            __syncthreads();
        }

        if (tid < 128) {
            tail_buf[0u * 128u + (size_t)tid] = s_tail[0][tid];
            tail_buf[1u * 128u + (size_t)tid] = s_tail[1][tid];
            tail_buf[2u * 128u + (size_t)tid] = s_tail[2][tid];
            tail_buf[3u * 128u + (size_t)tid] = s_tail[3][tid];
        }
        if (tid < 3 && d_tail_pos3d != NULL) {
            d_tail_pos3d[tid] = s_tp3[tid];
        }
    }
}

/*
 * Parallel 256-thread 11-bit winning-bin finder over hist[1..2047] (bin 0 derived implicitly since
 * num_complete > QW_QSA_BUDGET_BLOCKS). Replaces 2048-step serial tid==0 loop and separate thresh launch.
 */
__device__ __forceinline__ uint32_t qi8_find_win_bin_2048(
    const uint32_t * __restrict__ hist,
    int tid,
    uint32_t *s_wsum,
    uint32_t *s_win_out
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = 255 - tid;
    int base_bin = g << 3;
    uint32_t c0 = hist[base_bin + 7];
    uint32_t c1 = hist[base_bin + 6];
    uint32_t c2 = hist[base_bin + 5];
    uint32_t c3 = hist[base_bin + 4];
    uint32_t c4 = hist[base_bin + 3];
    uint32_t c5 = hist[base_bin + 2];
    uint32_t c6 = hist[base_bin + 1];
    uint32_t c7 = (g == 0) ? 0u : hist[base_bin + 0];
    uint32_t t_sum = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;

    uint32_t w_incl = t_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
        if (lane >= off) w_incl += n;
    }
    if (lane == 31) s_wsum[warp] = w_incl;
    if (tid == 0) *s_win_out = 0u;
    __syncthreads();

    uint32_t warp_base = 0u;
    #pragma unroll
    for (int w = 0; w < 8; w++) {
        if (w < warp) warp_base += s_wsum[w];
    }
    uint32_t incl = warp_base + w_incl;
    uint32_t excl = incl - t_sum;
    if (excl < (uint32_t)QW_QSA_BUDGET_BLOCKS && incl >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
        uint32_t acc = excl;
        uint32_t carr[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
        uint32_t win = 0u;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (acc + carr[j] >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                win = (uint32_t)(base_bin + 7 - j);
                break;
            }
            acc += carr[j];
        }
        *s_win_out = win;
    }
    __syncthreads();
    return *s_win_out;
}

__device__ __forceinline__ float qi8_eval_block_dp4a(
    int4 kv, float ks,
    int4 rq0, int4 rq1, int4 rq2, int4 rq3,
    float qs0, float qs1, float qs2, float qs3,
    uint32_t qmask
) {
    int d0 = __dp4a(rq0.x, kv.x, 0);
    d0 = __dp4a(rq0.y, kv.y, d0);
    d0 = __dp4a(rq0.z, kv.z, d0);
    d0 = __dp4a(rq0.w, kv.w, d0);

    int d1 = __dp4a(rq1.x, kv.x, 0);
    d1 = __dp4a(rq1.y, kv.y, d1);
    d1 = __dp4a(rq1.z, kv.z, d1);
    d1 = __dp4a(rq1.w, kv.w, d1);

    int d2 = __dp4a(rq2.x, kv.x, 0);
    d2 = __dp4a(rq2.y, kv.y, d2);
    d2 = __dp4a(rq2.z, kv.z, d2);
    d2 = __dp4a(rq2.w, kv.w, d2);

    int d3 = __dp4a(rq3.x, kv.x, 0);
    d3 = __dp4a(rq3.y, kv.y, d3);
    d3 = __dp4a(rq3.z, kv.z, d3);
    d3 = __dp4a(rq3.w, kv.w, d3);

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        d0 += __shfl_down_sync(qmask, d0, off, 8);
        d1 += __shfl_down_sync(qmask, d1, off, 8);
        d2 += __shfl_down_sync(qmask, d2, off, 8);
        d3 += __shfl_down_sync(qmask, d3, off, 8);
    }
    return (fmaxf((float)d0 * qs0, 0.0f) + fmaxf((float)d1 * qs1, 0.0f)
          + fmaxf((float)d2 * qs2, 0.0f) + fmaxf((float)d3 * qs3, 0.0f)) * ks;
}

/*
 * Wave 2: Wave-balanced 328-CTA K_TILE=4 register-resident __dp4a INT8xINT8 1M indexer:
 *   - Vectorized 64B coalesced pooled_k_s loads (lanes 0..15 -> 2 full 32B sectors).
 *   - Coalesced 32B uint16_t scores_u16 stores (top 16 bits of non-negative FP32 -> 2x less HBM, fits L2!).
 *   - Warp __match_any_sync coalescing across 16 blocks + 2 privatized sub-histograms (8.5 KB smem -> 4-6 CTAs/SM).
 */
__global__ void indexer_score_hist11_i8_kernel(
    const uint16_t * __restrict__ iq,
    const int8_t * __restrict__ pooled_k_q,
    const float * __restrict__ pooled_k_s,
    const int * __restrict__ d_pos,
    float * __restrict__ scores_out,
    uint32_t * __restrict__ idx_hist11,
    uint32_t * __restrict__ idx_meta
) {
    int tid = threadIdx.x; /* 0..255 */
    if (blockIdx.x == 0 && tid < 8) {
        idx_meta[tid] = 0u;
    }

    int pos = *d_pos;
    int num_complete = (pos + 1) >> 2;
    if (num_complete <= QW_QSA_BUDGET_BLOCKS) return;

    __shared__ __align__(16) uint32_t s_iq_q[4][32]; /* 512 B (4 heads x 128 i8) */
    __shared__ float s_iq_s[4];                      /* 16 B */
    __shared__ __align__(16) uint32_t s_hist_u32[2][1024]; /* 8 KB (2 privatized 2048-bin u16-pair hists) */

    int warp = tid >> 5;
    int lane = tid & 31;

    if (warp < 4) {
        int h = warp;
        uint2 qv = ((const uint2 *)(iq + (size_t)h * 128u))[lane];
        float f0 = qi8_bf16_lo(qv.x), f1 = qi8_bf16_hi(qv.x);
        float f2 = qi8_bf16_lo(qv.y), f3 = qi8_bf16_hi(qv.y);
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        amax = warp_max_f32(amax);
        amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
        int ok = (amax >= 1e-35f && isfinite(amax));
        float inv = ok ? (127.0f / amax) : 0.0f;
        uint32_t b0 = (uint32_t)(uint8_t)qi8_quant_scalar(f0, inv);
        uint32_t b1 = (uint32_t)(uint8_t)qi8_quant_scalar(f1, inv);
        uint32_t b2 = (uint32_t)(uint8_t)qi8_quant_scalar(f2, inv);
        uint32_t b3 = (uint32_t)(uint8_t)qi8_quant_scalar(f3, inv);
        s_iq_q[h][lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (lane == 0) {
            s_iq_s[h] = ok ? (amax * (1.0f / 127.0f) * rsqrtf(128.0f)) : 0.0f;
        }
    }
    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    ((uint4 *)s_hist_u32)[tid] = z4;
    ((uint4 *)s_hist_u32)[tid + 256] = z4;
    __syncthreads();

    int qw_in_warp = lane >> 3; /* 0..3 -> 4 consecutive blocks each = 16 blocks/warp */
    int qlane = lane & 7;       /* 0..7 -> 8 * 16 = 128 dims */
    uint32_t qmask = 0xFFu << (qw_in_warp * 8);
    int w_off = qlane << 2;

    int4 rq0 = *(const int4 *)(&s_iq_q[0][w_off]);
    int4 rq1 = *(const int4 *)(&s_iq_q[1][w_off]);
    int4 rq2 = *(const int4 *)(&s_iq_q[2][w_off]);
    int4 rq3 = *(const int4 *)(&s_iq_q[3][w_off]);
    float qs0 = s_iq_s[0], qs1 = s_iq_s[1], qs2 = s_iq_s[2], qs3 = s_iq_s[3];

    uint32_t *s_hist = s_hist_u32[warp & 1];
    uint16_t *scores_u16 = (uint16_t *)scores_out;
    int wstride = gridDim.x * 128;
    int wbase = (blockIdx.x * 8 + warp) * 16;
    int src_qw_lane = ((lane >> 1) & 3) * 8;

    for (; wbase + 16 <= num_complete; wbase += wstride) {
        float ks_lane = (lane < 16) ? __ldcs(pooled_k_s + wbase + lane) : 0.0f;
        float ks0 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 0);
        float ks1 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 1);
        float ks2 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 2);
        float ks3 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 3);

        int b0 = wbase + qw_in_warp * 4;
        int4 kv0 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 0) * 128u)) + qlane);
        int4 kv1 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 1) * 128u)) + qlane);
        float sc0 = qi8_eval_block_dp4a(kv0, ks0, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        float sc1 = qi8_eval_block_dp4a(kv1, ks1, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        uint32_t u0 = qi8_nonneg_f32_to_key(sc0) >> 16;
        uint32_t u1 = qi8_nonneg_f32_to_key(sc1) >> 16;
        uint32_t pair01 = u0 | (u1 << 16);

        int4 kv2 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 2) * 128u)) + qlane);
        int4 kv3 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 3) * 128u)) + qlane);
        float sc2 = qi8_eval_block_dp4a(kv2, ks2, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        float sc3 = qi8_eval_block_dp4a(kv3, ks3, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        uint32_t u2 = qi8_nonneg_f32_to_key(sc2) >> 16;
        uint32_t u3 = qi8_nonneg_f32_to_key(sc3) >> 16;
        uint32_t pair23 = u2 | (u3 << 16);

        uint32_t p_lo = __shfl_sync(0xFFFFFFFFu, pair01, src_qw_lane);
        uint32_t p_hi = __shfl_sync(0xFFFFFFFFu, pair23, src_qw_lane);
        uint32_t my_pair = (lane & 1) ? p_hi : p_lo;
        if (lane < 8) {
            ((uint32_t *)(scores_u16 + wbase))[lane] = my_pair;
        }
        uint32_t p_u16 = __shfl_sync(0xFFFFFFFFu, my_pair, lane >> 1);
        uint32_t my_u16 = (lane & 1) ? (p_u16 >> 16) : (p_u16 & 0xFFFFu);
        uint32_t bin = (lane < 16) ? (my_u16 >> 4) : 0u;
        uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, bin != 0u);
        if (bin != 0u) {
            uint32_t peer = __match_any_sync(nz_mask, bin);
            if (lane == (__ffs(peer) - 1)) {
                uint32_t cnt = (uint32_t)__popc(peer);
                atomicAdd(&s_hist[bin >> 1], (bin & 1u) ? (cnt << 16) : cnt);
            }
        }
    }

    if (wbase < num_complete) {
        int rem = num_complete - wbase;
        float ks_lane = (lane < rem) ? __ldcs(pooled_k_s + wbase + lane) : 0.0f;
        int b0 = wbase + qw_in_warp * 4;
        uint32_t u[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            float kst = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + t);
            int bt = b0 + t;
            int4 kv = (bt < num_complete)
                ? __ldcs(((const int4 *)(pooled_k_q + (size_t)bt * 128u)) + qlane)
                : make_int4(0, 0, 0, 0);
            float sc = qi8_eval_block_dp4a(kv, kst, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
            u[t] = (bt < num_complete) ? (qi8_nonneg_f32_to_key(sc) >> 16) : 0u;
        }
        uint32_t pair01 = u[0] | (u[1] << 16);
        uint32_t pair23 = u[2] | (u[3] << 16);
        uint32_t p_lo = __shfl_sync(0xFFFFFFFFu, pair01, src_qw_lane);
        uint32_t p_hi = __shfl_sync(0xFFFFFFFFu, pair23, src_qw_lane);
        uint32_t my_pair = (lane & 1) ? p_hi : p_lo;
        uint32_t p_u16 = __shfl_sync(0xFFFFFFFFu, my_pair, lane >> 1);
        uint32_t my_u16 = (lane & 1) ? (p_u16 >> 16) : (p_u16 & 0xFFFFu);
        if (lane < rem) {
            scores_u16[wbase + lane] = (uint16_t)my_u16;
        }
        uint32_t bin = (lane < rem) ? (my_u16 >> 4) : 0u;
        uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, bin != 0u);
        if (bin != 0u) {
            uint32_t peer = __match_any_sync(nz_mask, bin);
            if (lane == (__ffs(peer) - 1)) {
                uint32_t cnt = (uint32_t)__popc(peer);
                atomicAdd(&s_hist[bin >> 1], (bin & 1u) ? (cnt << 16) : cnt);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int i = tid; i < 1024; i += 256) {
        uint32_t p0 = s_hist_u32[0][i];
        uint32_t p1 = s_hist_u32[1][i];
        uint32_t c_lo = (p0 & 0xFFFFu) + (p1 & 0xFFFFu);
        uint32_t c_hi = (p0 >> 16) + (p1 >> 16);
        if (c_lo > 0u) atomicAdd(&idx_hist11[i * 2], c_lo);
        if (c_hi > 0u) atomicAdd(&idx_hist11[i * 2 + 1], c_hi);
    }
}

/* Stage 2: 164-CTA vectorized uint4 L2 scan over uint16_t scores with warp-skip + warp-aggregated compaction. */
__global__ void indexer_compact_top_blocks_kernel(
    const float * __restrict__ scores,
    const int * __restrict__ d_pos,
    const uint32_t * __restrict__ idx_hist11,
    uint32_t * __restrict__ idx_meta,
    int32_t * __restrict__ idx_strict_blk,
    int32_t * __restrict__ idx_eq_blk,
    uint32_t * __restrict__ idx_eq_key
) {
    int pos = *d_pos;
    int num_complete = (pos + 1) >> 2;
    if (num_complete <= QW_QSA_BUDGET_BLOCKS) return;

    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_win;
    int tid = threadIdx.x;
    int lane = tid & 31;
    uint32_t win_bin = qi8_find_win_bin_2048(idx_hist11, tid, s_wsum, &s_win);
    uint32_t win_u16_lo = win_bin << 4;

    const uint16_t *scores_u16 = (const uint16_t *)scores;
    int n_u4 = num_complete >> 3;
    int n_u4_aligned = ((n_u4 + 31) >> 5) << 5;
    int gtid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    for (int blk8 = gtid; blk8 < n_u4_aligned; blk8 += stride) {
        int valid8 = (blk8 < n_u4);
        uint4 v = valid8 ? ((const uint4 *)scores_u16)[blk8] : make_uint4(0u, 0u, 0u, 0u);
        uint32_t us[8] = {
            v.x & 0xFFFFu, v.x >> 16, v.y & 0xFFFFu, v.y >> 16,
            v.z & 0xFFFFu, v.z >> 16, v.w & 0xFFFFu, v.w >> 16
        };
        uint32_t mx = max(max(max(us[0], us[1]), max(us[2], us[3])),
                          max(max(us[4], us[5]), max(us[6], us[7])));
        if (!__any_sync(0xFFFFFFFFu, valid8 && (mx >= win_u16_lo))) continue;

        int base_b = blk8 << 3;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            uint32_t uj = us[j];
            uint32_t bin = uj >> 4;
            int is_strict = valid8 && (bin > win_bin);
            int is_eq = valid8 && (bin == win_bin);

            uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_strict);
            if (smask != 0u) {
                int leader = __ffs(smask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) {
                    base_slot = atomicAdd(&idx_meta[QIDX_STRICT_WR], (uint32_t)__popc(smask));
                }
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_strict) {
                    uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                    if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                        idx_strict_blk[slot] = base_b + j;
                    }
                }
            }

            uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (emask != 0u) {
                int leader = __ffs(emask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) {
                    base_slot = atomicAdd(&idx_meta[QIDX_EQ_CNT], (uint32_t)__popc(emask));
                }
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_eq) {
                    uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                    if (slot < (uint32_t)QSA_I8_EQ_CAP) {
                        idx_eq_blk[slot] = base_b + j;
                        idx_eq_key[slot] = uj;
                    }
                }
            }
        }
    }

    int tail_base = n_u4 << 3;
    if (blockIdx.x == 0 && tid < 32 && tail_base < num_complete) {
        int b = tail_base + lane;
        int valid = (b < num_complete);
        uint32_t u = valid ? (uint32_t)scores_u16[b] : 0u;
        uint32_t bin = u >> 4;
        int is_strict = valid && (bin > win_bin);
        int is_eq = valid && (bin == win_bin);

        uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_strict);
        if (smask != 0u) {
            int leader = __ffs(smask) - 1;
            uint32_t base_slot = 0u;
            if (lane == leader) {
                base_slot = atomicAdd(&idx_meta[QIDX_STRICT_WR], (uint32_t)__popc(smask));
            }
            base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
            if (is_strict) {
                uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) idx_strict_blk[slot] = b;
            }
        }

        uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (emask != 0u) {
            int leader = __ffs(emask) - 1;
            uint32_t base_slot = 0u;
            if (lane == leader) {
                base_slot = atomicAdd(&idx_meta[QIDX_EQ_CNT], (uint32_t)__popc(emask));
            }
            base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
            if (is_eq) {
                uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                if (slot < (uint32_t)QSA_I8_EQ_CAP) {
                    idx_eq_blk[slot] = b;
                    idx_eq_key[slot] = u;
                }
            }
        }
    }
}

/* Stage 3: 1-pass 16-bin u16 refine + exact FP32 __dp4a tie-recompute (0 topk mismatch!) + 512 bitonic sort. */
__global__ void indexer_finalize_topk_kernel(
    const uint16_t * __restrict__ iq,
    const int8_t * __restrict__ pooled_k_q,
    const float * __restrict__ pooled_k_s,
    const float * __restrict__ scores,
    const int * __restrict__ d_pos,
    uint32_t * __restrict__ idx_hist11,
    const uint32_t * __restrict__ idx_meta,
    const int32_t * __restrict__ idx_strict_blk,
    const int32_t * __restrict__ idx_eq_blk,
    const uint32_t * __restrict__ idx_eq_key,
    int32_t * __restrict__ topk_indices_out
) {
    int tid = threadIdx.x; /* 0..255 */
    int pos = *d_pos;
    int num_complete = (pos + 1) >> 2;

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

    __shared__ int32_t s_blocks[QW_QSA_BUDGET_BLOCKS];
    __shared__ int32_t s_cand[1024];
    __shared__ uint64_t s_tie_key[1024];
    __shared__ __align__(16) uint32_t s_iq_q[4][32];
    __shared__ float s_iq_s[4];
    __shared__ uint32_t s_hist[16];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_win;
    __shared__ uint32_t s_thresh_u16;
    __shared__ uint32_t s_eq_match_cnt;
    __shared__ int s_out_cnt;
    __shared__ int s_warp_cnt[8];
    __shared__ int s_warp_off[8];

    uint32_t win_bin = qi8_find_win_bin_2048(idx_hist11, tid, s_wsum, &s_win);
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) {
        idx_hist11[i] = 0u;
    }

    int strict_n = (int)idx_meta[QIDX_STRICT_WR];
    if (strict_n > QW_QSA_BUDGET_BLOCKS) strict_n = QW_QSA_BUDGET_BLOCKS;
    uint32_t eq_cnt = idx_meta[QIDX_EQ_CNT];

    for (int i = tid; i < strict_n; i += 256) {
        s_blocks[i] = idx_strict_blk[i];
    }
    if (tid < 16) s_hist[tid] = 0u;
    if (tid == 0) {
        s_out_cnt = strict_n;
    }
    __syncthreads();

    int rem_init = QW_QSA_BUDGET_BLOCKS - strict_n;
    if (rem_init > 0) {
        const uint16_t *scores_u16 = (const uint16_t *)scores;
        int use_compact = (eq_cnt <= (uint32_t)QSA_I8_EQ_CAP);

        if (use_compact) {
            for (int i = tid; i < (int)eq_cnt; i += 256) {
                atomicAdd(&s_hist[idx_eq_key[i] & 0xFu], 1u);
            }
        } else {
            for (int b = tid; b < num_complete; b += 256) {
                uint32_t u = (uint32_t)scores_u16[b];
                if ((u >> 4) == win_bin) {
                    atomicAdd(&s_hist[u & 0xFu], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0;
            uint32_t chosen = 0u;
            for (int bin = 15; bin >= 0; bin--) {
                int c = (int)s_hist[bin];
                if (acc + c >= rem_init) {
                    chosen = (uint32_t)bin;
                    break;
                }
                acc += c;
            }
            s_thresh_u16 = (win_bin << 4) | chosen;
        }
        __syncthreads();

        uint32_t thresh_u16 = s_thresh_u16;
        if (use_compact) {
            for (int i = tid; i < (int)eq_cnt; i += 256) {
                if (idx_eq_key[i] > thresh_u16) {
                    int slot = atomicAdd(&s_out_cnt, 1);
                    if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = idx_eq_blk[i];
                }
            }
        } else {
            for (int b = tid; b < num_complete; b += 256) {
                uint32_t u = (uint32_t)scores_u16[b];
                if ((u >> 4) == win_bin && u > thresh_u16) {
                    int slot = atomicAdd(&s_out_cnt, 1);
                    if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
                }
            }
        }
        __syncthreads();

        if (s_out_cnt < QW_QSA_BUDGET_BLOCKS) {
            int need = QW_QSA_BUDGET_BLOCKS - s_out_cnt;
            int base_slot = s_out_cnt;
            if (tid == 0) s_eq_match_cnt = 0u;
            __syncthreads();

            if (use_compact) {
                for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                    if (idx_eq_key[i] == thresh_u16) {
                        uint32_t mslot = atomicAdd(&s_eq_match_cnt, 1u);
                        if (mslot < 1024u) s_cand[mslot] = idx_eq_blk[i];
                    }
                }
            } else {
                for (int b = tid; b < num_complete; b += 256) {
                    if ((uint32_t)scores_u16[b] == thresh_u16) {
                        uint32_t mslot = atomicAdd(&s_eq_match_cnt, 1u);
                        if (mslot < 1024u) s_cand[mslot] = b;
                    }
                }
            }
            __syncthreads();

            uint32_t mcnt = s_eq_match_cnt;
            if (mcnt <= 1024u) {
                int sort_n = 2;
                while (sort_n < (int)mcnt) sort_n <<= 1;

                if (thresh_u16 != 0u && mcnt > (uint32_t)need) {
                    /* Re-evaluate exact FP32 __dp4a score ONLY for the tiny mcnt ties -> 0 topk mismatch! */
                    int warp = tid >> 5;
                    int lane = tid & 31;
                    if (warp < 4) {
                        int h = warp;
                        uint2 qv = ((const uint2 *)(iq + (size_t)h * 128u))[lane];
                        float f0 = qi8_bf16_lo(qv.x), f1 = qi8_bf16_hi(qv.x);
                        float f2 = qi8_bf16_lo(qv.y), f3 = qi8_bf16_hi(qv.y);
                        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
                        amax = warp_max_f32(amax);
                        amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
                        int ok = (amax >= 1e-35f && isfinite(amax));
                        float inv = ok ? (127.0f / amax) : 0.0f;
                        uint32_t c0 = (uint32_t)(uint8_t)qi8_quant_scalar(f0, inv);
                        uint32_t c1 = (uint32_t)(uint8_t)qi8_quant_scalar(f1, inv);
                        uint32_t c2 = (uint32_t)(uint8_t)qi8_quant_scalar(f2, inv);
                        uint32_t c3 = (uint32_t)(uint8_t)qi8_quant_scalar(f3, inv);
                        s_iq_q[h][lane] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
                        if (lane == 0) {
                            s_iq_s[h] = ok ? (amax * (1.0f / 127.0f) * rsqrtf(128.0f)) : 0.0f;
                        }
                    }
                    __syncthreads();

                    int qw_in_cta = tid >> 3;
                    int qlane = tid & 7;
                    int qw_in_warp = (tid >> 3) & 3;
                    uint32_t qmask = 0xFFu << (qw_in_warp * 8);
                    int w_off = qlane << 2;
                    int4 rq0 = *(const int4 *)(&s_iq_q[0][w_off]);
                    int4 rq1 = *(const int4 *)(&s_iq_q[1][w_off]);
                    int4 rq2 = *(const int4 *)(&s_iq_q[2][w_off]);
                    int4 rq3 = *(const int4 *)(&s_iq_q[3][w_off]);
                    float qs0 = s_iq_s[0], qs1 = s_iq_s[1], qs2 = s_iq_s[2], qs3 = s_iq_s[3];

                    for (uint32_t idx = (uint32_t)qw_in_cta; idx < mcnt; idx += 32u) {
                        int blk = s_cand[idx];
                        int4 kv = ((const int4 *)(pooled_k_q + (size_t)blk * 128u))[qlane];
                        float ks = (qlane == 0) ? pooled_k_s[blk] : 0.0f;
                        float sc = qi8_eval_block_dp4a(kv, ks, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
                        if (qlane == 0) {
                            uint32_t fkey = qi8_nonneg_f32_to_key(sc);
                            s_tie_key[idx] = ((uint64_t)fkey << 32) | (uint64_t)(0x7FFFFFFFu - (uint32_t)blk);
                        }
                    }
                    for (int i = tid; i < sort_n; i += 256) {
                        if ((uint32_t)i >= mcnt) s_tie_key[i] = 0ULL;
                    }
                    __syncthreads();

                    int half_n = sort_n >> 1;
                    for (int k = 2; k <= sort_n; k <<= 1) {
                        for (int j = k >> 1; j > 0; j >>= 1) {
                            for (int t = tid; t < half_n; t += 256) {
                                int idx0 = ((t & ~(j - 1)) << 1) | (t & (j - 1));
                                int idx1 = idx0 | j;
                                uint64_t a = s_tie_key[idx0];
                                uint64_t b = s_tie_key[idx1];
                                int desc = ((idx0 & k) == 0);
                                if ((desc && a < b) || (!desc && a > b)) {
                                    s_tie_key[idx0] = b;
                                    s_tie_key[idx1] = a;
                                }
                            }
                            __syncthreads();
                        }
                    }
                    for (int i = tid; i < need; i += 256) {
                        s_blocks[base_slot + i] = (int32_t)(0x7FFFFFFFu - (uint32_t)(s_tie_key[i] & 0xFFFFFFFFULL));
                    }
                    __syncthreads();
                } else {
                    for (int i = tid; i < sort_n; i += 256) {
                        if ((uint32_t)i >= mcnt) s_cand[i] = 0x7FFFFFFF;
                    }
                    __syncthreads();
                    if (mcnt > (uint32_t)need) {
                        int half_n = sort_n >> 1;
                        for (int k = 2; k <= sort_n; k <<= 1) {
                            for (int j = k >> 1; j > 0; j >>= 1) {
                                for (int t = tid; t < half_n; t += 256) {
                                    int idx0 = ((t & ~(j - 1)) << 1) | (t & (j - 1));
                                    int idx1 = idx0 | j;
                                    int32_t a = s_cand[idx0];
                                    int32_t b = s_cand[idx1];
                                    int asc = ((idx0 & k) == 0);
                                    if ((asc && a > b) || (!asc && a < b)) {
                                        s_cand[idx0] = b;
                                        s_cand[idx1] = a;
                                    }
                                }
                                __syncthreads();
                            }
                        }
                    }
                    for (int i = tid; i < need; i += 256) {
                        s_blocks[base_slot + i] = s_cand[i];
                    }
                    __syncthreads();
                }
            } else {
                int lane = tid & 31;
                int warp = tid >> 5;
                int filled = 0;
                for (int base = 0; base < num_complete && filled < need; base += 256) {
                    int b = base + tid;
                    int hit = (b < num_complete) && ((uint32_t)scores_u16[b] == thresh_u16);
                    if (!__syncthreads_or(hit)) continue;
                    uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
                    int wcnt = __popc(mask);
                    if (lane == 0) s_warp_cnt[warp] = wcnt;
                    __syncthreads();
                    if (tid == 0) {
                        int acc = filled;
                        for (int w = 0; w < 8; w++) {
                            s_warp_off[w] = acc;
                            acc += s_warp_cnt[w];
                        }
                    }
                    __syncthreads();
                    if (hit) {
                        int rank = __popc(mask & ((1u << lane) - 1u));
                        int idx = s_warp_off[warp] + rank;
                        if (idx < need) s_blocks[base_slot + idx] = b;
                    }
                    filled = s_warp_off[7] + s_warp_cnt[7];
                    __syncthreads();
                }
            }
        }
    }

    /* Bitonic sort 512 selected block IDs ascending for deterministic order & KV locality. */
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
        topk_indices_out[s] = s_blocks[s >> 2] * 4 + (s & 3);
    }
    if (tid < 3) {
        int tail_pos = num_complete * 4 + tid;
        topk_indices_out[2048 + tid] = (tail_pos <= pos) ? tail_pos : -1;
    }
}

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
        qi8_bf16_lo(qv.x), qi8_bf16_hi(qv.x),
        qi8_bf16_lo(qv.y), qi8_bf16_hi(qv.y),
        qi8_bf16_lo(qv.z), qi8_bf16_hi(qv.z),
        qi8_bf16_lo(qv.w), qi8_bf16_hi(qv.w)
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
                qi8_unpack4(k2.x, k0, k1, k2f, k3);
                qi8_unpack4(k2.y, k4, k5, k6, k7);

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
                qi8_unpack4(v2.x, v0, v1, v2f, v3);
                qi8_unpack4(v2.y, v4, v5, v6, v7);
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

extern "C" cudaError_t qw_qsa_prep_all_i8_fast_delta(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *idx_qk, const uint16_t *q_norm, const uint16_t *k_norm,
    const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    const int *d_pos, const int *d_rope_delta, int rope_offset, int hot_blocks, float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, int32_t *vram_slot,
    uint16_t *iq_out, uint16_t *tail_buf, int32_t *d_tail_pos3d, int8_t *pooled_k_q, float *pooled_k_s,
    cudaStream_t stream
) {
    qsa_prep_all_i8_fast_kernel<<<23, 256, 0, stream>>>(
        qg_interleaved, k_raw, v_raw, idx_qk, q_norm, k_norm, idx_q_norm, idx_k_norm,
        d_pos, d_rope_delta, rope_offset, hot_blocks, eps, rope_theta,
        q_out, gate_out, vram_kv, host_kv_dev, vram_slot, iq_out, tail_buf, d_tail_pos3d, pooled_k_q, pooled_k_s);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_prep_all_i8_fast_ex(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *idx_qk, const uint16_t *q_norm, const uint16_t *k_norm,
    const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    const int *d_pos, int rope_offset, int hot_blocks, float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, int32_t *vram_slot,
    uint16_t *iq_out, uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s,
    cudaStream_t stream
) {
    return qw_qsa_prep_all_i8_fast_delta(
        qg_interleaved, k_raw, v_raw, idx_qk, q_norm, k_norm, idx_q_norm, idx_k_norm,
        d_pos, NULL, rope_offset, hot_blocks, eps, rope_theta,
        q_out, gate_out, vram_kv, host_kv_dev, vram_slot, iq_out, tail_buf, NULL, pooled_k_q, pooled_k_s, stream);
}

extern "C" cudaError_t qw_qsa_prep_all_i8_fast(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *idx_qk, const uint16_t *q_norm, const uint16_t *k_norm,
    const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    const int *d_pos, int hot_blocks, float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, int32_t *vram_slot,
    uint16_t *iq_out, uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s,
    cudaStream_t stream
) {
    return qw_qsa_prep_all_i8_fast_ex(
        qg_interleaved, k_raw, v_raw, idx_qk, q_norm, k_norm, idx_q_norm, idx_k_norm,
        d_pos, 0, hot_blocks, eps, rope_theta,
        q_out, gate_out, vram_kv, host_kv_dev, vram_slot, iq_out, tail_buf, pooled_k_q, pooled_k_s, stream);
}

extern "C" cudaError_t qw_qsa_prep_all_i8_batch_fast(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *idx_qk, const uint16_t *q_norm, const uint16_t *k_norm,
    const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    const int *d_pos_start, const int *d_rope_delta, int rope_offset, int hot_blocks, float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, int32_t *vram_slot,
    uint16_t *iq_out, uint16_t *tail_buf, int32_t *d_tail_pos3d, int8_t *pooled_k_q, float *pooled_k_s,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > 8 || hot_blocks <= 0 || d_pos_start == NULL) return cudaErrorInvalidValue;
    if (B == 1) {
        return qw_qsa_prep_all_i8_fast_delta(
            qg_interleaved, k_raw, v_raw, idx_qk, q_norm, k_norm, idx_q_norm, idx_k_norm,
            d_pos_start, d_rope_delta, rope_offset, hot_blocks, eps, rope_theta,
            q_out, gate_out, vram_kv, host_kv_dev, vram_slot, iq_out, tail_buf, d_tail_pos3d,
            pooled_k_q, pooled_k_s, stream);
    }
    int kv_only = (qg_interleaved == NULL && q_out == NULL && iq_out == NULL);
    if (kv_only) {
        qsa_prep_all_i8_batch_fast_kernel<1><<<2 * B + 1, 256, 0, stream>>>(
            NULL, k_raw, v_raw, idx_qk, NULL, k_norm, NULL, idx_k_norm,
            d_pos_start, d_rope_delta, rope_offset, hot_blocks, eps, rope_theta,
            NULL, NULL, vram_kv, host_kv_dev, vram_slot, NULL, tail_buf, d_tail_pos3d,
            pooled_k_q, pooled_k_s, B);
    } else {
        qsa_prep_all_i8_batch_fast_kernel<0><<<22 * B + 1, 256, 0, stream>>>(
            qg_interleaved, k_raw, v_raw, idx_qk, q_norm, k_norm, idx_q_norm, idx_k_norm,
            d_pos_start, d_rope_delta, rope_offset, hot_blocks, eps, rope_theta,
            q_out, gate_out, vram_kv, host_kv_dev, vram_slot, iq_out, tail_buf, d_tail_pos3d,
            pooled_k_q, pooled_k_s, B);
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_indexer_score_and_topk_i8_fast(
    const uint16_t *iq, const int8_t *pooled_k_q, const float *pooled_k_s,
    const int *d_pos, float *scores_buf,
    uint32_t *idx_hist11, uint32_t *idx_meta,
    int32_t *idx_strict_blk, int32_t *idx_eq_blk, uint32_t *idx_eq_key,
    int32_t *topk_indices_out, cudaStream_t stream
) {
    cudaError_t err;
    indexer_score_hist11_i8_kernel<<<328, 256, 0, stream>>>(
        iq, pooled_k_q, pooled_k_s, d_pos, scores_buf, idx_hist11, idx_meta);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    indexer_compact_top_blocks_kernel<<<164, 256, 0, stream>>>(
        scores_buf, d_pos, idx_hist11, idx_meta, idx_strict_blk, idx_eq_blk, idx_eq_key);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    indexer_finalize_topk_kernel<<<1, 256, 0, stream>>>(
        iq, pooled_k_q, pooled_k_s, scores_buf, d_pos, idx_hist11, idx_meta,
        idx_strict_blk, idx_eq_blk, idx_eq_key, topk_indices_out);
    return cudaGetLastError();
}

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
