#include "qsa_internal.cuh"

/* Exact FP64 1.0 / pow(10000000.0, 2*j / 64.0) for Qwen4 rope_theta=1e7 (0-ULP vs pow()). */
static __constant__ double k_qpf_inv_freq_1e7[32] = {
    1.00000000000000000e+00, 6.04296390238132752e-01, 3.65174127254837666e-01, 2.20673406908458991e-01,
    1.33352143216332403e-01, 8.05842187761481865e-02, 4.86967525165863113e-02, 2.94272717620928173e-02,
    1.77827941003892293e-02, 1.07460782832131743e-02, 6.49381631576211385e-03, 3.92418975848453627e-03,
    2.37137370566165495e-03, 1.43301257023696268e-03, 8.65964323360065387e-04, 5.23299114681494734e-04,
    3.16227766016837939e-04, 1.91095297497044048e-04, 1.15478198468945822e-04, 6.97830584859866353e-05,
    4.21696503428582292e-05, 2.54829674797934675e-05, 1.53992652605949219e-05, 9.30572040929699043e-06,
    5.62341325190349121e-06, 3.39820832894255927e-06, 2.05352502645714607e-06, 1.24093776075171953e-06,
    7.49894209332455848e-07, 4.53158363760081793e-07, 2.73841963426436139e-07, 1.65481709994318162e-07
};

__device__ __forceinline__ void qpf_apply_rope_pair_bf16(
    uint16_t x0_b, uint16_t x1_b, int j, int pos, float rope_theta,
    uint16_t *out0, uint16_t *out1
) {
    double inv_freq = (rope_theta == 10000000.0f)
        ? k_qpf_inv_freq_1e7[j]
        : (1.0 / pow((double)rope_theta, (double)(2 * j) / 64.0));
    double angle = (double)pos * inv_freq;
    double s_d, c_d;
    sincos(angle, &s_d, &c_d);
    float cf = qw_bf16_to_f32(qw_f32_to_bf16((float)c_d));
    float sf = qw_bf16_to_f32(qw_f32_to_bf16((float)s_d));
    float x0 = qw_bf16_to_f32(x0_b);
    float x1 = qw_bf16_to_f32(x1_b);

    float p0 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * cf));
    float p1 = qw_bf16_to_f32(qw_f32_to_bf16((-x1) * sf));
    float q0 = qw_bf16_to_f32(qw_f32_to_bf16(x1 * cf));
    float q1 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * sf));
    *out0 = qw_f32_to_bf16(p0 + p1);
    *out1 = qw_f32_to_bf16(q0 + q1);
}

/* ======================= 1. PARALLEL INDEXER Q + K POOLING ======================= */

__global__ void qpf_prep_iq_i8_chunk_kernel(
    const uint16_t * __restrict__ idx_qk,
    const uint16_t * __restrict__ idx_q_norm,
    int start_pos,
    int rope_offset,
    const int32_t * __restrict__ d_pos3d,
    int T,
    float eps,
    float rope_theta,
    int8_t * __restrict__ iq_q_out,  /* [T, 4, 128] i8 */
    float * __restrict__ iq_s_out    /* [T, 4] f32 (scale * rsqrt(128)) */
) {
    int t = blockIdx.y;
    int ih = blockIdx.x; /* 0..3 */
    int tid = threadIdx.x; /* 0..127 */
    if (t >= T || ih >= 4) return;

    __shared__ float s_red[4];
    __shared__ uint16_t s_vec[128];
    __shared__ float s_rot[128];

    const uint16_t *src = idx_qk + (size_t)t * 640u + (size_t)ih * 128u;
    float vf = qw_bf16_to_f32(src[tid]);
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

    if (tid < 32) {
        int rpos;
        if (d_pos3d != NULL) {
            int pt = d_pos3d[(size_t)t * 3u + 0u];
            int ph = d_pos3d[(size_t)t * 3u + 1u];
            int pw = d_pos3d[(size_t)t * 3u + 2u];
            rpos = qw_mrope_pick(tid, pt, ph, pw);
        } else {
            rpos = start_pos + t + rope_offset;
        }
        uint16_t r0, r1;
        qpf_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta, &r0, &r1);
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
        s_red[0] = ok ? (127.0f / gm) : 0.0f;
        iq_s_out[(size_t)t * 4u + (size_t)ih] = ok ? (gm * (1.0f / 127.0f) * rsqrtf(128.0f)) : 0.0f;
    }
    __syncthreads();
    iq_q_out[(size_t)t * 512u + (size_t)ih * 128u + (size_t)tid] = qw_quant_i8_scalar(v, s_red[0]);
}

/*
 * Parallel pooling of all 4-token blocks closed within [start_pos, start_pos + T - 1].
 * Reads pre-existing tail_buf (and d_tail_pos3d) for the first closed block (if start_pos % 4 != 0)
 * before a separate tail update kernel overwrites tail_buf, guaranteeing zero read/write races.
 */
__global__ void qpf_pool_k_closed_blocks_kernel(
    const uint16_t * __restrict__ idx_qk,
    const uint16_t * __restrict__ idx_k_norm,
    const uint16_t * __restrict__ tail_buf,
    const int32_t * __restrict__ d_pos3d,
    const int32_t * __restrict__ d_tail_pos3d,
    const int32_t * __restrict__ d_blk_table,
    int start_pos,
    int rope_offset,
    int T,
    int first_closed_b,
    int num_closed,
    float eps,
    float rope_theta,
    int8_t * __restrict__ pooled_k_q,
    float * __restrict__ pooled_k_s
) {
    int bi = blockIdx.x;
    if (bi >= num_closed) return;
    int tid = threadIdx.x; /* 0..127 */
    int b = first_closed_b + bi;
    int pb = (d_blk_table != NULL) ? d_blk_table[b] : b;
    int b_pos = b * 4;

    __shared__ float s_red[4];
    __shared__ uint16_t s_vec[128];
    __shared__ float s_rot[128];

    float sum = 0.0f;
    #pragma unroll
    for (int off = 0; off < 4; off++) {
        int p = b_pos + off;
        uint16_t val;
        if (p < start_pos) {
            val = tail_buf[(size_t)off * 128u + (size_t)tid];
        } else {
            val = idx_qk[(size_t)(p - start_pos) * 640u + 512u + (size_t)tid];
        }
        sum += qw_bf16_to_f32(val);
    }
    float mf = qw_bf16_to_f32(qw_f32_to_bf16(0.25f * sum));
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
        int rpos;
        if (b_pos < start_pos) {
            if (d_tail_pos3d != NULL) {
                rpos = qw_mrope_pick(tid, d_tail_pos3d[0], d_tail_pos3d[1], d_tail_pos3d[2]);
            } else {
                rpos = b_pos + rope_offset;
            }
        } else {
            if (d_pos3d != NULL) {
                int ti = b_pos - start_pos;
                rpos = qw_mrope_pick(tid, d_pos3d[(size_t)ti * 3u + 0u],
                                     d_pos3d[(size_t)ti * 3u + 1u], d_pos3d[(size_t)ti * 3u + 2u]);
            } else {
                rpos = b_pos + rope_offset;
            }
        }
        qpf_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta, &r0, &r1);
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
        pooled_k_s[pb] = sc;
    }
    __syncthreads();
    pooled_k_q[(size_t)pb * 128u + (size_t)tid] = qw_quant_i8_scalar(v, s_red[1]);
}

__global__ void qpf_update_tail_buf_kernel(
    const uint16_t * __restrict__ idx_qk,
    const int32_t * __restrict__ d_pos3d,
    int start_pos,
    int rope_offset,
    int T,
    uint16_t * __restrict__ tail_buf,
    int32_t * __restrict__ d_tail_pos3d
) {
    int tid = threadIdx.x; /* 0..127 */
    int end_pos = start_pos + T;
    int tail_len = end_pos & 3;
    int tail_base = end_pos - tail_len;
    for (int off = 0; off < tail_len; off++) {
        int p = tail_base + off;
        if (p >= start_pos) {
            tail_buf[(size_t)off * 128u + (size_t)tid] =
                idx_qk[(size_t)(p - start_pos) * 640u + 512u + (size_t)tid];
        }
    }
    if (tid == 0 && tail_len > 0 && tail_base >= start_pos && d_tail_pos3d != NULL) {
        if (d_pos3d != NULL) {
            int ti = tail_base - start_pos;
            d_tail_pos3d[0] = d_pos3d[(size_t)ti * 3u + 0u];
            d_tail_pos3d[1] = d_pos3d[(size_t)ti * 3u + 1u];
            d_tail_pos3d[2] = d_pos3d[(size_t)ti * 3u + 2u];
        } else {
            int rp = tail_base + rope_offset;
            d_tail_pos3d[0] = rp;
            d_tail_pos3d[1] = rp;
            d_tail_pos3d[2] = rp;
        }
    }
}

/* ======================= 2. PARALLEL Q / KV PREP ======================= */

__global__ void qpf_vram_slot_advance_kernel(
    int b_open_first,
    int num_open,
    int hot_blocks,
    int32_t * __restrict__ vram_slot
) {
    /* First evict old ring entries, then claim new slots (safe when num_open <= hot_blocks). */
    for (int i = threadIdx.x; i < num_open; i += blockDim.x) {
        int b = b_open_first + i;
        if (b >= hot_blocks) {
            vram_slot[b - hot_blocks] = -1;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < num_open; i += blockDim.x) {
        int b = b_open_first + i;
        vram_slot[b] = b % hot_blocks;
    }
}

__global__ void qpf_prep_qkv_chunk_i8_kernel(
    const uint16_t * __restrict__ qg,
    const uint16_t * __restrict__ k_raw,
    const uint16_t * __restrict__ v_raw,
    const uint16_t * __restrict__ q_norm,
    const uint16_t * __restrict__ k_norm,
    int start_pos,
    int rope_offset,
    const int32_t * __restrict__ d_pos3d,
    const int32_t * __restrict__ d_blk_table,
    int T,
    int hot_blocks,
    float eps,
    float rope_theta,
    uint16_t * __restrict__ q_out,
    uint16_t * __restrict__ gate_out,
    qw_kv_block_i8 * __restrict__ vram_kv,
    qw_kv_block_i8 * __restrict__ host_kv_dev,
    const int32_t * __restrict__ vram_slot
) {
    int bid = blockIdx.x; /* 0..15 = Q heads, 16..17 = KV heads */
    int t = blockIdx.y;
    int tid = threadIdx.x; /* 0..255 */
    if (t >= T) return;

    int pos = start_pos + t;
    int pt, ph, pw;
    if (d_pos3d != NULL) {
        pt = d_pos3d[(size_t)t * 3u + 0u];
        ph = d_pos3d[(size_t)t * 3u + 1u];
        pw = d_pos3d[(size_t)t * 3u + 2u];
    } else {
        pt = ph = pw = pos + rope_offset;
    }
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ float s_red[8];
    __shared__ uint16_t s_vec[256];
    __shared__ float s_rot[256];

    if (qg != NULL && bid < 16) {
        int h = bid;
        const uint16_t *qg_h = qg + (size_t)t * 8192u + (size_t)h * 512u;
        gate_out[(size_t)t * 4096u + (size_t)h * 256u + (size_t)tid] = qg_h[256u + (size_t)tid];

        float vf = qw_bf16_to_f32(qg_h[tid]);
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

        uint16_t *dst = q_out + (size_t)t * 4096u + (size_t)h * 256u;
        if (tid < 32) {
            int rpos = qw_mrope_pick(tid, pt, ph, pw);
            qpf_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta,
                                     dst + tid, dst + tid + 32);
        } else if (tid >= 64) {
            dst[tid] = s_vec[tid];
        }
    } else {
        int kvh = (qg != NULL) ? (bid - 16) : bid; /* 0..1 */
        int b = pos >> 2;
        int off = pos & 3;
        int pb = (d_blk_table != NULL) ? d_blk_table[b] : b;
        int slot = vram_slot[pb];
        int write_vram = (vram_kv != NULL && slot >= 0 && slot < hot_blocks);

        /* V: per-(token, head) symmetric INT8 */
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
            host_kv_dev[pb].v[off][kvh][tid] = vq;
            if (tid == 0) host_kv_dev[pb].v_scale[off][kvh] = s_red[0];
        }
        __syncthreads();

        /* K: k_norm + RoPE + per-(token, head) symmetric INT8 */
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
            int rpos = qw_mrope_pick(tid, pt, ph, pw);
            qpf_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta, &r0, &r1);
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
            host_kv_dev[pb].k[off][kvh][tid] = kq;
            if (tid == 0) host_kv_dev[pb].k_scale[off][kvh] = s_red[0];
        }
    }
}

/* ======================= INTERNAL LAUNCH HELPER ======================= */

cudaError_t qw_qpf_launch_prep_iq_and_pool(
    const uint16_t *idx_qk, const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    int start_pos, int rope_offset, const int32_t *d_pos3d, int32_t *d_tail_pos3d,
    const int32_t *d_blk_table, int T, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s,
    int8_t *iq_q, float *iq_s, cudaStream_t stream
) {
    cudaError_t err;
    dim3 iq_grid(4, T);
    qpf_prep_iq_i8_chunk_kernel<<<iq_grid, 128, 0, stream>>>(
        idx_qk, idx_q_norm, start_pos, rope_offset, d_pos3d, T, eps, rope_theta, iq_q, iq_s);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    int first_closed_b = start_pos >> 2;
    int last_closed_b = ((start_pos + T) >> 2) - 1;
    int num_closed = last_closed_b - first_closed_b + 1;
    if (num_closed > 0) {
        qpf_pool_k_closed_blocks_kernel<<<num_closed, 128, 0, stream>>>(
            idx_qk, idx_k_norm, tail_buf, d_pos3d, d_tail_pos3d, d_blk_table, start_pos, rope_offset, T,
            first_closed_b, num_closed, eps, rope_theta, pooled_k_q, pooled_k_s);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    qpf_update_tail_buf_kernel<<<1, 128, 0, stream>>>(
        idx_qk, d_pos3d, start_pos, rope_offset, T, tail_buf, d_tail_pos3d);
    return cudaGetLastError();
}

/* ======================= C EXPORTS ======================= */

extern "C" cudaError_t qw_qsa_pool_only_chunk_i8_paged_mrope(
    const uint16_t *idx_qk, const uint16_t *idx_k_norm,
    int start_pos, int rope_offset, const int32_t *d_pos3d, int32_t *d_tail_pos3d,
    const int32_t *d_blk_table,
    int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s, cudaStream_t stream
) {
    if (T <= 0 || start_pos < 0 || max_blocks <= 0 || ((start_pos + T) >> 2) > max_blocks) {
        return cudaErrorInvalidValue;
    }
    int first_closed_b = start_pos >> 2;
    int last_closed_b = ((start_pos + T) >> 2) - 1;
    int num_closed = last_closed_b - first_closed_b + 1;
    if (num_closed > 0) {
        qpf_pool_k_closed_blocks_kernel<<<num_closed, 128, 0, stream>>>(
            idx_qk, idx_k_norm, tail_buf, d_pos3d, d_tail_pos3d, d_blk_table, start_pos, rope_offset, T,
            first_closed_b, num_closed, eps, rope_theta, pooled_k_q, pooled_k_s);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    qpf_update_tail_buf_kernel<<<1, 128, 0, stream>>>(
        idx_qk, d_pos3d, start_pos, rope_offset, T, tail_buf, d_tail_pos3d);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_pool_only_chunk_i8_fast_mrope(
    const uint16_t *idx_qk, const uint16_t *idx_k_norm,
    int start_pos, int rope_offset, const int32_t *d_pos3d, int32_t *d_tail_pos3d,
    int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s, cudaStream_t stream
) {
    return qw_qsa_pool_only_chunk_i8_paged_mrope(
        idx_qk, idx_k_norm, start_pos, rope_offset, d_pos3d, d_tail_pos3d, NULL,
        T, max_blocks, eps, rope_theta, tail_buf, pooled_k_q, pooled_k_s, stream);
}

extern "C" cudaError_t qw_qsa_pool_only_chunk_i8_fast(
    const uint16_t *idx_qk, const uint16_t *idx_k_norm,
    int start_pos, int rope_offset, int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s, cudaStream_t stream
) {
    return qw_qsa_pool_only_chunk_i8_paged_mrope(
        idx_qk, idx_k_norm, start_pos, rope_offset, NULL, NULL, NULL,
        T, max_blocks, eps, rope_theta, tail_buf, pooled_k_q, pooled_k_s, stream);
}

extern "C" cudaError_t qw_qsa_prep_kv_chunk_i8_paged_mrope(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *q_norm, const uint16_t *k_norm,
    int start_pos, int rope_offset, const int32_t *d_pos3d,
    const int32_t *d_blk_table,
    int T, int hot_blocks, float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, const int32_t *vram_slot,
    cudaStream_t stream
) {
    if (T <= 0 || start_pos < 0 || hot_blocks <= 0 || vram_slot == NULL) return cudaErrorInvalidValue;
    dim3 grid(qg_interleaved != NULL ? 18 : 2, T);
    qpf_prep_qkv_chunk_i8_kernel<<<grid, 256, 0, stream>>>(
        qg_interleaved, k_raw, v_raw, q_norm, k_norm, start_pos, rope_offset, d_pos3d, d_blk_table,
        T, hot_blocks, eps, rope_theta, q_out, gate_out, vram_kv, host_kv_dev, vram_slot);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_prep_kv_chunk_i8_fast_mrope(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *q_norm, const uint16_t *k_norm,
    int start_pos, int rope_offset, const int32_t *d_pos3d,
    int T, int hot_blocks, float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, int32_t *vram_slot,
    cudaStream_t stream
) {
    if (T <= 0 || start_pos < 0 || hot_blocks <= 0) return cudaErrorInvalidValue;
    int b_open_first = (start_pos + 3) >> 2;
    int b_open_last = (start_pos + T - 1) >> 2;
    int num_open = b_open_last - b_open_first + 1;

    /* If chunk spans more newly opened blocks than hot_blocks, fall back to sequential naive eviction (1D only). */
    if (num_open > hot_blocks) {
        if (d_pos3d != NULL) return cudaErrorInvalidValue;
        return qw_qsa_prep_kv_chunk_i8_naive_ex(
            qg_interleaved, k_raw, v_raw, q_norm, k_norm, start_pos, rope_offset, T, hot_blocks,
            eps, rope_theta, q_out, gate_out, vram_kv, host_kv_dev, vram_slot, stream);
    }

    if (num_open > 0) {
        qpf_vram_slot_advance_kernel<<<1, 256, 0, stream>>>(b_open_first, num_open, hot_blocks, vram_slot);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    dim3 grid(qg_interleaved != NULL ? 18 : 2, T);
    qpf_prep_qkv_chunk_i8_kernel<<<grid, 256, 0, stream>>>(
        qg_interleaved, k_raw, v_raw, q_norm, k_norm, start_pos, rope_offset, d_pos3d, NULL,
        T, hot_blocks, eps, rope_theta, q_out, gate_out, vram_kv, host_kv_dev, vram_slot);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_prep_kv_chunk_i8_fast_ex(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *q_norm, const uint16_t *k_norm,
    int start_pos, int rope_offset, int T, int hot_blocks, float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, int32_t *vram_slot,
    cudaStream_t stream
) {
    return qw_qsa_prep_kv_chunk_i8_fast_mrope(
        qg_interleaved, k_raw, v_raw, q_norm, k_norm, start_pos, rope_offset, NULL, T, hot_blocks,
        eps, rope_theta, q_out, gate_out, vram_kv, host_kv_dev, vram_slot, stream);
}

extern "C" cudaError_t qw_qsa_prep_kv_chunk_i8_fast(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *q_norm, const uint16_t *k_norm,
    int start_pos, int T, int hot_blocks, float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, int32_t *vram_slot,
    cudaStream_t stream
) {
    return qw_qsa_prep_kv_chunk_i8_fast_ex(
        qg_interleaved, k_raw, v_raw, q_norm, k_norm, start_pos, 0, T, hot_blocks, eps, rope_theta,
        q_out, gate_out, vram_kv, host_kv_dev, vram_slot, stream);
}
