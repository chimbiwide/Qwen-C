#include "qsa_internal.cuh"

/* ======================= FAST CUDA-GRAPH-SAFE STAGE 5 QSA PREP ======================= */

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
            qw_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta,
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
            qw_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta, &r0, &r1);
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
            qw_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta,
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
                ? qw_mrope_pick(tid, d_tail_pos3d[0], d_tail_pos3d[1], d_tail_pos3d[2])
                : (rpos - 3);
            qw_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, p_pool, rope_theta, &r0, &r1);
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
            pooled_k_q[(size_t)(pos >> 2) * 128u + (size_t)tid] = qw_quant_i8_scalar(v, s_red[1]);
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
            qw_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta,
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
                    int8_t vq = qw_quant_i8_scalar(vf, s_red[1]);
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
                        qw_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta, &r0, &r1);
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
        int8_t vq = qw_quant_i8_scalar(vf, s_red[1]);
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
            qw_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta, &r0, &r1);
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
            qw_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta,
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
                    ? qw_mrope_pick(tid, s_tp3[0], s_tp3[1], s_tp3[2])
                    : (rpos - 3);
                qw_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, p_pool, rope_theta, &r0, &r1);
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
                pooled_k_q[(size_t)(pos >> 2) * 128u + (size_t)tid] = qw_quant_i8_scalar(v, s_red[1]);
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

/* ======================= C EXPORTS ======================= */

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
