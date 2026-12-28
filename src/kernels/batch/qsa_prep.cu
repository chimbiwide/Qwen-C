#include "batch_internal.cuh"

/* ======================= 5. BATCHED MULTI-SEQ PAGED-KV QSA ======================= */

template <int IS_MTP_KV_ONLY>
__global__ void bd_qsa_prep_all_i8_kernel(
    const uint16_t * __restrict__ qg_all,
    const uint16_t * __restrict__ k_raw_all,
    const uint16_t * __restrict__ v_raw_all,
    const uint16_t * __restrict__ idx_qk_all,
    const uint16_t * __restrict__ q_norm,
    const uint16_t * __restrict__ k_norm,
    const uint16_t * __restrict__ idx_q_norm,
    const uint16_t * __restrict__ idx_k_norm,
    const qw_batch_step_desc * __restrict__ d_desc,
    int hot_blocks,
    float eps,
    float rope_theta,
    uint16_t * __restrict__ q_out_all,
    uint16_t * __restrict__ gate_out_all,
    qw_kv_block_i8 * __restrict__ vram_kv,
    qw_kv_block_i8 * __restrict__ host_kv_dev,
    int32_t * __restrict__ vram_slot,
    uint16_t * __restrict__ iq_out_all,
    bd_ptr4_u16 tail_slots,
    bd_ptr4_i32 tp3_slots,
    int8_t * __restrict__ pooled_k_q,
    float * __restrict__ pooled_k_s
) {
    int b_seq = blockIdx.y;
    int pos = IS_MTP_KV_ONLY ? d_desc->mtp_pos[b_seq] : d_desc->pos[b_seq];
    if (pos < 0) return;

    int bid = IS_MTP_KV_ONLY ? (blockIdx.x < 2 ? (16 + blockIdx.x) : 22) : blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    int lane = tid & 31;
    int warp = tid >> 5;
    int seq_slot = d_desc->seq_slot[b_seq];
    int rope_offset = IS_MTP_KV_ONLY ? 1 : 0;
    int rpos = pos + d_desc->rope_delta[b_seq] + rope_offset;
    const int32_t *bt = d_desc->blk_table[b_seq];

    __shared__ float s_red[8];
    __shared__ uint16_t s_vec[256];
    __shared__ float s_rot[256];

    if (!IS_MTP_KV_ONLY && bid < 16) {
        if (qg_all == NULL || q_out_all == NULL || gate_out_all == NULL) return;
        int h = bid;
        const uint16_t *qg = qg_all + (size_t)b_seq * 8192u;
        uint16_t *q_out = q_out_all + (size_t)b_seq * 4096u;
        uint16_t *gate_out = gate_out_all + (size_t)b_seq * 4096u;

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
    } else if (bid == 16 || bid == 17) {
        int kvh = bid - 16;
        int lb = pos >> 2;
        int off = pos & 3;
        int pb = (bt != NULL) ? bt[lb] : lb;
        int slot_v;
        int write_vram;
        if (bt != NULL) {
            /* Paged mode: host pre-assigned vram_slot[pb] (>= 0 hot, -1 cold); GPU never mutates vram_slot. */
            slot_v = vram_slot[pb];
            write_vram = (slot_v >= 0);
        } else {
            /* Identity mode: exact Stage 5 ring-buffer slot rule. */
            slot_v = pb % hot_blocks;
            if (kvh == 0 && tid == 0 && off == 0) {
                if (pb >= hot_blocks) vram_slot[pb - hot_blocks] = -1;
                vram_slot[pb] = slot_v;
            }
            write_vram = (off == 0) || (vram_slot[pb] == slot_v);
        }

        const uint16_t *k_raw = k_raw_all + (size_t)b_seq * 512u;
        const uint16_t *v_raw = v_raw_all + (size_t)b_seq * 512u;

        /* V: symmetric per-(token, head) INT8 */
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
            vram_kv[slot_v].v[off][kvh][tid] = vq;
            if (tid == 0) vram_kv[slot_v].v_scale[off][kvh] = s_red[0];
        }
        if (host_kv_dev != NULL) {
            host_kv_dev[pb].v[off][kvh][tid] = vq;
            if (tid == 0) host_kv_dev[pb].v_scale[off][kvh] = s_red[0];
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
            vram_kv[slot_v].k[off][kvh][tid] = kq;
            if (tid == 0) vram_kv[slot_v].k_scale[off][kvh] = s_red[0];
        }
        if (host_kv_dev != NULL) {
            host_kv_dev[pb].k[off][kvh][tid] = kq;
            if (tid == 0) host_kv_dev[pb].k_scale[off][kvh] = s_red[0];
        }
    } else if (!IS_MTP_KV_ONLY && bid >= 18 && bid < 22) {
        if (iq_out_all == NULL) return;
        int ih = bid - 18;
        const uint16_t *idx_qk = idx_qk_all + (size_t)b_seq * 640u;
        uint16_t *iq_out = iq_out_all + (size_t)b_seq * 512u;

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
        uint16_t *tail_buf = tail_slots.p[seq_slot];
        int32_t *d_tail_pos3d = tp3_slots.p[seq_slot];
        const uint16_t *idx_qk = idx_qk_all + (size_t)b_seq * 640u;

        int slot_t = pos & 3;
        if (slot_t == 0 && tid == 0 && d_tail_pos3d != NULL) {
            d_tail_pos3d[0] = rpos;
            d_tail_pos3d[1] = rpos;
            d_tail_pos3d[2] = rpos;
        }
        if (tid < 128) {
            tail_buf[(size_t)slot_t * 128u + (size_t)tid] = idx_qk[512u + (size_t)tid];
        }
        if (slot_t != 3) return;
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
        int lb = pos >> 2;
        int pb = (bt != NULL) ? bt[lb] : lb;
        if (tid == 0) {
            float gm = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
            int ok = (gm >= 1e-35f && isfinite(gm));
            float sc = ok ? (gm * (1.0f / 127.0f)) : 1.0f;
            s_red[0] = sc;
            s_red[1] = ok ? (127.0f / gm) : 0.0f;
            pooled_k_s[pb] = sc;
        }
        __syncthreads();
        if (tid < 128) {
            pooled_k_q[(size_t)pb * 128u + (size_t)tid] = qw_quant_i8_scalar(v, s_red[1]);
        }
    }
}

extern "C" cudaError_t qw_batch_qsa_prep_all_i8(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *idx_qk, const uint16_t *q_norm, const uint16_t *k_norm,
    const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    const qw_batch_step_desc *d_desc, int is_mtp_kv_only, int hot_blocks,
    float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, int32_t *vram_slot,
    uint16_t *iq_out,
    uint16_t *const tail_buf_slots[QW_BATCH_MAX],
    int32_t *const tail_pos3d_slots[QW_BATCH_MAX],
    int8_t *pooled_k_q, float *pooled_k_s,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !d_desc || !tail_buf_slots || hot_blocks <= 0) {
        return cudaErrorInvalidValue;
    }
    bd_ptr4_u16 ts;
    bd_ptr4_i32 tp3;
    for (int i = 0; i < QW_BATCH_MAX; i++) {
        ts.p[i] = tail_buf_slots[i];
        tp3.p[i] = tail_pos3d_slots ? tail_pos3d_slots[i] : NULL;
    }
    if (is_mtp_kv_only) {
        dim3 grid(3, B);
        bd_qsa_prep_all_i8_kernel<1><<<grid, 256, 0, stream>>>(
            NULL, k_raw, v_raw, idx_qk, NULL, k_norm, NULL, idx_k_norm,
            d_desc, hot_blocks, eps, rope_theta, NULL, NULL,
            vram_kv, host_kv_dev, vram_slot, NULL, ts, tp3, pooled_k_q, pooled_k_s);
    } else {
        dim3 grid(23, B);
        bd_qsa_prep_all_i8_kernel<0><<<grid, 256, 0, stream>>>(
            qg_interleaved, k_raw, v_raw, idx_qk, q_norm, k_norm, idx_q_norm, idx_k_norm,
            d_desc, hot_blocks, eps, rope_theta, q_out, gate_out,
            vram_kv, host_kv_dev, vram_slot, iq_out, ts, tp3, pooled_k_q, pooled_k_s);
    }
    return cudaGetLastError();
}
