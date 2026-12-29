#include "batch_internal.cuh"
#include "mtp_fast.h"

/* ======================= BATCHED SPECULATIVE TRUNK KERNELS (M <= 8) ======================= */

__global__ void bd_spec_ple_gate_kernel(
    const uint16_t * __restrict__ key_normed,
    const uint16_t * __restrict__ query_normed,
    const uint16_t * __restrict__ val,
    uint16_t * __restrict__ gated_out
) {
    int s = blockIdx.x; /* 0..3 */
    int m = blockIdx.y; /* 0..M-1 */
    int tid = threadIdx.x; /* 0..255 */
    if (s >= 4) return;

    uint4 kv = ((const uint4 *)(key_normed + (size_t)m * 8192u + (size_t)s * 2048u))[tid];
    uint4 qv = ((const uint4 *)(query_normed + (size_t)m * 8192u + (size_t)s * 2048u))[tid];
    float dot = 0.0f;
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_lo(kv.x) * qw_bf16_lo(qv.x)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_hi(kv.x) * qw_bf16_hi(qv.x)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_lo(kv.y) * qw_bf16_lo(qv.y)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_hi(kv.y) * qw_bf16_hi(qv.y)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_lo(kv.z) * qw_bf16_lo(qv.z)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_hi(kv.z) * qw_bf16_hi(qv.z)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_lo(kv.w) * qw_bf16_lo(qv.w)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_hi(kv.w) * qw_bf16_hi(qv.w)));

    __shared__ float smem[8];
    int lane = tid & 31, warp = tid >> 5;
    dot = warp_sum_f32(dot);
    if (lane == 0) smem[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
            uint16_t db = qw_f32_to_bf16(tot);
            uint16_t gb = qw_f32_to_bf16(qw_bf16_to_f32(db) * rsqrtf(2048.0f));
            float gf = qw_bf16_to_f32(gb);
            float sign = (gf > 0.0f) ? 1.0f : ((gf < 0.0f) ? -1.0f : 0.0f);
            uint16_t mb = qw_f32_to_bf16(sqrtf(fmaxf(fabsf(gf), 1e-6f)));
            uint16_t sb = qw_f32_to_bf16(qw_bf16_to_f32(mb) * sign);
            smem[0] = qw_bf16_to_f32(bf16_sigmoid(sb));
        }
    }
    __syncthreads();
    float sig = smem[0];
    uint4 vv = ((const uint4 *)(val + (size_t)m * 2048u))[tid];
    uint4 gv;
    gv.x = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.x)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.x)));
    gv.y = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.y)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.y)));
    gv.z = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.z)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.z)));
    gv.w = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.w)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.w)));
    ((uint4 *)(gated_out + (size_t)m * 8192u + (size_t)s * 2048u))[tid] = gv;
}

__global__ void bd_spec_ple_dilated_conv_add_kernel(
    const uint16_t * __restrict__ gated,
    const uint16_t * __restrict__ gated_normed,
    const uint16_t * __restrict__ conv_w,
    bd_ptr4_u16 conv_slots,
    const qw_batch_spec_desc * __restrict__ d_desc,
    uint16_t * __restrict__ spec_norm_conv,
    uint16_t * __restrict__ res_hc
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y; /* 0..3 */
    if (c >= 8192 || b >= d_desc->n_seqs) return;

    int slot = d_desc->seq_slot[b];
    int m0 = d_desc->seq_m0[b];
    int nt = d_desc->seq_n_toks[b];
    uint16_t *st = conv_slots.p[slot] + (size_t)c * 9u;
    uint2 wv = ((const uint2 *)conv_w)[c];
    float w0 = qw_bf16_lo(wv.x), w1 = qw_bf16_hi(wv.x);
    float w2 = qw_bf16_lo(wv.y), w3 = qw_bf16_hi(wv.y);

    uint16_t s[9];
    #pragma unroll
    for (int j = 0; j < 9; j++) s[j] = st[j];

    for (int step = 0; step < nt; step++) {
        size_t off = (size_t)(m0 + step) * 8192u + (size_t)c;
        uint16_t cur = gated_normed[off];

        float acc = w0 * qw_bf16_to_f32(s[0]);
        acc = fmaf(w1, qw_bf16_to_f32(s[3]), acc);
        acc = fmaf(w2, qw_bf16_to_f32(s[6]), acc);
        acc = fmaf(w3, qw_bf16_to_f32(cur), acc);

        #pragma unroll
        for (int j = 0; j < 8; j++) s[j] = s[j + 1];
        s[8] = cur;

        if (step == 0) {
            #pragma unroll
            for (int j = 0; j < 9; j++) st[j] = s[j];
        } else if (spec_norm_conv != NULL) {
            spec_norm_conv[(size_t)b * 8192u + (size_t)c] = cur;
        }

        uint16_t conv_act = bf16_silu(qw_f32_to_bf16(acc));
        uint16_t out_v = qw_f32_to_bf16(qw_bf16_to_f32(gated[off]) + qw_bf16_to_f32(conv_act));
        res_hc[off] = qw_f32_to_bf16(qw_bf16_to_f32(res_hc[off]) + qw_bf16_to_f32(out_v));
    }
}

__global__ void bd_spec_gdn_conv1d_step_kernel(
    const uint16_t * __restrict__ qkv_in,
    const uint16_t * __restrict__ conv_w,
    bd_ptr4_u16 conv_slots,
    const qw_batch_spec_desc * __restrict__ d_desc,
    uint16_t * __restrict__ qkv_out,
    uint16_t * __restrict__ spec_qkv_in
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y; /* 0..3 */
    if (c >= 8192 || b >= d_desc->n_seqs) return;

    int slot = d_desc->seq_slot[b];
    int m0 = d_desc->seq_m0[b];
    int nt = d_desc->seq_n_toks[b];
    uint16_t *st = conv_slots.p[slot] + (size_t)c * 3u;
    uint2 wv = ((const uint2 *)conv_w)[c];
    float w0 = qw_bf16_lo(wv.x), w1 = qw_bf16_hi(wv.x);
    float w2 = qw_bf16_lo(wv.y), w3 = qw_bf16_hi(wv.y);
    uint16_t s0 = st[0], s1 = st[1], s2 = st[2];

    for (int step = 0; step < nt; step++) {
        size_t off = (size_t)(m0 + step) * 8192u + (size_t)c;
        uint16_t x = qkv_in[off];

        float acc = w0 * qw_bf16_to_f32(s0);
        acc = fmaf(w1, qw_bf16_to_f32(s1), acc);
        acc = fmaf(w2, qw_bf16_to_f32(s2), acc);
        acc = fmaf(w3, qw_bf16_to_f32(x), acc);

        s0 = s1;
        s1 = s2;
        s2 = x;
        if (step == 0) {
            st[0] = s0;
            st[1] = s1;
            st[2] = s2;
        } else if (spec_qkv_in != NULL) {
            spec_qkv_in[(size_t)b * 8192u + (size_t)c] = x;
        }
        qkv_out[off] = bf16_silu(qw_f32_to_bf16(acc));
    }
}

/*
 * Paired 0-ULP multi-seq GDN recurrent verify kernel:
 *   Reads S[32,128,128] ONCE per sequence, updates S in-place to post-m0 (always accepted),
 *   evaluates m1 (if seq_n_toks[b]==2) in registers with 0 extra HBM reads of S, and saves
 *   m1's compact inputs into spec_*[b] for Phase-D commit. 0 register spills!
 */
__global__ void bd_spec_gdn_recurrent_step_kernel(
    const uint16_t * __restrict__ qkv_conv_all,
    const uint16_t * __restrict__ b_all,
    const uint16_t * __restrict__ a_all,
    const uint16_t * __restrict__ a_log,
    const uint16_t * __restrict__ dt_bias,
    bd_ptr4_f32 state_slots,
    const qw_batch_spec_desc * __restrict__ d_desc,
    uint16_t * __restrict__ core_out_all,
    uint16_t * __restrict__ spec_qkv_conv,
    uint16_t * __restrict__ spec_a,
    uint16_t * __restrict__ spec_b
) {
    int tile = blockIdx.x;  /* 0..7 -> 16 vd cols */
    int vh = blockIdx.y;    /* 0..31 */
    int b_seq = blockIdx.z; /* 0..3 */
    if (b_seq >= d_desc->n_seqs) return;

    int tid = threadIdx.x;  /* 0..127 */
    int warp = tid >> 5;
    int lane = tid & 31;
    int kh = vh >> 1;

    int slot = d_desc->seq_slot[b_seq];
    int m0 = d_desc->seq_m0[b_seq];
    int nt = d_desc->seq_n_toks[b_seq];
    float *state = state_slots.p[slot];

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_red[8][16];
    __shared__ float s_delta[16];
    __shared__ float s_decay;
    __shared__ float s_beta;

    int vd_off = tid & 15;
    int kd_grp = tid >> 4; /* 0..7 */
    int vd = tile * 16 + vd_off;
    float *S = state + (size_t)vh * (128u * 128u) + (size_t)vd;

    float r_s[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int kd = kd_grp + i * 8;
        r_s[i] = S[(size_t)kd * 128u];
    }

    for (int step = 0; step < nt; step++) {
        int m = m0 + step;
        const uint16_t *qkv_conv = qkv_conv_all + (size_t)m * 8192u;
        const uint16_t *b_ptr = b_all + (size_t)m * 32u;
        const uint16_t *a_ptr = a_all + (size_t)m * 32u;
        uint16_t *core_out = core_out_all + (size_t)m * 4096u;

        const uint16_t *q_src = qkv_conv + (size_t)kh * 128u;
        const uint16_t *k_src = qkv_conv + 2048u + (size_t)kh * 128u;
        const uint16_t *v_src = qkv_conv + 4096u + (size_t)vh * 128u;

        uint16_t q_u16 = q_src[tid];
        uint16_t k_u16 = k_src[tid];

        if (step == 1 && tile == 0 && spec_qkv_conv != NULL) {
            uint16_t *dst_qkv = spec_qkv_conv + (size_t)b_seq * 8192u;
            dst_qkv[4096u + (size_t)vh * 128u + (size_t)tid] = v_src[tid];
            if ((vh & 1) == 0) {
                dst_qkv[(size_t)kh * 128u + (size_t)tid] = q_u16;
                dst_qkv[2048u + (size_t)kh * 128u + (size_t)tid] = k_u16;
            }
            if (tid == 0) {
                spec_a[(size_t)b_seq * 32u + (size_t)vh] = a_ptr[vh];
                spec_b[(size_t)b_seq * 32u + (size_t)vh] = b_ptr[vh];
            }
        }

        float qv = qw_bf16_to_f32(q_u16);
        float kv = qw_bf16_to_f32(k_u16);
        float q1 = __shfl_down_sync(0xFFFFFFFFu, qv, 16);
        float k1 = __shfl_down_sync(0xFFFFFFFFu, kv, 16);
        float qsq = fmaf(q1, q1, qv * qv);
        float ksq = fmaf(k1, k1, kv * kv);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            qsq += __shfl_down_sync(0xFFFFFFFFu, qsq, off, 16);
            ksq += __shfl_down_sync(0xFFFFFFFFu, ksq, off, 16);
        }
        if (lane == 0) {
            s_red_q[warp] = qsq;
            s_red_k[warp] = ksq;
        }
        __syncthreads();

        if (tid == 0) {
            float q_tot = s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3];
            float k_tot = s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3];
            s_red_q[0] = rsqrtf(q_tot + 1e-6f) * rsqrtf(128.0f);
            s_red_k[0] = rsqrtf(k_tot + 1e-6f);

            s_beta = qw_bf16_to_f32(bf16_sigmoid(b_ptr[vh]));
            float a_plus_dt = qw_bf16_to_f32(a_ptr[vh]) + qw_bf16_to_f32(dt_bias[vh]);
            float sp = (a_plus_dt > 20.0f) ? a_plus_dt : log1pf(expf(a_plus_dt));
            float g = -expf(qw_bf16_to_f32(a_log[vh])) * sp;
            s_decay = expf(g);
        }
        __syncthreads();

        s_q[tid] = qv * s_red_q[0];
        s_k[tid] = kv * s_red_k[0];
        __syncthreads();

        float decay = s_decay;
        float beta = s_beta;
        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int kd = kd_grp + i * 8;
            float sv = r_s[i] * decay;
            r_s[i] = sv;
            kv_part = fmaf(sv, s_k[kd], kv_part);
        }
        s_red[kd_grp][vd_off] = kv_part;
        __syncthreads();

        if (kd_grp == 0) {
            float kv_mem = s_red[0][vd_off] + s_red[1][vd_off] + s_red[2][vd_off] + s_red[3][vd_off]
                         + s_red[4][vd_off] + s_red[5][vd_off] + s_red[6][vd_off] + s_red[7][vd_off];
            s_delta[vd_off] = (qw_bf16_to_f32(v_src[vd]) - kv_mem) * beta;
        }
        __syncthreads();

        float delta = s_delta[vd_off];
        float out_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int kd = kd_grp + i * 8;
            float sv = fmaf(s_k[kd], delta, r_s[i]);
            r_s[i] = sv;
            if (step == 0) {
                __stcs(&S[(size_t)kd * 128u], sv);
            }
            out_part = fmaf(sv, s_q[kd], out_part);
        }
        s_red[kd_grp][vd_off] = out_part;
        __syncthreads();

        if (kd_grp == 0) {
            float out_v = s_red[0][vd_off] + s_red[1][vd_off] + s_red[2][vd_off] + s_red[3][vd_off]
                        + s_red[4][vd_off] + s_red[5][vd_off] + s_red[6][vd_off] + s_red[7][vd_off];
            core_out[(size_t)vh * 128u + (size_t)vd] = qw_f32_to_bf16(out_v);
        }
        if (step + 1 < nt) __syncthreads();
    }
}

template <int IS_MTP_KV_ONLY>
__global__ void bd_spec_qsa_prep_all_i8_kernel(
    const uint16_t * __restrict__ qg_all,
    const uint16_t * __restrict__ k_raw_all,
    const uint16_t * __restrict__ v_raw_all,
    const uint16_t * __restrict__ idx_qk_all,
    const uint16_t * __restrict__ q_norm,
    const uint16_t * __restrict__ k_norm,
    const uint16_t * __restrict__ idx_q_norm,
    const uint16_t * __restrict__ idx_k_norm,
    const qw_batch_spec_desc * __restrict__ d_desc,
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
    uint16_t * __restrict__ tail_bak_all,
    int32_t * __restrict__ tp3_bak_all,
    int8_t * __restrict__ pooled_k_q,
    float * __restrict__ pooled_k_s
) {
    int b_seq = blockIdx.y; /* 0..3 */
    if (b_seq >= d_desc->n_seqs) return;

    int base_pos = d_desc->seq_pos[b_seq];
    int nt = d_desc->seq_n_toks[b_seq];
    if (base_pos < 0 || nt <= 0) return;

    int m0 = d_desc->seq_m0[b_seq];
    int seq_slot = d_desc->seq_slot[b_seq];
    int rope_delta = d_desc->seq_rope_delta[b_seq];
    const int32_t *bt = d_desc->seq_blk_table[b_seq];

    int bid = IS_MTP_KV_ONLY ? (blockIdx.x < 2 ? (16 + blockIdx.x) : 22) : blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ float s_red[8];
    __shared__ uint16_t s_vec[256];
    __shared__ float s_rot[256];

    if (!IS_MTP_KV_ONLY && bid < 16) {
        if (qg_all == NULL || q_out_all == NULL || gate_out_all == NULL) return;
        int h = bid;
        for (int step = 0; step < nt; step++) {
            int m = m0 + step;
            int rpos = base_pos + step + rope_delta;
            const uint16_t *qg = qg_all + (size_t)m * 8192u;
            uint16_t *q_out = q_out_all + (size_t)m * 4096u;
            uint16_t *gate_out = gate_out_all + (size_t)m * 4096u;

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
            if (step + 1 < nt) __syncthreads();
        }
    } else if (bid == 16 || bid == 17) {
        int kvh = bid - 16;
        for (int step = 0; step < nt; step++) {
            int m = m0 + step;
            int pos = base_pos + step;
            int rpos = pos + rope_delta;
            int lb = pos >> 2;
            int off = pos & 3;
            int pb = (bt != NULL) ? bt[lb] : lb;
            int slot_v;
            int write_vram;
            if (bt != NULL) {
                slot_v = vram_slot[pb];
                write_vram = (slot_v >= 0);
            } else {
                slot_v = pb % hot_blocks;
                if (kvh == 0 && tid == 0 && off == 0) {
                    if (pb >= hot_blocks) vram_slot[pb - hot_blocks] = -1;
                    vram_slot[pb] = slot_v;
                }
                write_vram = (off == 0) || (vram_slot[pb] == slot_v);
            }

            const uint16_t *k_raw = k_raw_all + (size_t)m * 512u;
            const uint16_t *v_raw = v_raw_all + (size_t)m * 512u;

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
            if (step + 1 < nt) __syncthreads();
        }
    } else if (!IS_MTP_KV_ONLY && bid >= 18 && bid < 22) {
        if (iq_out_all == NULL) return;
        int ih = bid - 18;
        for (int step = 0; step < nt; step++) {
            int m = m0 + step;
            int rpos = base_pos + step + rope_delta;
            const uint16_t *idx_qk = idx_qk_all + (size_t)m * 640u;
            uint16_t *iq_out = iq_out_all + (size_t)m * 512u;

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
            if (step + 1 < nt) __syncthreads();
        }
    } else if (bid == 22) {
        uint16_t *tail_buf = tail_slots.p[seq_slot];
        int32_t *d_tail_pos3d = tp3_slots.p[seq_slot];
        for (int step = 0; step < nt; step++) {
            int m = m0 + step;
            int pos = base_pos + step;
            int rpos = pos + rope_delta;
            const uint16_t *idx_qk = idx_qk_all + (size_t)m * 640u;

            int slot_t = pos & 3;
            if (slot_t == 0 && tid == 0 && d_tail_pos3d != NULL) {
                d_tail_pos3d[0] = rpos;
                d_tail_pos3d[1] = rpos;
                d_tail_pos3d[2] = rpos;
            }
            if (tid < 128) {
                tail_buf[(size_t)slot_t * 128u + (size_t)tid] = idx_qk[512u + (size_t)tid];
            }
            __syncthreads();

            if (slot_t == 3) {
                float mf = 0.0f;
                if (tid < 128) {
                    float avg = 0.25f * (
                        qw_bf16_to_f32(tail_buf[0u * 128u + (size_t)tid]) +
                        qw_bf16_to_f32(tail_buf[1u * 128u + (size_t)tid]) +
                        qw_bf16_to_f32(tail_buf[2u * 128u + (size_t)tid]) +
                        qw_bf16_to_f32(tail_buf[3u * 128u + (size_t)tid])
                    );
                    mf = qw_bf16_to_f32(qw_f32_to_bf16(avg));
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

            if (!IS_MTP_KV_ONLY && step == 0 && nt == 2 && tail_bak_all != NULL) {
                uint16_t *tb = tail_bak_all + (size_t)b_seq * (4u * 128u);
                if (tid < 128) {
                    #pragma unroll
                    for (int s = 0; s < 4; s++) {
                        tb[(size_t)s * 128u + (size_t)tid] = tail_buf[(size_t)s * 128u + (size_t)tid];
                    }
                }
                if (tid < 3 && tp3_bak_all != NULL && d_tail_pos3d != NULL) {
                    tp3_bak_all[(size_t)b_seq * 3u + (size_t)tid] = d_tail_pos3d[tid];
                }
            }
            if (step + 1 < nt) __syncthreads();
        }
    }
}

extern "C" cudaError_t qw_batch_spec_ple_step_i8(
    const uint8_t *ple_fp8, uint16_t *res_hc,
    const int8_t *key_proj_q, const float *key_proj_s,
    const int8_t *value_proj_q, const float *value_proj_s,
    const uint16_t *norm_key, const uint16_t *norm_query,
    const uint16_t *norm_conv, const uint16_t *conv1d_w,
    uint16_t *const conv_state_slots[QW_BATCH_MAX],
    const qw_batch_spec_desc *d_desc,
    uint16_t *spec_norm_conv,
    uint16_t *buf_emb, uint16_t *buf_key, uint16_t *buf_query,
    uint16_t *buf_val, uint16_t *buf_gated, uint16_t *buf_norm_conv,
    int M, float eps, cudaStream_t stream
) {
    if (M <= 0 || M > QW_BATCH_SPEC_MAX_M || !conv_state_slots || !d_desc) return cudaErrorInvalidValue;
    cudaError_t err;
    err = qw_dequant_fp8_to_bf16_naive(ple_fp8, buf_emb, (size_t)M * 2048u, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemv4_i8_batch_fast(
        key_proj_q, key_proj_s, buf_key, 8192,
        value_proj_q, value_proj_s, buf_val, 2048,
        NULL, NULL, NULL, 0,
        NULL, NULL, NULL, 0,
        buf_emb, M, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_hc_norm_scatter_batch_fast(buf_key, NULL, NULL, norm_key, buf_key, M, 0, eps, stream);
    if (err != cudaSuccess) return err;
    err = qw_hc_norm_scatter_batch_fast(res_hc, NULL, NULL, norm_query, buf_query, M, 0, eps, stream);
    if (err != cudaSuccess) return err;
    dim3 ggrid(4, M);
    bd_spec_ple_gate_kernel<<<ggrid, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_hc_norm_scatter_batch_fast(buf_gated, NULL, NULL, norm_conv, buf_norm_conv, M, 0, eps, stream);
    if (err != cudaSuccess) return err;

    bd_ptr4_u16 cs;
    for (int i = 0; i < QW_BATCH_MAX; i++) cs.p[i] = conv_state_slots[i];
    dim3 cgrid(8192 / 256, QW_BATCH_MAX);
    bd_spec_ple_dilated_conv_add_kernel<<<cgrid, 256, 0, stream>>>(
        buf_gated, buf_norm_conv, conv1d_w, cs, d_desc, spec_norm_conv, res_hc);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_spec_gdn_conv1d_step(
    const uint16_t *qkv_in, const uint16_t *conv_w,
    uint16_t *const conv_state_slots[QW_BATCH_MAX],
    const qw_batch_spec_desc *d_desc,
    uint16_t *qkv_out, uint16_t *spec_qkv_in, cudaStream_t stream
) {
    if (!conv_state_slots || !d_desc) return cudaErrorInvalidValue;
    bd_ptr4_u16 cs;
    for (int i = 0; i < QW_BATCH_MAX; i++) cs.p[i] = conv_state_slots[i];
    dim3 grid(8192 / 256, QW_BATCH_MAX);
    bd_spec_gdn_conv1d_step_kernel<<<grid, 256, 0, stream>>>(
        qkv_in, conv_w, cs, d_desc, qkv_out, spec_qkv_in);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_spec_gdn_recurrent_step(
    const uint16_t *qkv_conv, const uint16_t *b_in, const uint16_t *a_in,
    const uint16_t *a_log, const uint16_t *dt_bias,
    float *const state_slots[QW_BATCH_MAX],
    const qw_batch_spec_desc *d_desc,
    uint16_t *core_out,
    uint16_t *spec_qkv_conv, uint16_t *spec_a, uint16_t *spec_b,
    cudaStream_t stream
) {
    if (!state_slots || !d_desc) return cudaErrorInvalidValue;
    bd_ptr4_f32 ss;
    for (int i = 0; i < QW_BATCH_MAX; i++) ss.p[i] = state_slots[i];
    dim3 grid(8, 32, QW_BATCH_MAX);
    bd_spec_gdn_recurrent_step_kernel<<<grid, 128, 0, stream>>>(
        qkv_conv, b_in, a_in, a_log, dt_bias, ss, d_desc,
        core_out, spec_qkv_conv, spec_a, spec_b);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_spec_qsa_prep_all_i8(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *idx_qk, const uint16_t *q_norm, const uint16_t *k_norm,
    const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    const qw_batch_spec_desc *d_desc, int is_mtp_kv_only, int hot_blocks,
    float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, int32_t *vram_slot,
    uint16_t *iq_out,
    uint16_t *const tail_buf_slots[QW_BATCH_MAX],
    int32_t *const tail_pos3d_slots[QW_BATCH_MAX],
    uint16_t *tail_bak_layer, int32_t *tp3_bak_layer,
    int8_t *pooled_k_q, float *pooled_k_s,
    cudaStream_t stream
) {
    if (!d_desc || !tail_buf_slots || hot_blocks <= 0) return cudaErrorInvalidValue;
    bd_ptr4_u16 ts;
    bd_ptr4_i32 tp3;
    for (int i = 0; i < QW_BATCH_MAX; i++) {
        ts.p[i] = tail_buf_slots[i];
        tp3.p[i] = tail_pos3d_slots ? tail_pos3d_slots[i] : NULL;
    }
    if (is_mtp_kv_only) {
        dim3 grid(3, QW_BATCH_MAX);
        bd_spec_qsa_prep_all_i8_kernel<1><<<grid, 256, 0, stream>>>(
            NULL, k_raw, v_raw, idx_qk, NULL, k_norm, NULL, idx_k_norm,
            d_desc, hot_blocks, eps, rope_theta, NULL, NULL,
            vram_kv, host_kv_dev, vram_slot, NULL, ts, tp3, NULL, NULL, pooled_k_q, pooled_k_s);
    } else {
        dim3 grid(23, QW_BATCH_MAX);
        bd_spec_qsa_prep_all_i8_kernel<0><<<grid, 256, 0, stream>>>(
            qg_interleaved, k_raw, v_raw, idx_qk, q_norm, k_norm, idx_q_norm, idx_k_norm,
            d_desc, hot_blocks, eps, rope_theta, q_out, gate_out,
            vram_kv, host_kv_dev, vram_slot, iq_out, ts, tp3, tail_bak_layer, tp3_bak_layer,
            pooled_k_q, pooled_k_s);
    }
    return cudaGetLastError();
}
