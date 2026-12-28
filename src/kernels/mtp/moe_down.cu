#include "mtp_internal.cuh"

/*
 * Bank-padded per-token L2-cached MoE NVFP4 down_proj + INT8 shared_down + combine:
 *   grid = (512, B) x 64 threads (4 rows/CTA -> 7 CTAs/SM = 574 CTAs/wave) with 2x expert ILP (slot += 2).
 *   Exact 0-ULP mirror of B=1 dense_i8.cu; overlapping experts + shared_down_q hit automatically in 6 MB L2!
 */
template <int FUSE_SCATTER>
__global__ void moe_down_shared_i8_combine_batch_kernel(
    const uint16_t * __restrict__ exp_act_all,
    const int32_t * __restrict__ top_idx_all,
    const uint16_t * __restrict__ top_w_all,
    const uint8_t * __restrict__ dn_qdata,
    const uint8_t * __restrict__ dn_scales,
    const float * __restrict__ dn_tscale,
    const uint16_t * __restrict__ sh_act_all,
    const int8_t * __restrict__ shared_down_q,
    const float * __restrict__ shared_down_s,
    const uint16_t * __restrict__ sh_scalar_all,
    uint16_t * __restrict__ branch_out_all,
    uint16_t * __restrict__ res_hc_all,
    const uint16_t * __restrict__ inject_all
) {
    __shared__ __align__(16) __half2 s_ea[8][16][20]; /* 10 KB, bank-conflict-free LDS.128 */
    __shared__ __align__(16) float s_sh[32][20];      /* 2.5 KB, bank-conflict-free LDS.128 */
    __shared__ int32_t s_e[8];
    __shared__ float s_w[8];
    __shared__ float s_ts[8];
    __shared__ float s_sh_sig;
    __shared__ float s_inj[4];

    int tid = threadIdx.x; /* 0..63 */
    int warp_id = tid >> 5; /* 0..1 */
    int lane = tid & 31;
    int b = blockIdx.y;
    int g_a = lane >> 2;
    int g_b = g_a + 8;
    int off_ab = (lane & 3) << 2;

    const uint16_t *exp_act = exp_act_all + (size_t)b * 4096u;
    const int32_t *top_idx = top_idx_all + (size_t)b * 8u;
    const uint16_t *top_w = top_w_all + (size_t)b * 8u;
    const uint16_t *sh_act = sh_act_all + (size_t)b * 512u;
    const uint16_t *sh_scalar = sh_scalar_all + (size_t)b;
    uint16_t *branch_out = branch_out_all + (size_t)b * 2048u;

    #pragma unroll
    for (int sub = 0; sub < 4; sub++) {
        int slot = warp_id * 4 + sub;
        const uint4 *ea_slot = ((const uint4 *)exp_act) + (size_t)slot * 64u;
        uint4 va = ea_slot[lane];
        uint4 vb = ea_slot[lane + 32];
        float fa[8] = {
            qw_bf16_lo(va.x), qw_bf16_hi(va.x), qw_bf16_lo(va.y), qw_bf16_hi(va.y),
            qw_bf16_lo(va.z), qw_bf16_hi(va.z), qw_bf16_lo(va.w), qw_bf16_hi(va.w)
        };
        float fb[8] = {
            qw_bf16_lo(vb.x), qw_bf16_hi(vb.x), qw_bf16_lo(vb.y), qw_bf16_hi(vb.y),
            qw_bf16_lo(vb.z), qw_bf16_hi(vb.z), qw_bf16_lo(vb.w), qw_bf16_hi(vb.w)
        };
        float ma = fmaxf(fmaxf(fmaxf(fabsf(fa[0]), fabsf(fa[1])), fmaxf(fabsf(fa[2]), fabsf(fa[3]))),
                         fmaxf(fmaxf(fabsf(fa[4]), fabsf(fa[5])), fmaxf(fabsf(fa[6]), fabsf(fa[7]))));
        float mb = fmaxf(fmaxf(fmaxf(fabsf(fb[0]), fabsf(fb[1])), fmaxf(fabsf(fb[2]), fabsf(fb[3]))),
                         fmaxf(fmaxf(fabsf(fb[4]), fabsf(fb[5])), fmaxf(fabsf(fb[6]), fabsf(fb[7]))));
        float slot_max = warp_max_f32(fmaxf(ma, mb));
        slot_max = __shfl_sync(0xFFFFFFFFu, slot_max, 0);

        int sm_ok = (slot_max >= 1e-35f && isfinite(slot_max));
        float scale_m = sm_ok ? slot_max : 1.0f;
        float inv_m = sm_ok ? (1.0f / slot_max) : 0.0f;

        s_ea[slot][g_a][off_ab + 0] = __floats2half2_rn(fa[0] * inv_m, fa[1] * inv_m);
        s_ea[slot][g_a][off_ab + 1] = __floats2half2_rn(fa[2] * inv_m, fa[3] * inv_m);
        s_ea[slot][g_a][off_ab + 2] = __floats2half2_rn(fa[4] * inv_m, fa[5] * inv_m);
        s_ea[slot][g_a][off_ab + 3] = __floats2half2_rn(fa[6] * inv_m, fa[7] * inv_m);
        s_ea[slot][g_b][off_ab + 0] = __floats2half2_rn(fb[0] * inv_m, fb[1] * inv_m);
        s_ea[slot][g_b][off_ab + 1] = __floats2half2_rn(fb[2] * inv_m, fb[3] * inv_m);
        s_ea[slot][g_b][off_ab + 2] = __floats2half2_rn(fb[4] * inv_m, fb[5] * inv_m);
        s_ea[slot][g_b][off_ab + 3] = __floats2half2_rn(fb[6] * inv_m, fb[7] * inv_m);

        if (lane == 0) {
            int32_t e = top_idx[slot];
            s_e[slot] = e;
            s_w[slot] = qw_bf16_to_f32(top_w[slot]);
            s_ts[slot] = dn_tscale[e] * scale_m;
        }
    }
    {
        uint4 v = ((const uint4 *)sh_act)[tid];
        int g_s = tid >> 1;
        int off_s = (tid & 1) << 3;
        s_sh[g_s][off_s + 0] = qw_bf16_lo(v.x); s_sh[g_s][off_s + 1] = qw_bf16_hi(v.x);
        s_sh[g_s][off_s + 2] = qw_bf16_lo(v.y); s_sh[g_s][off_s + 3] = qw_bf16_hi(v.y);
        s_sh[g_s][off_s + 4] = qw_bf16_lo(v.z); s_sh[g_s][off_s + 5] = qw_bf16_hi(v.z);
        s_sh[g_s][off_s + 6] = qw_bf16_lo(v.w); s_sh[g_s][off_s + 7] = qw_bf16_hi(v.w);
    }
    if (tid == 0) {
        s_sh_sig = f32_sigmoid(qw_bf16_to_f32(sh_scalar[0]));
    }
    if (FUSE_SCATTER && tid < 4) {
        s_inj[tid] = qw_bf16_to_f32(inject_all[(size_t)b * 4u + (size_t)tid]);
    }
    __syncthreads();

    int hw = tid >> 4;
    int hl = tid & 15;
    uint32_t hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    int row = blockIdx.x * 4 + hw;
    if (row >= 2048) return;

    float routed_sum = 0.0f;
    #pragma unroll
    for (int slot = 0; slot < 8; slot += 2) {
        int e0 = s_e[slot], e1 = s_e[slot + 1];
        const uint4 *dq0 = (const uint4 *)(dn_qdata + (size_t)e0 * (2048u * 256u) + (size_t)row * 256u);
        const uint16_t *ds0 = (const uint16_t *)(dn_scales + (size_t)e0 * (2048u * 32u) + (size_t)row * 32u);
        const uint4 *dq1 = (const uint4 *)(dn_qdata + (size_t)e1 * (2048u * 256u) + (size_t)row * 256u);
        const uint16_t *ds1 = (const uint16_t *)(dn_scales + (size_t)e1 * (2048u * 32u) + (size_t)row * 32u);

        uint4 q4_0 = __ldcs(dq0 + hl);
        uint16_t sc2_0 = __ldcs(ds0 + hl);
        uint4 q4_1 = __ldcs(dq1 + hl);
        uint16_t sc2_1 = __ldcs(ds1 + hl);

        float s0a = qw_fp8_e4m3_fast((uint8_t)(sc2_0 & 0xFFu)) * s_ts[slot];
        float s0b = qw_fp8_e4m3_fast((uint8_t)(sc2_0 >> 8)) * s_ts[slot];
        const __half2 *xh0 = s_ea[slot][hl];
        float part0 = qw_dot16_nvfp4_prmt_h2_a16(q4_0.x, q4_0.y, xh0) * s0a
                    + qw_dot16_nvfp4_prmt_h2_a16(q4_0.z, q4_0.w, xh0 + 8) * s0b;

        float s1a = qw_fp8_e4m3_fast((uint8_t)(sc2_1 & 0xFFu)) * s_ts[slot + 1];
        float s1b = qw_fp8_e4m3_fast((uint8_t)(sc2_1 >> 8)) * s_ts[slot + 1];
        const __half2 *xh1 = s_ea[slot + 1][hl];
        float part1 = qw_dot16_nvfp4_prmt_h2_a16(q4_1.x, q4_1.y, xh1) * s1a
                    + qw_dot16_nvfp4_prmt_h2_a16(q4_1.z, q4_1.w, xh1 + 8) * s1b;

        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            part0 += __shfl_down_sync(hmask, part0, off, 16);
            part1 += __shfl_down_sync(hmask, part1, off, 16);
        }
        if (hl == 0) {
            float eb0 = qw_bf16_to_f32(qw_f32_to_bf16(part0));
            routed_sum = fmaf(eb0, s_w[slot], routed_sum);
            float eb1 = qw_bf16_to_f32(qw_f32_to_bf16(part1));
            routed_sum = fmaf(eb1, s_w[slot + 1], routed_sum);
        }
    }

    const uint4 *sd = (const uint4 *)(shared_down_q + (size_t)row * 512u);
    uint4 sq0 = __ldcs(sd + hl);
    uint4 sq1 = __ldcs(sd + hl + 16);
    float sh_part = qw_dot16_i8_smem(sq0, s_sh[hl])
                  + qw_dot16_i8_smem(sq1, s_sh[hl + 16]);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sh_part += __shfl_down_sync(hmask, sh_part, off, 16);
    }

    if (hl == 0) {
        float routed_b = qw_bf16_to_f32(qw_f32_to_bf16(routed_sum));
        float sh_b = qw_bf16_to_f32(qw_f32_to_bf16(sh_part * shared_down_s[row]));
        uint16_t bv = qw_f32_to_bf16(routed_b + s_sh_sig * sh_b);
        if (FUSE_SCATTER) {
            float bvf = qw_bf16_to_f32(bv);
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                size_t roff = (size_t)b * 8192u + (size_t)s * 2048u + (size_t)row;
                uint16_t prod = qw_f32_to_bf16(bvf * s_inj[s]);
                res_hc_all[roff] = qw_f32_to_bf16(qw_bf16_to_f32(res_hc_all[roff]) + qw_bf16_to_f32(prod));
            }
        } else {
            branch_out[row] = bv;
        }
    }
}

__device__ __forceinline__ void mtp_moe_down_apply_expert_w32(
    uint2 q2, uint8_t sc_code, uint32_t info,
    const uint4 * __restrict__ s_ea,
    const float * __restrict__ s_ts,
    uint16_t * __restrict__ s_eb_row,
    int lane
) {
    __half2 w0, w1, w2, w3, w4, w5, w6, w7;
    qw_decode_fp4x16_h2(q2.x, q2.y, w0, w1, w2, w3, w4, w5, w6, w7);
    float s_f = qw_fp8_e4m3_fast(sc_code);
    float s_f1 = __shfl_down_sync(0xFFFFFFFFu, s_f, 1);
    uint32_t m = info & 0xFFu;
    while (m) {
        int b = __ffs(m) - 1;
        m &= m - 1u;
        int slot = (int)((info >> (8 + 3 * b)) & 7u);
        int bs = b * 8 + slot;
        float d0 = qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7,
                                       s_ea[bs * 64 + lane], s_ea[bs * 64 + 32 + lane]);
        float d1 = __shfl_down_sync(0xFFFFFFFFu, d0, 1);
        float ts = s_ts[bs];
        /* 0-ULP exact FMUL+FFMA matching B=1 dense_i8.cu (dot0 * s0a + dot1 * s0b) + off=8,4,2,1! */
        float part = fmaf(d1, s_f1 * ts, d0 * (s_f * ts));
        part += __shfl_down_sync(0xFFFFFFFFu, part, 16);
        part += __shfl_down_sync(0xFFFFFFFFu, part, 8);
        part += __shfl_down_sync(0xFFFFFFFFu, part, 4);
        part += __shfl_down_sync(0xFFFFFFFFu, part, 2);
        if (lane == 0) s_eb_row[bs] = qw_f32_to_bf16(part);
    }
}

/*
 * Wave 2: 32-lane-per-row + 4x-expert-ILP dedup NVFP4 down_proj + single-read INT8 shared_down (B in 2..8):
 *   - 25 active warps/SM (800 active threads/SM) across ALL B=2..8 (2x occupancy vs 16-lane!).
 *   - 4x expert ILP (4 uint2 + 4 uint8_t loads in flight per warp = 100 expert rows/SM!).
 *   - Single uint4 shared_down_q load per lane, 0 bank conflicts on s_ea[B*8][2][32] & s_sh[B][2][32].
 *   - Optional fused 0-ULP HC scatter-add epilogue (FUSE_SCATTER=1) eliminates 40 MLP hc_norm_scatter launches/step!
 */
template <int B, int BLOCK_THREADS, int FUSE_SCATTER>
__global__ void moe_down_shared_i8_combine_dedup_kernel(
    const uint16_t * __restrict__ exp_act_all,
    const int32_t * __restrict__ top_idx_all,
    const uint16_t * __restrict__ top_w_all,
    const uint8_t * __restrict__ dn_qdata,
    const uint8_t * __restrict__ dn_scales,
    const float * __restrict__ dn_tscale,
    const uint16_t * __restrict__ sh_act_all,
    const int8_t * __restrict__ shared_down_q,
    const float * __restrict__ shared_down_s,
    const uint16_t * __restrict__ sh_scalar_all,
    uint16_t * __restrict__ branch_out_all,
    uint16_t * __restrict__ res_hc_all,
    const uint16_t * __restrict__ inject_all
) {
    enum { NUM_WARPS = BLOCK_THREADS >> 5 };
    extern __shared__ uint4 s_dyn[];
    uint4 *s_ea = s_dyn;                       /* [B*8][2][32] uint4 = B * 8 KB */
    uint4 *s_sh = s_dyn + (B * 8 * 64);        /* [B][2][32] uint4 = B * 1 KB */

    __shared__ union {
        uint32_t exp_info[256];
        uint16_t eb[NUM_WARPS][B * 8];
    } s_u;
    __shared__ int32_t s_u_exp[B * 8];
    __shared__ uint32_t s_u_info[B * 8];
    __shared__ int s_num_u;
    __shared__ float s_w[B * 8];
    __shared__ float s_ts[B * 8];
    __shared__ float s_sh_sig[B];
    __shared__ float s_inj[B][4];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    /* Phase 1: Deduplicate top_idx_all[B*8] into ascending unique expert list s_u_exp[0..U-1]. */
    for (int i = tid; i < 256; i += BLOCK_THREADS) {
        s_u.exp_info[i] = 0u;
    }
    __syncthreads();

    if (tid < B * 8) {
        int b = tid >> 3;
        int slot = tid & 7;
        int32_t e = top_idx_all[tid];
        atomicOr(&s_u.exp_info[e], (1u << b) | ((uint32_t)slot << (8 + 3 * b)));
        s_w[tid] = qw_bf16_to_f32(top_w_all[tid]);
    }
    if (tid < B) {
        s_sh_sig[tid] = f32_sigmoid(qw_bf16_to_f32(sh_scalar_all[tid]));
    }
    if (FUSE_SCATTER && tid < B * 4) {
        s_inj[tid >> 2][tid & 3] = qw_bf16_to_f32(inject_all[tid]);
    }
    __syncthreads();

    if (warp_id == 0) {
        int u_cnt = 0;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int e = g * 32 + lane;
            uint32_t info = s_u.exp_info[e];
            uint32_t m = __ballot_sync(0xFFFFFFFFu, info != 0u);
            if (info != 0u) {
                int pos = u_cnt + __popc(m & ((1u << lane) - 1u));
                s_u_exp[pos] = e;
                s_u_info[pos] = info;
            }
            u_cnt += __popc(m);
        }
        if (lane == 0) s_num_u = u_cnt;
    }

    /* Phase 2: Cooperatively load & normalize exp_act[B*8, 512] into bank-conflict-free s_ea[B*8][2][32]. */
    int g_a = lane >> 1;      /* 0..15 */
    int g_b = g_a + 16;       /* 16..31 */
    int half_off = (lane & 1) * 32;
    for (int bs = warp_id; bs < B * 8; bs += NUM_WARPS) {
        const uint4 *ea_slot = ((const uint4 *)exp_act_all) + (size_t)bs * 64u;
        uint4 va = ea_slot[lane];
        uint4 vb = ea_slot[lane + 32];
        float fa[8] = {
            qw_bf16_lo(va.x), qw_bf16_hi(va.x), qw_bf16_lo(va.y), qw_bf16_hi(va.y),
            qw_bf16_lo(va.z), qw_bf16_hi(va.z), qw_bf16_lo(va.w), qw_bf16_hi(va.w)
        };
        float fb[8] = {
            qw_bf16_lo(vb.x), qw_bf16_hi(vb.x), qw_bf16_lo(vb.y), qw_bf16_hi(vb.y),
            qw_bf16_lo(vb.z), qw_bf16_hi(vb.z), qw_bf16_lo(vb.w), qw_bf16_hi(vb.w)
        };
        float ma = fmaxf(fmaxf(fmaxf(fabsf(fa[0]), fabsf(fa[1])), fmaxf(fabsf(fa[2]), fabsf(fa[3]))),
                         fmaxf(fmaxf(fabsf(fa[4]), fabsf(fa[5])), fmaxf(fabsf(fa[6]), fabsf(fa[7]))));
        float mb = fmaxf(fmaxf(fmaxf(fabsf(fb[0]), fabsf(fb[1])), fmaxf(fabsf(fb[2]), fabsf(fb[3]))),
                         fmaxf(fmaxf(fabsf(fb[4]), fabsf(fb[5])), fmaxf(fabsf(fb[6]), fabsf(fb[7]))));
        float slot_max = warp_max_f32(fmaxf(ma, mb));
        slot_max = __shfl_sync(0xFFFFFFFFu, slot_max, 0);

        int sm_ok = (slot_max >= 1e-35f && isfinite(slot_max));
        float scale_m = sm_ok ? slot_max : 1.0f;
        float inv_m = sm_ok ? (1.0f / slot_max) : 0.0f;

        __half2 ha0 = __floats2half2_rn(fa[0] * inv_m, fa[1] * inv_m);
        __half2 ha1 = __floats2half2_rn(fa[2] * inv_m, fa[3] * inv_m);
        __half2 ha2 = __floats2half2_rn(fa[4] * inv_m, fa[5] * inv_m);
        __half2 ha3 = __floats2half2_rn(fa[6] * inv_m, fa[7] * inv_m);
        __half2 hb0 = __floats2half2_rn(fb[0] * inv_m, fb[1] * inv_m);
        __half2 hb1 = __floats2half2_rn(fb[2] * inv_m, fb[3] * inv_m);
        __half2 hb2 = __floats2half2_rn(fb[4] * inv_m, fb[5] * inv_m);
        __half2 hb3 = __floats2half2_rn(fb[6] * inv_m, fb[7] * inv_m);

        uint4 ua, ub;
        memcpy(&ua.x, &ha0, 4); memcpy(&ua.y, &ha1, 4); memcpy(&ua.z, &ha2, 4); memcpy(&ua.w, &ha3, 4);
        memcpy(&ub.x, &hb0, 4); memcpy(&ub.y, &hb1, 4); memcpy(&ub.z, &hb2, 4); memcpy(&ub.w, &hb3, 4);
        s_ea[bs * 64 + half_off + g_a] = ua;
        s_ea[bs * 64 + half_off + g_b] = ub;

        if (lane == 0) {
            int32_t e = top_idx_all[bs];
            s_ts[bs] = dn_tscale[e] * scale_m;
        }
    }

    /* Load sh_act[B, 512] BF16 into bank-conflict-free s_sh[B][2][32]. */
    for (int idx = tid; idx < B * 64; idx += BLOCK_THREADS) {
        int b = idx >> 6;
        int j = idx & 63;
        int g = j >> 1;
        int h = j & 1;
        s_sh[b * 64 + h * 32 + g] = ((const uint4 *)(sh_act_all + (size_t)b * 512u))[j];
    }
    __syncthreads();

    /* Phase 3: Compute assigned row slice (1 warp = 1 row) across all unique active experts (4x ILP) + shared_down. */
    int r_start = (blockIdx.x * 2048) / gridDim.x;
    int r_end = ((blockIdx.x + 1) * 2048) / gridDim.x;
    int row = r_start + warp_id;
    if (row >= r_end) return;

    int num_u = s_num_u;
    uint16_t *eb_row = s_u.eb[warp_id];
    int u = 0;
    for (; u + 3 < num_u; u += 4) {
        int e0 = s_u_exp[u], e1 = s_u_exp[u + 1], e2 = s_u_exp[u + 2], e3 = s_u_exp[u + 3];
        uint2 q0 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e0 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t s0 = __ldcs((dn_scales + (size_t)e0 * (2048u * 32u) + (size_t)row * 32u) + lane);
        uint2 q1 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e1 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t s1 = __ldcs((dn_scales + (size_t)e1 * (2048u * 32u) + (size_t)row * 32u) + lane);
        uint2 q2 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e2 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t s2 = __ldcs((dn_scales + (size_t)e2 * (2048u * 32u) + (size_t)row * 32u) + lane);
        uint2 q3 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e3 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t s3 = __ldcs((dn_scales + (size_t)e3 * (2048u * 32u) + (size_t)row * 32u) + lane);

        mtp_moe_down_apply_expert_w32(q0, s0, s_u_info[u],     s_ea, s_ts, eb_row, lane);
        mtp_moe_down_apply_expert_w32(q1, s1, s_u_info[u + 1], s_ea, s_ts, eb_row, lane);
        mtp_moe_down_apply_expert_w32(q2, s2, s_u_info[u + 2], s_ea, s_ts, eb_row, lane);
        mtp_moe_down_apply_expert_w32(q3, s3, s_u_info[u + 3], s_ea, s_ts, eb_row, lane);
    }
    for (; u < num_u; u++) {
        int e0 = s_u_exp[u];
        uint2 q0 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e0 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t s0 = __ldcs((dn_scales + (size_t)e0 * (2048u * 32u) + (size_t)row * 32u) + lane);
        mtp_moe_down_apply_expert_w32(q0, s0, s_u_info[u], s_ea, s_ts, eb_row, lane);
    }

    /* Single-read INT8 shared_down across ALL B tokens! */
    uint4 sq = __ldcs(((const uint4 *)(shared_down_q + (size_t)row * 512u)) + lane);
    float sh_part[B];
    mtp_dot16_i8_s_sh_w32<B>(sq, s_sh, lane, sh_part);

    float sh_s = (lane == 0) ? shared_down_s[row] : 0.0f;
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float sp = sh_part[b];
        sp += __shfl_down_sync(0xFFFFFFFFu, sp, 16);
        sp += __shfl_down_sync(0xFFFFFFFFu, sp, 8);
        sp += __shfl_down_sync(0xFFFFFFFFu, sp, 4);
        sp += __shfl_down_sync(0xFFFFFFFFu, sp, 2);
        sp += __shfl_down_sync(0xFFFFFFFFu, sp, 1);
        if (lane == 0) {
            float routed_sum = 0.0f;
            #pragma unroll
            for (int slot = 0; slot < 8; slot++) {
                float eb = qw_bf16_to_f32(eb_row[b * 8 + slot]);
                routed_sum = fmaf(eb, s_w[b * 8 + slot], routed_sum);
            }
            float routed_b = qw_bf16_to_f32(qw_f32_to_bf16(routed_sum));
            float sh_b = qw_bf16_to_f32(qw_f32_to_bf16(sp * sh_s));
            uint16_t bv = qw_f32_to_bf16(routed_b + s_sh_sig[b] * sh_b);
            if (FUSE_SCATTER) {
                float bvf = qw_bf16_to_f32(bv);
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    size_t roff = (size_t)b * 8192u + (size_t)s * 2048u + (size_t)row;
                    uint16_t prod = qw_f32_to_bf16(bvf * s_inj[b][s]);
                    res_hc_all[roff] = qw_f32_to_bf16(qw_bf16_to_f32(res_hc_all[roff]) + qw_bf16_to_f32(prod));
                }
            } else {
                branch_out_all[(size_t)b * 2048u + (size_t)row] = bv;
            }
        }
    }
}

static void mtp_moe_down_configure_smem_carveout_once(void) {
    static int configured = 0;
    if (configured) return;
    configured = 1;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<2, 224, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<3, 288, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<4, 416, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<5, 416, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<6, 800, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<7, 800, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<8, 800, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);

    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<2, 224, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<3, 288, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<4, 416, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<5, 416, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<6, 800, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<7, 800, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<8, 800, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);

    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<5, 416, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 5 * 9 * 1024);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<6, 800, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 6 * 9 * 1024);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<7, 800, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 7 * 9 * 1024);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<8, 800, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * 9 * 1024);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<5, 416, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 5 * 9 * 1024);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<6, 800, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 6 * 9 * 1024);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<7, 800, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 7 * 9 * 1024);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<8, 800, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * 9 * 1024);
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
}

extern "C" cudaError_t qw_moe_down_shared_i8_combine_batch_fast(
    const uint16_t *exp_act, const int32_t *top_idx, const uint16_t *top_w,
    const uint8_t *dn_qdata, const uint8_t *dn_scales, const float *dn_tscale,
    const uint16_t *sh_act, const int8_t *shared_down_q, const float *shared_down_s,
    const uint16_t *sh_scalar, uint16_t *branch_out, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    if (B == 1) {
        return qw_moe_down_shared_i8_combine_fast(
            exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale,
            sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, stream);
    }
    mtp_moe_down_configure_smem_carveout_once();
    size_t dyn_smem = (size_t)B * 9u * 1024u;
    switch (B) {
        case 2: moe_down_shared_i8_combine_dedup_kernel<2, 224, 0><<<328, 224, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        case 3: moe_down_shared_i8_combine_dedup_kernel<3, 288, 0><<<246, 288, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        case 4: moe_down_shared_i8_combine_dedup_kernel<4, 416, 0><<<164, 416, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        case 5: moe_down_shared_i8_combine_dedup_kernel<5, 416, 0><<<164, 416, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        case 6: moe_down_shared_i8_combine_dedup_kernel<6, 800, 0><<<82, 800, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        case 7: moe_down_shared_i8_combine_dedup_kernel<7, 800, 0><<<82, 800, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        case 8: moe_down_shared_i8_combine_dedup_kernel<8, 800, 0><<<82, 800, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_down_shared_i8_combine_hc_scatter_batch_fast(
    const uint16_t *exp_act, const int32_t *top_idx, const uint16_t *top_w,
    const uint8_t *dn_qdata, const uint8_t *dn_scales, const float *dn_tscale,
    const uint16_t *sh_act, const int8_t *shared_down_q, const float *shared_down_s,
    const uint16_t *sh_scalar, uint16_t *res_hc, const uint16_t *inject,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY || !res_hc || !inject) return cudaErrorInvalidValue;
    if (B == 1) {
        return qw_moe_down_shared_i8_combine_hc_scatter_fast(
            exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale,
            sh_act, shared_down_q, shared_down_s, sh_scalar, inject, res_hc, stream);
    }
    mtp_moe_down_configure_smem_carveout_once();
    size_t dyn_smem = (size_t)B * 9u * 1024u;
    switch (B) {
        case 2: moe_down_shared_i8_combine_dedup_kernel<2, 224, 1><<<328, 224, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        case 3: moe_down_shared_i8_combine_dedup_kernel<3, 288, 1><<<246, 288, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        case 4: moe_down_shared_i8_combine_dedup_kernel<4, 416, 1><<<164, 416, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        case 5: moe_down_shared_i8_combine_dedup_kernel<5, 416, 1><<<164, 416, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        case 6: moe_down_shared_i8_combine_dedup_kernel<6, 800, 1><<<82, 800, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        case 7: moe_down_shared_i8_combine_dedup_kernel<7, 800, 1><<<82, 800, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        case 8: moe_down_shared_i8_combine_dedup_kernel<8, 800, 1><<<82, 800, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
