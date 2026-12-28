#include "mtp_internal.cuh"

/* ======================= 6. BIT-EXACT BATCHED MoE (NVFP4 + INT8 SHARED) ======================= */

/*
 * Single-unpack batched router_gate [256] + shared_gate/up [512] + shared_gate_inp [1] for ALL B=1..8.
 * Unpacks weights ONCE and shares BF16->FP32 conversion across paired rows (0-ULP bit-exact).
 */
template <int B>
__global__ void moe_router_shared_gate_up_i8_batch_kernel(
    const uint16_t * __restrict__ cur,
    const int8_t * __restrict__ router_gate_q, const float * __restrict__ router_gate_s,
    const int8_t * __restrict__ shared_gate_q, const float * __restrict__ shared_gate_s,
    const int8_t * __restrict__ shared_up_q, const float * __restrict__ shared_up_s,
    const int8_t * __restrict__ shared_gate_inp_q, const float * __restrict__ shared_gate_inp_s,
    uint16_t * __restrict__ router_logits_out,
    uint16_t * __restrict__ sh_act_out,
    uint16_t * __restrict__ sh_scalar_out
) {
    int tid = threadIdx.x; /* 0..127 -> 128 * 16 = 2048 */
    int warp = tid >> 5;
    int lane = tid & 31;
    int bid = blockIdx.x;

    __shared__ float s_g[B][4];
    __shared__ float s_u[B][4];

    if (bid < 128) {
        int r0 = bid * 2;
        uint4 w0 = __ldcs(((const uint4 *)(router_gate_q + (size_t)r0 * 2048u)) + tid);
        uint4 w1 = __ldcs(((const uint4 *)(router_gate_q + (size_t)(r0 + 1) * 2048u)) + tid);
        float a0[B], a1[B];
        #pragma unroll
        for (int b = 0; b < B; b++) { a0[b] = 0.0f; a1[b] = 0.0f; }
        mtp_dot16_i8_bf16ldg_pair<B>(w0, w1, cur, 2048, tid, a0, a1);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            float t0 = warp_sum_f32(a0[b]);
            float t1 = warp_sum_f32(a1[b]);
            if (lane == 0) { s_g[b][warp] = t0; s_u[b][warp] = t1; }
        }
        __syncthreads();
        if (warp == 0 && lane < B) {
            int b = lane;
            float sc0 = router_gate_s[r0], sc1 = router_gate_s[r0 + 1];
            router_logits_out[(size_t)b * 256u + (size_t)r0] =
                qw_f32_to_bf16((s_g[b][0] + s_g[b][1] + s_g[b][2] + s_g[b][3]) * sc0);
            router_logits_out[(size_t)b * 256u + (size_t)(r0 + 1)] =
                qw_f32_to_bf16((s_u[b][0] + s_u[b][1] + s_u[b][2] + s_u[b][3]) * sc1);
        }
    } else if (bid < 640) {
        int row = bid - 128;
        uint4 wg = __ldcs(((const uint4 *)(shared_gate_q + (size_t)row * 2048u)) + tid);
        uint4 wu = __ldcs(((const uint4 *)(shared_up_q + (size_t)row * 2048u)) + tid);
        float ga[B], ua[B];
        #pragma unroll
        for (int b = 0; b < B; b++) { ga[b] = 0.0f; ua[b] = 0.0f; }
        mtp_dot16_i8_bf16ldg_pair<B>(wg, wu, cur, 2048, tid, ga, ua);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            float tg = warp_sum_f32(ga[b]);
            float tu = warp_sum_f32(ua[b]);
            if (lane == 0) { s_g[b][warp] = tg; s_u[b][warp] = tu; }
        }
        __syncthreads();
        if (warp == 0 && lane < B) {
            int b = lane;
            float sg = shared_gate_s[row], su = shared_up_s[row];
            float gf = qw_bf16_to_f32(qw_f32_to_bf16((s_g[b][0] + s_g[b][1] + s_g[b][2] + s_g[b][3]) * sg));
            float uf = qw_bf16_to_f32(qw_f32_to_bf16((s_u[b][0] + s_u[b][1] + s_u[b][2] + s_u[b][3]) * su));
            sh_act_out[(size_t)b * 512u + (size_t)row] = qw_f32_to_bf16(f32_silu(gf) * uf);
        }
    } else if (bid == 640) {
        uint4 wr = __ldcs(((const uint4 *)shared_gate_inp_q) + tid);
        float acc[B];
        #pragma unroll
        for (int b = 0; b < B; b++) acc[b] = 0.0f;
        mtp_dot16_i8_bf16ldg_single<B>(wr, cur, 2048, tid, acc);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            float tot = warp_sum_f32(acc[b]);
            if (lane == 0) s_g[b][warp] = tot;
        }
        __syncthreads();
        if (warp == 0 && lane < B) {
            int b = lane;
            float sc = shared_gate_inp_s[0];
            sh_scalar_out[b] = qw_f32_to_bf16((s_g[b][0] + s_g[b][1] + s_g[b][2] + s_g[b][3]) * sc);
        }
    }
}

__device__ __forceinline__ int32_t mtp_warp_router_topk_all8(
    const uint16_t * __restrict__ router_logits,
    int lane,
    int write_out,
    int32_t * __restrict__ top_idx_out,
    uint16_t * __restrict__ top_w_out
) {
    uint4 lv = ((const uint4 *)router_logits)[lane];
    float raw[8] = {
        qw_bf16_lo(lv.x), qw_bf16_hi(lv.x),
        qw_bf16_lo(lv.y), qw_bf16_hi(lv.y),
        qw_bf16_lo(lv.z), qw_bf16_hi(lv.z),
        qw_bf16_lo(lv.w), qw_bf16_hi(lv.w)
    };
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        v[j] = isfinite(raw[j]) ? raw[j] : -INFINITY;
    }

    int base = lane << 3;
    uint32_t used = 0u;
    float my_top_v = -INFINITY;
    int32_t my_top_i = 0;
    float top0_v = -INFINITY;

    #pragma unroll
    for (int k = 0; k < 8; k++) {
        float bv = -INFINITY;
        int32_t bi = 256;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if ((used & (1u << j)) == 0u) {
                float val = v[j];
                int32_t idx = base + j;
                if (val > bv || (val == bv && idx < bi)) {
                    bv = val;
                    bi = idx;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
        int32_t win_i = __shfl_sync(0xFFFFFFFFu, bi, 0);
        if (k == 0) top0_v = win_v;
        if (k == lane) {
            my_top_v = win_v;
            my_top_i = win_i;
        }
        int local_j = win_i - base;
        if (local_j >= 0 && local_j < 8) {
            used |= (1u << local_j);
        }
    }

    if (write_out && lane < 8) {
        float m = top0_v;
        float e = (isfinite(m) && isfinite(my_top_v)) ? expf(my_top_v - m) : 0.0f;
        float tot = e;
        tot += __shfl_xor_sync(0x000000FFu, tot, 1);
        tot += __shfl_xor_sync(0x000000FFu, tot, 2);
        tot += __shfl_xor_sync(0x000000FFu, tot, 4);
        float w = (tot > 0.0f && isfinite(tot)) ? (e / tot) : 0.125f;
        top_idx_out[lane] = my_top_i;
        top_w_out[lane] = qw_f32_to_bf16(w);
    }
    return my_top_i;
}

__device__ __forceinline__ int32_t mtp_warp_router_topk(
    const uint16_t * __restrict__ router_logits,
    int lane,
    int n_iters,
    int write_out,
    int32_t * __restrict__ top_idx_out,
    uint16_t * __restrict__ top_w_out
) {
    uint4 lv = ((const uint4 *)router_logits)[lane];
    float raw[8] = {
        qw_bf16_lo(lv.x), qw_bf16_hi(lv.x),
        qw_bf16_lo(lv.y), qw_bf16_hi(lv.y),
        qw_bf16_lo(lv.z), qw_bf16_hi(lv.z),
        qw_bf16_lo(lv.w), qw_bf16_hi(lv.w)
    };
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        v[j] = isfinite(raw[j]) ? raw[j] : -INFINITY;
    }

    int base = lane << 3;
    uint32_t used = 0u;
    float my_top_v = -INFINITY;
    int32_t my_top_i = 0;
    float top0_v = -INFINITY;
    int32_t top0_i = 0;
    int32_t last_i = 0;

    for (int k = 0; k < n_iters; k++) {
        float bv = -INFINITY;
        int32_t bi = 256;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if ((used & (1u << j)) == 0u) {
                float val = v[j];
                int32_t idx = base + j;
                if (val > bv || (val == bv && idx < bi)) {
                    bv = val;
                    bi = idx;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
        int32_t win_i = __shfl_sync(0xFFFFFFFFu, bi, 0);
        if (k == 0) {
            top0_v = win_v;
            top0_i = win_i;
        }
        if (k == lane) {
            my_top_v = win_v;
            my_top_i = win_i;
        }
        last_i = win_i;
        int local_j = win_i - base;
        if (local_j >= 0 && local_j < 8) {
            used |= (1u << local_j);
        }
    }

    if (write_out && lane < 8) {
        float m = top0_v;
        float e = (isfinite(m) && isfinite(my_top_v)) ? expf(my_top_v - m) : 0.0f;
        float tot = e;
        tot += __shfl_xor_sync(0x000000FFu, tot, 1);
        tot += __shfl_xor_sync(0x000000FFu, tot, 2);
        tot += __shfl_xor_sync(0x000000FFu, tot, 4);
        float w = (tot > 0.0f && isfinite(tot)) ? (e / tot) : 0.125f;
        top_idx_out[lane] = my_top_i;
        top_w_out[lane] = qw_f32_to_bf16(w);
    }
    return write_out ? top0_i : last_i;
}

/*
 * Expert-deduplicated batched NVFP4 gate_up + SwiGLU for B in 2..8:
 *   grid = (32, 8*B) x 256 threads (8 warps/CTA, 2 rows/warp = 16 rows/CTA -> 512 rows).
 *   Deduplicates active (expert_id -> token bitmask + 3-bit slots) inline across all B tokens
 *   in ~100 cycles with ZERO extra VRAM and ZERO extra kernel launches:
 *   - Inactive y-slices (u >= U) exit immediately before loading X or weights.
 *   - Each unique active expert's NVFP4 gate_up weights & FP8 scales are loaded from HBM and
 *     decoded EXACTLY ONCE and multiplied against all matching tokens in registers (0-ULP exact to B=1!).
 */
template <int B>
__global__ void moe_topk_gate_up_nvfp4_dedup_kernel(
    const uint16_t * __restrict__ X,
    const uint16_t * __restrict__ router_logits_all,
    const uint8_t * __restrict__ gu_qdata,
    const uint8_t * __restrict__ gu_scales,
    const float * __restrict__ gu_tscale,
    int32_t * __restrict__ top_idx_all,
    uint16_t * __restrict__ top_w_all,
    uint16_t * __restrict__ exp_act_all
) {
    /* Zero-pad transposed uint4 s_x[B][4][64] = B * 4 KB (20% less smem -> 3 CTAs/SM at B=8, 0 LDS.128 bank conflicts!) */
    __shared__ union {
        uint32_t exp_info[256];
        __align__(16) uint4 x[B][4][64];
    } s_mem;
    __shared__ float s_red[8];
    __shared__ float s_ts[B];
    __shared__ float s_x_inv[B];
    __shared__ float s_gsilu[8][B];
    __shared__ int32_t s_exp_id;
    __shared__ int s_tok_list[B];
    __shared__ int s_slot_list[B];
    __shared__ int s_k;

    int tid = threadIdx.x; /* 0..255 */
    int warp_id = tid >> 5; /* 0..7 */
    int lane = tid & 31;

    /* Phase 1: Parallel top-8 router across all B tokens + race-free inline dedup into s_mem.exp_info[256]. */
    s_mem.exp_info[tid] = 0u;
    __syncthreads();

    if (warp_id < B) {
        int write_out = (blockIdx.x == 0 && blockIdx.y == 0);
        int32_t my_e = mtp_warp_router_topk_all8(
            router_logits_all + (size_t)warp_id * 256u,
            lane, write_out,
            top_idx_all + (size_t)warp_id * 8u,
            top_w_all + (size_t)warp_id * 8u);
        if (lane < 8) {
            atomicOr(&s_mem.exp_info[my_e], (1u << warp_id) | ((uint32_t)lane << (8 + 3 * warp_id)));
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        int target_u = (int)blockIdx.y;
        int count = 0;
        int found_e = -1;
        uint32_t found_info = 0u;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int e = g * 32 + lane;
            uint32_t info = s_mem.exp_info[e];
            uint32_t m = __ballot_sync(0xFFFFFFFFu, info != 0u);
            int c = __popc(m);
            if (found_e < 0 && target_u < count + c) {
                int rank = target_u - count;
                int my_pos = __popc(m & ((1u << lane) - 1u));
                uint32_t hm = __ballot_sync(0xFFFFFFFFu, (info != 0u) && (my_pos == rank));
                int win_lane = __ffs(hm) - 1;
                found_e = g * 32 + win_lane;
                found_info = __shfl_sync(0xFFFFFFFFu, info, win_lane);
            }
            count += c;
        }
        if (lane == 0) {
            s_exp_id = found_e;
            if (found_e >= 0) {
                uint32_t mask = found_info & 0xFFu;
                int k = 0;
                #pragma unroll
                for (int b = 0; b < B; b++) {
                    if (mask & (1u << b)) {
                        s_tok_list[k] = b;
                        s_slot_list[k] = (int)((found_info >> (8 + 3 * b)) & 7u);
                        k++;
                    }
                }
                s_k = k;
            }
        }
    }
    __syncthreads();

    int e = s_exp_id;
    if (e < 0) return;

    /* Phase 2: Load & normalize ONLY the k active tokens for expert e into s_mem.x[0..k-1]. */
    int k = s_k;
    float gu_ts_e = gu_tscale[e];
    int chunk = tid >> 2; /* 0..63 */
    int seg = tid & 3;    /* 0..3 */

    for (int t = 0; t < k; t++) {
        int b = s_tok_list[t];
        uint4 xv = ((const uint4 *)(X + (size_t)b * 2048u))[tid];
        float xf[8] = {
            qw_bf16_lo(xv.x), qw_bf16_hi(xv.x),
            qw_bf16_lo(xv.y), qw_bf16_hi(xv.y),
            qw_bf16_lo(xv.z), qw_bf16_hi(xv.z),
            qw_bf16_lo(xv.w), qw_bf16_hi(xv.w)
        };
        float m0 = fmaxf(fmaxf(fmaxf(fabsf(xf[0]), fabsf(xf[1])), fmaxf(fabsf(xf[2]), fabsf(xf[3]))),
                         fmaxf(fmaxf(fabsf(xf[4]), fabsf(xf[5])), fmaxf(fabsf(xf[6]), fabsf(xf[7]))));
        float lmax = warp_max_f32(m0);
        if (lane == 0) s_red[warp_id] = lmax;
        __syncthreads();

        if (warp_id == 0) {
            float m = (lane < 8) ? s_red[lane] : 0.0f;
            m = warp_max_f32(m);
            if (lane == 0) {
                if (m >= 1e-35f && isfinite(m)) {
                    s_ts[t] = gu_ts_e * m;
                    s_x_inv[t] = 1.0f / m;
                } else {
                    s_ts[t] = gu_ts_e;
                    s_x_inv[t] = 0.0f;
                }
            }
        }
        __syncthreads();

        float inv = s_x_inv[t];
        __half2 h0 = __floats2half2_rn(xf[0] * inv, xf[1] * inv);
        __half2 h1 = __floats2half2_rn(xf[2] * inv, xf[3] * inv);
        __half2 h2 = __floats2half2_rn(xf[4] * inv, xf[5] * inv);
        __half2 h3 = __floats2half2_rn(xf[6] * inv, xf[7] * inv);
        uint4 u_h2;
        memcpy(&u_h2.x, &h0, 4); memcpy(&u_h2.y, &h1, 4); memcpy(&u_h2.z, &h2, 4); memcpy(&u_h2.w, &h3, 4);
        s_mem.x[t][seg][chunk] = u_h2;
    }
    __syncthreads();

    /* Phase 3: Load gu_qdata[e] & gu_scales[e] ONCE, decode ONCE, compute all k active tokens. */
    const size_t exp_q_stride = 1024u * 1024u;
    const size_t exp_s_stride = 1024u * 128u;
    int p0 = lane;
    int p1 = lane + 32;

    if (k == 1) {
        /* Fast interleaved gate+up path for unique (non-overlapping) experts (reads directly from smem -> low regs). */
        float ts = s_ts[0];
        int b = s_tok_list[0];
        int slot = s_slot_list[0];

        #pragma unroll
        for (int r = 0; r < 2; r++) {
            int row = blockIdx.x * 16 + warp_id * 2 + r;
            if (row >= 512) break;

            const uint4 *gq = (const uint4 *)(gu_qdata + (size_t)e * exp_q_stride + (size_t)row * 1024u);
            const uint16_t *gs = (const uint16_t *)(gu_scales + (size_t)e * exp_s_stride + (size_t)row * 128u);
            const uint4 *uq = (const uint4 *)(gu_qdata + (size_t)e * exp_q_stride + (size_t)(row + 512) * 1024u);
            const uint16_t *us = (const uint16_t *)(gu_scales + (size_t)e * exp_s_stride + (size_t)(row + 512) * 128u);

            uint4 gq0 = __ldcs(gq + p0);
            uint16_t gs0_p = __ldcs(gs + p0);
            uint4 uq0 = __ldcs(uq + p0);
            uint16_t us0_p = __ldcs(us + p0);
            uint4 gq1 = __ldcs(gq + p1);
            uint16_t gs1_p = __ldcs(gs + p1);
            uint4 uq1 = __ldcs(uq + p1);
            uint16_t us1_p = __ldcs(us + p1);

            __half2 w0, w1, w2, w3, w4, w5, w6, w7;
            qw_decode_fp4x16_h2(gq0.x, gq0.y, w0, w1, w2, w3, w4, w5, w6, w7);
            float g_acc = qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][0][p0], s_mem.x[0][1][p0])
                        * (qw_fp8_e4m3_fast((uint8_t)(gs0_p & 0xFFu)) * ts);
            qw_decode_fp4x16_h2(gq0.z, gq0.w, w0, w1, w2, w3, w4, w5, w6, w7);
            g_acc = fmaf(qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][2][p0], s_mem.x[0][3][p0]),
                         qw_fp8_e4m3_fast((uint8_t)(gs0_p >> 8)) * ts, g_acc);

            qw_decode_fp4x16_h2(uq0.x, uq0.y, w0, w1, w2, w3, w4, w5, w6, w7);
            float u_acc = qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][0][p0], s_mem.x[0][1][p0])
                        * (qw_fp8_e4m3_fast((uint8_t)(us0_p & 0xFFu)) * ts);
            qw_decode_fp4x16_h2(uq0.z, uq0.w, w0, w1, w2, w3, w4, w5, w6, w7);
            u_acc = fmaf(qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][2][p0], s_mem.x[0][3][p0]),
                         qw_fp8_e4m3_fast((uint8_t)(us0_p >> 8)) * ts, u_acc);

            qw_decode_fp4x16_h2(gq1.x, gq1.y, w0, w1, w2, w3, w4, w5, w6, w7);
            g_acc = fmaf(qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][0][p1], s_mem.x[0][1][p1]),
                         qw_fp8_e4m3_fast((uint8_t)(gs1_p & 0xFFu)) * ts, g_acc);
            qw_decode_fp4x16_h2(gq1.z, gq1.w, w0, w1, w2, w3, w4, w5, w6, w7);
            g_acc = fmaf(qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][2][p1], s_mem.x[0][3][p1]),
                         qw_fp8_e4m3_fast((uint8_t)(gs1_p >> 8)) * ts, g_acc);

            qw_decode_fp4x16_h2(uq1.x, uq1.y, w0, w1, w2, w3, w4, w5, w6, w7);
            u_acc = fmaf(qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][0][p1], s_mem.x[0][1][p1]),
                         qw_fp8_e4m3_fast((uint8_t)(us1_p & 0xFFu)) * ts, u_acc);
            qw_decode_fp4x16_h2(uq1.z, uq1.w, w0, w1, w2, w3, w4, w5, w6, w7);
            u_acc = fmaf(qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][2][p1], s_mem.x[0][3][p1]),
                         qw_fp8_e4m3_fast((uint8_t)(us1_p >> 8)) * ts, u_acc);

            g_acc = warp_sum_f32(g_acc);
            u_acc = warp_sum_f32(u_acc);
            if (lane == 0) {
                exp_act_all[(size_t)b * 4096u + (size_t)slot * 512u + (size_t)row] =
                    qw_f32_to_bf16(f32_silu(g_acc) * u_acc);
            }
        }
        return;
    }

    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int row = blockIdx.x * 16 + warp_id * 2 + r;
        if (row >= 512) break;

        const uint4 *gq = (const uint4 *)(gu_qdata + (size_t)e * exp_q_stride + (size_t)row * 1024u);
        const uint16_t *gs = (const uint16_t *)(gu_scales + (size_t)e * exp_s_stride + (size_t)row * 128u);
        const uint4 *uq = (const uint4 *)(gu_qdata + (size_t)e * exp_q_stride + (size_t)(row + 512) * 1024u);
        const uint16_t *us = (const uint16_t *)(gu_scales + (size_t)e * exp_s_stride + (size_t)(row + 512) * 128u);

        uint4 gq0 = __ldcs(gq + p0);
        uint16_t gs0_p = __ldcs(gs + p0);
        uint4 uq0 = __ldcs(uq + p0);
        uint16_t us0_p = __ldcs(us + p0);
        uint4 gq1 = __ldcs(gq + p1);
        uint16_t gs1_p = __ldcs(gs + p1);
        uint4 uq1 = __ldcs(uq + p1);
        uint16_t us1_p = __ldcs(us + p1);

        float acc[B];
        __half2 w0, w1, w2, w3, w4, w5, w6, w7;

        /* Gate projection across all k active tokens */
        qw_decode_fp4x16_h2(gq0.x, gq0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        float sf = qw_fp8_e4m3_fast((uint8_t)(gs0_p & 0xFFu));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][0][p0], s_mem.x[t][1][p0]) * (sf * s_ts[t]);
        }
        qw_decode_fp4x16_h2(gq0.z, gq0.w, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = qw_fp8_e4m3_fast((uint8_t)(gs0_p >> 8));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = fmaf(qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][2][p0], s_mem.x[t][3][p0]), sf * s_ts[t], acc[t]);
        }
        qw_decode_fp4x16_h2(gq1.x, gq1.y, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = qw_fp8_e4m3_fast((uint8_t)(gs1_p & 0xFFu));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = fmaf(qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][0][p1], s_mem.x[t][1][p1]), sf * s_ts[t], acc[t]);
        }
        qw_decode_fp4x16_h2(gq1.z, gq1.w, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = qw_fp8_e4m3_fast((uint8_t)(gs1_p >> 8));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) {
                acc[t] = fmaf(qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][2][p1], s_mem.x[t][3][p1]), sf * s_ts[t], acc[t]);
                float gt = warp_sum_f32(acc[t]);
                if (lane == 0) s_gsilu[warp_id][t] = f32_silu(gt);
            }
        }

        /* Up projection across all k active tokens + SwiGLU emit */
        qw_decode_fp4x16_h2(uq0.x, uq0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = qw_fp8_e4m3_fast((uint8_t)(us0_p & 0xFFu));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][0][p0], s_mem.x[t][1][p0]) * (sf * s_ts[t]);
        }
        qw_decode_fp4x16_h2(uq0.z, uq0.w, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = qw_fp8_e4m3_fast((uint8_t)(us0_p >> 8));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = fmaf(qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][2][p0], s_mem.x[t][3][p0]), sf * s_ts[t], acc[t]);
        }
        qw_decode_fp4x16_h2(uq1.x, uq1.y, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = qw_fp8_e4m3_fast((uint8_t)(us1_p & 0xFFu));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = fmaf(qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][0][p1], s_mem.x[t][1][p1]), sf * s_ts[t], acc[t]);
        }
        qw_decode_fp4x16_h2(uq1.z, uq1.w, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = qw_fp8_e4m3_fast((uint8_t)(us1_p >> 8));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) {
                acc[t] = fmaf(qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][2][p1], s_mem.x[t][3][p1]), sf * s_ts[t], acc[t]);
                float ut = warp_sum_f32(acc[t]);
                if (lane == 0) {
                    int b = s_tok_list[t];
                    int slot = s_slot_list[t];
                    exp_act_all[(size_t)b * 4096u + (size_t)slot * 512u + (size_t)row] =
                        qw_f32_to_bf16(s_gsilu[warp_id][t] * ut);
                }
            }
        }
    }
}

/*
 * B=1 fast NVFP4 gate_up + SwiGLU (exact 0-ULP mirror of moe_fast.cu).
 */
__global__ void moe_topk_gate_up_nvfp4_batch_kernel(
    const uint16_t * __restrict__ X,
    const uint16_t * __restrict__ router_logits_all,
    const uint8_t * __restrict__ gu_qdata,
    const uint8_t * __restrict__ gu_scales,
    const float * __restrict__ gu_tscale,
    int32_t * __restrict__ top_idx_all,
    uint16_t * __restrict__ top_w_all,
    uint16_t * __restrict__ exp_act_all
) {
    __shared__ __align__(16) __half2 s_x[64][20]; /* 5 KB, 16B-aligned bank-conflict-free LDS.128 */
    __shared__ float s_red[4];
    __shared__ float s_x_scale;
    __shared__ float s_x_inv;
    __shared__ int32_t s_exp_id;

    int tid = threadIdx.x; /* 0..127 */
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int slot = blockIdx.y; /* 0..7 */
    int b = blockIdx.z;    /* 0..B-1 */

    const uint16_t *x = X + (size_t)b * 2048u;
    const uint16_t *router_logits = router_logits_all + (size_t)b * 256u;
    int32_t *top_idx_out = top_idx_all + (size_t)b * 8u;
    uint16_t *top_w_out = top_w_all + (size_t)b * 8u;
    uint16_t *exp_act = exp_act_all + (size_t)b * 4096u;

    uint4 xv0 = ((const uint4 *)x)[tid * 2 + 0];
    uint4 xv1 = ((const uint4 *)x)[tid * 2 + 1];
    float xf0[8] = {
        qw_bf16_lo(xv0.x), qw_bf16_hi(xv0.x),
        qw_bf16_lo(xv0.y), qw_bf16_hi(xv0.y),
        qw_bf16_lo(xv0.z), qw_bf16_hi(xv0.z),
        qw_bf16_lo(xv0.w), qw_bf16_hi(xv0.w)
    };
    float xf1[8] = {
        qw_bf16_lo(xv1.x), qw_bf16_hi(xv1.x),
        qw_bf16_lo(xv1.y), qw_bf16_hi(xv1.y),
        qw_bf16_lo(xv1.z), qw_bf16_hi(xv1.z),
        qw_bf16_lo(xv1.w), qw_bf16_hi(xv1.w)
    };

    float m0 = fmaxf(fmaxf(fmaxf(fabsf(xf0[0]), fabsf(xf0[1])), fmaxf(fabsf(xf0[2]), fabsf(xf0[3]))),
                     fmaxf(fmaxf(fabsf(xf0[4]), fabsf(xf0[5])), fmaxf(fabsf(xf0[6]), fabsf(xf0[7]))));
    float m1 = fmaxf(fmaxf(fmaxf(fabsf(xf1[0]), fabsf(xf1[1])), fmaxf(fabsf(xf1[2]), fabsf(xf1[3]))),
                     fmaxf(fmaxf(fabsf(xf1[4]), fabsf(xf1[5])), fmaxf(fabsf(xf1[6]), fabsf(xf1[7]))));
    float lmax = warp_max_f32(fmaxf(m0, m1));
    if (lane == 0) s_red[warp_id] = lmax;
    __syncthreads();

    if (warp_id == 0) {
        float m = (lane < 4) ? s_red[lane] : 0.0f;
        m = warp_max_f32(m);
        if (lane == 0) {
            if (m >= 1e-35f && isfinite(m)) {
                s_x_scale = m;
                s_x_inv = 1.0f / m;
            } else {
                s_x_scale = 1.0f;
                s_x_inv = 0.0f;
            }
        }
        int write_out = (blockIdx.x == 0 && slot == 0);
        int n_iters = write_out ? 8 : (slot + 1);
        int32_t chosen = mtp_warp_router_topk(
            router_logits, lane, n_iters, write_out, top_idx_out, top_w_out);
        if (lane == 0) s_exp_id = chosen;
    }
    __syncthreads();

    float inv = s_x_inv;
    int chunk = tid >> 1;          /* 0..63 */
    int half_off = (tid & 1) << 3; /* 0 or 8 */
    s_x[chunk][half_off + 0] = __floats2half2_rn(xf0[0] * inv, xf0[1] * inv);
    s_x[chunk][half_off + 1] = __floats2half2_rn(xf0[2] * inv, xf0[3] * inv);
    s_x[chunk][half_off + 2] = __floats2half2_rn(xf0[4] * inv, xf0[5] * inv);
    s_x[chunk][half_off + 3] = __floats2half2_rn(xf0[6] * inv, xf0[7] * inv);
    s_x[chunk][half_off + 4] = __floats2half2_rn(xf1[0] * inv, xf1[1] * inv);
    s_x[chunk][half_off + 5] = __floats2half2_rn(xf1[2] * inv, xf1[3] * inv);
    s_x[chunk][half_off + 6] = __floats2half2_rn(xf1[4] * inv, xf1[5] * inv);
    s_x[chunk][half_off + 7] = __floats2half2_rn(xf1[6] * inv, xf1[7] * inv);
    __syncthreads();

    int e = s_exp_id;
    float ts = gu_tscale[e] * s_x_scale;
    const size_t exp_q_stride = 1024u * 1024u;
    const size_t exp_s_stride = 1024u * 128u;
    int p0 = lane;
    int p1 = lane + 32;
    const __half2 *xh0 = s_x[p0];
    const __half2 *xh1 = s_x[p1];

    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int row = blockIdx.x * 8 + warp_id * 2 + r;
        if (row >= 512) break;

        const uint4 *gq = (const uint4 *)(gu_qdata + (size_t)e * exp_q_stride + (size_t)row * 1024u);
        const uint16_t *gs = (const uint16_t *)(gu_scales + (size_t)e * exp_s_stride + (size_t)row * 128u);
        const uint4 *uq = (const uint4 *)(gu_qdata + (size_t)e * exp_q_stride + (size_t)(row + 512) * 1024u);
        const uint16_t *us = (const uint16_t *)(gu_scales + (size_t)e * exp_s_stride + (size_t)(row + 512) * 128u);

        uint4 gq0 = __ldcs(gq + p0);
        uint16_t gs0_p = __ldcs(gs + p0);
        uint4 uq0 = __ldcs(uq + p0);
        uint16_t us0_p = __ldcs(us + p0);
        uint4 gq1 = __ldcs(gq + p1);
        uint16_t gs1_p = __ldcs(gs + p1);
        uint4 uq1 = __ldcs(uq + p1);
        uint16_t us1_p = __ldcs(us + p1);

        float g_acc = qw_dot16_nvfp4_prmt_h2_a16(gq0.x, gq0.y, xh0) * (qw_fp8_e4m3_fast((uint8_t)(gs0_p & 0xFFu)) * ts);
        g_acc = fmaf(qw_dot16_nvfp4_prmt_h2_a16(gq0.z, gq0.w, xh0 + 8), qw_fp8_e4m3_fast((uint8_t)(gs0_p >> 8)) * ts, g_acc);
        float u_acc = qw_dot16_nvfp4_prmt_h2_a16(uq0.x, uq0.y, xh0) * (qw_fp8_e4m3_fast((uint8_t)(us0_p & 0xFFu)) * ts);
        u_acc = fmaf(qw_dot16_nvfp4_prmt_h2_a16(uq0.z, uq0.w, xh0 + 8), qw_fp8_e4m3_fast((uint8_t)(us0_p >> 8)) * ts, u_acc);

        g_acc = fmaf(qw_dot16_nvfp4_prmt_h2_a16(gq1.x, gq1.y, xh1),     qw_fp8_e4m3_fast((uint8_t)(gs1_p & 0xFFu)) * ts, g_acc);
        g_acc = fmaf(qw_dot16_nvfp4_prmt_h2_a16(gq1.z, gq1.w, xh1 + 8), qw_fp8_e4m3_fast((uint8_t)(gs1_p >> 8)) * ts, g_acc);
        u_acc = fmaf(qw_dot16_nvfp4_prmt_h2_a16(uq1.x, uq1.y, xh1),     qw_fp8_e4m3_fast((uint8_t)(us1_p & 0xFFu)) * ts, u_acc);
        u_acc = fmaf(qw_dot16_nvfp4_prmt_h2_a16(uq1.z, uq1.w, xh1 + 8), qw_fp8_e4m3_fast((uint8_t)(us1_p >> 8)) * ts, u_acc);

        g_acc = warp_sum_f32(g_acc);
        u_acc = warp_sum_f32(u_acc);
        if (lane == 0) {
            exp_act[(size_t)slot * 512u + (size_t)row] = qw_f32_to_bf16(f32_silu(g_acc) * u_acc);
        }
    }
}

static void mtp_moe_gu_configure_smem_carveout_once(void) {
    static int configured = 0;
    if (configured) return;
    configured = 1;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
    cudaFuncSetAttribute(moe_topk_gate_up_nvfp4_dedup_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_topk_gate_up_nvfp4_dedup_kernel<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_topk_gate_up_nvfp4_dedup_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_topk_gate_up_nvfp4_dedup_kernel<5>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_topk_gate_up_nvfp4_dedup_kernel<6>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_topk_gate_up_nvfp4_dedup_kernel<7>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_topk_gate_up_nvfp4_dedup_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
}

extern "C" cudaError_t qw_moe_router_and_shared_gate_up_i8_batch_fast(
    const uint16_t *cur,
    const int8_t *router_gate_q, const float *router_gate_s,
    const int8_t *shared_gate_q, const float *shared_gate_s,
    const int8_t *shared_up_q, const float *shared_up_s,
    const int8_t *shared_gate_inp_q, const float *shared_gate_inp_s,
    uint16_t *router_logits_out, uint16_t *sh_act_out, uint16_t *sh_scalar_out,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    switch (B) {
        case 1: moe_router_shared_gate_up_i8_batch_kernel<1><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 2: moe_router_shared_gate_up_i8_batch_kernel<2><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 3: moe_router_shared_gate_up_i8_batch_kernel<3><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 4: moe_router_shared_gate_up_i8_batch_kernel<4><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 5: moe_router_shared_gate_up_i8_batch_kernel<5><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 6: moe_router_shared_gate_up_i8_batch_kernel<6><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 7: moe_router_shared_gate_up_i8_batch_kernel<7><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 8: moe_router_shared_gate_up_i8_batch_kernel<8><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_topk_and_gate_up_nvfp4_batch_fast(
    const uint16_t *x, const uint16_t *router_logits,
    const uint8_t *gu_qdata, const uint8_t *gu_scales, const float *gu_tscale,
    int32_t *top_idx_out, uint16_t *top_w_out, uint16_t *exp_act_out,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    if (B == 1) {
        dim3 grid(64, 8, 1);
        moe_topk_gate_up_nvfp4_batch_kernel<<<grid, 128, 0, stream>>>(
            x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out);
        return cudaGetLastError();
    }
    mtp_moe_gu_configure_smem_carveout_once();
    dim3 grid(32, 8 * B);
    switch (B) {
        case 2: moe_topk_gate_up_nvfp4_dedup_kernel<2><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        case 3: moe_topk_gate_up_nvfp4_dedup_kernel<3><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        case 4: moe_topk_gate_up_nvfp4_dedup_kernel<4><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        case 5: moe_topk_gate_up_nvfp4_dedup_kernel<5><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        case 6: moe_topk_gate_up_nvfp4_dedup_kernel<6><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        case 7: moe_topk_gate_up_nvfp4_dedup_kernel<7><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        case 8: moe_topk_gate_up_nvfp4_dedup_kernel<8><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
