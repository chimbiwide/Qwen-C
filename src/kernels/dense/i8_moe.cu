#include "dense_internal.cuh"

/* ======================= NAIVE CHUNKED SHARED-EXPERT HELPERS ======================= */

__global__ void i8_swiglu_inplace_kernel(uint16_t *gate, const uint16_t *up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    gate[i] = qw_f32_to_bf16(f32_silu(qw_bf16_to_f32(gate[i])) * qw_bf16_to_f32(up[i]));
}

__global__ void i8_moe_add_shared_chunk_kernel(
    const uint16_t * __restrict__ moe_out,
    const uint16_t * __restrict__ sh_down,
    const uint16_t * __restrict__ sh_scalar,
    uint16_t * __restrict__ branch_out,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = idx / 2048;
    int d = idx % 2048;
    if (t >= T) return;
    float sig = f32_sigmoid(qw_bf16_to_f32(sh_scalar[t]));
    size_t off = (size_t)t * 2048u + (size_t)d;
    branch_out[off] = qw_f32_to_bf16(qw_bf16_to_f32(moe_out[off]) + sig * qw_bf16_to_f32(sh_down[off]));
}

/* ======================= FAST ROUTER + SHARED + NVFP4 MOE DOWN ======================= */

/*
 * Balanced zero-smem fused INT8 router_gate [256] + shared_gate/up [512] + shared_gate_inp [1]:
 *   grid = 641 blocks x 128 threads (1 uint4 = 16 INT8s/thread across 128 threads = 2048!).
 */
__global__ void moe_router_shared_gate_up_i8_kernel(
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

    const uint4 *x8 = (const uint4 *)cur;
    uint4 xa = x8[tid * 2];
    uint4 xb = x8[tid * 2 + 1];

    __shared__ float s_g[4];
    __shared__ float s_u[4];

    if (bid < 128) {
        int r0 = bid * 2;
        const uint4 *w0 = (const uint4 *)(router_gate_q + (size_t)r0 * 2048u);
        const uint4 *w1 = (const uint4 *)(router_gate_q + (size_t)(r0 + 1) * 2048u);
        float a0 = qw_dot16_i8_bf16u4(__ldcs(w0 + tid), xa, xb);
        float a1 = qw_dot16_i8_bf16u4(__ldcs(w1 + tid), xa, xb);
        a0 = warp_sum_f32(a0);
        a1 = warp_sum_f32(a1);
        if (lane == 0) {
            s_g[warp] = a0;
            s_u[warp] = a1;
        }
        __syncthreads();
        if (tid == 0) {
            router_logits_out[r0] = qw_f32_to_bf16((s_g[0] + s_g[1] + s_g[2] + s_g[3]) * router_gate_s[r0]);
            router_logits_out[r0 + 1] = qw_f32_to_bf16((s_u[0] + s_u[1] + s_u[2] + s_u[3]) * router_gate_s[r0 + 1]);
        }
    } else if (bid < 640) {
        int row = bid - 128;
        const uint4 *wg = (const uint4 *)(shared_gate_q + (size_t)row * 2048u);
        const uint4 *wu = (const uint4 *)(shared_up_q + (size_t)row * 2048u);
        float ga = qw_dot16_i8_bf16u4(__ldcs(wg + tid), xa, xb);
        float ua = qw_dot16_i8_bf16u4(__ldcs(wu + tid), xa, xb);
        ga = warp_sum_f32(ga);
        ua = warp_sum_f32(ua);
        if (lane == 0) {
            s_g[warp] = ga;
            s_u[warp] = ua;
        }
        __syncthreads();
        if (tid == 0) {
            float gf = qw_bf16_to_f32(qw_f32_to_bf16((s_g[0] + s_g[1] + s_g[2] + s_g[3]) * shared_gate_s[row]));
            float uf = qw_bf16_to_f32(qw_f32_to_bf16((s_u[0] + s_u[1] + s_u[2] + s_u[3]) * shared_up_s[row]));
            sh_act_out[row] = qw_f32_to_bf16(f32_silu(gf) * uf);
        }
    } else if (bid == 640) {
        const uint4 *wr = (const uint4 *)shared_gate_inp_q;
        float acc = qw_dot16_i8_bf16u4(__ldcs(wr + tid), xa, xb);
        acc = warp_sum_f32(acc);
        if (lane == 0) s_g[warp] = acc;
        __syncthreads();
        if (tid == 0) {
            sh_scalar_out[0] = qw_f32_to_bf16((s_g[0] + s_g[1] + s_g[2] + s_g[3]) * shared_gate_inp_s[0]);
        }
    }
}

__device__ __forceinline__ void i8_moe_down_accum_expert_w32(
    uint2 q2, uint8_t sc_code,
    const uint4 * __restrict__ s_ea_slot,
    float ts, float w_slot,
    float &routed_sum,
    int lane
) {
    float d0 = qw_dot16_nvfp4_u4(q2.x, q2.y, s_ea_slot[lane], s_ea_slot[32 + lane]);
    float s0 = qw_fp8_e4m3_fast(sc_code);
    float d1 = __shfl_down_sync(0xFFFFFFFFu, d0, 1);
    float s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    /* Exact 0-ULP FMUL + FFMA matching original 16-lane dot0*s0a + dot1*s0b AND mtp_fast/batch_decode w32! */
    float part = fmaf(d1, s1 * ts, d0 * (s0 * ts));
    part += __shfl_down_sync(0xFFFFFFFFu, part, 16);
    part += __shfl_down_sync(0xFFFFFFFFu, part, 8);
    part += __shfl_down_sync(0xFFFFFFFFu, part, 4);
    part += __shfl_down_sync(0xFFFFFFFFu, part, 2);
    if (lane == 0) {
        routed_sum = fmaf(qw_bf16_to_f32(qw_f32_to_bf16(part)), w_slot, routed_sum);
    }
}

/*
 * Wave-balanced 32-lane + 4x-expert-ILP B=1 NVFP4 down_proj + INT8 shared_down + combine:
 *   410 CTAs x 160 threads (5 warps/CTA = exact 5 CTAs/SM = 25 warps/SM = 100% SM wave balance!).
 *   Bank-conflict-free uint4 s_ea[8][2][32] (8 KB) + s_sh[2][32] (1 KB) = 9.1 KB smem/CTA.
 *   4x expert ILP (100 expert rows in flight/SM) + 0-ULP bit-exact FMUL+FFMA parity with mtp_fast/batch_decode!
 */
template <int DO_SCATTER>
__global__ void moe_down_shared_i8_combine_fast_kernel(
    const uint16_t * __restrict__ exp_act,
    const int32_t * __restrict__ top_idx,
    const uint16_t * __restrict__ top_w,
    const uint8_t * __restrict__ dn_qdata,
    const uint8_t * __restrict__ dn_scales,
    const float * __restrict__ dn_tscale,
    const uint16_t * __restrict__ sh_act,
    const int8_t * __restrict__ shared_down_q,
    const float * __restrict__ shared_down_s,
    const uint16_t * __restrict__ sh_scalar,
    uint16_t * __restrict__ branch_out,
    const uint16_t * __restrict__ inject,
    uint16_t * __restrict__ res_hc
) {
    __shared__ __align__(16) uint4 s_ea[8 * 64]; /* [8][2][32] uint4 = 8 KB, 0 bank conflicts */
    __shared__ __align__(16) uint4 s_sh[64];     /* [2][32] uint4 = 1 KB, 0 bank conflicts */
    __shared__ int32_t s_e[8];
    __shared__ float s_w[8];
    __shared__ float s_ts[8];
    __shared__ float s_sh_sig;
    __shared__ float s_inj[4];

    int tid = threadIdx.x;  /* 0..159 */
    int warp_id = tid >> 5; /* 0..4 */
    int lane = tid & 31;    /* 0..31 */

    int g_a = lane >> 1;      /* 0..15 */
    int g_b = g_a + 16;       /* 16..31 */
    int half_off = (lane & 1) * 32;
    for (int slot = warp_id; slot < 8; slot += 5) {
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
        s_ea[slot * 64 + half_off + g_a] = ua;
        s_ea[slot * 64 + half_off + g_b] = ub;

        if (lane == 0) {
            int32_t e = top_idx[slot];
            s_e[slot] = e;
            s_w[slot] = qw_bf16_to_f32(top_w[slot]);
            s_ts[slot] = dn_tscale[e] * scale_m;
        }
    }
    if (tid < 64) {
        int g = tid >> 1;
        int h = tid & 1;
        s_sh[h * 32 + g] = ((const uint4 *)sh_act)[tid];
    }
    if (tid == 0) {
        s_sh_sig = f32_sigmoid(qw_bf16_to_f32(sh_scalar[0]));
    }
    if (DO_SCATTER && tid < 4) {
        s_inj[tid] = qw_bf16_to_f32(inject[tid]);
    }
    __syncthreads();

    int row = blockIdx.x * 5 + warp_id;
    if (row >= 2048) return;

    float routed_sum = 0.0f;
    #pragma unroll
    for (int base = 0; base < 8; base += 4) {
        int e0 = s_e[base + 0], e1 = s_e[base + 1], e2 = s_e[base + 2], e3 = s_e[base + 3];
        uint2 q0 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e0 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t sc0 = __ldcs((dn_scales + (size_t)e0 * (2048u * 32u) + (size_t)row * 32u) + lane);
        uint2 q1 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e1 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t sc1 = __ldcs((dn_scales + (size_t)e1 * (2048u * 32u) + (size_t)row * 32u) + lane);
        uint2 q2 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e2 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t sc2 = __ldcs((dn_scales + (size_t)e2 * (2048u * 32u) + (size_t)row * 32u) + lane);
        uint2 q3 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e3 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t sc3 = __ldcs((dn_scales + (size_t)e3 * (2048u * 32u) + (size_t)row * 32u) + lane);

        i8_moe_down_accum_expert_w32(q0, sc0, s_ea + (base + 0) * 64, s_ts[base + 0], s_w[base + 0], routed_sum, lane);
        i8_moe_down_accum_expert_w32(q1, sc1, s_ea + (base + 1) * 64, s_ts[base + 1], s_w[base + 1], routed_sum, lane);
        i8_moe_down_accum_expert_w32(q2, sc2, s_ea + (base + 2) * 64, s_ts[base + 2], s_w[base + 2], routed_sum, lane);
        i8_moe_down_accum_expert_w32(q3, sc3, s_ea + (base + 3) * 64, s_ts[base + 3], s_w[base + 3], routed_sum, lane);
    }

    /* Single-read INT8 shared_down [2048, 512]: 1 uint4 (16 INT8s) per lane! */
    uint4 sq = __ldcs(((const uint4 *)(shared_down_q + (size_t)row * 512u)) + lane);
    float sp = qw_dot16_i8_bf16u4(sq, s_sh[lane], s_sh[32 + lane]);
    sp += __shfl_down_sync(0xFFFFFFFFu, sp, 16);
    sp += __shfl_down_sync(0xFFFFFFFFu, sp, 8);
    sp += __shfl_down_sync(0xFFFFFFFFu, sp, 4);
    sp += __shfl_down_sync(0xFFFFFFFFu, sp, 2);
    sp += __shfl_down_sync(0xFFFFFFFFu, sp, 1);

    if (DO_SCATTER) {
        float b_val = 0.0f;
        if (lane == 0) {
            float routed_b = qw_bf16_to_f32(qw_f32_to_bf16(routed_sum));
            float sh_b = qw_bf16_to_f32(qw_f32_to_bf16(sp * shared_down_s[row]));
            b_val = qw_bf16_to_f32(qw_f32_to_bf16(routed_b + s_sh_sig * sh_b));
        }
        b_val = __shfl_sync(0xFFFFFFFFu, b_val, 0);
        if (lane < 4) {
            int s = lane;
            size_t off = (size_t)s * 2048u + (size_t)row;
            float v = qw_bf16_to_f32(res_hc[off]);
            uint16_t prod = qw_f32_to_bf16(b_val * s_inj[s]);
            res_hc[off] = qw_f32_to_bf16(v + qw_bf16_to_f32(prod));
        }
    } else if (lane == 0) {
        float routed_b = qw_bf16_to_f32(qw_f32_to_bf16(routed_sum));
        float sh_b = qw_bf16_to_f32(qw_f32_to_bf16(sp * shared_down_s[row]));
        branch_out[row] = qw_f32_to_bf16(routed_b + s_sh_sig * sh_b);
    }
}

/* ======================= C EXPORTS ======================= */

extern "C" cudaError_t qw_moe_shared_and_add_chunk_i8_naive(
    const uint16_t *cur, const uint16_t *moe_out,
    const int8_t *shared_gate_q, const float *shared_gate_s,
    const int8_t *shared_up_q, const float *shared_up_s,
    const int8_t *shared_down_q, const float *shared_down_s,
    const int8_t *shared_gate_inp_q, const float *shared_gate_inp_s,
    uint16_t *sh_gate, uint16_t *sh_up, uint16_t *sh_down, uint16_t *sh_scalar,
    uint16_t *branch_out, int T, cudaStream_t stream
) {
    cudaError_t err;
    err = qw_gemm_i8_naive(shared_gate_q, shared_gate_s, cur, sh_gate, T, 512, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_i8_naive(shared_up_q, shared_up_s, cur, sh_up, T, 512, 2048, stream);
    if (err != cudaSuccess) return err;
    i8_swiglu_inplace_kernel<<<(T * 512 + 255) / 256, 256, 0, stream>>>(sh_gate, sh_up, T * 512);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_gemm_i8_naive(shared_down_q, shared_down_s, sh_gate, sh_down, T, 2048, 512, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_i8_naive(shared_gate_inp_q, shared_gate_inp_s, cur, sh_scalar, T, 1, 2048, stream);
    if (err != cudaSuccess) return err;
    i8_moe_add_shared_chunk_kernel<<<(T * 2048 + 255) / 256, 256, 0, stream>>>(
        moe_out, sh_down, sh_scalar, branch_out, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_router_and_shared_gate_up_i8_fast(
    const uint16_t *cur,
    const int8_t *router_gate_q, const float *router_gate_s,
    const int8_t *shared_gate_q, const float *shared_gate_s,
    const int8_t *shared_up_q, const float *shared_up_s,
    const int8_t *shared_gate_inp_q, const float *shared_gate_inp_s,
    uint16_t *router_logits_out, uint16_t *sh_act_out, uint16_t *sh_scalar_out,
    cudaStream_t stream
) {
    moe_router_shared_gate_up_i8_kernel<<<641, 128, 0, stream>>>(
        cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s,
        shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s,
        router_logits_out, sh_act_out, sh_scalar_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_down_shared_i8_combine_fast(
    const uint16_t *exp_act, const int32_t *top_idx, const uint16_t *top_w,
    const uint8_t *dn_qdata, const uint8_t *dn_scales, const float *dn_tscale,
    const uint16_t *sh_act, const int8_t *shared_down_q, const float *shared_down_s,
    const uint16_t *sh_scalar, uint16_t *branch_out, cudaStream_t stream
) {
    moe_down_shared_i8_combine_fast_kernel<0><<<410, 160, 0, stream>>>(
        exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale,
        sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_down_shared_i8_combine_hc_scatter_fast(
    const uint16_t *exp_act, const int32_t *top_idx, const uint16_t *top_w,
    const uint8_t *dn_qdata, const uint8_t *dn_scales, const float *dn_tscale,
    const uint16_t *sh_act, const int8_t *shared_down_q, const float *shared_down_s,
    const uint16_t *sh_scalar, const uint16_t *inject, uint16_t *res_hc,
    cudaStream_t stream
) {
    if (!inject || !res_hc) return cudaErrorInvalidValue;
    moe_down_shared_i8_combine_fast_kernel<1><<<410, 160, 0, stream>>>(
        exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale,
        sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, inject, res_hc);
    return cudaGetLastError();
}
