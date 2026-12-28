#include "moe_chunk.h"
#include "common.cuh"
#include "gemm_naive.h"

__global__ void moe_router_topk_chunk_kernel(
    const uint16_t * __restrict__ router_logits,
    int32_t * __restrict__ top_idx_out,
    uint16_t * __restrict__ top_w_out,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; /* 0..255 */

    __shared__ float s_probs[256];
    __shared__ float s_red[8];
    __shared__ float s_max;
    __shared__ float s_sum;

    const uint16_t *rt = router_logits + (size_t)t * 256u;
    float val = qw_bf16_to_f32(rt[tid]);
    int lane = tid & 31;
    int warp = tid >> 5;

    float wmax = warp_max_f32(val);
    if (lane == 0) s_red[warp] = wmax;
    __syncthreads();

    if (warp == 0) {
        float m = (lane < 8) ? s_red[lane] : -INFINITY;
        m = warp_max_f32(m);
        if (lane == 0) s_max = m;
    }
    __syncthreads();
    float max_v = s_max;

    float e = expf(val - max_v);
    float wsum = warp_sum_f32(e);
    if (lane == 0) s_red[warp] = wsum;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) s_sum = tot;
    }
    __syncthreads();
    s_probs[tid] = e / s_sum;
    __syncthreads();

    if (tid == 0) {
        float vals[8];
        int32_t idxs[8];
        float sum = 0.0f;
        for (int k = 0; k < 8; k++) {
            float best = -1.0f;
            int best_i = 0;
            for (int i = 0; i < 256; i++) {
                float p = s_probs[i];
                if (p > best) {
                    best = p;
                    best_i = i;
                }
            }
            vals[k] = best;
            idxs[k] = best_i;
            s_probs[best_i] = -2.0f;
            sum += best;
        }
        int32_t *oi = top_idx_out + (size_t)t * 8u;
        uint16_t *ow = top_w_out + (size_t)t * 8u;
        for (int k = 0; k < 8; k++) {
            oi[k] = idxs[k];
            ow[k] = qw_f32_to_bf16(vals[k] / sum);
        }
    }
}

/* Single-CTA histogram + prefix sum + scatter for T*8 expert assignments (256 threads). */
__global__ void moe_group_experts_kernel(
    const int32_t * __restrict__ top_idx,
    int T,
    int32_t * __restrict__ exp_counts,
    int32_t * __restrict__ exp_offsets,
    int32_t * __restrict__ sorted_tok,
    int32_t * __restrict__ sorted_slot
) {
    int tid = threadIdx.x; /* 0..255 */
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[256];
    __shared__ int32_t s_cur[256];

    s_cnt[tid] = 0;
    __syncthreads();

    int n_pairs = T * 8;
    for (int i = tid; i < n_pairs; i += 256) {
        int e = top_idx[i];
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < 256; e++) {
            s_off[e] = acc;
            s_cur[e] = acc;
            acc += s_cnt[e];
        }
    }
    __syncthreads();

    exp_counts[tid] = s_cnt[tid];
    exp_offsets[tid] = s_off[tid];

    for (int i = tid; i < n_pairs; i += 256) {
        int e = top_idx[i];
        int dst = atomicAdd(&s_cur[e], 1);
        sorted_tok[dst] = i >> 3;
        sorted_slot[dst] = i & 7;
    }
}

/* NVFP4 gate_up + SwiGLU grouped by expert: grid (64, 256), 8 warps/CTA -> 512 rows/expert. */
__global__ void moe_gate_up_swiglu_nvfp4_chunk_kernel(
    const uint16_t * __restrict__ x,
    const int32_t * __restrict__ exp_counts,
    const int32_t * __restrict__ exp_offsets,
    const int32_t * __restrict__ sorted_tok,
    const int32_t * __restrict__ sorted_slot,
    const uint8_t * __restrict__ gu_qdata,
    const uint8_t * __restrict__ gu_scales,
    const float * __restrict__ gu_tscale,
    uint16_t * __restrict__ exp_act
) {
    int e = blockIdx.y; /* 0..255 */
    int cnt = exp_counts[e];
    if (cnt == 0) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id; /* 0..511 */
    if (row >= 512) return;

    int off = exp_offsets[e];
    float ts = gu_tscale[e];

    const size_t exp_q_stride = 1024u * 1024u;
    const size_t exp_s_stride = 1024u * 128u;
    const uint8_t *gq = gu_qdata + (size_t)e * exp_q_stride + (size_t)row * 1024u;
    const uint8_t *gs = gu_scales + (size_t)e * exp_s_stride + (size_t)row * 128u;
    const uint8_t *uq = gu_qdata + (size_t)e * exp_q_stride + (size_t)(row + 512) * 1024u;
    const uint8_t *us = gu_scales + (size_t)e * exp_s_stride + (size_t)(row + 512) * 128u;

    /* Reuse NVFP4 weights across up to 4 tokens per pass. */
    for (int b0 = 0; b0 < cnt; b0 += 4) {
        int bcnt = cnt - b0;
        if (bcnt > 4) bcnt = 4;

        int toks[4];
        int slots[4];
        float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int bi = 0; bi < bcnt; bi++) {
            toks[bi] = sorted_tok[off + b0 + bi];
            slots[bi] = sorted_slot[off + b0 + bi];
        }

        for (int grp = lane; grp < 128; grp += 32) {
            float g_sc = qw_fp8_e4m3_to_f32(gs[grp]) * ts;
            float u_sc = qw_fp8_e4m3_to_f32(us[grp]) * ts;
            const uint8_t *gqb = gq + (size_t)grp * 8u;
            const uint8_t *uqb = uq + (size_t)grp * 8u;

            float gw[16], uw[16];
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                uint8_t gp = gqb[j];
                uint8_t up = uqb[j];
                gw[2 * j]     = qw_fp4_e2m1_to_f32(gp & 0x0Fu);
                gw[2 * j + 1] = qw_fp4_e2m1_to_f32(gp >> 4);
                uw[2 * j]     = qw_fp4_e2m1_to_f32(up & 0x0Fu);
                uw[2 * j + 1] = qw_fp4_e2m1_to_f32(up >> 4);
            }

            for (int bi = 0; bi < bcnt; bi++) {
                const uint16_t *xb = x + (size_t)toks[bi] * 2048u + (size_t)grp * 16u;
                float gs_sum = 0.0f;
                float us_sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; j++) {
                    float xv = qw_bf16_to_f32(xb[j]);
                    gs_sum = fmaf(gw[j], xv, gs_sum);
                    us_sum = fmaf(uw[j], xv, us_sum);
                }
                g_acc[bi] = fmaf(gs_sum, g_sc, g_acc[bi]);
                u_acc[bi] = fmaf(us_sum, u_sc, u_acc[bi]);
            }
        }

        for (int bi = 0; bi < bcnt; bi++) {
            float ga = warp_sum_f32(g_acc[bi]);
            float ua = warp_sum_f32(u_acc[bi]);
            if (lane == 0) {
                size_t pair_idx = (size_t)toks[bi] * 8u + (size_t)slots[bi];
                exp_act[pair_idx * 512u + (size_t)row] = qw_f32_to_bf16(f32_silu(ga) * ua);
            }
        }
    }
}

/* NVFP4 down_proj grouped by expert: grid (256, 256), 8 warps/CTA -> 2048 rows/expert. */
__global__ void moe_down_nvfp4_chunk_kernel(
    const uint16_t * __restrict__ exp_act,
    const int32_t * __restrict__ exp_counts,
    const int32_t * __restrict__ exp_offsets,
    const int32_t * __restrict__ sorted_tok,
    const int32_t * __restrict__ sorted_slot,
    const uint8_t * __restrict__ dn_qdata,
    const uint8_t * __restrict__ dn_scales,
    const float * __restrict__ dn_tscale,
    uint16_t * __restrict__ exp_out
) {
    int e = blockIdx.y; /* 0..255 */
    int cnt = exp_counts[e];
    if (cnt == 0) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id; /* 0..2047 */
    if (row >= 2048) return;

    int off = exp_offsets[e];
    float ts = dn_tscale[e];

    /* down_proj is [256, 2048, 512]: 32 groups of 16 -> exactly 1 group per lane. */
    const uint8_t *dq = dn_qdata + (size_t)e * (2048u * 256u) + (size_t)row * 256u + (size_t)lane * 8u;
    const uint8_t *ds = dn_scales + (size_t)e * (2048u * 32u) + (size_t)row * 32u;
    float sc = qw_fp8_e4m3_to_f32(ds[lane]) * ts;

    float dw[16];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        uint8_t p = dq[j];
        dw[2 * j]     = qw_fp4_e2m1_to_f32(p & 0x0Fu);
        dw[2 * j + 1] = qw_fp4_e2m1_to_f32(p >> 4);
    }

    for (int bi = 0; bi < cnt; bi++) {
        int tok = sorted_tok[off + bi];
        int slot = sorted_slot[off + bi];
        size_t pair_idx = (size_t)tok * 8u + (size_t)slot;
        const uint16_t *xb = exp_act + pair_idx * 512u + (size_t)lane * 16u;

        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            sum = fmaf(dw[j], qw_bf16_to_f32(xb[j]), sum);
        }
        float acc = warp_sum_f32(sum * sc);
        if (lane == 0) {
            exp_out[pair_idx * 2048u + (size_t)row] = qw_f32_to_bf16(acc);
        }
    }
}

__global__ void moe_weighted_sum_chunk_kernel(
    const uint16_t * __restrict__ exp_out,
    const uint16_t * __restrict__ top_w,
    uint16_t * __restrict__ moe_out,
    int T
) {
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= 2048) return;

    const uint16_t *tw = top_w + (size_t)t * 8u;
    const uint16_t *eo = exp_out + (size_t)t * 8u * 2048u;
    float acc = 0.0f;
    for (int k = 0; k < 8; k++) {
        acc += qw_bf16_to_f32(eo[(size_t)k * 2048u + (size_t)d]) * qw_bf16_to_f32(tw[k]);
    }
    moe_out[(size_t)t * 2048u + (size_t)d] = qw_f32_to_bf16(acc);
}

__global__ void swiglu_inplace_chunk_kernel(uint16_t *gate, const uint16_t *up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sg = f32_silu(qw_bf16_to_f32(gate[i]));
    gate[i] = qw_f32_to_bf16(sg * qw_bf16_to_f32(up[i]));
}

__global__ void moe_shared_combine_chunk_kernel(
    const uint16_t * __restrict__ moe_out,
    const uint16_t * __restrict__ sh_down,
    const uint16_t * __restrict__ sh_scalar,
    uint16_t * __restrict__ mlp_out,
    int T
) {
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= 2048) return;

    size_t idx = (size_t)t * 2048u + (size_t)d;
    float g = f32_sigmoid(qw_bf16_to_f32(sh_scalar[t]));
    float sh = g * qw_bf16_to_f32(sh_down[idx]);
    mlp_out[idx] = qw_f32_to_bf16(qw_bf16_to_f32(moe_out[idx]) + sh);
}

extern "C" cudaError_t qw_moe_router_topk_chunk_naive(
    const uint16_t *router_logits,
    int32_t *top_idx_out,
    uint16_t *top_w_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    moe_router_topk_chunk_kernel<<<T, 256, 0, stream>>>(router_logits, top_idx_out, top_w_out, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_experts_nvfp4_chunk_naive(
    const uint16_t *x,
    const int32_t *top_idx,
    const uint16_t *top_w,
    const uint8_t *gu_qdata,
    const uint8_t *gu_scales,
    const float *gu_tscale,
    const uint8_t *dn_qdata,
    const uint8_t *dn_scales,
    const float *dn_tscale,
    int32_t *exp_counts,
    int32_t *exp_offsets,
    int32_t *sorted_tok,
    int32_t *sorted_slot,
    uint16_t *exp_act_buf,
    uint16_t *exp_out_buf,
    uint16_t *moe_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    moe_group_experts_kernel<<<1, 256, 0, stream>>>(
        top_idx, T, exp_counts, exp_offsets, sorted_tok, sorted_slot);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    dim3 gu_grid(64, 256);
    moe_gate_up_swiglu_nvfp4_chunk_kernel<<<gu_grid, 256, 0, stream>>>(
        x, exp_counts, exp_offsets, sorted_tok, sorted_slot,
        gu_qdata, gu_scales, gu_tscale, exp_act_buf);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    dim3 dn_grid(256, 256);
    moe_down_nvfp4_chunk_kernel<<<dn_grid, 256, 0, stream>>>(
        exp_act_buf, exp_counts, exp_offsets, sorted_tok, sorted_slot,
        dn_qdata, dn_scales, dn_tscale, exp_out_buf);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    dim3 sum_grid(8, T);
    moe_weighted_sum_chunk_kernel<<<sum_grid, 256, 0, stream>>>(exp_out_buf, top_w, moe_out, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_shared_and_add_chunk_naive(
    const uint16_t *x,
    const uint16_t *moe_out,
    const uint16_t *shared_gate,
    const uint16_t *shared_up,
    const uint16_t *shared_down,
    const uint16_t *shared_gate_inp,
    uint16_t *sh_gate_buf,
    uint16_t *sh_up_buf,
    uint16_t *sh_down_buf,
    uint16_t *sh_scalar_buf,
    uint16_t *mlp_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    err = qw_gemm_bf16_naive(shared_gate, x, sh_gate_buf, T, 512, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_bf16_naive(shared_up, x, sh_up_buf, T, 512, 2048, stream);
    if (err != cudaSuccess) return err;
    int n512 = T * 512;
    swiglu_inplace_chunk_kernel<<<(n512 + 255) / 256, 256, 0, stream>>>(sh_gate_buf, sh_up_buf, n512);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_gemm_bf16_naive(shared_down, sh_gate_buf, sh_down_buf, T, 2048, 512, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_bf16_naive(shared_gate_inp, x, sh_scalar_buf, T, 1, 2048, stream);
    if (err != cudaSuccess) return err;
    dim3 comb_grid(8, T);
    moe_shared_combine_chunk_kernel<<<comb_grid, 256, 0, stream>>>(
        moe_out, sh_down_buf, sh_scalar_buf, mlp_out, T);
    return cudaGetLastError();
}
