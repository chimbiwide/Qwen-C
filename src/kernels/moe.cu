#include "moe.h"
#include "common.cuh"
#include "gemv.h"

__global__ void moe_router_topk_kernel(
    const uint16_t * __restrict__ router_logits,
    int32_t * __restrict__ top_idx_out,
    uint16_t * __restrict__ top_w_out
) {
    int tid = threadIdx.x; /* 0..255 */
    __shared__ float s_probs[256];
    __shared__ float s_red[8];
    __shared__ float s_max;
    __shared__ float s_sum;

    float val = qw_bf16_to_f32(router_logits[tid]);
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

    /* Select top-8 deterministically (highest prob, lowest index on tie). */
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
        for (int k = 0; k < 8; k++) {
            top_idx_out[k] = idxs[k];
            top_w_out[k] = qw_f32_to_bf16(vals[k] / sum);
        }
    }
}

/* NVFP4 gate_up + SwiGLU for 8 active experts: grid (64, 8), 8 warps/block -> 512 rows per expert. */
__global__ void moe_gate_up_swiglu_nvfp4_kernel(
    const uint16_t * __restrict__ x,
    const int32_t * __restrict__ top_idx,
    const uint8_t * __restrict__ gu_qdata,
    const uint8_t * __restrict__ gu_scales,
    const float * __restrict__ gu_tscale,
    uint16_t * __restrict__ exp_act
) {
    int slot = blockIdx.y; /* 0..7 */
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id; /* 0..511 */
    if (row >= 512) return;

    int e = top_idx[slot];
    float ts = gu_tscale[e];

    /* gate_up_proj is [256, 1024, 2048]: rows 0..511 = gate, rows 512..1023 = up. */
    const size_t exp_q_stride = 1024u * 1024u;
    const size_t exp_s_stride = 1024u * 128u;
    const uint8_t *gq = gu_qdata + (size_t)e * exp_q_stride + (size_t)row * 1024u;
    const uint8_t *gs = gu_scales + (size_t)e * exp_s_stride + (size_t)row * 128u;
    const uint8_t *uq = gu_qdata + (size_t)e * exp_q_stride + (size_t)(row + 512) * 1024u;
    const uint8_t *us = gu_scales + (size_t)e * exp_s_stride + (size_t)(row + 512) * 128u;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int grp = lane; grp < 128; grp += 32) {
        float g_sc = qw_fp8_e4m3_to_f32(gs[grp]) * ts;
        float u_sc = qw_fp8_e4m3_to_f32(us[grp]) * ts;
        const uint8_t *gqb = gq + (size_t)grp * 8;
        const uint8_t *uqb = uq + (size_t)grp * 8;
        const uint16_t *xb = x + (size_t)grp * 16;
        float gs_sum = 0.0f;
        float us_sum = 0.0f;
        for (int j = 0; j < 8; j++) {
            float x0 = qw_bf16_to_f32(xb[2 * j]);
            float x1 = qw_bf16_to_f32(xb[2 * j + 1]);
            uint8_t gp = gqb[j];
            uint8_t up = uqb[j];
            gs_sum += qw_fp4_e2m1_to_f32(gp & 0x0Fu) * x0 + qw_fp4_e2m1_to_f32(gp >> 4) * x1;
            us_sum += qw_fp4_e2m1_to_f32(up & 0x0Fu) * x0 + qw_fp4_e2m1_to_f32(up >> 4) * x1;
        }
        g_acc += gs_sum * g_sc;
        u_acc += us_sum * u_sc;
    }

    g_acc = warp_sum_f32(g_acc);
    u_acc = warp_sum_f32(u_acc);
    if (lane == 0) {
        exp_act[(size_t)slot * 512u + row] = qw_f32_to_bf16(f32_silu(g_acc) * u_acc);
    }
}

/* NVFP4 down_proj for 8 active experts: grid (256, 8), 8 warps/block -> 2048 rows per expert. */
__global__ void moe_down_nvfp4_kernel(
    const uint16_t * __restrict__ exp_act,
    const int32_t * __restrict__ top_idx,
    const uint8_t * __restrict__ dn_qdata,
    const uint8_t * __restrict__ dn_scales,
    const float * __restrict__ dn_tscale,
    uint16_t * __restrict__ exp_out
) {
    int slot = blockIdx.y; /* 0..7 */
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id; /* 0..2047 */
    if (row >= 2048) return;

    int e = top_idx[slot];
    float ts = dn_tscale[e];
    const uint16_t *act = exp_act + (size_t)slot * 512u;

    /* down_proj is [256, 2048, 512]: 32 groups of 16 -> exactly 1 group per lane! */
    const uint8_t *dq = dn_qdata + (size_t)e * (2048u * 256u) + (size_t)row * 256u + (size_t)lane * 8u;
    const uint8_t *ds = dn_scales + (size_t)e * (2048u * 32u) + (size_t)row * 32u;
    const uint16_t *xb = act + (size_t)lane * 16u;

    float sc = qw_fp8_e4m3_to_f32(ds[lane]) * ts;
    float sum = 0.0f;
    for (int j = 0; j < 8; j++) {
        uint8_t p = dq[j];
        sum += qw_fp4_e2m1_to_f32(p & 0x0Fu) * qw_bf16_to_f32(xb[2 * j]);
        sum += qw_fp4_e2m1_to_f32(p >> 4)    * qw_bf16_to_f32(xb[2 * j + 1]);
    }

    float acc = warp_sum_f32(sum * sc);
    if (lane == 0) {
        exp_out[(size_t)slot * 2048u + row] = qw_f32_to_bf16(acc);
    }
}

/* Exact BF16 gate_up + SwiGLU for 8 active experts (Stage 2 --exact-bf16 Gate A). */
__global__ void moe_gate_up_swiglu_bf16_kernel(
    const uint16_t * __restrict__ x,
    const int32_t * __restrict__ top_idx,
    const uint16_t * __restrict__ gu_bf16,
    uint16_t * __restrict__ exp_act
) {
    int slot = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= 512) return;

    int e = top_idx[slot];
    const uint2 *g4 = (const uint2 *)(gu_bf16 + (size_t)e * (1024u * 2048u) + (size_t)row * 2048u);
    const uint2 *u4 = (const uint2 *)(gu_bf16 + (size_t)e * (1024u * 2048u) + (size_t)(row + 512) * 2048u);
    const uint2 *x4 = (const uint2 *)x;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int i = lane; i < 512; i += 32) {
        uint2 xv = x4[i];
        uint2 gv = g4[i];
        uint2 uv = u4[i];
        float x0 = qw_bf16_to_f32((uint16_t)(xv.x & 0xFFFFu));
        float x1 = qw_bf16_to_f32((uint16_t)(xv.x >> 16));
        float x2 = qw_bf16_to_f32((uint16_t)(xv.y & 0xFFFFu));
        float x3 = qw_bf16_to_f32((uint16_t)(xv.y >> 16));
        g_acc += qw_bf16_to_f32((uint16_t)(gv.x & 0xFFFFu)) * x0
               + qw_bf16_to_f32((uint16_t)(gv.x >> 16))     * x1
               + qw_bf16_to_f32((uint16_t)(gv.y & 0xFFFFu)) * x2
               + qw_bf16_to_f32((uint16_t)(gv.y >> 16))     * x3;
        u_acc += qw_bf16_to_f32((uint16_t)(uv.x & 0xFFFFu)) * x0
               + qw_bf16_to_f32((uint16_t)(uv.x >> 16))     * x1
               + qw_bf16_to_f32((uint16_t)(uv.y & 0xFFFFu)) * x2
               + qw_bf16_to_f32((uint16_t)(uv.y >> 16))     * x3;
    }

    g_acc = warp_sum_f32(g_acc);
    u_acc = warp_sum_f32(u_acc);
    if (lane == 0) {
        exp_act[(size_t)slot * 512u + row] = qw_f32_to_bf16(f32_silu(g_acc) * u_acc);
    }
}

/* Exact BF16 down_proj for 8 active experts (Stage 2 --exact-bf16 Gate A). */
__global__ void moe_down_bf16_kernel(
    const uint16_t * __restrict__ exp_act,
    const int32_t * __restrict__ top_idx,
    const uint16_t * __restrict__ dn_bf16,
    uint16_t * __restrict__ exp_out
) {
    int slot = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= 2048) return;

    int e = top_idx[slot];
    const uint2 *d4 = (const uint2 *)(dn_bf16 + (size_t)e * (2048u * 512u) + (size_t)row * 512u);
    const uint2 *x4 = (const uint2 *)(exp_act + (size_t)slot * 512u);

    float acc = 0.0f;
    for (int i = lane; i < 128; i += 32) {
        uint2 xv = x4[i];
        uint2 dv = d4[i];
        acc += qw_bf16_to_f32((uint16_t)(dv.x & 0xFFFFu)) * qw_bf16_to_f32((uint16_t)(xv.x & 0xFFFFu))
             + qw_bf16_to_f32((uint16_t)(dv.x >> 16))     * qw_bf16_to_f32((uint16_t)(xv.x >> 16))
             + qw_bf16_to_f32((uint16_t)(dv.y & 0xFFFFu)) * qw_bf16_to_f32((uint16_t)(xv.y & 0xFFFFu))
             + qw_bf16_to_f32((uint16_t)(dv.y >> 16))     * qw_bf16_to_f32((uint16_t)(xv.y >> 16));
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        exp_out[(size_t)slot * 2048u + row] = qw_f32_to_bf16(acc);
    }
}

__global__ void moe_weighted_sum_kernel(
    const uint16_t * __restrict__ exp_out,
    const uint16_t * __restrict__ top_w,
    uint16_t * __restrict__ moe_out
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= 2048) return;

    float acc = 0.0f;
    for (int k = 0; k < 8; k++) {
        acc += qw_bf16_to_f32(exp_out[(size_t)k * 2048u + d]) * qw_bf16_to_f32(top_w[k]);
    }
    moe_out[d] = qw_f32_to_bf16(acc);
}

__global__ void swiglu_inplace_kernel(uint16_t *gate, const uint16_t *up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sg = f32_silu(qw_bf16_to_f32(gate[i]));
    gate[i] = qw_f32_to_bf16(sg * qw_bf16_to_f32(up[i]));
}

__global__ void moe_shared_combine_kernel(
    const uint16_t * __restrict__ moe_out,
    const uint16_t * __restrict__ sh_down,
    const uint16_t * __restrict__ sh_scalar,
    uint16_t * __restrict__ mlp_out
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= 2048) return;
    float g = f32_sigmoid(qw_bf16_to_f32(sh_scalar[0]));
    float sh = g * qw_bf16_to_f32(sh_down[d]);
    mlp_out[d] = qw_f32_to_bf16(qw_bf16_to_f32(moe_out[d]) + sh);
}

extern "C" cudaError_t qw_moe_router_topk_naive(
    const uint16_t *router_logits,
    int32_t *top_idx_out,
    uint16_t *top_w_out,
    cudaStream_t stream
) {
    moe_router_topk_kernel<<<1, 256, 0, stream>>>(router_logits, top_idx_out, top_w_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_experts_nvfp4_naive(
    const uint16_t *x,
    const int32_t *top_idx,
    const uint16_t *top_w,
    const uint8_t *gu_qdata,
    const uint8_t *gu_scales,
    const float *gu_tscale,
    const uint8_t *dn_qdata,
    const uint8_t *dn_scales,
    const float *dn_tscale,
    uint16_t *exp_act_buf,
    uint16_t *exp_out_buf,
    uint16_t *moe_out,
    cudaStream_t stream
) {
    dim3 gu_grid(64, 8);
    moe_gate_up_swiglu_nvfp4_kernel<<<gu_grid, 256, 0, stream>>>(
        x, top_idx, gu_qdata, gu_scales, gu_tscale, exp_act_buf);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    dim3 dn_grid(256, 8);
    moe_down_nvfp4_kernel<<<dn_grid, 256, 0, stream>>>(
        exp_act_buf, top_idx, dn_qdata, dn_scales, dn_tscale, exp_out_buf);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    moe_weighted_sum_kernel<<<8, 256, 0, stream>>>(exp_out_buf, top_w, moe_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_experts_bf16_naive(
    const uint16_t *x,
    const int32_t *top_idx,
    const uint16_t *top_w,
    const uint16_t *gu_bf16,
    const uint16_t *dn_bf16,
    uint16_t *exp_act_buf,
    uint16_t *exp_out_buf,
    uint16_t *moe_out,
    cudaStream_t stream
) {
    dim3 gu_grid(64, 8);
    moe_gate_up_swiglu_bf16_kernel<<<gu_grid, 256, 0, stream>>>(
        x, top_idx, gu_bf16, exp_act_buf);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    dim3 dn_grid(256, 8);
    moe_down_bf16_kernel<<<dn_grid, 256, 0, stream>>>(
        exp_act_buf, top_idx, dn_bf16, exp_out_buf);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    moe_weighted_sum_kernel<<<8, 256, 0, stream>>>(exp_out_buf, top_w, moe_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_shared_and_add_naive(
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
    cudaStream_t stream
) {
    cudaError_t err;
    err = qw_gemv_bf16_naive(shared_gate, x, sh_gate_buf, 512, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemv_bf16_naive(shared_up, x, sh_up_buf, 512, 2048, stream);
    if (err != cudaSuccess) return err;
    swiglu_inplace_kernel<<<2, 256, 0, stream>>>(sh_gate_buf, sh_up_buf, 512);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_gemv_bf16_naive(shared_down, sh_gate_buf, sh_down_buf, 2048, 512, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemv_bf16_naive(shared_gate_inp, x, sh_scalar_buf, 1, 2048, stream);
    if (err != cudaSuccess) return err;
    moe_shared_combine_kernel<<<8, 256, 0, stream>>>(moe_out, sh_down_buf, sh_scalar_buf, mlp_out);
    return cudaGetLastError();
}
