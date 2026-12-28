#include "hc.h"
#include "common.cuh"
#include "gemv.h"
#include "norm.h"

__global__ void hc_silu_div4_kernel(uint16_t *lo, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(lo[i]) * 0.25f);
    lo[i] = bf16_silu(scaled);
}

__global__ void hc_gate_mean_kernel(
    const uint16_t * __restrict__ up,
    const uint16_t * __restrict__ xn,
    uint16_t * __restrict__ mixed_out
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= 2048) return;

    float sum = 0.0f;
    for (int s = 0; s < 4; s++) {
        int idx = s * 2048 + d;
        uint16_t g = bf16_sigmoid(up[idx]);
        uint16_t prod = qw_f32_to_bf16(qw_bf16_to_f32(g) * qw_bf16_to_f32(xn[idx]));
        sum += qw_bf16_to_f32(prod);
    }
    mixed_out[d] = qw_f32_to_bf16(sum * 0.25f);
}

__global__ void hc_inject_act_kernel(uint16_t *inject) {
    int s = threadIdx.x;
    if (s >= 4) return;
    uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(inject[s]) * 0.25f);
    uint16_t sig = bf16_sigmoid(scaled);
    inject[s] = qw_f32_to_bf16(2.0f * qw_bf16_to_f32(sig));
}

__global__ void hc_scatter_add_kernel(
    uint16_t * __restrict__ res_hc,
    const uint16_t * __restrict__ branch,
    const uint16_t * __restrict__ inject
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 8192) return;
    int s = idx >> 11;
    int d = idx & 2047;
    uint16_t inj = qw_f32_to_bf16(qw_bf16_to_f32(branch[d]) * qw_bf16_to_f32(inject[s]));
    res_hc[idx] = qw_f32_to_bf16(qw_bf16_to_f32(res_hc[idx]) + qw_bf16_to_f32(inj));
}

extern "C" cudaError_t qw_hc_mix_naive(
    const uint16_t *res_hc,
    const uint16_t *hc_norm,
    const uint16_t *mix_down,
    const uint16_t *mix_up,
    const uint16_t *block_inject,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    uint16_t *xn_buf,
    uint16_t *lo_buf,
    uint16_t *up_buf,
    float eps,
    cudaStream_t stream
) {
    cudaError_t err;
    err = qw_rmsnorm_bf16_naive(res_hc, hc_norm, xn_buf, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;

    err = qw_gemv_bf16_naive(mix_down, xn_buf, lo_buf, 256, 8192, stream);
    if (err != cudaSuccess) return err;

    hc_silu_div4_kernel<<<1, 256, 0, stream>>>(lo_buf, 256);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    err = qw_gemv_bf16_naive(mix_up, lo_buf, up_buf, 8192, 256, stream);
    if (err != cudaSuccess) return err;

    hc_gate_mean_kernel<<<8, 256, 0, stream>>>(up_buf, xn_buf, mixed_out);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (block_inject != NULL && inject_out != NULL) {
        err = qw_gemv_bf16_naive(block_inject, xn_buf, inject_out, 4, 8192, stream);
        if (err != cudaSuccess) return err;
        hc_inject_act_kernel<<<1, 4, 0, stream>>>(inject_out);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

extern "C" cudaError_t qw_hc_scatter_add_naive(
    uint16_t *res_hc,
    const uint16_t *branch,
    const uint16_t *inject,
    cudaStream_t stream
) {
    hc_scatter_add_kernel<<<32, 256, 0, stream>>>(res_hc, branch, inject);
    return cudaGetLastError();
}
