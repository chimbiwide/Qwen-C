#include "norm.h"
#include "common.cuh"

__global__ void rmsnorm_bf16_kernel(
    const uint16_t *x,
    const uint16_t * __restrict__ w,
    uint16_t *out,
    int groups,
    int dim,
    int weight_shared,
    float eps
) {
    int g = blockIdx.x;
    if (g >= groups) return;

    const uint16_t *xg = x + (size_t)g * (size_t)dim;
    const uint16_t *wg = weight_shared ? w : (w + (size_t)g * (size_t)dim);
    uint16_t *og = out + (size_t)g * (size_t)dim;

    __shared__ float smem[8];
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = qw_bf16_to_f32(xg[i]);
        sum_sq += v * v;
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum_sq = warp_sum_f32(sum_sq);
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        float tot = (lane < nwarps) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();

    float inv_rms = smem[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = qw_bf16_to_f32(xg[i]) * inv_rms;
        float s = 1.0f + qw_bf16_to_f32(wg[i]);
        og[i] = qw_f32_to_bf16(v * s);
    }
}

__global__ void rmsnorm_gated_bf16_kernel(
    const uint16_t * __restrict__ x,
    const uint16_t * __restrict__ z,
    const uint16_t * __restrict__ w,
    uint16_t * __restrict__ out,
    int heads,
    int dim,
    float eps
) {
    int h = blockIdx.x;
    if (h >= heads) return;

    const uint16_t *xh = x + (size_t)h * (size_t)dim;
    const uint16_t *zh = z + (size_t)h * (size_t)dim;
    uint16_t *oh = out + (size_t)h * (size_t)dim;

    __shared__ float smem[8];
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = qw_bf16_to_f32(xh[i]);
        sum_sq += v * v;
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum_sq = warp_sum_f32(sum_sq);
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        float tot = (lane < nwarps) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();

    float inv_rms = smem[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        uint16_t xn = qw_f32_to_bf16(qw_bf16_to_f32(xh[i]) * inv_rms);
        /* Plain weight (NO +1.0) in BF16, then multiply by fp32 sigmoid(z), cast BF16. */
        uint16_t xw = qw_f32_to_bf16(qw_bf16_to_f32(w[i]) * qw_bf16_to_f32(xn));
        float g = f32_sigmoid(qw_bf16_to_f32(zh[i]));
        oh[i] = qw_f32_to_bf16(qw_bf16_to_f32(xw) * g);
    }
}

extern "C" cudaError_t qw_rmsnorm_bf16_naive(
    const uint16_t *x,
    const uint16_t *w,
    uint16_t *out,
    int groups,
    int dim,
    int weight_shared,
    float eps,
    cudaStream_t stream
) {
    if (groups <= 0 || dim <= 0) return cudaErrorInvalidValue;
    int threads = (dim <= 128) ? 128 : 256;
    rmsnorm_bf16_kernel<<<groups, threads, 0, stream>>>(x, w, out, groups, dim, weight_shared, eps);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_rmsnorm_gated_bf16_naive(
    const uint16_t *x,
    const uint16_t *z,
    const uint16_t *w,
    uint16_t *out,
    int heads,
    int dim,
    float eps,
    cudaStream_t stream
) {
    if (heads <= 0 || dim <= 0) return cudaErrorInvalidValue;
    int threads = (dim <= 128) ? 128 : 256;
    rmsnorm_gated_bf16_kernel<<<heads, threads, 0, stream>>>(x, z, w, out, heads, dim, eps);
    return cudaGetLastError();
}
