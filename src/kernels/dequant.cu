#include "dequant.h"
#include "../fp_formats.h"

static const int NVFP4_GROUP = 16;

__global__ void dequant_fp8_to_f32_kernel(const uint8_t * __restrict__ in, float * __restrict__ out, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        out[i] = qw_fp8_e4m3_to_f32(in[i]);
    }
}

__global__ void dequant_fp8_to_bf16_kernel(const uint8_t * __restrict__ in, uint16_t * __restrict__ out, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        out[i] = qw_f32_to_bf16(qw_fp8_e4m3_to_f32(in[i]));
    }
}

__global__ void dequant_nvfp4_to_f32_kernel(
    const uint8_t * __restrict__ qdata,
    const uint8_t * __restrict__ scales,
    const float * __restrict__ tensor_scale,
    float * __restrict__ out,
    size_t total,
    int rows,
    int cols
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t expert_elems = (size_t)rows * (size_t)cols;

    for (size_t i = idx; i < total; i += stride) {
        size_t e = i / expert_elems;
        uint8_t packed = qdata[i >> 1];
        uint8_t nib = (i & 1u) ? (packed >> 4) : (packed & 0x0Fu);
        float val = qw_fp4_e2m1_to_f32(nib);
        float blk_scale = qw_fp8_e4m3_to_f32(scales[i / NVFP4_GROUP]);
        float eff_scale = blk_scale * tensor_scale[e];
        out[i] = val * eff_scale;
    }
}

__global__ void dequant_nvfp4_to_bf16_kernel(
    const uint8_t * __restrict__ qdata,
    const uint8_t * __restrict__ scales,
    const float * __restrict__ tensor_scale,
    uint16_t * __restrict__ out,
    size_t total,
    int rows,
    int cols
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t expert_elems = (size_t)rows * (size_t)cols;

    for (size_t i = idx; i < total; i += stride) {
        size_t e = i / expert_elems;
        uint8_t packed = qdata[i >> 1];
        uint8_t nib = (i & 1u) ? (packed >> 4) : (packed & 0x0Fu);
        float val = qw_fp4_e2m1_to_f32(nib);
        float blk_scale = qw_fp8_e4m3_to_f32(scales[i / NVFP4_GROUP]);
        float eff_scale = blk_scale * tensor_scale[e];
        out[i] = qw_f32_to_bf16(val * eff_scale);
    }
}

static int grid_for(size_t n, int threads) {
    size_t blocks = 1u + (n - 1u) / (size_t)threads;
    if (blocks > 65535u) blocks = 65535u;
    return (int)blocks;
}

extern "C" cudaError_t qw_dequant_fp8_to_f32_naive(
    const uint8_t *in,
    float *out,
    size_t n,
    cudaStream_t stream
) {
    if (n == 0) return cudaSuccess;
    const int threads = 256;
    dequant_fp8_to_f32_kernel<<<grid_for(n, threads), threads, 0, stream>>>(in, out, n);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_dequant_fp8_to_bf16_naive(
    const uint8_t *in,
    uint16_t *out,
    size_t n,
    cudaStream_t stream
) {
    if (n == 0) return cudaSuccess;
    const int threads = 256;
    dequant_fp8_to_bf16_kernel<<<grid_for(n, threads), threads, 0, stream>>>(in, out, n);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_dequant_nvfp4_to_f32_naive(
    const uint8_t *qdata,
    const uint8_t *scales,
    const float *tensor_scale,
    float *out,
    int n_experts,
    int rows,
    int cols,
    cudaStream_t stream
) {
    if (n_experts <= 0 || rows <= 0 || cols <= 0 || (cols % NVFP4_GROUP) != 0) {
        return cudaErrorInvalidValue;
    }
    size_t total = (size_t)n_experts * (size_t)rows * (size_t)cols;
    const int threads = 256;
    dequant_nvfp4_to_f32_kernel<<<grid_for(total, threads), threads, 0, stream>>>(
        qdata, scales, tensor_scale, out, total, rows, cols);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_dequant_nvfp4_to_bf16_naive(
    const uint8_t *qdata,
    const uint8_t *scales,
    const float *tensor_scale,
    uint16_t *out,
    int n_experts,
    int rows,
    int cols,
    cudaStream_t stream
) {
    if (n_experts <= 0 || rows <= 0 || cols <= 0 || (cols % NVFP4_GROUP) != 0) {
        return cudaErrorInvalidValue;
    }
    size_t total = (size_t)n_experts * (size_t)rows * (size_t)cols;
    const int threads = 256;
    dequant_nvfp4_to_bf16_kernel<<<grid_for(total, threads), threads, 0, stream>>>(
        qdata, scales, tensor_scale, out, total, rows, cols);
    return cudaGetLastError();
}
