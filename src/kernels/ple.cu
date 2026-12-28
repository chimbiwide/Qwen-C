#include "ple.h"
#include "common.cuh"
#include "gemv.h"
#include "norm.h"

__global__ void ple_gate_kernel(
    const uint16_t * __restrict__ key_normed,
    const uint16_t * __restrict__ query_normed,
    const uint16_t * __restrict__ val,
    uint16_t * __restrict__ gated_out
) {
    int s = blockIdx.x;
    if (s >= 4) return;

    const uint16_t *ks = key_normed + (size_t)s * 2048;
    const uint16_t *qs = query_normed + (size_t)s * 2048;
    uint16_t *gs = gated_out + (size_t)s * 2048;

    __shared__ float smem[8];
    float dot = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        uint16_t prod = qw_f32_to_bf16(qw_bf16_to_f32(ks[i]) * qw_bf16_to_f32(qs[i]));
        dot += qw_bf16_to_f32(prod);
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    dot = warp_sum_f32(dot);
    if (lane == 0) smem[warp] = dot;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
            /* Match modeling_qwen4_moe.py:981-983 BF16 gate steps. */
            uint16_t dot_b = qw_f32_to_bf16(tot);
            uint16_t g_b = qw_f32_to_bf16(qw_bf16_to_f32(dot_b) * rsqrtf(2048.0f));
            float gf = qw_bf16_to_f32(g_b);
            float sign = (gf > 0.0f) ? 1.0f : ((gf < 0.0f) ? -1.0f : 0.0f);
            float mag = fmaxf(fabsf(gf), 1e-6f);
            uint16_t mag_b = qw_f32_to_bf16(sqrtf(mag));
            uint16_t signed_b = qw_f32_to_bf16(qw_bf16_to_f32(mag_b) * sign);
            smem[0] = qw_bf16_to_f32(bf16_sigmoid(signed_b));
        }
    }
    __syncthreads();

    float sig = smem[0];
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        gs[i] = qw_f32_to_bf16(sig * qw_bf16_to_f32(val[i]));
    }
}

__global__ void ple_dilated_conv_step_kernel(
    const uint16_t * __restrict__ gated,
    const uint16_t * __restrict__ gated_normed,
    const uint16_t * __restrict__ conv_w,
    uint16_t * __restrict__ conv_state,
    uint16_t * __restrict__ ple_out
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    uint16_t *st = conv_state + (size_t)c * 9;
    const uint16_t *w = conv_w + (size_t)c * 4;
    uint16_t cur = gated_normed[c];

    /* kernel=4, dilation=3: taps at t-9 (st[0]), t-6 (st[3]), t-3 (st[6]), t (cur). */
    float acc = qw_bf16_to_f32(w[0]) * qw_bf16_to_f32(st[0])
              + qw_bf16_to_f32(w[1]) * qw_bf16_to_f32(st[3])
              + qw_bf16_to_f32(w[2]) * qw_bf16_to_f32(st[6])
              + qw_bf16_to_f32(w[3]) * qw_bf16_to_f32(cur);

    for (int j = 0; j < 8; j++) {
        st[j] = st[j + 1];
    }
    st[8] = cur;

    uint16_t conv_act = bf16_silu(qw_f32_to_bf16(acc));
    ple_out[c] = qw_f32_to_bf16(qw_bf16_to_f32(gated[c]) + qw_bf16_to_f32(conv_act));
}

__global__ void add_bf16_inplace_kernel(uint16_t *dst, const uint16_t *src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = qw_f32_to_bf16(qw_bf16_to_f32(dst[i]) + qw_bf16_to_f32(src[i]));
}

extern "C" cudaError_t qw_ple_step_naive(
    const uint16_t *emb_bf16,
    const uint16_t *res_hc,
    const uint16_t *key_proj,
    const uint16_t *value_proj,
    const uint16_t *norm_key,
    const uint16_t *norm_query,
    const uint16_t *norm_conv,
    const uint16_t *conv1d_w,
    uint16_t *conv_state,
    uint16_t *ple_out,
    uint16_t *buf_key,
    uint16_t *buf_query,
    uint16_t *buf_val,
    uint16_t *buf_gated,
    uint16_t *buf_norm_conv,
    float eps,
    cudaStream_t stream
) {
    cudaError_t err;
    err = qw_gemv_bf16_naive(key_proj, emb_bf16, buf_key, 8192, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_rmsnorm_bf16_naive(buf_key, norm_key, buf_key, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;

    err = qw_gemv_bf16_naive(value_proj, emb_bf16, buf_val, 2048, 2048, stream);
    if (err != cudaSuccess) return err;

    err = qw_rmsnorm_bf16_naive(res_hc, norm_query, buf_query, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;

    ple_gate_kernel<<<4, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    err = qw_rmsnorm_bf16_naive(buf_gated, norm_conv, buf_norm_conv, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;

    ple_dilated_conv_step_kernel<<<32, 256, 0, stream>>>(
        buf_gated, buf_norm_conv, conv1d_w, conv_state, ple_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_add_bf16_inplace_naive(
    uint16_t *dst,
    const uint16_t *src,
    int n,
    cudaStream_t stream
) {
    if (n <= 0) return cudaErrorInvalidValue;
    int blocks = (n + 255) / 256;
    add_bf16_inplace_kernel<<<blocks, 256, 0, stream>>>(dst, src, n);
    return cudaGetLastError();
}
