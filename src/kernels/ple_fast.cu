#include "ple_fast.h"
#include "common.cuh"
#include "dequant.h"
#include "gemv_fast.h"
#include "hc_fast.h"

__device__ __forceinline__ float ple_bf16_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float ple_bf16_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t ple_pack_bf16x2(uint16_t lo, uint16_t hi) {
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__global__ void ple_gate_fast_kernel(
    const uint16_t * __restrict__ key_normed,
    const uint16_t * __restrict__ query_normed,
    const uint16_t * __restrict__ val,
    uint16_t * __restrict__ gated_out
) {
    int s = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 -> 256 * 8 = 2048 */
    if (s >= 4) return;

    uint4 kv = ((const uint4 *)(key_normed + (size_t)s * 2048u))[tid];
    uint4 qv = ((const uint4 *)(query_normed + (size_t)s * 2048u))[tid];

    float dot = 0.0f;
    dot += qw_bf16_to_f32(qw_f32_to_bf16(ple_bf16_lo(kv.x) * ple_bf16_lo(qv.x)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(ple_bf16_hi(kv.x) * ple_bf16_hi(qv.x)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(ple_bf16_lo(kv.y) * ple_bf16_lo(qv.y)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(ple_bf16_hi(kv.y) * ple_bf16_hi(qv.y)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(ple_bf16_lo(kv.z) * ple_bf16_lo(qv.z)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(ple_bf16_hi(kv.z) * ple_bf16_hi(qv.z)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(ple_bf16_lo(kv.w) * ple_bf16_lo(qv.w)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(ple_bf16_hi(kv.w) * ple_bf16_hi(qv.w)));

    __shared__ float smem[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    dot = warp_sum_f32(dot);
    if (lane == 0) smem[warp] = dot;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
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
    uint4 vv = ((const uint4 *)val)[tid];
    uint4 gv;
    gv.x = ple_pack_bf16x2(qw_f32_to_bf16(sig * ple_bf16_lo(vv.x)), qw_f32_to_bf16(sig * ple_bf16_hi(vv.x)));
    gv.y = ple_pack_bf16x2(qw_f32_to_bf16(sig * ple_bf16_lo(vv.y)), qw_f32_to_bf16(sig * ple_bf16_hi(vv.y)));
    gv.z = ple_pack_bf16x2(qw_f32_to_bf16(sig * ple_bf16_lo(vv.z)), qw_f32_to_bf16(sig * ple_bf16_hi(vv.z)));
    gv.w = ple_pack_bf16x2(qw_f32_to_bf16(sig * ple_bf16_lo(vv.w)), qw_f32_to_bf16(sig * ple_bf16_hi(vv.w)));
    ((uint4 *)(gated_out + (size_t)s * 2048u))[tid] = gv;
}

__global__ void ple_dilated_conv_add_fast_kernel(
    const uint16_t * __restrict__ gated,
    const uint16_t * __restrict__ gated_normed,
    const uint16_t * __restrict__ conv_w,
    uint16_t * __restrict__ conv_state,
    uint16_t * __restrict__ ple_out,
    uint16_t * __restrict__ res_hc,
    int add_to_res_hc
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    uint16_t *st = conv_state + (size_t)c * 9u;
    uint2 wv = ((const uint2 *)conv_w)[c];
    uint16_t cur = gated_normed[c];

    float acc = ple_bf16_lo(wv.x) * qw_bf16_to_f32(st[0]);
    acc = fmaf(ple_bf16_hi(wv.x), qw_bf16_to_f32(st[3]), acc);
    acc = fmaf(ple_bf16_lo(wv.y), qw_bf16_to_f32(st[6]), acc);
    acc = fmaf(ple_bf16_hi(wv.y), qw_bf16_to_f32(cur), acc);

    #pragma unroll
    for (int j = 0; j < 8; j++) {
        st[j] = st[j + 1];
    }
    st[8] = cur;

    uint16_t conv_act = bf16_silu(qw_f32_to_bf16(acc));
    uint16_t out_v = qw_f32_to_bf16(qw_bf16_to_f32(gated[c]) + qw_bf16_to_f32(conv_act));
    if (ple_out) ple_out[c] = out_v;
    if (add_to_res_hc) {
        res_hc[c] = qw_f32_to_bf16(qw_bf16_to_f32(res_hc[c]) + qw_bf16_to_f32(out_v));
    }
}

extern "C" cudaError_t qw_ple_step_fast(
    const uint8_t *ple_fp8,
    uint16_t *res_hc,
    const uint16_t *key_proj,
    const uint16_t *value_proj,
    const uint16_t *norm_key,
    const uint16_t *norm_query,
    const uint16_t *norm_conv,
    const uint16_t *conv1d_w,
    uint16_t *conv_state,
    uint16_t *ple_out,
    uint16_t *buf_emb,
    uint16_t *buf_key,
    uint16_t *buf_query,
    uint16_t *buf_val,
    uint16_t *buf_gated,
    uint16_t *buf_norm_conv,
    int add_to_res_hc,
    float eps,
    cudaStream_t stream
) {
    cudaError_t err;
    err = qw_dequant_fp8_to_bf16_naive(ple_fp8, buf_emb, 2048u, stream);
    if (err != cudaSuccess) return err;

    err = qw_gemv2_bf16_fast(key_proj, buf_key, 8192, value_proj, buf_val, 2048, buf_emb, 2048, stream);
    if (err != cudaSuccess) return err;

    err = qw_hc_norm_fast(buf_key, norm_key, buf_key, eps, stream);
    if (err != cudaSuccess) return err;

    err = qw_hc_norm_fast(res_hc, norm_query, buf_query, eps, stream);
    if (err != cudaSuccess) return err;

    ple_gate_fast_kernel<<<4, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    err = qw_hc_norm_fast(buf_gated, norm_conv, buf_norm_conv, eps, stream);
    if (err != cudaSuccess) return err;

    ple_dilated_conv_add_fast_kernel<<<32, 256, 0, stream>>>(
        buf_gated, buf_norm_conv, conv1d_w, conv_state, ple_out, res_hc, add_to_res_hc);
    return cudaGetLastError();
}
