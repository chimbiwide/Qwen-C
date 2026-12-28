#include "hc_fast.h"
#include "common.cuh"

__device__ __forceinline__ float hc_bf16_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float hc_bf16_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2(uint16_t lo, uint16_t hi) {
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

template <int DO_SCATTER>
__global__ void hc_norm_scatter_kernel(
    uint16_t *res_hc,
    const uint16_t * __restrict__ branch,
    const uint16_t * __restrict__ inject,
    const uint16_t * __restrict__ hc_norm,
    uint16_t *xn_out,
    float eps
) {
    int s = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 -> 256 * 8 = 2048 */
    if (s >= 4) return;

    uint4 *res4 = (uint4 *)(res_hc + (size_t)s * 2048u);
    /* Prefetch cold HBM hc_norm weight BEFORE scatter & both barriers so HBM latency is 100% hidden! */
    uint4 wv = __ldcs(((const uint4 *)(hc_norm + (size_t)s * 2048u)) + tid);
    uint4 rv = res4[tid];

    float v[8];
    v[0] = hc_bf16_lo(rv.x); v[1] = hc_bf16_hi(rv.x);
    v[2] = hc_bf16_lo(rv.y); v[3] = hc_bf16_hi(rv.y);
    v[4] = hc_bf16_lo(rv.z); v[5] = hc_bf16_hi(rv.z);
    v[6] = hc_bf16_lo(rv.w); v[7] = hc_bf16_hi(rv.w);

    if (DO_SCATTER) {
        float inj = qw_bf16_to_f32(inject[s]);
        uint4 bv = ((const uint4 *)branch)[tid];
        float b[8];
        b[0] = hc_bf16_lo(bv.x); b[1] = hc_bf16_hi(bv.x);
        b[2] = hc_bf16_lo(bv.y); b[3] = hc_bf16_hi(bv.y);
        b[4] = hc_bf16_lo(bv.z); b[5] = hc_bf16_hi(bv.z);
        b[6] = hc_bf16_lo(bv.w); b[7] = hc_bf16_hi(bv.w);

        uint16_t r16[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            uint16_t prod = qw_f32_to_bf16(b[j] * inj);
            r16[j] = qw_f32_to_bf16(v[j] + qw_bf16_to_f32(prod));
            v[j] = qw_bf16_to_f32(r16[j]);
        }
        uint4 out_r;
        out_r.x = pack_bf16x2(r16[0], r16[1]);
        out_r.y = pack_bf16x2(r16[2], r16[3]);
        out_r.z = pack_bf16x2(r16[4], r16[5]);
        out_r.w = pack_bf16x2(r16[6], r16[7]);
        res4[tid] = out_r;
    }

    float sum_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        sum_sq = fmaf(v[j], v[j], sum_sq);
    }

    __shared__ float smem[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sum_sq = warp_sum_f32(sum_sq);
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) smem[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    float inv_rms = smem[0];
    float w[8];
    w[0] = hc_bf16_lo(wv.x); w[1] = hc_bf16_hi(wv.x);
    w[2] = hc_bf16_lo(wv.y); w[3] = hc_bf16_hi(wv.y);
    w[4] = hc_bf16_lo(wv.z); w[5] = hc_bf16_hi(wv.z);
    w[6] = hc_bf16_lo(wv.w); w[7] = hc_bf16_hi(wv.w);

    uint16_t o16[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        o16[j] = qw_f32_to_bf16((v[j] * inv_rms) * (1.0f + w[j]));
    }
    uint4 out_x;
    out_x.x = pack_bf16x2(o16[0], o16[1]);
    out_x.y = pack_bf16x2(o16[2], o16[3]);
    out_x.z = pack_bf16x2(o16[4], o16[5]);
    out_x.w = pack_bf16x2(o16[6], o16[7]);
    ((uint4 *)(xn_out + (size_t)s * 2048u))[tid] = out_x;
}

/*
 * Single-resident-wave fused mix_down [256, 8192] + block_inject [4, 8192]:
 *   grid = 260 (or 256) blocks x 256 threads (8 warps/block -> 260 <= 492 max resident blocks on 82 SMs!).
 *   Each thread reads 4 uint4s (32 BF16s) of W (__ldcs) and 4 uint4s of xn (L1-resident 16 KB).
 */
__global__ void hc_down_inject_kernel(
    const uint16_t * __restrict__ xn,
    const uint16_t * __restrict__ mix_down,
    const uint16_t * __restrict__ block_inject,
    uint16_t * __restrict__ lo_out,
    uint16_t * __restrict__ inject_out
) {
    int row = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */

    const uint4 *w_row = (row < 256)
        ? (const uint4 *)(mix_down + (size_t)row * 8192u)
        : (const uint4 *)(block_inject + (size_t)(row - 256) * 8192u);
    const uint4 *x_u4 = (const uint4 *)xn;

    float acc = 0.0f;
    #pragma unroll
    for (int step = 0; step < 4; step++) {
        int idx = tid + step * 256;
        uint4 wv = __ldcs(w_row + idx);
        uint4 xv = x_u4[idx];
        acc = fmaf(hc_bf16_lo(wv.x), hc_bf16_lo(xv.x), acc);
        acc = fmaf(hc_bf16_hi(wv.x), hc_bf16_hi(xv.x), acc);
        acc = fmaf(hc_bf16_lo(wv.y), hc_bf16_lo(xv.y), acc);
        acc = fmaf(hc_bf16_hi(wv.y), hc_bf16_hi(xv.y), acc);
        acc = fmaf(hc_bf16_lo(wv.z), hc_bf16_lo(xv.z), acc);
        acc = fmaf(hc_bf16_hi(wv.z), hc_bf16_hi(xv.z), acc);
        acc = fmaf(hc_bf16_lo(wv.w), hc_bf16_lo(xv.w), acc);
        acc = fmaf(hc_bf16_hi(wv.w), hc_bf16_hi(xv.w), acc);
    }

    __shared__ float smem[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    acc = warp_sum_f32(acc);
    if (lane == 0) smem[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
            uint16_t raw = qw_f32_to_bf16(tot);
            uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(raw) * 0.25f);
            if (row < 256) {
                lo_out[row] = bf16_silu(scaled);
            } else {
                uint16_t sig = bf16_sigmoid(scaled);
                inject_out[row - 256] = qw_f32_to_bf16(2.0f * qw_bf16_to_f32(sig));
            }
        }
    }
}

/*
 * Zero-smem, zero-__syncthreads() fused mix_up [8192, 256] + sigmoid * xn + mean over 4 streams:
 *   1 warp (32 threads = 4 quarter-warps of 8 lanes, 1 quarter-warp per stream s=0..3) per channel d,
 *   2 warps (64 threads) per CTA -> 1,024 CTAs across 82 SMs (96.1% 13:12 SM wave balance in 1 wave
 *   at 24-26 warps/SM vs 78.0% 4:3 tail at 256 CTAs). Computes all 4 stream sigmoids in parallel.
 */
__global__ void hc_up_gate_mean_kernel(
    const uint16_t * __restrict__ lo,
    const uint16_t * __restrict__ mix_up,
    const uint16_t * __restrict__ xn,
    uint16_t * __restrict__ mixed_out
) {
    int tid = threadIdx.x; /* 0..63 */
    int warp = tid >> 5;   /* 0..1 */
    int lane = tid & 31;
    int s = lane >> 3;     /* 0..3 -> stream */
    int ql = lane & 7;     /* 0..7 -> 32 BF16s per lane */
    uint32_t qmask = 0xFFu << (s * 8);
    int d = blockIdx.x * 2 + warp;
    if (d >= 2048) return;

    const uint4 *lo4 = (const uint4 *)lo;
    uint4 la0 = lo4[ql],      lb0 = lo4[ql + 16];
    uint4 la1 = lo4[ql + 8],  lb1 = lo4[ql + 24];

    const uint4 *wr = (const uint4 *)(mix_up + ((size_t)s * 2048u + (size_t)d) * 256u);
    uint4 wa0 = __ldcs(wr + ql),      wb0 = __ldcs(wr + ql + 16);
    uint4 wa1 = __ldcs(wr + ql + 8),  wb1 = __ldcs(wr + ql + 24);

    float a0 = 0.0f;
    a0 = fmaf(hc_bf16_lo(wa0.x), hc_bf16_lo(la0.x), a0);
    a0 = fmaf(hc_bf16_hi(wa0.x), hc_bf16_hi(la0.x), a0);
    a0 = fmaf(hc_bf16_lo(wa0.y), hc_bf16_lo(la0.y), a0);
    a0 = fmaf(hc_bf16_hi(wa0.y), hc_bf16_hi(la0.y), a0);
    a0 = fmaf(hc_bf16_lo(wa0.z), hc_bf16_lo(la0.z), a0);
    a0 = fmaf(hc_bf16_hi(wa0.z), hc_bf16_hi(la0.z), a0);
    a0 = fmaf(hc_bf16_lo(wa0.w), hc_bf16_lo(la0.w), a0);
    a0 = fmaf(hc_bf16_hi(wa0.w), hc_bf16_hi(la0.w), a0);
    a0 = fmaf(hc_bf16_lo(wb0.x), hc_bf16_lo(lb0.x), a0);
    a0 = fmaf(hc_bf16_hi(wb0.x), hc_bf16_hi(lb0.x), a0);
    a0 = fmaf(hc_bf16_lo(wb0.y), hc_bf16_lo(lb0.y), a0);
    a0 = fmaf(hc_bf16_hi(wb0.y), hc_bf16_hi(lb0.y), a0);
    a0 = fmaf(hc_bf16_lo(wb0.z), hc_bf16_lo(lb0.z), a0);
    a0 = fmaf(hc_bf16_hi(wb0.z), hc_bf16_hi(lb0.z), a0);
    a0 = fmaf(hc_bf16_lo(wb0.w), hc_bf16_lo(lb0.w), a0);
    a0 = fmaf(hc_bf16_hi(wb0.w), hc_bf16_hi(lb0.w), a0);

    float a1 = 0.0f;
    a1 = fmaf(hc_bf16_lo(wa1.x), hc_bf16_lo(la1.x), a1);
    a1 = fmaf(hc_bf16_hi(wa1.x), hc_bf16_hi(la1.x), a1);
    a1 = fmaf(hc_bf16_lo(wa1.y), hc_bf16_lo(la1.y), a1);
    a1 = fmaf(hc_bf16_hi(wa1.y), hc_bf16_hi(la1.y), a1);
    a1 = fmaf(hc_bf16_lo(wa1.z), hc_bf16_lo(la1.z), a1);
    a1 = fmaf(hc_bf16_hi(wa1.z), hc_bf16_hi(la1.z), a1);
    a1 = fmaf(hc_bf16_lo(wa1.w), hc_bf16_lo(la1.w), a1);
    a1 = fmaf(hc_bf16_hi(wa1.w), hc_bf16_hi(la1.w), a1);
    a1 = fmaf(hc_bf16_lo(wb1.x), hc_bf16_lo(lb1.x), a1);
    a1 = fmaf(hc_bf16_hi(wb1.x), hc_bf16_hi(lb1.x), a1);
    a1 = fmaf(hc_bf16_lo(wb1.y), hc_bf16_lo(lb1.y), a1);
    a1 = fmaf(hc_bf16_hi(wb1.y), hc_bf16_hi(lb1.y), a1);
    a1 = fmaf(hc_bf16_lo(wb1.z), hc_bf16_lo(lb1.z), a1);
    a1 = fmaf(hc_bf16_hi(wb1.z), hc_bf16_hi(lb1.z), a1);
    a1 = fmaf(hc_bf16_lo(wb1.w), hc_bf16_lo(lb1.w), a1);
    a1 = fmaf(hc_bf16_hi(wb1.w), hc_bf16_hi(lb1.w), a1);

    float a = a0 + a1;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        a += __shfl_down_sync(qmask, a, off, 8);
    }

    float pf = 0.0f;
    if (ql == 0) {
        uint16_t g = bf16_sigmoid(qw_f32_to_bf16(a));
        uint16_t prod = qw_f32_to_bf16(qw_bf16_to_f32(g) * qw_bf16_to_f32(xn[(size_t)s * 2048u + (size_t)d]));
        pf = qw_bf16_to_f32(prod);
    }
    float p1 = __shfl_sync(0xFFFFFFFFu, pf, 8);
    float p2 = __shfl_sync(0xFFFFFFFFu, pf, 16);
    float p3 = __shfl_sync(0xFFFFFFFFu, pf, 24);
    if (lane == 0) {
        mixed_out[d] = qw_f32_to_bf16((((pf + p1) + p2) + p3) * 0.25f);
    }
}

extern "C" cudaError_t qw_hc_norm_fast(
    const uint16_t *res_hc,
    const uint16_t *hc_norm,
    uint16_t *xn_out,
    float eps,
    cudaStream_t stream
) {
    hc_norm_scatter_kernel<0><<<4, 256, 0, stream>>>(
        (uint16_t *)res_hc, NULL, NULL, hc_norm, xn_out, eps);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_scatter_add_and_norm_fast(
    uint16_t *res_hc,
    const uint16_t *branch,
    const uint16_t *inject,
    const uint16_t *next_hc_norm,
    uint16_t *xn_out,
    float eps,
    cudaStream_t stream
) {
    hc_norm_scatter_kernel<1><<<4, 256, 0, stream>>>(
        res_hc, branch, inject, next_hc_norm, xn_out, eps);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_mix_from_xn_fast(
    const uint16_t *xn_buf,
    const uint16_t *mix_down,
    const uint16_t *mix_up,
    const uint16_t *block_inject,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    uint16_t *lo_buf,
    cudaStream_t stream
) {
    int n_down = (block_inject != NULL && inject_out != NULL) ? 260 : 256;
    hc_down_inject_kernel<<<n_down, 256, 0, stream>>>(
        xn_buf, mix_down, block_inject, lo_buf, inject_out);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    hc_up_gate_mean_kernel<<<1024, 64, 0, stream>>>(lo_buf, mix_up, xn_buf, mixed_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_mix_fast(
    const uint16_t *res_hc,
    const uint16_t *hc_norm,
    const uint16_t *mix_down,
    const uint16_t *mix_up,
    const uint16_t *block_inject,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    uint16_t *xn_buf,
    uint16_t *lo_buf,
    float eps,
    cudaStream_t stream
) {
    cudaError_t err = qw_hc_norm_fast(res_hc, hc_norm, xn_buf, eps, stream);
    if (err != cudaSuccess) return err;
    return qw_hc_mix_from_xn_fast(
        xn_buf, mix_down, mix_up, block_inject, mixed_out, inject_out, lo_buf, stream);
}
