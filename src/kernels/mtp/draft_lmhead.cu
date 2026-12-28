#include "mtp_internal.cuh"

/* ======================= STAGE 9C: NVFP4 DRAFT LM_HEAD GEMV ======================= */

__global__ void gemv_nvfp4_to_f32_naive_kernel(
    const uint8_t * __restrict__ qdata,
    const uint8_t * __restrict__ scales,
    const float * __restrict__ tensor_scale,
    const uint16_t * __restrict__ x,
    float * __restrict__ y_out,
    int M,
    int K
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    static const float fp4_lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    float ts = tensor_scale[0];
    const uint8_t *rq = qdata + (size_t)row * (size_t)(K >> 1);
    const uint8_t *rs = scales + (size_t)row * (size_t)(K >> 4);
    float acc = 0.0f;
    for (int g = 0; g < (K >> 4); g++) {
        float sc = qw_fp8_e4m3_fast(rs[g]) * ts;
        float gacc = 0.0f;
        int k0 = g << 4;
        for (int j = 0; j < 8; j++) {
            uint8_t b = rq[(g << 3) + j];
            gacc = fmaf(fp4_lut[b & 0xFu], qw_bf16_to_f32(x[k0 + j * 2]), gacc);
            gacc = fmaf(fp4_lut[b >> 4], qw_bf16_to_f32(x[k0 + j * 2 + 1]), gacc);
        }
        acc = fmaf(gacc, sc, acc);
    }
    y_out[row] = acc;
}

__global__ void gemv_nvfp4_to_f32_k2048_kernel(
    const uint8_t * __restrict__ qdata,
    const uint8_t * __restrict__ scales,
    const float * __restrict__ tensor_scale,
    const uint16_t * __restrict__ x,
    float * __restrict__ y_out,
    int M
) {
    __shared__ __half2 s_xh[32][33]; /* +1 pad eliminates 32-way smem bank conflicts */
    __shared__ float s_wmax[8];
    __shared__ float s_inv_xmax;
    __shared__ float s_scale;

    int tid = threadIdx.x; /* 0..255 */
    int warp = tid >> 5;
    int lane = tid & 31;

    /* Load x[0..2047] BF16 (1 uint4 = 8 elements per thread) and normalize to |xh| <= 1.0. */
    uint4 xv = ((const uint4 *)x)[tid];
    float f0 = qw_bf16_lo(xv.x), f1 = qw_bf16_hi(xv.x);
    float f2 = qw_bf16_lo(xv.y), f3 = qw_bf16_hi(xv.y);
    float f4 = qw_bf16_lo(xv.z), f5 = qw_bf16_hi(xv.z);
    float f6 = qw_bf16_lo(xv.w), f7 = qw_bf16_hi(xv.w);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                       fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    amax = warp_max_f32(amax);
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float gm = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                         fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
        int ok = (gm >= 1e-35f && isfinite(gm));
        s_inv_xmax = ok ? (1.0f / gm) : 0.0f;
        s_scale = ok ? (gm * tensor_scale[0]) : 0.0f;
    }
    __syncthreads();

    float inv = s_inv_xmax;
    int blk32 = tid >> 3;
    int off4 = (tid & 7) << 2;
    s_xh[blk32][off4 + 0] = __floats2half2_rn(f0 * inv, f1 * inv);
    s_xh[blk32][off4 + 1] = __floats2half2_rn(f2 * inv, f3 * inv);
    s_xh[blk32][off4 + 2] = __floats2half2_rn(f4 * inv, f5 * inv);
    s_xh[blk32][off4 + 3] = __floats2half2_rn(f6 * inv, f7 * inv);
    __syncthreads();

    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    const uint4 *rq = (const uint4 *)(qdata + (size_t)row * 1024u);
    const uint32_t *rs4 = (const uint32_t *)(scales + (size_t)row * 128u);
    uint4 q0 = __ldcs(rq + lane * 2);
    uint4 q1 = __ldcs(rq + lane * 2 + 1);
    uint32_t sc4 = __ldcs(rs4 + lane);

    const __half2 *xh = s_xh[lane];
    float acc = mtp_dot16_nvfp4_prmt_h2(q0.x, q0.y, xh + 0) * qw_fp8_e4m3_fast((uint8_t)(sc4 & 0xFFu));
    acc = fmaf(mtp_dot16_nvfp4_prmt_h2(q0.z, q0.w, xh + 8), qw_fp8_e4m3_fast((uint8_t)((sc4 >> 8) & 0xFFu)), acc);
    acc = fmaf(mtp_dot16_nvfp4_prmt_h2(q1.x, q1.y, xh + 16), qw_fp8_e4m3_fast((uint8_t)((sc4 >> 16) & 0xFFu)), acc);
    acc = fmaf(mtp_dot16_nvfp4_prmt_h2(q1.z, q1.w, xh + 24), qw_fp8_e4m3_fast((uint8_t)(sc4 >> 24)), acc);
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        y_out[row] = acc * s_scale;
    }
}

extern "C" cudaError_t qw_gemv_nvfp4_to_f32_naive(
    const uint8_t *qdata, const uint8_t *scales, const float *tensor_scale,
    const uint16_t *x, float *y_out, int M, int K, cudaStream_t stream
) {
    if (M <= 0 || K <= 0 || (K & 15) != 0) return cudaErrorInvalidValue;
    int blocks = (M + 255) / 256;
    gemv_nvfp4_to_f32_naive_kernel<<<blocks, 256, 0, stream>>>(qdata, scales, tensor_scale, x, y_out, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_nvfp4_to_f32_fast(
    const uint8_t *qdata, const uint8_t *scales, const float *tensor_scale,
    const uint16_t *x, float *y_out, int M, int K, cudaStream_t stream
) {
    if (M <= 0 || K <= 0 || (K & 15) != 0) return cudaErrorInvalidValue;
    if (K != 2048) {
        return qw_gemv_nvfp4_to_f32_naive(qdata, scales, tensor_scale, x, y_out, M, K, stream);
    }
    int blocks = (M + 7) / 8;
    gemv_nvfp4_to_f32_k2048_kernel<<<blocks, 256, 0, stream>>>(qdata, scales, tensor_scale, x, y_out, M);
    return cudaGetLastError();
}

__global__ void gemv_nvfp4_shortlist_to_f32_k2048_kernel(
    const uint8_t * __restrict__ qdata,
    const uint8_t * __restrict__ scales,
    const float * __restrict__ tensor_scale,
    const uint16_t * __restrict__ x,
    float * __restrict__ y_out,
    int v_short,
    int tail_gap,
    int v_eff
) {
    __shared__ __half2 s_xh[32][33]; /* +1 pad eliminates 32-way smem bank conflicts */
    __shared__ float s_wmax[8];
    __shared__ float s_inv_xmax;
    __shared__ float s_scale;

    int tid = threadIdx.x; /* 0..255 */
    int warp = tid >> 5;
    int lane = tid & 31;

    uint4 xv = ((const uint4 *)x)[tid];
    float f0 = qw_bf16_lo(xv.x), f1 = qw_bf16_hi(xv.x);
    float f2 = qw_bf16_lo(xv.y), f3 = qw_bf16_hi(xv.y);
    float f4 = qw_bf16_lo(xv.z), f5 = qw_bf16_hi(xv.z);
    float f6 = qw_bf16_lo(xv.w), f7 = qw_bf16_hi(xv.w);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                       fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    amax = warp_max_f32(amax);
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float gm = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                         fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
        int ok = (gm >= 1e-35f && isfinite(gm));
        s_inv_xmax = ok ? (1.0f / gm) : 0.0f;
        s_scale = ok ? (gm * tensor_scale[0]) : 0.0f;
    }
    __syncthreads();

    float inv = s_inv_xmax;
    int blk32 = tid >> 3;
    int off4 = (tid & 7) << 2;
    s_xh[blk32][off4 + 0] = __floats2half2_rn(f0 * inv, f1 * inv);
    s_xh[blk32][off4 + 1] = __floats2half2_rn(f2 * inv, f3 * inv);
    s_xh[blk32][off4 + 2] = __floats2half2_rn(f4 * inv, f5 * inv);
    s_xh[blk32][off4 + 3] = __floats2half2_rn(f6 * inv, f7 * inv);
    __syncthreads();

    const __half2 *xh = s_xh[lane];
    #pragma unroll
    for (int u = 0; u < 2; u++) {
        int c = blockIdx.x * 16 + u * 8 + warp;
        if (c >= v_eff) break;
        int row = (c < v_short) ? c : (c + tail_gap);
        const uint4 *rq = (const uint4 *)(qdata + (size_t)row * 1024u);
        const uint32_t *rs4 = (const uint32_t *)(scales + (size_t)row * 128u);
        uint4 q0 = __ldcs(rq + lane * 2);
        uint4 q1 = __ldcs(rq + lane * 2 + 1);
        uint32_t sc4 = __ldcs(rs4 + lane);

        float acc = mtp_dot16_nvfp4_prmt_h2(q0.x, q0.y, xh + 0) * qw_fp8_e4m3_fast((uint8_t)(sc4 & 0xFFu));
        acc = fmaf(mtp_dot16_nvfp4_prmt_h2(q0.z, q0.w, xh + 8), qw_fp8_e4m3_fast((uint8_t)((sc4 >> 8) & 0xFFu)), acc);
        acc = fmaf(mtp_dot16_nvfp4_prmt_h2(q1.x, q1.y, xh + 16), qw_fp8_e4m3_fast((uint8_t)((sc4 >> 16) & 0xFFu)), acc);
        acc = fmaf(mtp_dot16_nvfp4_prmt_h2(q1.z, q1.w, xh + 24), qw_fp8_e4m3_fast((uint8_t)(sc4 >> 24)), acc);
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            y_out[c] = acc * s_scale;
        }
    }
}

__global__ void gemv_i8_shortlist_to_f32_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    float * __restrict__ Y_f32,
    int v_short,
    int tail_gap,
    int v_eff,
    int K
) {
    extern __shared__ uint4 s_x8[];
    int tid = threadIdx.x; /* 0..255 */
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k8 = K >> 3;
    int k16 = K >> 4;

    const uint4 *xg = (const uint4 *)X;
    for (int i = tid; i < k8; i += 256) {
        s_x8[i] = xg[i];
    }
    __syncthreads();

    #pragma unroll
    for (int u = 0; u < 2; u++) {
        int c = blockIdx.x * 16 + u * 8 + warp_id;
        if (c >= v_eff) break;
        int row = (c < v_short) ? c : (c + tail_gap);
        const uint4 *wr = (const uint4 *)(W_q + (size_t)row * (size_t)K);
        float acc = 0.0f;
        for (int i = lane; i < k16; i += 32) {
            uint4 q4 = __ldcs(wr + i);
            acc += qw_dot16_i8_bf16u4(q4, s_x8[i * 2], s_x8[i * 2 + 1]);
        }
        float tot = warp_sum_f32(acc);
        if (lane == 0) {
            Y_f32[c] = tot * W_s[row];
        }
    }
}

extern "C" cudaError_t qw_gemv_nvfp4_shortlist_to_f32_fast(
    const uint8_t *qdata, const uint8_t *scales, const float *tensor_scale,
    const uint16_t *x, float *y_out,
    int v_short, int tail_start, int vocab_size, int K, cudaStream_t stream
) {
    if (vocab_size <= 0 || K <= 0 || (K & 15) != 0) return cudaErrorInvalidValue;
    if (tail_start < 0) tail_start = 0;
    if (tail_start > vocab_size) tail_start = vocab_size;
    if (v_short <= 0 || v_short >= tail_start) {
        return qw_gemv_nvfp4_to_f32_fast(qdata, scales, tensor_scale, x, y_out, vocab_size, K, stream);
    }
    if (K != 2048) return cudaErrorInvalidValue;
    int v_eff = v_short + (vocab_size - tail_start);
    int tail_gap = tail_start - v_short;
    int blocks = (v_eff + 15) / 16;
    gemv_nvfp4_shortlist_to_f32_k2048_kernel<<<blocks, 256, 0, stream>>>(
        qdata, scales, tensor_scale, x, y_out, v_short, tail_gap, v_eff);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_i8_shortlist_to_f32_fast(
    const int8_t *W_q, const float *W_s, const uint16_t *x, float *y_out,
    int v_short, int tail_start, int vocab_size, int K, cudaStream_t stream
) {
    if (vocab_size <= 0 || K <= 0 || K > 2048 || (K & 15) != 0) return cudaErrorInvalidValue;
    if (tail_start < 0) tail_start = 0;
    if (tail_start > vocab_size) tail_start = vocab_size;
    if (v_short <= 0 || v_short >= tail_start) {
        return qw_gemv_i8_to_f32_batch_fast(W_q, W_s, x, y_out, 1, vocab_size, K, stream);
    }
    int v_eff = v_short + (vocab_size - tail_start);
    int tail_gap = tail_start - v_short;
    int blocks = (v_eff + 15) / 16;
    size_t smem = (size_t)K * sizeof(uint16_t);
    gemv_i8_shortlist_to_f32_kernel<<<blocks, 256, smem, stream>>>(
        W_q, W_s, x, y_out, v_short, tail_gap, v_eff, K);
    return cudaGetLastError();
}
