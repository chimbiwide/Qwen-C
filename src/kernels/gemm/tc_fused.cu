#include "gemm_internal.cuh"

/* Vectorized uint4 chunk RMSNorm (8 BF16s per load/store, alias-safe). */
__global__ void tc_rmsnorm_bf16_chunk_vec_kernel(
    const uint16_t *x,
    const uint16_t * __restrict__ w,
    uint16_t *out,
    int T,
    int groups,
    int dim,
    int weight_shared,
    float eps
) {
    int g = blockIdx.x;
    int t = blockIdx.y;
    if (g >= groups || t >= T) return;

    size_t row_off = ((size_t)t * (size_t)groups + (size_t)g) * (size_t)dim;
    const uint4 *x8 = (const uint4 *)(x + row_off);
    const uint4 *w8 = (const uint4 *)(weight_shared ? w : (w + (size_t)g * (size_t)dim));
    uint4 *o8 = (uint4 *)(out + row_off);

    int n8 = dim >> 3;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float sum_sq = 0.0f;
    for (int i = tid; i < n8; i += blockDim.x) {
        uint4 v = x8[i];
        float f0 = qw_bf16_lo(v.x), f1 = qw_bf16_hi(v.x);
        float f2 = qw_bf16_lo(v.y), f3 = qw_bf16_hi(v.y);
        float f4 = qw_bf16_lo(v.z), f5 = qw_bf16_hi(v.z);
        float f6 = qw_bf16_lo(v.w), f7 = qw_bf16_hi(v.w);
        sum_sq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, sum_sq))));
        sum_sq = fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, sum_sq))));
    }
    sum_sq = warp_sum_f32(sum_sq);
    __shared__ float smem[8];
    __shared__ float s_inv;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nwarps) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_inv;

    for (int i = tid; i < n8; i += blockDim.x) {
        uint4 xv = x8[i];
        uint4 wv = w8[i];
        uint32_t out_w[4];
        uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
        uint32_t warr[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float x0 = qw_bf16_lo(xarr[j]) * inv;
            float x1 = qw_bf16_hi(xarr[j]) * inv;
            float s0 = 1.0f + qw_bf16_lo(warr[j]);
            float s1 = 1.0f + qw_bf16_hi(warr[j]);
            __nv_bfloat162 p = __floats2bfloat162_rn(x0 * s0, x1 * s1);
            memcpy(&out_w[j], &p, sizeof(uint32_t));
        }
        o8[i] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
}

/* Vectorized warp-per-head GDN gated RMSNorm + optional fused group-128 INT8 quant (0-ULP bit-exact!). */
template <bool WRITE_BF16, bool QUANT_G128>
__global__ void tc_rmsnorm_gated_chunk_kernel(
    const uint16_t * __restrict__ x,   /* [T, 32, 128] */
    const uint16_t * __restrict__ z,   /* [T, 32, 128] */
    const uint16_t * __restrict__ w,   /* [128] (plain weight, NO +1) */
    uint16_t * __restrict__ out_bf16,  /* [T, 32, 128] (when WRITE_BF16) */
    int8_t * __restrict__ out_q,       /* [T, 4096] i8 (when QUANT_G128) */
    float * __restrict__ out_s,        /* [T, 32] f32 (when QUANT_G128) */
    int total_heads,
    float eps
) {
    int warp = threadIdx.x >> 5; /* 0..7 -> 8 heads per CTA */
    int lane = threadIdx.x & 31; /* 0..31 -> 4 dims (uint2) per lane */
    int h = blockIdx.x * 8 + warp;
    if (h >= total_heads) return;

    size_t off = (size_t)h * 128u + (size_t)lane * 4u;
    uint2 xv = *(const uint2 *)(x + off);
    uint2 zv = *(const uint2 *)(z + off);
    uint2 wv = *(const uint2 *)(w + (size_t)lane * 4u);

    float xf[4] = {
        qw_bf16_lo(xv.x), qw_bf16_hi(xv.x),
        qw_bf16_lo(xv.y), qw_bf16_hi(xv.y)
    };
    float zf[4] = {
        qw_bf16_lo(zv.x), qw_bf16_hi(zv.x),
        qw_bf16_lo(zv.y), qw_bf16_hi(zv.y)
    };
    float wf[4] = {
        qw_bf16_lo(wv.x), qw_bf16_hi(wv.x),
        qw_bf16_lo(wv.y), qw_bf16_hi(wv.y)
    };

    float sq = xf[0] * xf[0] + xf[1] * xf[1] + xf[2] * xf[2] + xf[3] * xf[3];
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    uint16_t o16[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        uint16_t xn = qw_f32_to_bf16(xf[k] * inv_rms);
        uint16_t xw = qw_f32_to_bf16(wf[k] * qw_bf16_to_f32(xn));
        float g = 1.0f / (1.0f + expf(-zf[k]));
        o16[k] = qw_f32_to_bf16(qw_bf16_to_f32(xw) * g);
    }
    if constexpr (WRITE_BF16) {
        uint2 ov = make_uint2(
            qw_pack_bf16x2(o16[0], o16[1]),
            qw_pack_bf16x2(o16[2], o16[3])
        );
        *(uint2 *)(out_bf16 + off) = ov;
    }
    if constexpr (QUANT_G128) {
        float f0 = qw_bf16_to_f32(o16[0]);
        float f1 = qw_bf16_to_f32(o16[1]);
        float f2 = qw_bf16_to_f32(o16[2]);
        float f3 = qw_bf16_to_f32(o16[3]);
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
        float scale = amax * (1.0f / 127.0f);
        float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (lane == 0) out_s[h] = scale;
        ((uint32_t *)(out_q + (size_t)h * 128u))[lane] =
            tc_pack4_s8(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s);
    }
}

__global__ void tc_embed_repeat_hc_chunk_kernel(
    const uint16_t * __restrict__ embed_in, /* [T, 2048] */
    uint16_t * __restrict__ res_hc_out,     /* [T, 8192] */
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int d8 = threadIdx.x; /* 0..255 */
    uint4 v = *((const uint4 *)(embed_in + (size_t)t * 2048u) + d8);
    uint4 *dst = (uint4 *)(res_hc_out + (size_t)t * 8192u);
    dst[0 * 256 + d8] = v;
    dst[1 * 256 + d8] = v;
    dst[2 * 256 + d8] = v;
    dst[3 * 256 + d8] = v;
}

__global__ void tc_ple_gate_chunk_kernel(
    const uint16_t * __restrict__ key_normed,
    const uint16_t * __restrict__ query_normed,
    const uint16_t * __restrict__ val,
    uint16_t * __restrict__ gated_out,
    int T
) {
    int s = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    if (s >= 4 || t >= T) return;

    const uint16_t *kp = key_normed + ((size_t)t * 4u + (size_t)s) * 2048u;
    const uint16_t *qp = query_normed + ((size_t)t * 4u + (size_t)s) * 2048u;
    const uint16_t *vp = val + (size_t)t * 2048u;
    uint16_t *gp = gated_out + ((size_t)t * 4u + (size_t)s) * 2048u;

    __shared__ float smem[8];
    float dot = 0.0f;
    for (int d = tid; d < 2048; d += 256) {
        uint16_t p = qw_f32_to_bf16(qw_bf16_to_f32(kp[d]) * qw_bf16_to_f32(qp[d]));
        dot += qw_bf16_to_f32(p);
    }
    dot = warp_sum_f32(dot);
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) smem[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
            uint16_t db = qw_f32_to_bf16(tot);
            uint16_t gb = qw_f32_to_bf16(qw_bf16_to_f32(db) * rsqrtf(2048.0f));
            float gf = qw_bf16_to_f32(gb);
            float sign = (gf > 0.0f) ? 1.0f : ((gf < 0.0f) ? -1.0f : 0.0f);
            uint16_t mb = qw_f32_to_bf16(sqrtf(fmaxf(fabsf(gf), 1e-6f)));
            uint16_t sb = qw_f32_to_bf16(qw_bf16_to_f32(mb) * sign);
            smem[0] = qw_bf16_to_f32(bf16_sigmoid(sb));
        }
    }
    __syncthreads();
    float sig = smem[0];
    for (int d = tid; d < 2048; d += 256) {
        gp[d] = qw_f32_to_bf16(sig * qw_bf16_to_f32(vp[d]));
    }
}

__global__ void tc_ple_dilated_conv_chunk_kernel(
    const uint16_t * __restrict__ gated,
    const uint16_t * __restrict__ gated_normed,
    const uint16_t * __restrict__ conv_w,
    uint16_t * __restrict__ conv_state,
    uint16_t * __restrict__ ple_out,
    int T
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    uint16_t *st = conv_state + (size_t)c * 9u;
    float w0 = qw_bf16_to_f32(conv_w[c * 4 + 0]);
    float w1 = qw_bf16_to_f32(conv_w[c * 4 + 1]);
    float w2 = qw_bf16_to_f32(conv_w[c * 4 + 2]);
    float w3 = qw_bf16_to_f32(conv_w[c * 4 + 3]);

    uint16_t s[9];
    #pragma unroll
    for (int j = 0; j < 9; j++) s[j] = st[j];

    for (int t = 0; t < T; t++) {
        size_t off = (size_t)t * 8192u + (size_t)c;
        uint16_t cur = gated_normed[off];
        float acc = w0 * qw_bf16_to_f32(s[0])
                  + w1 * qw_bf16_to_f32(s[3])
                  + w2 * qw_bf16_to_f32(s[6])
                  + w3 * qw_bf16_to_f32(cur);
        #pragma unroll
        for (int j = 0; j < 8; j++) s[j] = s[j + 1];
        s[8] = cur;
        uint16_t ca = bf16_silu(qw_f32_to_bf16(acc));
        ple_out[off] = qw_f32_to_bf16(qw_bf16_to_f32(gated[off]) + qw_bf16_to_f32(ca));
    }
    #pragma unroll
    for (int j = 0; j < 9; j++) st[j] = s[j];
}

__global__ void tc_swiglu_inplace_kernel(uint16_t *gate, const uint16_t *up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    gate[i] = qw_f32_to_bf16(f32_silu(qw_bf16_to_f32(gate[i])) * qw_bf16_to_f32(up[i]));
}

/* Fused SwiGLU(gate, up) + group-128 INT8 quant (K=512 -> 4 groups/tok; 0-ULP exact to swiglu+quant!). */
__global__ void tc_swiglu_quant_g128_kernel(
    const uint16_t * __restrict__ gate,
    const uint16_t * __restrict__ up,
    int8_t * __restrict__ out_q,
    float * __restrict__ out_s,
    int T,
    int K
) {
    int ng = K >> 7;
    int g_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (g_idx >= T * ng) return;
    int t = g_idx / ng;
    int g = g_idx - t * ng;

    size_t off = (size_t)t * (size_t)K + (size_t)(g << 7);
    uint2 gv = ((const uint2 *)(gate + off))[lane];
    uint2 uv = ((const uint2 *)(up + off))[lane];

    float f0 = qw_bf16_to_f32(qw_f32_to_bf16(f32_silu(qw_bf16_lo(gv.x)) * qw_bf16_lo(uv.x)));
    float f1 = qw_bf16_to_f32(qw_f32_to_bf16(f32_silu(qw_bf16_hi(gv.x)) * qw_bf16_hi(uv.x)));
    float f2 = qw_bf16_to_f32(qw_f32_to_bf16(f32_silu(qw_bf16_lo(gv.y)) * qw_bf16_lo(uv.y)));
    float f3 = qw_bf16_to_f32(qw_f32_to_bf16(f32_silu(qw_bf16_hi(gv.y)) * qw_bf16_hi(uv.y)));

    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    float scale = amax * (1.0f / 127.0f);
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) out_s[(size_t)t * (size_t)ng + (size_t)g] = scale;
    ((uint32_t *)(out_q + off))[lane] = tc_pack4_s8(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s);
}

/* Vectorized uint4 MoE + sigmoid(sh_scalar) * sh_down add (256 threads/token = 8 dims/thread, 0 integer div!). */
__global__ void tc_moe_add_shared_chunk_vec_kernel(
    const uint16_t * __restrict__ moe_out,
    const uint16_t * __restrict__ sh_down,
    const uint16_t * __restrict__ sh_scalar,
    uint16_t * __restrict__ branch_out,
    int T
) {
    int t = blockIdx.x;
    int d8 = threadIdx.x; /* 0..255 */
    if (t >= T) return;
    float sig = f32_sigmoid(qw_bf16_to_f32(sh_scalar[t]));
    uint4 mv = ((const uint4 *)(moe_out + (size_t)t * 2048u))[d8];
    uint4 sv = ((const uint4 *)(sh_down + (size_t)t * 2048u))[d8];
    uint32_t ma[4] = {mv.x, mv.y, mv.z, mv.w};
    uint32_t sa[4] = {sv.x, sv.y, sv.z, sv.w};
    uint32_t oa[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float y0 = qw_bf16_lo(ma[j]) + sig * qw_bf16_lo(sa[j]);
        float y1 = qw_bf16_hi(ma[j]) + sig * qw_bf16_hi(sa[j]);
        __nv_bfloat162 p = __floats2bfloat162_rn(y0, y1);
        memcpy(&oa[j], &p, 4);
    }
    ((uint4 *)(branch_out + (size_t)t * 2048u))[d8] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
}

__global__ void tc_moe_add_shared_chunk_kernel(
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

/* ======================= C EXPORTS ======================= */

extern "C" cudaError_t qw_rmsnorm_bf16_chunk_fast(
    const uint16_t *x, const uint16_t *w, uint16_t *out,
    int T, int groups, int dim, int weight_shared, float eps, cudaStream_t stream
) {
    if (T <= 0 || groups <= 0 || dim <= 0) return cudaErrorInvalidValue;
    if ((dim & 7) != 0 || (((uintptr_t)x & 15u) != 0u) || (((uintptr_t)w & 15u) != 0u) || (((uintptr_t)out & 15u) != 0u)) {
        return qw_rmsnorm_bf16_chunk_naive(x, w, out, T, groups, dim, weight_shared, eps, stream);
    }
    int threads = (dim >= 1024) ? 256 : 128;
    dim3 grid(groups, T);
    tc_rmsnorm_bf16_chunk_vec_kernel<<<grid, threads, 0, stream>>>(x, w, out, T, groups, dim, weight_shared, eps);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_rmsnorm_gated_chunk_fast(
    const uint16_t *x, const uint16_t *z, const uint16_t *w,
    uint16_t *out, int T, float eps, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    int total_heads = T * 32;
    int blocks = (total_heads + 7) / 8;
    tc_rmsnorm_gated_chunk_kernel<true, false><<<blocks, 256, 0, stream>>>(
        x, z, w, out, NULL, NULL, total_heads, eps);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_rmsnorm_gated_quant_g128_chunk_fast(
    const uint16_t *x, const uint16_t *z, const uint16_t *w,
    uint16_t *out_bf16, int8_t *out_q, float *out_s,
    int T, float eps, cudaStream_t stream
) {
    if (T <= 0 || out_q == NULL || out_s == NULL) return cudaErrorInvalidValue;
    int total_heads = T * 32;
    int blocks = (total_heads + 7) / 8;
    if (out_bf16 != NULL) {
        tc_rmsnorm_gated_chunk_kernel<true, true><<<blocks, 256, 0, stream>>>(
            x, z, w, out_bf16, out_q, out_s, total_heads, eps);
    } else {
        tc_rmsnorm_gated_chunk_kernel<false, true><<<blocks, 256, 0, stream>>>(
            x, z, w, NULL, out_q, out_s, total_heads, eps);
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_embed_repeat_hc_chunk_fast(
    const uint16_t *embed_in, uint16_t *res_hc_out, int T, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    tc_embed_repeat_hc_chunk_kernel<<<T, 256, 0, stream>>>(embed_in, res_hc_out, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_ple_chunk_i8_fast(
    const uint16_t *ple_emb, const uint16_t *res_hc,
    const int8_t *key_proj_q, const float *key_proj_s,
    const int8_t *value_proj_q, const float *value_proj_s,
    const uint16_t *norm_key, const uint16_t *norm_query,
    const uint16_t *norm_conv, const uint16_t *conv1d_w,
    uint16_t *conv_state, uint16_t *ple_out,
    uint16_t *buf_key, uint16_t *buf_query, uint16_t *buf_val,
    uint16_t *buf_gated, uint16_t *buf_norm_conv,
    int T, float eps, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    if (T >= 64 && qw_gemm_i8_tc_use_w8a8()) {
        int8_t *xq = (int8_t *)buf_query;
        float *xs = (float *)((uint8_t *)buf_query + (((size_t)T * 2048u + 255u) & ~(size_t)255u));
        err = qw_quant_bf16_to_i8_g128(ple_emb, xq, xs, T, 2048, stream);
        if (err != cudaSuccess) return err;
        err = qw_gemm_i8_tc_preq(key_proj_q, key_proj_s, xq, xs, buf_key, T, 8192, 2048, stream);
        if (err != cudaSuccess) return err;
        err = qw_gemm_i8_tc_preq(value_proj_q, value_proj_s, xq, xs, buf_val, T, 2048, 2048, stream);
        if (err != cudaSuccess) return err;
    } else {
        err = qw_gemm_i8_tc(key_proj_q, key_proj_s, ple_emb, buf_key, T, 8192, 2048, stream);
        if (err != cudaSuccess) return err;
        err = qw_gemm_i8_tc(value_proj_q, value_proj_s, ple_emb, buf_val, T, 2048, 2048, stream);
        if (err != cudaSuccess) return err;
    }
    err = qw_rmsnorm_bf16_chunk_fast(buf_key, norm_key, buf_key, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;
    err = qw_rmsnorm_bf16_chunk_fast(res_hc, norm_query, buf_query, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;
    dim3 ggrid(4, T);
    tc_ple_gate_chunk_kernel<<<ggrid, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated, T);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_rmsnorm_bf16_chunk_fast(buf_gated, norm_conv, buf_norm_conv, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;
    tc_ple_dilated_conv_chunk_kernel<<<32, 256, 0, stream>>>(
        buf_gated, buf_norm_conv, conv1d_w, conv_state, ple_out, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_ple_chunk_bf16_fast(
    const uint16_t *ple_emb, const uint16_t *res_hc,
    const uint16_t *key_proj, const uint16_t *value_proj,
    const uint16_t *norm_key, const uint16_t *norm_query,
    const uint16_t *norm_conv, const uint16_t *conv1d_w,
    uint16_t *conv_state, uint16_t *ple_out,
    uint16_t *buf_key, uint16_t *buf_query, uint16_t *buf_val,
    uint16_t *buf_gated, uint16_t *buf_norm_conv,
    int T, float eps, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    err = qw_gemm_bf16_tc(key_proj, ple_emb, buf_key, T, 8192, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_bf16_tc(value_proj, ple_emb, buf_val, T, 2048, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_rmsnorm_bf16_chunk_fast(buf_key, norm_key, buf_key, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;
    err = qw_rmsnorm_bf16_chunk_fast(res_hc, norm_query, buf_query, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;
    dim3 ggrid(4, T);
    tc_ple_gate_chunk_kernel<<<ggrid, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated, T);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_rmsnorm_bf16_chunk_fast(buf_gated, norm_conv, buf_norm_conv, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;
    tc_ple_dilated_conv_chunk_kernel<<<32, 256, 0, stream>>>(
        buf_gated, buf_norm_conv, conv1d_w, conv_state, ple_out, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_shared_and_add_chunk_i8_preq(
    const uint16_t *cur, const int8_t *cur_q, const float *cur_s, const uint16_t *moe_out,
    const int8_t *shared_gate_q, const float *shared_gate_s,
    const int8_t *shared_up_q, const float *shared_up_s,
    const int8_t *shared_down_q, const float *shared_down_s,
    const int8_t *shared_gate_inp_q, const float *shared_gate_inp_s,
    uint16_t *sh_gate, uint16_t *sh_up, uint16_t *sh_down, uint16_t *sh_scalar,
    uint16_t *branch_out, int T, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    if (T >= 64 && qw_gemm_i8_tc_use_w8a8()) {
        const int8_t *xq = cur_q;
        const float *xs = cur_s;
        if (xq == NULL || xs == NULL) {
            int8_t *xq_tmp = (int8_t *)sh_down;
            float *xs_tmp = (float *)((uint8_t *)sh_down + (((size_t)T * 2048u + 255u) & ~(size_t)255u));
            err = qw_quant_bf16_to_i8_g128(cur, xq_tmp, xs_tmp, T, 2048, stream);
            if (err != cudaSuccess) return err;
            xq = xq_tmp;
            xs = xs_tmp;
        }
        err = qw_gemm_i8_tc_preq(shared_gate_q, shared_gate_s, xq, xs, sh_gate, T, 512, 2048, stream);
        if (err != cudaSuccess) return err;
        err = qw_gemm_i8_tc_preq(shared_up_q, shared_up_s, xq, xs, sh_up, T, 512, 2048, stream);
        if (err != cudaSuccess) return err;

        int can_use_br = (branch_out != cur && branch_out != moe_out &&
                          branch_out != sh_gate && branch_out != sh_up && branch_out != sh_down &&
                          (const void *)branch_out != (const void *)cur_q &&
                          (const void *)branch_out != (const void *)cur_s);
        if (can_use_br) {
            int8_t *dq = (int8_t *)branch_out;
            float *ds = (float *)((uint8_t *)branch_out + (((size_t)T * 512u + 255u) & ~(size_t)255u));
            int ng = T * 4;
            tc_swiglu_quant_g128_kernel<<<(ng + 7) / 8, 256, 0, stream>>>(sh_gate, sh_up, dq, ds, T, 512);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            err = qw_gemm_i8_tc_preq(shared_down_q, shared_down_s, dq, ds, sh_down, T, 2048, 512, stream);
            if (err != cudaSuccess) return err;
        } else {
            tc_swiglu_inplace_kernel<<<(T * 512 + 255) / 256, 256, 0, stream>>>(sh_gate, sh_up, T * 512);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            int8_t *dq = (int8_t *)sh_up;
            float *ds = (float *)((uint8_t *)sh_up + (((size_t)T * 512u + 255u) & ~(size_t)255u));
            err = qw_quant_bf16_to_i8_g128(sh_gate, dq, ds, T, 512, stream);
            if (err != cudaSuccess) return err;
            err = qw_gemm_i8_tc_preq(shared_down_q, shared_down_s, dq, ds, sh_down, T, 2048, 512, stream);
            if (err != cudaSuccess) return err;
        }
    } else {
        err = qw_gemm_i8_tc(shared_gate_q, shared_gate_s, cur, sh_gate, T, 512, 2048, stream);
        if (err != cudaSuccess) return err;
        err = qw_gemm_i8_tc(shared_up_q, shared_up_s, cur, sh_up, T, 512, 2048, stream);
        if (err != cudaSuccess) return err;
        tc_swiglu_inplace_kernel<<<(T * 512 + 255) / 256, 256, 0, stream>>>(sh_gate, sh_up, T * 512);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        err = qw_gemm_i8_tc(shared_down_q, shared_down_s, sh_gate, sh_down, T, 2048, 512, stream);
        if (err != cudaSuccess) return err;
    }
    err = qw_gemm_i8_tc(shared_gate_inp_q, shared_gate_inp_s, cur, sh_scalar, T, 1, 2048, stream);
    if (err != cudaSuccess) return err;
    if ((((uintptr_t)moe_out & 15u) == 0u) && (((uintptr_t)sh_down & 15u) == 0u) && (((uintptr_t)branch_out & 15u) == 0u)) {
        tc_moe_add_shared_chunk_vec_kernel<<<T, 256, 0, stream>>>(moe_out, sh_down, sh_scalar, branch_out, T);
    } else {
        tc_moe_add_shared_chunk_kernel<<<(T * 2048 + 255) / 256, 256, 0, stream>>>(
            moe_out, sh_down, sh_scalar, branch_out, T);
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_shared_and_add_chunk_i8_fast(
    const uint16_t *cur, const uint16_t *moe_out,
    const int8_t *shared_gate_q, const float *shared_gate_s,
    const int8_t *shared_up_q, const float *shared_up_s,
    const int8_t *shared_down_q, const float *shared_down_s,
    const int8_t *shared_gate_inp_q, const float *shared_gate_inp_s,
    uint16_t *sh_gate, uint16_t *sh_up, uint16_t *sh_down, uint16_t *sh_scalar,
    uint16_t *branch_out, int T, cudaStream_t stream
) {
    return qw_moe_shared_and_add_chunk_i8_preq(
        cur, NULL, NULL, moe_out,
        shared_gate_q, shared_gate_s, shared_up_q, shared_up_s,
        shared_down_q, shared_down_s, shared_gate_inp_q, shared_gate_inp_s,
        sh_gate, sh_up, sh_down, sh_scalar, branch_out, T, stream);
}

extern "C" cudaError_t qw_moe_shared_and_add_chunk_bf16_fast(
    const uint16_t *cur, const uint16_t *moe_out,
    const uint16_t *shared_gate, const uint16_t *shared_up,
    const uint16_t *shared_down, const uint16_t *shared_gate_inp,
    uint16_t *sh_gate, uint16_t *sh_up, uint16_t *sh_down, uint16_t *sh_scalar,
    uint16_t *branch_out, int T, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    err = qw_gemm_bf16_tc(shared_gate, cur, sh_gate, T, 512, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_bf16_tc(shared_up, cur, sh_up, T, 512, 2048, stream);
    if (err != cudaSuccess) return err;
    tc_swiglu_inplace_kernel<<<(T * 512 + 255) / 256, 256, 0, stream>>>(sh_gate, sh_up, T * 512);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_gemm_bf16_tc(shared_down, sh_gate, sh_down, T, 2048, 512, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_bf16_tc(shared_gate_inp, cur, sh_scalar, T, 1, 2048, stream);
    if (err != cudaSuccess) return err;
    tc_moe_add_shared_chunk_kernel<<<(T * 2048 + 255) / 256, 256, 0, stream>>>(
        moe_out, sh_down, sh_scalar, branch_out, T);
    return cudaGetLastError();
}
