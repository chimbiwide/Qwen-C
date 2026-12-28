#include "prefill_ops.h"
#include "common.cuh"
#include "gemm_naive.h"
#include "qsa.h"

/* --- Batched RMSNorm (1+w), alias-safe --- */
__global__ void rmsnorm_bf16_chunk_kernel(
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
    const uint16_t *xg = x + row_off;
    const uint16_t *wg = weight_shared ? w : (w + (size_t)g * (size_t)dim);
    uint16_t *og = out + row_off;

    __shared__ float smem[8];
    __shared__ float s_inv;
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
        if (lane == 0) s_inv = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();

    float inv_rms = s_inv;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = qw_bf16_to_f32(xg[i]) * inv_rms;
        float s = 1.0f + qw_bf16_to_f32(wg[i]);
        og[i] = qw_f32_to_bf16(v * s);
    }
}

extern "C" cudaError_t qw_rmsnorm_bf16_chunk_naive(
    const uint16_t *x,
    const uint16_t *w,
    uint16_t *out,
    int T,
    int groups,
    int dim,
    int weight_shared,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0 || groups <= 0 || dim <= 0) return cudaErrorInvalidValue;
    int threads = (dim <= 128) ? 128 : 256;
    dim3 grid(groups, T);
    rmsnorm_bf16_chunk_kernel<<<grid, threads, 0, stream>>>(
        x, w, out, T, groups, dim, weight_shared, eps);
    return cudaGetLastError();
}

/* --- Batched HC --- */
__global__ void hc_silu_div4_chunk_kernel(uint16_t *lo, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(lo[i]) * 0.25f);
    lo[i] = bf16_silu(scaled);
}

__global__ void hc_gate_mean_chunk_kernel(
    const uint16_t * __restrict__ up,
    const uint16_t * __restrict__ xn,
    uint16_t * __restrict__ mixed_out,
    int T
) {
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= 2048) return;

    const uint16_t *up_t = up + (size_t)t * 8192u;
    const uint16_t *xn_t = xn + (size_t)t * 8192u;
    float sum = 0.0f;
    for (int s = 0; s < 4; s++) {
        int idx = s * 2048 + d;
        uint16_t g = bf16_sigmoid(up_t[idx]);
        uint16_t prod = qw_f32_to_bf16(qw_bf16_to_f32(g) * qw_bf16_to_f32(xn_t[idx]));
        sum += qw_bf16_to_f32(prod);
    }
    mixed_out[(size_t)t * 2048u + (size_t)d] = qw_f32_to_bf16(sum * 0.25f);
}

__global__ void hc_inject_act_chunk_kernel(uint16_t *inject, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(inject[i]) * 0.25f);
    uint16_t sig = bf16_sigmoid(scaled);
    inject[i] = qw_f32_to_bf16(2.0f * qw_bf16_to_f32(sig));
}

__global__ void hc_scatter_add_chunk_kernel(
    uint16_t * __restrict__ res_hc,
    const uint16_t * __restrict__ branch,
    const uint16_t * __restrict__ inject,
    int T
) {
    int t = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || idx >= 8192) return;

    int s = idx >> 11;
    int d = idx & 2047;
    size_t r_off = (size_t)t * 8192u + (size_t)idx;
    uint16_t inj = qw_f32_to_bf16(
        qw_bf16_to_f32(branch[(size_t)t * 2048u + (size_t)d]) *
        qw_bf16_to_f32(inject[(size_t)t * 4u + (size_t)s]));
    res_hc[r_off] = qw_f32_to_bf16(qw_bf16_to_f32(res_hc[r_off]) + qw_bf16_to_f32(inj));
}

extern "C" cudaError_t qw_hc_mix_chunk_naive(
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
    int T,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    err = qw_rmsnorm_bf16_chunk_naive(res_hc, hc_norm, xn_buf, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;

    err = qw_gemm_bf16_naive(mix_down, xn_buf, lo_buf, T, 256, 8192, stream);
    if (err != cudaSuccess) return err;

    int n_lo = T * 256;
    hc_silu_div4_chunk_kernel<<<(n_lo + 255) / 256, 256, 0, stream>>>(lo_buf, n_lo);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    err = qw_gemm_bf16_naive(mix_up, lo_buf, up_buf, T, 8192, 256, stream);
    if (err != cudaSuccess) return err;

    dim3 gm_grid(8, T);
    hc_gate_mean_chunk_kernel<<<gm_grid, 256, 0, stream>>>(up_buf, xn_buf, mixed_out, T);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (block_inject != NULL && inject_out != NULL) {
        err = qw_gemm_bf16_naive(block_inject, xn_buf, inject_out, T, 4, 8192, stream);
        if (err != cudaSuccess) return err;
        int n_inj = T * 4;
        hc_inject_act_chunk_kernel<<<(n_inj + 255) / 256, 256, 0, stream>>>(inject_out, n_inj);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

extern "C" cudaError_t qw_hc_scatter_add_chunk_naive(
    uint16_t *res_hc,
    const uint16_t *branch,
    const uint16_t *inject,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    dim3 grid(32, T);
    hc_scatter_add_chunk_kernel<<<grid, 256, 0, stream>>>(res_hc, branch, inject, T);
    return cudaGetLastError();
}

/* --- Batched PLE --- */
__global__ void ple_gate_chunk_kernel(
    const uint16_t * __restrict__ key_normed,
    const uint16_t * __restrict__ query_normed,
    const uint16_t * __restrict__ val,
    uint16_t * __restrict__ gated_out,
    int T
) {
    int s = blockIdx.x;
    int t = blockIdx.y;
    if (s >= 4 || t >= T) return;

    size_t row_off = ((size_t)t * 4u + (size_t)s) * 2048u;
    const uint16_t *ks = key_normed + row_off;
    const uint16_t *qs = query_normed + row_off;
    const uint16_t *vt = val + (size_t)t * 2048u;
    uint16_t *gs = gated_out + row_off;

    __shared__ float smem[8];
    __shared__ float s_sig;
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
            uint16_t dot_b = qw_f32_to_bf16(tot);
            uint16_t g_b = qw_f32_to_bf16(qw_bf16_to_f32(dot_b) * rsqrtf(2048.0f));
            float gf = qw_bf16_to_f32(g_b);
            float sign = (gf > 0.0f) ? 1.0f : ((gf < 0.0f) ? -1.0f : 0.0f);
            float mag = fmaxf(fabsf(gf), 1e-6f);
            uint16_t mag_b = qw_f32_to_bf16(sqrtf(mag));
            uint16_t signed_b = qw_f32_to_bf16(qw_bf16_to_f32(mag_b) * sign);
            s_sig = qw_bf16_to_f32(bf16_sigmoid(signed_b));
        }
    }
    __syncthreads();

    float sig = s_sig;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        gs[i] = qw_f32_to_bf16(sig * qw_bf16_to_f32(vt[i]));
    }
}

__global__ void ple_dilated_conv_chunk_kernel(
    const uint16_t * __restrict__ gated,
    const uint16_t * __restrict__ gated_normed,
    const uint16_t * __restrict__ conv_w,
    uint16_t * __restrict__ conv_state,
    uint16_t * __restrict__ ple_out,
    int T
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    uint16_t *st_mem = conv_state + (size_t)c * 9u;
    const uint16_t *w = conv_w + (size_t)c * 4u;
    float w0 = qw_bf16_to_f32(w[0]);
    float w1 = qw_bf16_to_f32(w[1]);
    float w2 = qw_bf16_to_f32(w[2]);
    float w3 = qw_bf16_to_f32(w[3]);

    uint16_t st[9];
    #pragma unroll
    for (int j = 0; j < 9; j++) st[j] = st_mem[j];

    for (int t = 0; t < T; t++) {
        size_t off = (size_t)t * 8192u + (size_t)c;
        uint16_t cur = gated_normed[off];
        float acc = w0 * qw_bf16_to_f32(st[0])
                  + w1 * qw_bf16_to_f32(st[3])
                  + w2 * qw_bf16_to_f32(st[6])
                  + w3 * qw_bf16_to_f32(cur);
        #pragma unroll
        for (int j = 0; j < 8; j++) st[j] = st[j + 1];
        st[8] = cur;

        uint16_t conv_act = bf16_silu(qw_f32_to_bf16(acc));
        ple_out[off] = qw_f32_to_bf16(qw_bf16_to_f32(gated[off]) + qw_bf16_to_f32(conv_act));
    }

    #pragma unroll
    for (int j = 0; j < 9; j++) st_mem[j] = st[j];
}

extern "C" cudaError_t qw_ple_chunk_naive(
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
    int T,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    err = qw_gemm_bf16_naive(key_proj, emb_bf16, buf_key, T, 8192, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_rmsnorm_bf16_chunk_naive(buf_key, norm_key, buf_key, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;

    err = qw_gemm_bf16_naive(value_proj, emb_bf16, buf_val, T, 2048, 2048, stream);
    if (err != cudaSuccess) return err;

    err = qw_rmsnorm_bf16_chunk_naive(res_hc, norm_query, buf_query, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;

    dim3 g_grid(4, T);
    ple_gate_chunk_kernel<<<g_grid, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated, T);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    err = qw_rmsnorm_bf16_chunk_naive(buf_gated, norm_conv, buf_norm_conv, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;

    ple_dilated_conv_chunk_kernel<<<32, 256, 0, stream>>>(
        buf_gated, buf_norm_conv, conv1d_w, conv_state, ple_out, T);
    return cudaGetLastError();
}

/* --- Batched GDN --- */
__global__ void gdn_conv1d_chunk_kernel(
    const uint16_t * __restrict__ qkv_in,
    const uint16_t * __restrict__ conv_w,
    uint16_t * __restrict__ conv_state,
    uint16_t * __restrict__ qkv_out,
    int T
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    uint16_t *st_mem = conv_state + (size_t)c * 3u;
    const uint16_t *w = conv_w + (size_t)c * 4u;
    float w0 = qw_bf16_to_f32(w[0]);
    float w1 = qw_bf16_to_f32(w[1]);
    float w2 = qw_bf16_to_f32(w[2]);
    float w3 = qw_bf16_to_f32(w[3]);

    uint16_t s0 = st_mem[0], s1 = st_mem[1], s2 = st_mem[2];
    for (int t = 0; t < T; t++) {
        size_t off = (size_t)t * 8192u + (size_t)c;
        uint16_t x = qkv_in[off];
        float acc = w0 * qw_bf16_to_f32(s0)
                  + w1 * qw_bf16_to_f32(s1)
                  + w2 * qw_bf16_to_f32(s2)
                  + w3 * qw_bf16_to_f32(x);
        s0 = s1;
        s1 = s2;
        s2 = x;
        qkv_out[off] = bf16_silu(qw_f32_to_bf16(acc));
    }
    st_mem[0] = s0;
    st_mem[1] = s1;
    st_mem[2] = s2;
}

__global__ void gdn_recurrent_chunk_kernel(
    const uint16_t * __restrict__ qkv_conv,
    const uint16_t * __restrict__ b,
    const uint16_t * __restrict__ a,
    const uint16_t * __restrict__ a_log,
    const uint16_t * __restrict__ dt_bias,
    float * __restrict__ state,
    uint16_t * __restrict__ core_out,
    int T
) {
    int vh = blockIdx.x;
    int vd = threadIdx.x;
    if (vh >= 32 || vd >= 128) return;

    int kh = vh >> 1;
    int lane = vd & 31;
    int warp = vd >> 5;
    float *S = state + (size_t)vh * (128u * 128u);
    float alog_exp = expf(qw_bf16_to_f32(a_log[vh]));
    float dt_b = qw_bf16_to_f32(dt_bias[vh]);

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float red_q[4];
    __shared__ float red_k[4];
    __shared__ float s_qinv;
    __shared__ float s_kinv;
    __shared__ float s_decay;
    __shared__ float s_beta;

    for (int t = 0; t < T; t++) {
        const uint16_t *qt = qkv_conv + (size_t)t * 8192u;
        const uint16_t *q_src = qt + (size_t)kh * 128u;
        const uint16_t *k_src = qt + 2048u + (size_t)kh * 128u;
        const uint16_t *v_src = qt + 4096u + (size_t)vh * 128u;

        float qv = qw_bf16_to_f32(q_src[vd]);
        float kv = qw_bf16_to_f32(k_src[vd]);
        float qsq = warp_sum_f32(qv * qv);
        float ksq = warp_sum_f32(kv * kv);

        if (lane == 0) {
            red_q[warp] = qsq;
            red_k[warp] = ksq;
        }
        __syncthreads();

        if (vd == 0) {
            float q_tot = red_q[0] + red_q[1] + red_q[2] + red_q[3];
            float k_tot = red_k[0] + red_k[1] + red_k[2] + red_k[3];
            s_qinv = rsqrtf(q_tot + 1e-6f) * rsqrtf(128.0f);
            s_kinv = rsqrtf(k_tot + 1e-6f);

            s_beta = qw_bf16_to_f32(bf16_sigmoid(b[(size_t)t * 32u + (size_t)vh]));
            float a_plus_dt = qw_bf16_to_f32(a[(size_t)t * 32u + (size_t)vh]) + dt_b;
            float sp = (a_plus_dt > 20.0f) ? a_plus_dt : log1pf(expf(a_plus_dt));
            s_decay = expf(-alog_exp * sp);
        }
        __syncthreads();

        s_q[vd] = qv * s_qinv;
        s_k[vd] = kv * s_kinv;
        __syncthreads();

        float decay = s_decay;
        float beta = s_beta;

        float kv_mem = 0.0f;
        for (int kd = 0; kd < 128; kd++) {
            float s_val = S[(size_t)kd * 128u + (size_t)vd] * decay;
            S[(size_t)kd * 128u + (size_t)vd] = s_val;
            kv_mem += s_val * s_k[kd];
        }

        float delta = (qw_bf16_to_f32(v_src[vd]) - kv_mem) * beta;

        float out_v = 0.0f;
        for (int kd = 0; kd < 128; kd++) {
            float s_val = S[(size_t)kd * 128u + (size_t)vd] + s_k[kd] * delta;
            S[(size_t)kd * 128u + (size_t)vd] = s_val;
            out_v += s_val * s_q[kd];
        }

        core_out[((size_t)t * 32u + (size_t)vh) * 128u + (size_t)vd] = qw_f32_to_bf16(out_v);
        __syncthreads();
    }
}

extern "C" cudaError_t qw_gdn_conv1d_chunk_naive(
    const uint16_t *qkv_in,
    const uint16_t *conv_w,
    uint16_t *conv_state,
    uint16_t *qkv_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    gdn_conv1d_chunk_kernel<<<32, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gdn_recurrent_chunk_naive(
    const uint16_t *qkv_conv,
    const uint16_t *b,
    const uint16_t *a,
    const uint16_t *a_log,
    const uint16_t *dt_bias,
    float *state,
    uint16_t *core_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    gdn_recurrent_chunk_kernel<<<32, 128, 0, stream>>>(
        qkv_conv, b, a, a_log, dt_bias, state, core_out, T);
    return cudaGetLastError();
}

/* --- Batched QSA --- */
__global__ void apply_partial_rope_chunk_kernel(
    uint16_t * __restrict__ x,
    int T,
    int n_heads,
    int head_dim,
    int start_pos,
    float rope_theta
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int j = threadIdx.x;
    if (h >= n_heads || t >= T || j >= 32) return;

    int pos = start_pos + t;
    double inv_freq = 1.0 / pow((double)rope_theta, (double)(2 * j) / 64.0);
    double angle = (double)pos * inv_freq;
    float cf = qw_bf16_to_f32(qw_f32_to_bf16((float)cos(angle)));
    float sf = qw_bf16_to_f32(qw_f32_to_bf16((float)sin(angle)));

    uint16_t *xh = x + ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
    float x0 = qw_bf16_to_f32(xh[j]);
    float x1 = qw_bf16_to_f32(xh[j + 32]);

    float p0 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * cf));
    float p1 = qw_bf16_to_f32(qw_f32_to_bf16((-x1) * sf));
    float q0 = qw_bf16_to_f32(qw_f32_to_bf16(x1 * cf));
    float q1 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * sf));
    xh[j] = qw_f32_to_bf16(p0 + p1);
    xh[j + 32] = qw_f32_to_bf16(q0 + q1);
}

/* Extract first 512 elements of idx_qk[t, 640] into iq[t, 512] with q_layernorm (1+w). */
__global__ void indexer_prep_iq_chunk_kernel(
    const uint16_t * __restrict__ idx_qk,
    const uint16_t * __restrict__ idx_q_norm,
    int T,
    int start_pos,
    float eps,
    float rope_theta,
    uint16_t * __restrict__ iq_out
) {
    int h = blockIdx.x; /* 0..3 */
    int t = blockIdx.y; /* 0..T-1 */
    int i = threadIdx.x; /* 0..127 */
    if (h >= 4 || t >= T || i >= 128) return;

    const uint16_t *src = idx_qk + (size_t)t * 640u + (size_t)h * 128u;
    float v = qw_bf16_to_f32(src[i]);

    __shared__ float s_red[4];
    __shared__ float s_inv;
    __shared__ uint16_t s_norm[128];

    float sq = warp_sum_f32(v * v);
    if ((i & 31) == 0) s_red[i >> 5] = sq;
    __syncthreads();

    if (i == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_inv = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();

    float nv = v * s_inv * (1.0f + qw_bf16_to_f32(idx_q_norm[i]));
    s_norm[i] = qw_f32_to_bf16(nv);
    __syncthreads();

    uint16_t *dst = iq_out + ((size_t)t * 4u + (size_t)h) * 128u;
    if (i < 32) {
        int pos = start_pos + t;
        double inv_freq = 1.0 / pow((double)rope_theta, (double)(2 * i) / 64.0);
        double angle = (double)pos * inv_freq;
        float cf = qw_bf16_to_f32(qw_f32_to_bf16((float)cos(angle)));
        float sf = qw_bf16_to_f32(qw_f32_to_bf16((float)sin(angle)));
        float x0 = qw_bf16_to_f32(s_norm[i]);
        float x1 = qw_bf16_to_f32(s_norm[i + 32]);
        float p0 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * cf));
        float p1 = qw_bf16_to_f32(qw_f32_to_bf16((-x1) * sf));
        float q0 = qw_bf16_to_f32(qw_f32_to_bf16(x1 * cf));
        float q1 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * sf));
        dst[i] = qw_f32_to_bf16(p0 + p1);
        dst[i + 32] = qw_f32_to_bf16(q0 + q1);
    } else if (i >= 64) {
        dst[i] = s_norm[i];
    }
}

__global__ void indexer_update_tail_and_pool_chunk_kernel(
    const uint16_t * __restrict__ idx_qk,
    const uint16_t * __restrict__ idx_k_norm,
    int start_pos,
    int T,
    float eps,
    float rope_theta,
    uint16_t * __restrict__ tail_buf,
    uint16_t * __restrict__ pooled_k_cache
) {
    int i = threadIdx.x; /* 0..127 */
    if (i >= 128) return;

    __shared__ float s_red[4];
    __shared__ float s_inv;
    __shared__ uint16_t s_knorm[128];

    for (int t = 0; t < T; t++) {
        int pos = start_pos + t;
        int slot = pos & 3;
        const uint16_t *ik_raw = idx_qk + (size_t)t * 640u + 512u;
        tail_buf[slot * 128 + i] = ik_raw[i];
        if (slot != 3) continue;
        __syncthreads();

        float m = 0.25f * (
            qw_bf16_to_f32(tail_buf[0 * 128 + i]) +
            qw_bf16_to_f32(tail_buf[1 * 128 + i]) +
            qw_bf16_to_f32(tail_buf[2 * 128 + i]) +
            qw_bf16_to_f32(tail_buf[3 * 128 + i])
        );
        float mf = qw_bf16_to_f32(qw_f32_to_bf16(m));

        float sq = warp_sum_f32(mf * mf);
        if ((i & 31) == 0) s_red[i >> 5] = sq;
        __syncthreads();

        if (i == 0) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            s_inv = rsqrtf(tot / 128.0f + eps);
        }
        __syncthreads();

        s_knorm[i] = qw_f32_to_bf16(mf * s_inv * (1.0f + qw_bf16_to_f32(idx_k_norm[i])));
        __syncthreads();

        uint16_t *dst = pooled_k_cache + (size_t)(pos >> 2) * 128u;
        if (i < 32) {
            double inv_freq = 1.0 / pow((double)rope_theta, (double)(2 * i) / 64.0);
            double angle = (double)(pos - 3) * inv_freq;
            float cf = qw_bf16_to_f32(qw_f32_to_bf16((float)cos(angle)));
            float sf = qw_bf16_to_f32(qw_f32_to_bf16((float)sin(angle)));
            float x0 = qw_bf16_to_f32(s_knorm[i]);
            float x1 = qw_bf16_to_f32(s_knorm[i + 32]);
            float p0 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * cf));
            float p1 = qw_bf16_to_f32(qw_f32_to_bf16((-x1) * sf));
            float q0 = qw_bf16_to_f32(qw_f32_to_bf16(x1 * cf));
            float q1 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * sf));
            dst[i] = qw_f32_to_bf16(p0 + p1);
            dst[i + 32] = qw_f32_to_bf16(q0 + q1);
        } else if (i >= 64) {
            dst[i] = s_knorm[i];
        }
        __syncthreads();
    }
}

__global__ void indexer_score_blocks_chunk_kernel(
    const uint16_t * __restrict__ iq,       /* [T, 4, 128] */
    const uint16_t * __restrict__ pooled_k, /* [max_blocks, 128] */
    int start_pos,
    int T,
    int score_stride,
    float * __restrict__ scores_out         /* [T, score_stride] */
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.x * 8 + warp_id;
    int t = blockIdx.y;
    if (t >= T) return;

    int num_complete = (start_pos + t + 1) >> 2;
    if (num_complete <= QW_QSA_BUDGET_BLOCKS || b >= num_complete) return;

    const uint16_t *kb = pooled_k + (size_t)b * 128u;
    float k0 = qw_bf16_to_f32(kb[lane]);
    float k1 = qw_bf16_to_f32(kb[lane + 32]);
    float k2 = qw_bf16_to_f32(kb[lane + 64]);
    float k3 = qw_bf16_to_f32(kb[lane + 96]);

    const uint16_t *iq_t = iq + (size_t)t * 512u;
    float total = 0.0f;
    for (int h = 0; h < 4; h++) {
        const uint16_t *qh = iq_t + (size_t)h * 128u;
        float dot = qw_bf16_to_f32(qh[lane])      * k0
                  + qw_bf16_to_f32(qh[lane + 32]) * k1
                  + qw_bf16_to_f32(qh[lane + 64]) * k2
                  + qw_bf16_to_f32(qh[lane + 96]) * k3;
        dot = warp_sum_f32(dot);
        if (lane == 0 && dot > 0.0f) {
            total += dot;
        }
    }
    if (lane == 0) {
        scores_out[(size_t)t * (size_t)score_stride + (size_t)b] = total * rsqrtf(128.0f);
    }
}

__device__ __forceinline__ uint32_t nonneg_f32_to_key_chunk(float x) {
    return (x > 0.0f) ? qw_f32_to_bits(x) : 0u;
}

__global__ void indexer_select_topk_chunk_kernel(
    const float * __restrict__ scores_all,
    int start_pos,
    int T,
    int score_stride,
    int32_t * __restrict__ topk_indices_all
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;

    int pos = start_pos + t;
    int num_complete = (pos + 1) >> 2;
    const float *scores = scores_all + (size_t)t * (size_t)score_stride;
    int32_t *topk_out = topk_indices_all + (size_t)t * (size_t)QW_QSA_TOPK_LEN;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rem;
    __shared__ int s_strict_count;
    __shared__ int32_t s_blocks[QW_QSA_BUDGET_BLOCKS];

    if (num_complete <= QW_QSA_BUDGET_BLOCKS) {
        for (int s = tid; s < 2048; s += blockDim.x) {
            int b = s >> 2;
            topk_out[s] = (b < num_complete) ? s : -1;
        }
        if (tid < 3) {
            int tail_pos = num_complete * 4 + tid;
            topk_out[2048 + tid] = (tail_pos <= pos) ? tail_pos : -1;
        }
        return;
    }

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem = QW_QSA_BUDGET_BLOCKS;
        s_strict_count = 0;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();

        uint32_t pfx = s_prefix;
        uint32_t msk = s_mask;
        for (int b = tid; b < num_complete; b += blockDim.x) {
            uint32_t key = nonneg_f32_to_key_chunk(scores[b]);
            if ((key & msk) == pfx) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0;
            int rem = s_rem;
            uint32_t chosen = 0u;
            for (int bin = 255; bin >= 0; bin--) {
                int c = (int)s_hist[bin];
                if (acc + c >= rem) {
                    chosen = (uint32_t)bin;
                    s_rem = rem - acc;
                    break;
                }
                acc += c;
            }
            s_prefix = pfx | (chosen << shift);
            s_mask = msk | (0xFFu << shift);
        }
        __syncthreads();
    }

    uint32_t thresh = s_prefix;

    for (int b = tid; b < num_complete; b += blockDim.x) {
        if (nonneg_f32_to_key_chunk(scores[b]) > thresh) {
            int slot = atomicAdd(&s_strict_count, 1);
            if (slot < QW_QSA_BUDGET_BLOCKS) {
                s_blocks[slot] = b;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int slot = s_strict_count;
        for (int b = 0; b < num_complete && slot < QW_QSA_BUDGET_BLOCKS; b++) {
            if (nonneg_f32_to_key_chunk(scores[b]) == thresh) {
                s_blocks[slot++] = b;
            }
        }
    }
    __syncthreads();

    for (int k = 2; k <= QW_QSA_BUDGET_BLOCKS; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            int ixj = i | j;
            int32_t a = s_blocks[i];
            int32_t b = s_blocks[ixj];
            int asc = ((i & k) == 0);
            if ((asc && a > b) || (!asc && a < b)) {
                s_blocks[i] = b;
                s_blocks[ixj] = a;
            }
            __syncthreads();
        }
    }

    for (int s = tid; s < 2048; s += blockDim.x) {
        int bi = s >> 2;
        int off = s & 3;
        topk_out[s] = s_blocks[bi] * 4 + off;
    }
    if (tid < 3) {
        int tail_pos = num_complete * 4 + tid;
        topk_out[2048 + tid] = (tail_pos <= pos) ? tail_pos : -1;
    }
}

__global__ void qsa_split_qg_chunk_kernel(
    const uint16_t * __restrict__ qg,
    uint16_t * __restrict__ q_out,
    uint16_t * __restrict__ gate_out,
    int T
) {
    int t = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || idx >= 4096) return;

    int h = idx >> 8;
    int d = idx & 255;
    const uint16_t *qg_t = qg + (size_t)t * 8192u;
    size_t dst = (size_t)t * 4096u + (size_t)idx;
    q_out[dst] = qg_t[h * 512 + d];
    gate_out[dst] = qg_t[h * 512 + 256 + d];
}

__global__ void qsa_attn_chunk_kernel(
    const uint16_t * __restrict__ q_all,
    const uint16_t * __restrict__ gate_all,
    const uint16_t * __restrict__ k_cache,
    const uint16_t * __restrict__ v_cache,
    const int32_t * __restrict__ topk_all,
    uint16_t * __restrict__ attn_gated_all,
    int T
) {
    int qh = blockIdx.x;
    int t_tok = blockIdx.y;
    int tid = threadIdx.x;
    if (qh >= 16 || t_tok >= T) return;
    int kvh = qh >> 3;

    const uint16_t *q = q_all + (size_t)t_tok * 4096u;
    const uint16_t *gate = gate_all + (size_t)t_tok * 4096u;
    const int32_t *topk_indices = topk_all + (size_t)t_tok * (size_t)QW_QSA_TOPK_LEN;
    uint16_t *attn_gated_out = attn_gated_all + (size_t)t_tok * 4096u;

    __shared__ float s_q[256];
    __shared__ float s_scores[QW_QSA_TOPK_LEN];
    __shared__ uint16_t s_probs[QW_QSA_TOPK_LEN];
    __shared__ float s_red[8];
    __shared__ float s_max;
    __shared__ float s_inv_sum;

    s_q[tid] = qw_bf16_to_f32(q[(size_t)qh * 256u + (size_t)tid]);
    __syncthreads();

    int warp_id = tid >> 5;
    int lane = tid & 31;
    for (int s = warp_id; s < QW_QSA_TOPK_LEN; s += 8) {
        int32_t pos = topk_indices[s];
        if (pos < 0) {
            if (lane == 0) s_scores[s] = -INFINITY;
            continue;
        }
        const uint16_t *kt = k_cache + ((size_t)pos * 2u + (size_t)kvh) * 256u;
        float dot = 0.0f;
        for (int d = lane; d < 256; d += 32) {
            dot += s_q[d] * qw_bf16_to_f32(kt[d]);
        }
        dot = warp_sum_f32(dot);
        if (lane == 0) {
            s_scores[s] = qw_bf16_to_f32(qw_f32_to_bf16(dot)) * 0.0625f;
        }
    }
    __syncthreads();

    float local_max = -INFINITY;
    for (int s = tid; s < QW_QSA_TOPK_LEN; s += blockDim.x) {
        local_max = fmaxf(local_max, s_scores[s]);
    }
    local_max = warp_max_f32(local_max);
    if (lane == 0) s_red[warp_id] = local_max;
    __syncthreads();

    if (warp_id == 0) {
        float m = (lane < 8) ? s_red[lane] : -INFINITY;
        m = warp_max_f32(m);
        if (lane == 0) s_max = m;
    }
    __syncthreads();
    float max_val = s_max;

    float local_sum = 0.0f;
    for (int s = tid; s < QW_QSA_TOPK_LEN; s += blockDim.x) {
        float sc = s_scores[s];
        float e = isfinite(sc) ? expf(sc - max_val) : 0.0f;
        s_scores[s] = e;
        local_sum += e;
    }
    local_sum = warp_sum_f32(local_sum);
    if (lane == 0) s_red[warp_id] = local_sum;
    __syncthreads();

    if (warp_id == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) s_inv_sum = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    __syncthreads();
    float inv_sum = s_inv_sum;

    for (int s = tid; s < QW_QSA_TOPK_LEN; s += blockDim.x) {
        s_probs[s] = qw_f32_to_bf16(s_scores[s] * inv_sum);
    }
    __syncthreads();

    float acc = 0.0f;
    for (int s = 0; s < QW_QSA_TOPK_LEN; s++) {
        int32_t pos = topk_indices[s];
        if (pos < 0) continue;
        float w = qw_bf16_to_f32(s_probs[s]);
        if (w == 0.0f) continue;
        const uint16_t *vt = v_cache + ((size_t)pos * 2u + (size_t)kvh) * 256u;
        acc += w * qw_bf16_to_f32(vt[tid]);
    }

    uint16_t out_b = qw_f32_to_bf16(acc);
    uint16_t g_b = bf16_sigmoid(gate[(size_t)qh * 256u + (size_t)tid]);
    attn_gated_out[(size_t)qh * 256u + (size_t)tid] =
        qw_f32_to_bf16(qw_bf16_to_f32(out_b) * qw_bf16_to_f32(g_b));
}

extern "C" cudaError_t qw_qsa_indexer_chunk_naive(
    const uint16_t *idx_qk,
    const uint16_t *idx_q_norm,
    const uint16_t *idx_k_norm,
    int start_pos,
    int T,
    int max_blocks,
    float eps,
    float rope_theta,
    uint16_t *tail_buf,
    uint16_t *pooled_k_cache,
    uint16_t *iq_scratch,
    float *scores_buf,
    int32_t *topk_indices_out,
    cudaStream_t stream
) {
    if (start_pos < 0 || T <= 0) return cudaErrorInvalidValue;
    int last_complete = (start_pos + T) >> 2;
    if (last_complete > max_blocks) return cudaErrorInvalidValue;

    cudaError_t err;
    dim3 iq_grid(4, T);
    indexer_prep_iq_chunk_kernel<<<iq_grid, 128, 0, stream>>>(
        idx_qk, idx_q_norm, T, start_pos, eps, rope_theta, iq_scratch);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    indexer_update_tail_and_pool_chunk_kernel<<<1, 128, 0, stream>>>(
        idx_qk, idx_k_norm, start_pos, T, eps, rope_theta, tail_buf, pooled_k_cache);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (last_complete > QW_QSA_BUDGET_BLOCKS) {
        dim3 sc_grid((last_complete + 7) / 8, T);
        indexer_score_blocks_chunk_kernel<<<sc_grid, 256, 0, stream>>>(
            iq_scratch, pooled_k_cache, start_pos, T, max_blocks, scores_buf);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    indexer_select_topk_chunk_kernel<<<T, 256, 0, stream>>>(
        scores_buf, start_pos, T, max_blocks, topk_indices_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_prep_kv_chunk_naive(
    const uint16_t *qg_interleaved,
    const uint16_t *k_raw,
    const uint16_t *v_raw,
    const uint16_t *q_norm,
    const uint16_t *k_norm,
    int start_pos,
    int T,
    float eps,
    float rope_theta,
    uint16_t *q_out,
    uint16_t *gate_out,
    uint16_t *k_cache,
    uint16_t *v_cache,
    cudaStream_t stream
) {
    if (start_pos < 0 || T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;

    dim3 sp_grid(16, T);
    qsa_split_qg_chunk_kernel<<<sp_grid, 256, 0, stream>>>(qg_interleaved, q_out, gate_out, T);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    err = qw_rmsnorm_bf16_chunk_naive(q_out, q_norm, q_out, T, 16, 256, 1, eps, stream);
    if (err != cudaSuccess) return err;

    dim3 rq_grid(16, T);
    apply_partial_rope_chunk_kernel<<<rq_grid, 32, 0, stream>>>(q_out, T, 16, 256, start_pos, rope_theta);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    uint16_t *k_dst = k_cache + (size_t)start_pos * 512u;
    uint16_t *v_dst = v_cache + (size_t)start_pos * 512u;
    err = qw_rmsnorm_bf16_chunk_naive(k_raw, k_norm, k_dst, T, 2, 256, 1, eps, stream);
    if (err != cudaSuccess) return err;

    dim3 rk_grid(2, T);
    apply_partial_rope_chunk_kernel<<<rk_grid, 32, 0, stream>>>(k_dst, T, 2, 256, start_pos, rope_theta);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    return cudaMemcpyAsync(v_dst, v_raw, (size_t)T * 512u * sizeof(uint16_t),
                           cudaMemcpyDeviceToDevice, stream);
}

extern "C" cudaError_t qw_qsa_attn_chunk_naive(
    const uint16_t *q,
    const uint16_t *gate,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    const int32_t *topk_indices,
    uint16_t *attn_gated_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    dim3 grid(16, T);
    qsa_attn_chunk_kernel<<<grid, 256, 0, stream>>>(
        q, gate, k_cache, v_cache, topk_indices, attn_gated_out, T);
    return cudaGetLastError();
}
