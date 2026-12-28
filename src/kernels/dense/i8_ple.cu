#include "dense_internal.cuh"

/* ======================= PLE CHUNK & STEP KERNELS ======================= */

__global__ void i8_ple_gate_chunk_kernel(
    const uint16_t * __restrict__ key_normed,
    const uint16_t * __restrict__ query_normed,
    const uint16_t * __restrict__ val,
    uint16_t * __restrict__ gated_out,
    int T
) {
    int t = blockIdx.y;
    int s = blockIdx.x;
    int tid = threadIdx.x;
    if (t >= T || s >= 4) return;
    const uint16_t *kp = key_normed + (size_t)t * 8192u + (size_t)s * 2048u;
    const uint16_t *qp = query_normed + (size_t)t * 8192u + (size_t)s * 2048u;
    const uint16_t *vp = val + (size_t)t * 2048u;
    uint16_t *gp = gated_out + (size_t)t * 8192u + (size_t)s * 2048u;

    float dot = 0.0f;
    for (int d = tid; d < 2048; d += 256) {
        dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(kp[d]) * qw_bf16_to_f32(qp[d])));
    }
    __shared__ float smem[8];
    int lane = tid & 31, warp = tid >> 5;
    dot = warp_sum_f32(dot);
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

__global__ void i8_ple_dilated_conv_chunk_kernel(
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
        uint16_t cur = gated_normed[(size_t)t * 8192u + (size_t)c];
        float acc = w0 * qw_bf16_to_f32(s[0])
                  + w1 * qw_bf16_to_f32(s[3])
                  + w2 * qw_bf16_to_f32(s[6])
                  + w3 * qw_bf16_to_f32(cur);
        #pragma unroll
        for (int j = 0; j < 8; j++) s[j] = s[j + 1];
        s[8] = cur;
        uint16_t ca = bf16_silu(qw_f32_to_bf16(acc));
        ple_out[(size_t)t * 8192u + (size_t)c] =
            qw_f32_to_bf16(qw_bf16_to_f32(gated[(size_t)t * 8192u + (size_t)c]) + qw_bf16_to_f32(ca));
    }
    #pragma unroll
    for (int j = 0; j < 9; j++) st[j] = s[j];
}

/* PLE fast step helpers (shared with ple_fast.cu). */
__global__ void i8_ple_gate_step_kernel(
    const uint16_t * __restrict__ key_normed,
    const uint16_t * __restrict__ query_normed,
    const uint16_t * __restrict__ val,
    uint16_t * __restrict__ gated_out
) {
    int s = blockIdx.x;
    int tid = threadIdx.x;
    if (s >= 4) return;
    uint4 kv = ((const uint4 *)(key_normed + (size_t)s * 2048u))[tid];
    uint4 qv = ((const uint4 *)(query_normed + (size_t)s * 2048u))[tid];
    float dot = 0.0f;
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_lo(kv.x) * qw_bf16_lo(qv.x)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_hi(kv.x) * qw_bf16_hi(qv.x)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_lo(kv.y) * qw_bf16_lo(qv.y)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_hi(kv.y) * qw_bf16_hi(qv.y)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_lo(kv.z) * qw_bf16_lo(qv.z)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_hi(kv.z) * qw_bf16_hi(qv.z)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_lo(kv.w) * qw_bf16_lo(qv.w)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_hi(kv.w) * qw_bf16_hi(qv.w)));
    __shared__ float smem[8];
    int lane = tid & 31, warp = tid >> 5;
    dot = warp_sum_f32(dot);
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
    uint4 vv = ((const uint4 *)val)[tid];
    uint4 gv;
    gv.x = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.x)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.x)));
    gv.y = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.y)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.y)));
    gv.z = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.z)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.z)));
    gv.w = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.w)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.w)));
    ((uint4 *)(gated_out + (size_t)s * 2048u))[tid] = gv;
}

__global__ void i8_ple_dilated_conv_add_kernel(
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
    float acc = qw_bf16_lo(wv.x) * qw_bf16_to_f32(st[0]);
    acc = fmaf(qw_bf16_hi(wv.x), qw_bf16_to_f32(st[3]), acc);
    acc = fmaf(qw_bf16_lo(wv.y), qw_bf16_to_f32(st[6]), acc);
    acc = fmaf(qw_bf16_hi(wv.y), qw_bf16_to_f32(cur), acc);
    #pragma unroll
    for (int j = 0; j < 8; j++) st[j] = st[j + 1];
    st[8] = cur;
    uint16_t conv_act = bf16_silu(qw_f32_to_bf16(acc));
    uint16_t out_v = qw_f32_to_bf16(qw_bf16_to_f32(gated[c]) + qw_bf16_to_f32(conv_act));
    if (ple_out) ple_out[c] = out_v;
    if (add_to_res_hc) res_hc[c] = qw_f32_to_bf16(qw_bf16_to_f32(res_hc[c]) + qw_bf16_to_f32(out_v));
}

/* ======================= UTILITY SCATTER / CLEAR KERNELS ======================= */

typedef struct {
    int32_t tok[8];
} qw_presence_ids8_t;

__global__ void set_presence_batch_kernel(
    uint8_t * __restrict__ d_presence,
    qw_presence_ids8_t ids,
    int n_tokens,
    int vocab_size
) {
    int i = threadIdx.x;
    if (i < n_tokens) {
        int32_t t = ids.tok[i];
        if (t >= 0 && t < vocab_size) d_presence[t] = 1u;
    }
}

__global__ void kv_vram_slot_clear_layers_kernel(
    int32_t *const * __restrict__ d_vram_slot_ptrs,
    int num_layers,
    int first_clear,
    int n_clear
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = num_layers * n_clear;
    if (idx < tot) {
        int l = idx / n_clear;
        int off = idx - l * n_clear;
        d_vram_slot_ptrs[l][first_clear + off] = -1;
    }
}

/* ======================= C EXPORTS ======================= */

extern "C" cudaError_t qw_ple_chunk_i8_naive(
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
    cudaError_t err;
    err = qw_gemm_i8_naive(key_proj_q, key_proj_s, ple_emb, buf_key, T, 8192, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_i8_naive(value_proj_q, value_proj_s, ple_emb, buf_val, T, 2048, 2048, stream);
    if (err != cudaSuccess) return err;
    for (int t = 0; t < T; t++) {
        err = qw_rmsnorm_bf16_naive(buf_key + (size_t)t * 8192u, norm_key, buf_key + (size_t)t * 8192u, 4, 2048, 0, eps, stream);
        if (err != cudaSuccess) return err;
        err = qw_rmsnorm_bf16_naive(res_hc + (size_t)t * 8192u, norm_query, buf_query + (size_t)t * 8192u, 4, 2048, 0, eps, stream);
        if (err != cudaSuccess) return err;
    }
    dim3 ggrid(4, T);
    i8_ple_gate_chunk_kernel<<<ggrid, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated, T);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    for (int t = 0; t < T; t++) {
        err = qw_rmsnorm_bf16_naive(buf_gated + (size_t)t * 8192u, norm_conv, buf_norm_conv + (size_t)t * 8192u, 4, 2048, 0, eps, stream);
        if (err != cudaSuccess) return err;
    }
    i8_ple_dilated_conv_chunk_kernel<<<32, 256, 0, stream>>>(
        buf_gated, buf_norm_conv, conv1d_w, conv_state, ple_out, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_ple_step_i8_fast(
    const uint8_t *ple_fp8, uint16_t *res_hc,
    const int8_t *key_proj_q, const float *key_proj_s,
    const int8_t *value_proj_q, const float *value_proj_s,
    const uint16_t *norm_key, const uint16_t *norm_query,
    const uint16_t *norm_conv, const uint16_t *conv1d_w,
    uint16_t *conv_state, uint16_t *ple_out,
    uint16_t *buf_emb, uint16_t *buf_key, uint16_t *buf_query,
    uint16_t *buf_val, uint16_t *buf_gated, uint16_t *buf_norm_conv,
    int add_to_res_hc, float eps, cudaStream_t stream
) {
    cudaError_t err;
    err = qw_dequant_fp8_to_bf16_naive(ple_fp8, buf_emb, 2048u, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemv2_i8_fast(key_proj_q, key_proj_s, buf_key, 8192, value_proj_q, value_proj_s, buf_val, 2048, buf_emb, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_hc_norm_fast(buf_key, norm_key, buf_key, eps, stream);
    if (err != cudaSuccess) return err;
    err = qw_hc_norm_fast(res_hc, norm_query, buf_query, eps, stream);
    if (err != cudaSuccess) return err;
    i8_ple_gate_step_kernel<<<4, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_hc_norm_fast(buf_gated, norm_conv, buf_norm_conv, eps, stream);
    if (err != cudaSuccess) return err;
    i8_ple_dilated_conv_add_kernel<<<32, 256, 0, stream>>>(
        buf_gated, buf_norm_conv, conv1d_w, conv_state, ple_out, res_hc, add_to_res_hc);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_set_presence_batch_fast(
    uint8_t *d_presence,
    const int32_t *h_tokens,
    int n_tokens,
    int vocab_size,
    cudaStream_t stream
) {
    if (!d_presence || !h_tokens || n_tokens < 0 || n_tokens > 8 || vocab_size <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_tokens == 0) return cudaSuccess;
    qw_presence_ids8_t ids;
    for (int i = 0; i < 8; i++) ids.tok[i] = (i < n_tokens) ? h_tokens[i] : -1;
    set_presence_batch_kernel<<<1, 8, 0, stream>>>(d_presence, ids, n_tokens, vocab_size);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_kv_vram_slot_clear_layers_fast(
    int32_t *const *d_vram_slot_ptrs,
    int num_layers,
    int first_clear,
    int n_clear,
    cudaStream_t stream
) {
    if (!d_vram_slot_ptrs || num_layers <= 0 || first_clear < 0 || n_clear < 0) {
        return cudaErrorInvalidValue;
    }
    if (n_clear == 0) return cudaSuccess;
    int tot = num_layers * n_clear;
    int blocks = (tot + 63) / 64;
    kv_vram_slot_clear_layers_kernel<<<blocks, 64, 0, stream>>>(
        d_vram_slot_ptrs, num_layers, first_clear, n_clear);
    return cudaGetLastError();
}
