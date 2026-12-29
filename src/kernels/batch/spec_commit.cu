#include "batch_internal.cuh"

/* ======================= 1. BATCHED SHORTLIST DRAFT LM_HEAD (B = 1..4) ======================= */

template <int B>
__global__ void bd_gemv_nvfp4_shortlist_to_f32_k2048_kernel(
    const uint8_t * __restrict__ qdata,
    const uint8_t * __restrict__ scales,
    const float * __restrict__ tensor_scale,
    const uint16_t * __restrict__ X,
    float * __restrict__ y_out,
    size_t y_stride,
    int v_short,
    int tail_gap,
    int v_eff
) {
    /* Bank-conflict-free transposed uint4 s_xh[B][8][32] = B * 4 KB (16 KB at B=4 -> 100% occupancy!). */
    __shared__ __align__(16) uint4 s_xh[B][8][32];
    __shared__ float s_wmax[8];
    __shared__ float s_inv_xmax[B];
    __shared__ float s_scale[B];

    int tid = threadIdx.x; /* 0..255 */
    int warp = tid >> 5;
    int lane = tid & 31;
    int lane_idx = tid >> 3; /* 0..31 */
    int seg = tid & 7;       /* 0..7 */
    float ts0 = tensor_scale[0];

    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xv = ((const uint4 *)(X + (size_t)b * 2048u))[tid];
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
            s_inv_xmax[b] = ok ? (1.0f / gm) : 0.0f;
            s_scale[b] = ok ? (gm * ts0) : 0.0f;
        }
        __syncthreads();

        float inv = s_inv_xmax[b];
        __half2 h0 = __floats2half2_rn(f0 * inv, f1 * inv);
        __half2 h1 = __floats2half2_rn(f2 * inv, f3 * inv);
        __half2 h2 = __floats2half2_rn(f4 * inv, f5 * inv);
        __half2 h3 = __floats2half2_rn(f6 * inv, f7 * inv);
        uint4 u_h2;
        memcpy(&u_h2.x, &h0, 4);
        memcpy(&u_h2.y, &h1, 4);
        memcpy(&u_h2.z, &h2, 4);
        memcpy(&u_h2.w, &h3, 4);
        s_xh[b][seg][lane_idx] = u_h2;
        if (b + 1 < B) __syncthreads();
    }
    __syncthreads();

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

        float acc[B];
        __half2 w0, w1, w2, w3, w4, w5, w6, w7;

        qw_decode_fp4x16_h2(q0.x, q0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        float sf = qw_fp8_e4m3_fast((uint8_t)(sc4 & 0xFFu));
        #pragma unroll
        for (int b = 0; b < B; b++) {
            acc[b] = qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_xh[b][0][lane], s_xh[b][1][lane]) * sf;
        }

        qw_decode_fp4x16_h2(q0.z, q0.w, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = qw_fp8_e4m3_fast((uint8_t)((sc4 >> 8) & 0xFFu));
        #pragma unroll
        for (int b = 0; b < B; b++) {
            acc[b] = fmaf(qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_xh[b][2][lane], s_xh[b][3][lane]), sf, acc[b]);
        }

        qw_decode_fp4x16_h2(q1.x, q1.y, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = qw_fp8_e4m3_fast((uint8_t)((sc4 >> 16) & 0xFFu));
        #pragma unroll
        for (int b = 0; b < B; b++) {
            acc[b] = fmaf(qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_xh[b][4][lane], s_xh[b][5][lane]), sf, acc[b]);
        }

        qw_decode_fp4x16_h2(q1.z, q1.w, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = qw_fp8_e4m3_fast((uint8_t)(sc4 >> 24));
        #pragma unroll
        for (int b = 0; b < B; b++) {
            acc[b] = fmaf(qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_xh[b][6][lane], s_xh[b][7][lane]), sf, acc[b]);
            float tot = warp_sum_f32(acc[b]);
            if (lane == 0) {
                y_out[(size_t)b * y_stride + (size_t)c] = tot * s_scale[b];
            }
        }
    }
}

template <int B>
__global__ void bd_gemv_i8_shortlist_to_f32_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    float * __restrict__ Y_f32,
    size_t y_stride,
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
    int bk8 = B * k8;

    const uint4 *xg = (const uint4 *)X;
    for (int i = tid; i < bk8; i += 256) {
        s_x8[i] = xg[i];
    }
    __syncthreads();

    #pragma unroll
    for (int u = 0; u < 2; u++) {
        int c = blockIdx.x * 16 + u * 8 + warp_id;
        if (c >= v_eff) break;
        int row = (c < v_short) ? c : (c + tail_gap);
        const uint4 *wr = (const uint4 *)(W_q + (size_t)row * (size_t)K);
        float acc[B];
        #pragma unroll
        for (int b = 0; b < B; b++) acc[b] = 0.0f;
        for (int i = lane; i < k16; i += 32) {
            uint4 q4 = __ldcs(wr + i);
            bd_dot16_i8_bf16smem_single<B>(q4, s_x8, k8, i, acc);
        }
        float sc = W_s[row];
        #pragma unroll
        for (int b = 0; b < B; b++) {
            float tot = warp_sum_f32(acc[b]);
            if (lane == 0) {
                Y_f32[(size_t)b * y_stride + (size_t)c] = tot * sc;
            }
        }
    }
}

/* ======================= 2. PHASE-D COMMIT, RESTORE & SCATTER HELPERS ======================= */

struct bd_int4_arr { int v[QW_BATCH_MAX]; };
struct bd_ptr8_cu16 { const uint16_t *p[QW_BATCH_SPEC_MAX_M]; };
struct bd_ptr8_u8 { uint8_t *p[QW_BATCH_SPEC_MAX_M]; };
struct bd_i32_8 { int32_t v[QW_BATCH_SPEC_MAX_M]; };

__global__ void bd_spec_commit_gdn_states_kernel(
    bd_ptr4_f32 gdn_state_base,
    const uint16_t * __restrict__ spec_qkv_conv_all,
    const uint16_t * __restrict__ spec_a_all,
    const uint16_t * __restrict__ spec_b_all,
    const uint16_t *const * __restrict__ d_a_log_ptrs,
    const uint16_t *const * __restrict__ d_dt_bias_ptrs,
    bd_int4_arr seq_slots,
    uint32_t commit_mask
) {
    int tile = blockIdx.x;        /* 0..7 -> 16 vd cols */
    int vh = blockIdx.y;          /* 0..31 */
    int gi_b = blockIdx.z;        /* 0..119 = gi * 4 + b */
    int gi = gi_b >> 2;           /* 0..29 */
    int b_seq = gi_b & 3;         /* 0..3 */
    if (((commit_mask >> b_seq) & 1u) == 0u) return;

    int tid = threadIdx.x;        /* 0..127 */
    int warp = tid >> 5;
    int lane = tid & 31;
    int kh = vh >> 1;
    int slot = seq_slots.v[b_seq];

    const uint16_t *qkv_t = spec_qkv_conv_all + ((size_t)gi * (size_t)QW_BATCH_MAX + (size_t)b_seq) * 8192u;
    const uint16_t *a_ptr = spec_a_all + ((size_t)gi * (size_t)QW_BATCH_MAX + (size_t)b_seq) * 32u;
    const uint16_t *b_ptr = spec_b_all + ((size_t)gi * (size_t)QW_BATCH_MAX + (size_t)b_seq) * 32u;
    const uint16_t *a_log = d_a_log_ptrs[gi];
    const uint16_t *dt_bias = d_dt_bias_ptrs[gi];

    const uint16_t *k_src = qkv_t + 2048u + (size_t)kh * 128u;
    const uint16_t *v_src = qkv_t + 4096u + (size_t)vh * 128u;

    __shared__ float s_k[128];
    __shared__ float s_red_k[4];
    __shared__ float s_red[8][16];
    __shared__ float s_delta[16];
    __shared__ float s_decay;
    __shared__ float s_beta;

    float kv = qw_bf16_to_f32(k_src[tid]);
    float k1 = __shfl_down_sync(0xFFFFFFFFu, kv, 16);
    float ksq = fmaf(k1, k1, kv * kv);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        ksq += __shfl_down_sync(0xFFFFFFFFu, ksq, off, 16);
    }
    if (lane == 0) s_red_k[warp] = ksq;
    __syncthreads();

    if (tid == 0) {
        float k_tot = s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3];
        s_red_k[0] = rsqrtf(k_tot + 1e-6f);
        s_beta = qw_bf16_to_f32(bf16_sigmoid(b_ptr[vh]));
        float a_plus_dt = qw_bf16_to_f32(a_ptr[vh]) + qw_bf16_to_f32(dt_bias[vh]);
        float sp = (a_plus_dt > 20.0f) ? a_plus_dt : log1pf(expf(a_plus_dt));
        float g = -expf(qw_bf16_to_f32(a_log[vh])) * sp;
        s_decay = expf(g);
    }
    __syncthreads();

    s_k[tid] = kv * s_red_k[0];
    __syncthreads();

    float decay = s_decay;
    float beta = s_beta;
    int vd_off = tid & 15;
    int kd_grp = tid >> 4;
    int vd = tile * 16 + vd_off;
    float *S = gdn_state_base.p[slot] + (size_t)gi * (32u * 128u * 128u) + (size_t)vh * (128u * 128u) + (size_t)vd;

    float r_s[16];
    float kv_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int kd = kd_grp + i * 8;
        float sv = S[(size_t)kd * 128u] * decay;
        r_s[i] = sv;
        kv_part = fmaf(sv, s_k[kd], kv_part);
    }
    s_red[kd_grp][vd_off] = kv_part;
    __syncthreads();

    if (kd_grp == 0) {
        float kv_mem = s_red[0][vd_off] + s_red[1][vd_off] + s_red[2][vd_off] + s_red[3][vd_off]
                     + s_red[4][vd_off] + s_red[5][vd_off] + s_red[6][vd_off] + s_red[7][vd_off];
        s_delta[vd_off] = (qw_bf16_to_f32(v_src[vd]) - kv_mem) * beta;
    }
    __syncthreads();

    float delta = s_delta[vd_off];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int kd = kd_grp + i * 8;
        float sv = fmaf(s_k[kd], delta, r_s[i]);
        __stcs(&S[(size_t)kd * 128u], sv);
    }
}

__global__ void bd_spec_commit_gdn_convs_kernel(
    bd_ptr4_u16 gdn_conv_base,
    const uint16_t * __restrict__ spec_qkv_in_all,
    bd_int4_arr seq_slots,
    uint32_t commit_mask
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int gi = blockIdx.y;    /* 0..29 */
    int b_seq = blockIdx.z; /* 0..3 */
    if (c >= 8192 || ((commit_mask >> b_seq) & 1u) == 0u) return;

    int slot = seq_slots.v[b_seq];
    uint16_t *st = gdn_conv_base.p[slot] + (size_t)gi * (8192u * 3u) + (size_t)c * 3u;
    uint16_t x = spec_qkv_in_all[((size_t)gi * (size_t)QW_BATCH_MAX + (size_t)b_seq) * 8192u + (size_t)c];
    st[0] = st[1];
    st[1] = st[2];
    st[2] = x;
}

__global__ void bd_spec_commit_ple_convs_kernel(
    bd_ptr4_u16 ple_conv_slots,
    const uint16_t * __restrict__ spec_ple_norm_conv,
    bd_int4_arr seq_slots,
    uint32_t commit_mask
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b_seq = blockIdx.y; /* 0..3 */
    if (c >= 8192 || ((commit_mask >> b_seq) & 1u) == 0u) return;

    int slot = seq_slots.v[b_seq];
    uint16_t *st = ple_conv_slots.p[slot] + (size_t)c * 9u;
    uint16_t s[9];
    #pragma unroll
    for (int j = 0; j < 8; j++) s[j] = st[j + 1];
    s[8] = spec_ple_norm_conv[(size_t)b_seq * 8192u + (size_t)c];
    #pragma unroll
    for (int j = 0; j < 9; j++) st[j] = s[j];
}

__global__ void bd_spec_restore_qsa_tails_kernel(
    uint16_t *const * __restrict__ d_seq0_tail_ptrs,
    bd_ptr4_u16 seq_tail_base,
    bd_ptr4_i32 seq_tp3_base,
    const uint16_t * __restrict__ tail_bak_all,
    const int32_t * __restrict__ tp3_bak_all,
    bd_int4_arr seq_slots,
    uint32_t restore_mask
) {
    int qsa_i = blockIdx.x; /* 0..9 */
    int b_seq = blockIdx.y; /* 0..3 */
    int tid = threadIdx.x;  /* 0..127 */
    if (qsa_i >= QW_KV_NUM_QSA_LAYERS || ((restore_mask >> b_seq) & 1u) == 0u) return;

    int slot = seq_slots.v[b_seq];
    uint16_t *dst_tail = (slot == 0)
        ? d_seq0_tail_ptrs[qsa_i]
        : (seq_tail_base.p[slot] + (size_t)qsa_i * (4u * 128u));
    const uint16_t *src_tail = tail_bak_all + ((size_t)qsa_i * (size_t)QW_BATCH_MAX + (size_t)b_seq) * (4u * 128u);
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        dst_tail[(size_t)s * 128u + (size_t)tid] = src_tail[(size_t)s * 128u + (size_t)tid];
    }
    if (tid < 3 && seq_tp3_base.p[slot] != NULL && tp3_bak_all != NULL) {
        int32_t *dst_tp3 = seq_tp3_base.p[slot] + (size_t)qsa_i * 3u;
        const int32_t *src_tp3 = tp3_bak_all + ((size_t)qsa_i * (size_t)QW_BATCH_MAX + (size_t)b_seq) * 3u;
        dst_tp3[tid] = src_tp3[tid];
    }
}

__global__ void bd_spec_scatter_rows_kernel(
    const uint16_t * __restrict__ src_batch,
    bd_ptr4_u16 dst_slots,
    bd_int4_arr seq_slots,
    bd_int4_arr row_idx,
    int n_items,
    int dim_bf16
) {
    int b = blockIdx.y;
    int i8 = blockIdx.x * 256 + threadIdx.x;
    int n8 = dim_bf16 >> 3;
    if (b >= n_items || i8 >= n8) return;
    int slot = seq_slots.v[b];
    int m = row_idx.v[b];
    uint16_t *dst = (slot >= 0 && slot < QW_BATCH_MAX) ? dst_slots.p[slot] : NULL;
    if (!dst || m < 0) return;
    ((uint4 *)dst)[i8] = ((const uint4 *)(src_batch + (size_t)m * (size_t)dim_bf16))[i8];
}

__global__ void bd_spec_gather_mtp_prev_hc_kernel(
    bd_ptr8_cu16 src_ptrs,
    uint16_t * __restrict__ dst_hc_batch,
    int M_mtp
) {
    int k = blockIdx.y;
    int i8 = blockIdx.x * 256 + threadIdx.x; /* 0..1023 -> 8192 bf16s */
    if (k >= M_mtp || i8 >= 1024) return;
    const uint16_t *src = src_ptrs.p[k];
    uint4 v = src ? ((const uint4 *)src)[i8] : make_uint4(0u, 0u, 0u, 0u);
    ((uint4 *)(dst_hc_batch + (size_t)k * 8192u))[i8] = v;
}

__global__ void bd_set_presence_multi_kernel(
    bd_ptr8_u8 pres_ptrs,
    bd_i32_8 toks,
    int n_tokens,
    int vocab_size
) {
    int k = threadIdx.x;
    if (k < n_tokens) {
        int32_t t = toks.v[k];
        if (pres_ptrs.p[k] != NULL && t >= 0 && t < vocab_size) {
            pres_ptrs.p[k][t] = 1u;
        }
    }
}

/* ======================= C EXPORTS ======================= */

extern "C" cudaError_t qw_batch_gemv_nvfp4_shortlist_to_f32(
    const uint8_t *qdata, const uint8_t *scales, const float *tensor_scale,
    const uint16_t *X, float *y_out, size_t y_stride,
    int B, int v_short, int tail_start, int vocab_size, int K,
    cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || vocab_size <= 0 || K != 2048 || y_stride < (size_t)vocab_size) {
        return cudaErrorInvalidValue;
    }
    if (tail_start < 0) tail_start = 0;
    if (tail_start > vocab_size) tail_start = vocab_size;
    int v_short_eff = (v_short > 0 && v_short < tail_start) ? v_short : vocab_size;
    int tail_gap = (v_short_eff < vocab_size) ? (tail_start - v_short_eff) : 0;
    int v_eff = (v_short_eff < vocab_size) ? (v_short_eff + (vocab_size - tail_start)) : vocab_size;
    int blocks = (v_eff + 15) / 16;
    switch (B) {
        case 1: bd_gemv_nvfp4_shortlist_to_f32_k2048_kernel<1><<<blocks, 256, 0, stream>>>(qdata, scales, tensor_scale, X, y_out, y_stride, v_short_eff, tail_gap, v_eff); break;
        case 2: bd_gemv_nvfp4_shortlist_to_f32_k2048_kernel<2><<<blocks, 256, 0, stream>>>(qdata, scales, tensor_scale, X, y_out, y_stride, v_short_eff, tail_gap, v_eff); break;
        case 3: bd_gemv_nvfp4_shortlist_to_f32_k2048_kernel<3><<<blocks, 256, 0, stream>>>(qdata, scales, tensor_scale, X, y_out, y_stride, v_short_eff, tail_gap, v_eff); break;
        case 4: bd_gemv_nvfp4_shortlist_to_f32_k2048_kernel<4><<<blocks, 256, 0, stream>>>(qdata, scales, tensor_scale, X, y_out, y_stride, v_short_eff, tail_gap, v_eff); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_gemv_i8_shortlist_to_f32(
    const int8_t *W_q, const float *W_s, const uint16_t *X, float *y_out, size_t y_stride,
    int B, int v_short, int tail_start, int vocab_size, int K,
    cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || vocab_size <= 0 || K <= 0 || K > 2048 || (K & 15) != 0 ||
        y_stride < (size_t)vocab_size) {
        return cudaErrorInvalidValue;
    }
    if (tail_start < 0) tail_start = 0;
    if (tail_start > vocab_size) tail_start = vocab_size;
    int v_short_eff = (v_short > 0 && v_short < tail_start) ? v_short : vocab_size;
    int tail_gap = (v_short_eff < vocab_size) ? (tail_start - v_short_eff) : 0;
    int v_eff = (v_short_eff < vocab_size) ? (v_short_eff + (vocab_size - tail_start)) : vocab_size;
    if (v_eff == vocab_size && y_stride == (size_t)vocab_size) {
        return qw_batch_gemv_i8_to_f32(W_q, W_s, X, y_out, B, vocab_size, K, stream);
    }
    int blocks = (v_eff + 15) / 16;
    size_t smem = (size_t)B * (size_t)K * sizeof(uint16_t);
    switch (B) {
        case 1: bd_gemv_i8_shortlist_to_f32_kernel<1><<<blocks, 256, smem, stream>>>(W_q, W_s, X, y_out, y_stride, v_short_eff, tail_gap, v_eff, K); break;
        case 2: bd_gemv_i8_shortlist_to_f32_kernel<2><<<blocks, 256, smem, stream>>>(W_q, W_s, X, y_out, y_stride, v_short_eff, tail_gap, v_eff, K); break;
        case 3: bd_gemv_i8_shortlist_to_f32_kernel<3><<<blocks, 256, smem, stream>>>(W_q, W_s, X, y_out, y_stride, v_short_eff, tail_gap, v_eff, K); break;
        case 4: bd_gemv_i8_shortlist_to_f32_kernel<4><<<blocks, 256, smem, stream>>>(W_q, W_s, X, y_out, y_stride, v_short_eff, tail_gap, v_eff, K); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_spec_commit_gdn_ple(
    float *const gdn_state_base[QW_BATCH_MAX],
    uint16_t *const gdn_conv_base[QW_BATCH_MAX],
    uint16_t *const ple_conv_slots[QW_BATCH_MAX],
    const uint16_t *spec_gdn_qkv_in_all,
    const uint16_t *spec_gdn_qkv_conv_all,
    const uint16_t *spec_gdn_a_all,
    const uint16_t *spec_gdn_b_all,
    const uint16_t *spec_ple_norm_conv,
    const uint16_t *const *d_a_log_ptrs,
    const uint16_t *const *d_dt_bias_ptrs,
    const int seq_slots[QW_BATCH_MAX],
    uint32_t commit_mask,
    cudaStream_t stream
) {
    if ((commit_mask & 0xFu) == 0u) return cudaSuccess;
    if (!gdn_state_base || !gdn_conv_base || !ple_conv_slots || !seq_slots) return cudaErrorInvalidValue;
    bd_ptr4_f32 sb;
    bd_ptr4_u16 cb, pb;
    bd_int4_arr ss;
    for (int i = 0; i < QW_BATCH_MAX; i++) {
        sb.p[i] = gdn_state_base[i];
        cb.p[i] = gdn_conv_base[i];
        pb.p[i] = ple_conv_slots[i];
        ss.v[i] = seq_slots[i];
    }
    dim3 sgrid(8, 32, 30 * QW_BATCH_MAX);
    bd_spec_commit_gdn_states_kernel<<<sgrid, 128, 0, stream>>>(
        sb, spec_gdn_qkv_conv_all, spec_gdn_a_all, spec_gdn_b_all,
        d_a_log_ptrs, d_dt_bias_ptrs, ss, commit_mask);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    dim3 cgrid(8192 / 256, 30, QW_BATCH_MAX);
    bd_spec_commit_gdn_convs_kernel<<<cgrid, 256, 0, stream>>>(cb, spec_gdn_qkv_in_all, ss, commit_mask);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    dim3 pgrid(8192 / 256, QW_BATCH_MAX);
    bd_spec_commit_ple_convs_kernel<<<pgrid, 256, 0, stream>>>(pb, spec_ple_norm_conv, ss, commit_mask);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_spec_restore_qsa_tails(
    uint16_t *const *d_seq0_tail_ptrs,
    uint16_t *const seq_tail_base[QW_BATCH_MAX],
    int32_t *const seq_tp3_base[QW_BATCH_MAX],
    const uint16_t *tail_bak_all,
    const int32_t *tp3_bak_all,
    const int seq_slots[QW_BATCH_MAX],
    uint32_t restore_mask,
    cudaStream_t stream
) {
    if ((restore_mask & 0xFu) == 0u) return cudaSuccess;
    if (!d_seq0_tail_ptrs || !seq_tail_base || !seq_tp3_base || !tail_bak_all || !seq_slots) {
        return cudaErrorInvalidValue;
    }
    bd_ptr4_u16 tb;
    bd_ptr4_i32 tp;
    bd_int4_arr ss;
    for (int i = 0; i < QW_BATCH_MAX; i++) {
        tb.p[i] = seq_tail_base[i];
        tp.p[i] = seq_tp3_base[i];
        ss.v[i] = seq_slots[i];
    }
    dim3 grid(QW_KV_NUM_QSA_LAYERS, QW_BATCH_MAX);
    bd_spec_restore_qsa_tails_kernel<<<grid, 128, 0, stream>>>(
        d_seq0_tail_ptrs, tb, tp, tail_bak_all, tp3_bak_all, ss, restore_mask);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_spec_scatter_rows(
    const uint16_t *src_batch,
    uint16_t *const dst_slots[QW_BATCH_MAX],
    const int seq_slots[QW_BATCH_MAX],
    const int row_idx[QW_BATCH_MAX],
    int n_items,
    int dim_bf16,
    cudaStream_t stream
) {
    if (n_items <= 0 || n_items > QW_BATCH_MAX || !src_batch || !dst_slots || !seq_slots || !row_idx ||
        (dim_bf16 != 2048 && dim_bf16 != 8192)) {
        return cudaErrorInvalidValue;
    }
    bd_ptr4_u16 ds;
    bd_int4_arr ss, ri;
    for (int i = 0; i < QW_BATCH_MAX; i++) {
        ds.p[i] = dst_slots[i];
        ss.v[i] = (i < n_items) ? seq_slots[i] : 0;
        ri.v[i] = (i < n_items) ? row_idx[i] : -1;
    }
    dim3 grid(dim_bf16 / 2048, n_items);
    bd_spec_scatter_rows_kernel<<<grid, 256, 0, stream>>>(src_batch, ds, ss, ri, n_items, dim_bf16);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_spec_gather_mtp_prev_hc(
    const uint16_t *const src_ptrs[QW_BATCH_SPEC_MAX_M],
    uint16_t *dst_hc_batch,
    int M_mtp,
    cudaStream_t stream
) {
    if (M_mtp <= 0 || M_mtp > QW_BATCH_SPEC_MAX_M || !src_ptrs || !dst_hc_batch) {
        return cudaErrorInvalidValue;
    }
    bd_ptr8_cu16 sp;
    for (int i = 0; i < QW_BATCH_SPEC_MAX_M; i++) {
        sp.p[i] = (i < M_mtp) ? src_ptrs[i] : NULL;
    }
    dim3 grid(4, M_mtp);
    bd_spec_gather_mtp_prev_hc_kernel<<<grid, 256, 0, stream>>>(sp, dst_hc_batch, M_mtp);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_set_presence_multi(
    uint8_t *const d_presence_ptrs[QW_BATCH_SPEC_MAX_M],
    const int32_t tokens[QW_BATCH_SPEC_MAX_M],
    int n_tokens,
    int vocab_size,
    cudaStream_t stream
) {
    if (n_tokens <= 0) return cudaSuccess;
    if (n_tokens > QW_BATCH_SPEC_MAX_M || !d_presence_ptrs || !tokens || vocab_size <= 0) {
        return cudaErrorInvalidValue;
    }
    bd_ptr8_u8 pp;
    bd_i32_8 tk;
    for (int i = 0; i < QW_BATCH_SPEC_MAX_M; i++) {
        pp.p[i] = (i < n_tokens) ? d_presence_ptrs[i] : NULL;
        tk.v[i] = (i < n_tokens) ? tokens[i] : -1;
    }
    bd_set_presence_multi_kernel<<<1, 32, 0, stream>>>(pp, tk, n_tokens, vocab_size);
    return cudaGetLastError();
}
