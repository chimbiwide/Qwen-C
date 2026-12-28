#include "mtp_internal.cuh"

/* ======================= 5. BIT-EXACT BATCHED GDN VERIFY & COMMIT ======================= */

template <int B>
__global__ void gdn_conv1d_verify_batch_kernel(
    const uint16_t * __restrict__ qkv_in,
    const uint16_t * __restrict__ conv_w,
    uint16_t * __restrict__ conv_state,
    uint16_t * __restrict__ qkv_out,
    uint16_t * __restrict__ spec_qkv_in
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    uint16_t *st = conv_state + (size_t)c * 3u;
    uint2 wv = ((const uint2 *)conv_w)[c];
    float w0 = qw_bf16_lo(wv.x), w1 = qw_bf16_hi(wv.x);
    float w2 = qw_bf16_lo(wv.y), w3 = qw_bf16_hi(wv.y);
    uint16_t s0 = st[0], s1 = st[1], s2 = st[2];

    #pragma unroll
    for (int b = 0; b < B; b++) {
        size_t off = (size_t)b * 8192u + (size_t)c;
        uint16_t x = qkv_in[off];
        float acc = w0 * qw_bf16_to_f32(s0);
        acc = fmaf(w1, qw_bf16_to_f32(s1), acc);
        acc = fmaf(w2, qw_bf16_to_f32(s2), acc);
        acc = fmaf(w3, qw_bf16_to_f32(x), acc);
        s0 = s1; s1 = s2; s2 = x;
        if (b == 0) {
            st[0] = s0; st[1] = s1; st[2] = s2;
        } else if (spec_qkv_in) {
            spec_qkv_in[(size_t)(b - 1) * 8192u + (size_t)c] = x;
        }
        qkv_out[off] = bf16_silu(qw_f32_to_bf16(acc));
    }
}

/*
 * Wave-balanced register-tiled batched GDN verify:
 *   grid = (16, 32) = 512 CTAs x 64 threads (8 vd cols/CTA = exact 32B sector, 89.3% SM balance).
 *   Hoists Q/K L2-norm + beta/decay + spec save across all B tokens before the serial recurrence loop,
 *   cutting barrier count from 6*B-1 to 2*B+3 while reading/writing S[32,128,128] ONCE.
 */
template <int B>
__global__ void gdn_recurrent_verify_batch_kernel(
    const uint16_t * __restrict__ qkv_conv,
    const uint16_t * __restrict__ b_in,
    const uint16_t * __restrict__ a_in,
    const uint16_t * __restrict__ a_log,
    const uint16_t * __restrict__ dt_bias,
    float * __restrict__ state,
    uint16_t * __restrict__ core_out,
    uint16_t * __restrict__ spec_qkv_conv,
    uint16_t * __restrict__ spec_a,
    uint16_t * __restrict__ spec_b
) {
    int tile = blockIdx.x; /* 0..15 -> 8 vd cols */
    int vh = blockIdx.y;   /* 0..31 */
    int tid = threadIdx.x; /* 0..63 */
    int hw = tid >> 4;     /* 0..3 */
    int hl = tid & 15;     /* 0..15 */
    uint32_t hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    int kh = vh >> 1;

    __shared__ float s_q[B][128];
    __shared__ float s_k[B][128];
    __shared__ float s_red_q[B][4];
    __shared__ float s_red_k[B][4];
    __shared__ float s_red_kv[8][8];
    __shared__ float s_red_out[B][8][8];
    __shared__ float s_delta[8];
    __shared__ float s_decay[B];
    __shared__ float s_beta[B];

    int vd_off = tid & 7;
    int kd_grp = tid >> 3;
    int vd = tile * 8 + vd_off;
    float *S = state + (size_t)vh * (128u * 128u) + (size_t)vd;

    float r_s[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int kd = kd_grp + i * 8;
        r_s[i] = S[(size_t)kd * 128u];
    }

    int i0 = (hw << 5) + hl;
    int i1 = i0 + 16;
    float q0_arr[B], q1_arr[B], k0_arr[B], k1_arr[B];
    #pragma unroll
    for (int t = 0; t < B; t++) {
        const uint16_t *qkv_t = qkv_conv + (size_t)t * 8192u;
        const uint16_t *q_src = qkv_t + (size_t)kh * 128u;
        const uint16_t *k_src = qkv_t + 2048u + (size_t)kh * 128u;
        const uint16_t *v_src = qkv_t + 4096u + (size_t)vh * 128u;

        if (t > 0 && tile == 0 && spec_qkv_conv) {
            uint16_t *dst_qkv = spec_qkv_conv + (size_t)(t - 1) * 8192u;
            dst_qkv[4096u + (size_t)vh * 128u + (size_t)tid] = v_src[tid];
            dst_qkv[4096u + (size_t)vh * 128u + (size_t)(tid + 64)] = v_src[tid + 64];
            if ((vh & 1) == 0) {
                dst_qkv[(size_t)kh * 128u + (size_t)tid] = q_src[tid];
                dst_qkv[(size_t)kh * 128u + (size_t)(tid + 64)] = q_src[tid + 64];
                dst_qkv[2048u + (size_t)kh * 128u + (size_t)tid] = k_src[tid];
                dst_qkv[2048u + (size_t)kh * 128u + (size_t)(tid + 64)] = k_src[tid + 64];
            }
            if (tid == 0) {
                spec_a[(size_t)(t - 1) * 32u + (size_t)vh] = a_in[(size_t)t * 32u + (size_t)vh];
                spec_b[(size_t)(t - 1) * 32u + (size_t)vh] = b_in[(size_t)t * 32u + (size_t)vh];
            }
        }

        float q0 = qw_bf16_to_f32(q_src[i0]);
        float q1 = qw_bf16_to_f32(q_src[i1]);
        float k0 = qw_bf16_to_f32(k_src[i0]);
        float k1 = qw_bf16_to_f32(k_src[i1]);
        q0_arr[t] = q0; q1_arr[t] = q1;
        k0_arr[t] = k0; k1_arr[t] = k1;

        float qsq = q0 * q0 + q1 * q1;
        float ksq = k0 * k0 + k1 * k1;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            qsq += __shfl_down_sync(hmask, qsq, off, 16);
            ksq += __shfl_down_sync(hmask, ksq, off, 16);
        }
        if (hl == 0) {
            s_red_q[t][hw] = qsq;
            s_red_k[t][hw] = ksq;
        }
    }
    __syncthreads();

    if (tid < B) {
        int t = tid;
        float q_tot = s_red_q[t][0] + s_red_q[t][1] + s_red_q[t][2] + s_red_q[t][3];
        float k_tot = s_red_k[t][0] + s_red_k[t][1] + s_red_k[t][2] + s_red_k[t][3];
        s_red_q[t][0] = rsqrtf(q_tot + 1e-6f) * rsqrtf(128.0f);
        s_red_k[t][0] = rsqrtf(k_tot + 1e-6f);

        s_beta[t] = qw_bf16_to_f32(bf16_sigmoid(b_in[(size_t)t * 32u + (size_t)vh]));
        float a_plus_dt = qw_bf16_to_f32(a_in[(size_t)t * 32u + (size_t)vh]) + qw_bf16_to_f32(dt_bias[vh]);
        float sp = (a_plus_dt > 20.0f) ? a_plus_dt : log1pf(expf(a_plus_dt));
        float g = -expf(qw_bf16_to_f32(a_log[vh])) * sp;
        s_decay[t] = expf(g);
    }
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < B; t++) {
        float rqs = s_red_q[t][0];
        float rks = s_red_k[t][0];
        s_q[t][i0] = q0_arr[t] * rqs;
        s_q[t][i1] = q1_arr[t] * rqs;
        s_k[t][i0] = k0_arr[t] * rks;
        s_k[t][i1] = k1_arr[t] * rks;
    }
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < B; t++) {
        const uint16_t *v_src = qkv_conv + (size_t)t * 8192u + 4096u + (size_t)vh * 128u;
        float decay = s_decay[t];
        float beta = s_beta[t];
        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int kd = kd_grp + i * 8;
            float sv = r_s[i] * decay;
            r_s[i] = sv;
            kv_part = fmaf(sv, s_k[t][kd], kv_part);
        }
        s_red_kv[kd_grp][vd_off] = kv_part;
        __syncthreads();

        if (kd_grp == 0) {
            float kv_mem = s_red_kv[0][vd_off] + s_red_kv[1][vd_off] + s_red_kv[2][vd_off] + s_red_kv[3][vd_off]
                         + s_red_kv[4][vd_off] + s_red_kv[5][vd_off] + s_red_kv[6][vd_off] + s_red_kv[7][vd_off];
            s_delta[vd_off] = (qw_bf16_to_f32(v_src[vd]) - kv_mem) * beta;
        }
        __syncthreads();

        float delta = s_delta[vd_off];
        float out_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int kd = kd_grp + i * 8;
            float sv = fmaf(s_k[t][kd], delta, r_s[i]);
            r_s[i] = sv;
            if (t == 0) {
                S[(size_t)kd * 128u] = sv;
            }
            out_part = fmaf(sv, s_q[t][kd], out_part);
        }
        s_red_out[t][kd_grp][vd_off] = out_part;
    }
    __syncthreads();

    if (kd_grp == 0) {
        #pragma unroll
        for (int t = 0; t < B; t++) {
            float out_v = s_red_out[t][0][vd_off] + s_red_out[t][1][vd_off] + s_red_out[t][2][vd_off] + s_red_out[t][3][vd_off]
                        + s_red_out[t][4][vd_off] + s_red_out[t][5][vd_off] + s_red_out[t][6][vd_off] + s_red_out[t][7][vd_off];
            core_out[(size_t)t * 4096u + (size_t)vh * 128u + (size_t)vd] = qw_f32_to_bf16(out_v);
        }
    }
}

template <int B>
__global__ void gdn_recurrent_verify_batch_large_kernel(
    const uint16_t * __restrict__ qkv_conv,
    const uint16_t * __restrict__ b_in,
    const uint16_t * __restrict__ a_in,
    const uint16_t * __restrict__ a_log,
    const uint16_t * __restrict__ dt_bias,
    float * __restrict__ state,
    uint16_t * __restrict__ core_out,
    uint16_t * __restrict__ spec_qkv_conv,
    uint16_t * __restrict__ spec_a,
    uint16_t * __restrict__ spec_b
) {
    int tile = blockIdx.x; /* 0..15 -> 8 vd cols */
    int vh = blockIdx.y;   /* 0..31 */
    int tid = threadIdx.x; /* 0..63 */
    int hw = tid >> 4;     /* 0..3 */
    int hl = tid & 15;     /* 0..15 */
    uint32_t hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    int kh = vh >> 1;

    __shared__ float s_q[B][128];
    __shared__ float s_k[B][128];
    __shared__ float s_red_q[B][4];
    __shared__ float s_red_k[B][4];
    __shared__ float s_red_kv[8][8];
    __shared__ float s_red_out[B][8][8];
    __shared__ float s_delta[8];
    __shared__ float s_decay[B];
    __shared__ float s_beta[B];

    int vd_off = tid & 7;
    int kd_grp = tid >> 3;
    int vd = tile * 8 + vd_off;
    float *S = state + (size_t)vh * (128u * 128u) + (size_t)vd;

    float r_s[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int kd = kd_grp + i * 8;
        r_s[i] = S[(size_t)kd * 128u];
    }

    int i0 = (hw << 5) + hl;
    int i1 = i0 + 16;
    #pragma unroll
    for (int t = 0; t < B; t++) {
        const uint16_t *qkv_t = qkv_conv + (size_t)t * 8192u;
        const uint16_t *q_src = qkv_t + (size_t)kh * 128u;
        const uint16_t *k_src = qkv_t + 2048u + (size_t)kh * 128u;
        const uint16_t *v_src = qkv_t + 4096u + (size_t)vh * 128u;

        if (t > 0 && tile == 0 && spec_qkv_conv) {
            uint16_t *dst_qkv = spec_qkv_conv + (size_t)(t - 1) * 8192u;
            dst_qkv[4096u + (size_t)vh * 128u + (size_t)tid] = v_src[tid];
            dst_qkv[4096u + (size_t)vh * 128u + (size_t)(tid + 64)] = v_src[tid + 64];
            if ((vh & 1) == 0) {
                dst_qkv[(size_t)kh * 128u + (size_t)tid] = q_src[tid];
                dst_qkv[(size_t)kh * 128u + (size_t)(tid + 64)] = q_src[tid + 64];
                dst_qkv[2048u + (size_t)kh * 128u + (size_t)tid] = k_src[tid];
                dst_qkv[2048u + (size_t)kh * 128u + (size_t)(tid + 64)] = k_src[tid + 64];
            }
            if (tid == 0) {
                spec_a[(size_t)(t - 1) * 32u + (size_t)vh] = a_in[(size_t)t * 32u + (size_t)vh];
                spec_b[(size_t)(t - 1) * 32u + (size_t)vh] = b_in[(size_t)t * 32u + (size_t)vh];
            }
        }

        float q0 = qw_bf16_to_f32(q_src[i0]);
        float q1 = qw_bf16_to_f32(q_src[i1]);
        float k0 = qw_bf16_to_f32(k_src[i0]);
        float k1 = qw_bf16_to_f32(k_src[i1]);
        s_q[t][i0] = q0; s_q[t][i1] = q1;
        s_k[t][i0] = k0; s_k[t][i1] = k1;

        float qsq = q0 * q0 + q1 * q1;
        float ksq = k0 * k0 + k1 * k1;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            qsq += __shfl_down_sync(hmask, qsq, off, 16);
            ksq += __shfl_down_sync(hmask, ksq, off, 16);
        }
        if (hl == 0) {
            s_red_q[t][hw] = qsq;
            s_red_k[t][hw] = ksq;
        }
    }
    __syncthreads();

    if (tid < B) {
        int t = tid;
        float q_tot = s_red_q[t][0] + s_red_q[t][1] + s_red_q[t][2] + s_red_q[t][3];
        float k_tot = s_red_k[t][0] + s_red_k[t][1] + s_red_k[t][2] + s_red_k[t][3];
        s_red_q[t][0] = rsqrtf(q_tot + 1e-6f) * rsqrtf(128.0f);
        s_red_k[t][0] = rsqrtf(k_tot + 1e-6f);

        s_beta[t] = qw_bf16_to_f32(bf16_sigmoid(b_in[(size_t)t * 32u + (size_t)vh]));
        float a_plus_dt = qw_bf16_to_f32(a_in[(size_t)t * 32u + (size_t)vh]) + qw_bf16_to_f32(dt_bias[vh]);
        float sp = (a_plus_dt > 20.0f) ? a_plus_dt : log1pf(expf(a_plus_dt));
        float g = -expf(qw_bf16_to_f32(a_log[vh])) * sp;
        s_decay[t] = expf(g);
    }
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < B; t++) {
        float rqs = s_red_q[t][0];
        float rks = s_red_k[t][0];
        s_q[t][i0] *= rqs;
        s_q[t][i1] *= rqs;
        s_k[t][i0] *= rks;
        s_k[t][i1] *= rks;
    }
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < B; t++) {
        const uint16_t *v_src = qkv_conv + (size_t)t * 8192u + 4096u + (size_t)vh * 128u;
        float decay = s_decay[t];
        float beta = s_beta[t];
        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int kd = kd_grp + i * 8;
            float sv = r_s[i] * decay;
            r_s[i] = sv;
            kv_part = fmaf(sv, s_k[t][kd], kv_part);
        }
        s_red_kv[kd_grp][vd_off] = kv_part;
        __syncthreads();

        if (kd_grp == 0) {
            float kv_mem = s_red_kv[0][vd_off] + s_red_kv[1][vd_off] + s_red_kv[2][vd_off] + s_red_kv[3][vd_off]
                         + s_red_kv[4][vd_off] + s_red_kv[5][vd_off] + s_red_kv[6][vd_off] + s_red_kv[7][vd_off];
            s_delta[vd_off] = (qw_bf16_to_f32(v_src[vd]) - kv_mem) * beta;
        }
        __syncthreads();

        float delta = s_delta[vd_off];
        float out_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int kd = kd_grp + i * 8;
            float sv = fmaf(s_k[t][kd], delta, r_s[i]);
            r_s[i] = sv;
            if (t == 0) {
                S[(size_t)kd * 128u] = sv;
            }
            out_part = fmaf(sv, s_q[t][kd], out_part);
        }
        s_red_out[t][kd_grp][vd_off] = out_part;
    }
    __syncthreads();

    if (kd_grp == 0) {
        #pragma unroll
        for (int t = 0; t < B; t++) {
            float out_v = s_red_out[t][0][vd_off] + s_red_out[t][1][vd_off] + s_red_out[t][2][vd_off] + s_red_out[t][3][vd_off]
                        + s_red_out[t][4][vd_off] + s_red_out[t][5][vd_off] + s_red_out[t][6][vd_off] + s_red_out[t][7][vd_off];
            core_out[(size_t)t * 4096u + (size_t)vh * 128u + (size_t)vd] = qw_f32_to_bf16(out_v);
        }
    }
}

__global__ void gdn_rmsnorm_gated_d128_batch_kernel(
    const uint16_t * __restrict__ x,
    const uint16_t * __restrict__ z,
    const uint16_t * __restrict__ w,
    uint16_t * __restrict__ out,
    float eps
) {
    int h = blockIdx.x;    /* 0..31 -> 1 warp/head across SMs */
    int b = blockIdx.y;    /* 0..B-1 */
    int lane = threadIdx.x; /* 0..31 */
    if (h >= 32) return;

    size_t off = (size_t)b * 4096u + (size_t)h * 128u;
    uint2 xv = ((const uint2 *)(x + off))[lane];
    uint2 zv = ((const uint2 *)(z + off))[lane];
    uint2 wv = ((const uint2 *)w)[lane];

    float xf[4] = { qw_bf16_lo(xv.x), qw_bf16_hi(xv.x), qw_bf16_lo(xv.y), qw_bf16_hi(xv.y) };
    float zf[4] = { qw_bf16_lo(zv.x), qw_bf16_hi(zv.x), qw_bf16_lo(zv.y), qw_bf16_hi(zv.y) };
    float wf[4] = { qw_bf16_lo(wv.x), qw_bf16_hi(wv.x), qw_bf16_lo(wv.y), qw_bf16_hi(wv.y) };

    float sum_sq = xf[0] * xf[0] + xf[1] * xf[1] + xf[2] * xf[2] + xf[3] * xf[3];
    sum_sq = warp_sum_f32(sum_sq);
    float inv_rms = __shfl_sync(0xFFFFFFFFu, rsqrtf(sum_sq * (1.0f / 128.0f) + eps), 0);

    uint16_t o16[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        uint16_t xn = qw_f32_to_bf16(xf[j] * inv_rms);
        uint16_t xw = qw_f32_to_bf16(wf[j] * qw_bf16_to_f32(xn));
        float g = f32_sigmoid(zf[j]);
        o16[j] = qw_f32_to_bf16(qw_bf16_to_f32(xw) * g);
    }
    ((uint2 *)(out + off))[lane] = make_uint2(qw_pack_bf16x2(o16[0], o16[1]), qw_pack_bf16x2(o16[2], o16[3]));
}

/* Single-launch commit of all 30 GDN layers' recurrent state for n_extra (1..3) accepted draft tokens. */
__global__ void gdn_commit_all_states_kernel(
    float *const * __restrict__ d_gdn_state_ptrs,
    const uint16_t * __restrict__ spec_qkv_conv_all,
    const uint16_t * __restrict__ spec_a_all,
    const uint16_t * __restrict__ spec_b_all,
    const uint16_t *const * __restrict__ d_a_log_ptrs,
    const uint16_t *const * __restrict__ d_dt_bias_ptrs,
    int n_extra
) {
    int tile = blockIdx.x; /* 0..15 */
    int vh = blockIdx.y;   /* 0..31 */
    int gi = blockIdx.z;   /* 0..29 */
    int tid = threadIdx.x; /* 0..63 */
    int hw = tid >> 4;     /* 0..3 */
    int hl = tid & 15;     /* 0..15 */
    uint32_t hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    int kh = vh >> 1;

    __shared__ float s_k[128];
    __shared__ float s_red_k[4];
    __shared__ float s_red[8][8];
    __shared__ float s_delta[8];
    __shared__ float s_decay;
    __shared__ float s_beta;

    const int max_ext = QW_MTP_MAX_VERIFY - 1;
    const uint16_t *qkv_base = spec_qkv_conv_all + (size_t)gi * (size_t)max_ext * 8192u;
    const uint16_t *a_base = spec_a_all + (size_t)gi * (size_t)max_ext * 32u;
    const uint16_t *b_base = spec_b_all + (size_t)gi * (size_t)max_ext * 32u;
    const uint16_t *a_log = d_a_log_ptrs[gi];
    const uint16_t *dt_bias = d_dt_bias_ptrs[gi];

    int vd_off = tid & 7;
    int kd_grp = tid >> 3;
    int vd = tile * 8 + vd_off;
    float *S = d_gdn_state_ptrs[gi] + (size_t)vh * (128u * 128u) + (size_t)vd;

    float r_s[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int kd = kd_grp + i * 8;
        r_s[i] = S[(size_t)kd * 128u];
    }

    int i0 = (hw << 5) + hl;
    int i1 = i0 + 16;
    for (int t = 0; t < n_extra; t++) {
        const uint16_t *qkv_t = qkv_base + (size_t)t * 8192u;
        const uint16_t *k_src = qkv_t + 2048u + (size_t)kh * 128u;
        const uint16_t *v_src = qkv_t + 4096u + (size_t)vh * 128u;

        float k0 = qw_bf16_to_f32(k_src[i0]);
        float k1 = qw_bf16_to_f32(k_src[i1]);
        float ksq = k0 * k0 + k1 * k1;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            ksq += __shfl_down_sync(hmask, ksq, off, 16);
        }
        if (hl == 0) s_red_k[hw] = ksq;
        __syncthreads();

        if (tid == 0) {
            float k_tot = s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3];
            s_red_k[0] = rsqrtf(k_tot + 1e-6f);
            s_beta = qw_bf16_to_f32(bf16_sigmoid(b_base[(size_t)t * 32u + (size_t)vh]));
            float a_plus_dt = qw_bf16_to_f32(a_base[(size_t)t * 32u + (size_t)vh]) + qw_bf16_to_f32(dt_bias[vh]);
            float sp = (a_plus_dt > 20.0f) ? a_plus_dt : log1pf(expf(a_plus_dt));
            float g = -expf(qw_bf16_to_f32(a_log[vh])) * sp;
            s_decay = expf(g);
        }
        __syncthreads();

        float rks = s_red_k[0];
        s_k[i0] = k0 * rks;
        s_k[i1] = k1 * rks;
        __syncthreads();

        float decay = s_decay;
        float beta = s_beta;
        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int kd = kd_grp + i * 8;
            float sv = r_s[i] * decay;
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
            r_s[i] = fmaf(s_k[kd], delta, r_s[i]);
        }
        if (t + 1 < n_extra) __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int kd = kd_grp + i * 8;
        S[(size_t)kd * 128u] = r_s[i];
    }
}

__global__ void gdn_commit_all_convs_kernel(
    uint16_t *const * __restrict__ d_gdn_conv_ptrs,
    const uint16_t * __restrict__ spec_qkv_in_all,
    int n_extra
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int gi = blockIdx.y; /* 0..29 */
    if (c >= 8192 || gi >= 30) return;

    const int max_ext = QW_MTP_MAX_VERIFY - 1;
    uint16_t *st = d_gdn_conv_ptrs[gi] + (size_t)c * 3u;
    const uint16_t *src = spec_qkv_in_all + (size_t)gi * (size_t)max_ext * 8192u;
    uint16_t s0 = st[0], s1 = st[1], s2 = st[2];
    for (int t = 0; t < n_extra; t++) {
        s0 = s1; s1 = s2; s2 = src[(size_t)t * 8192u + (size_t)c];
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

extern "C" cudaError_t qw_gdn_conv1d_verify_batch_fast(
    const uint16_t *qkv_in, const uint16_t *conv_w, uint16_t *conv_state,
    uint16_t *qkv_out, uint16_t *spec_qkv_in, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    switch (B) {
        case 1: gdn_conv1d_verify_batch_kernel<1><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        case 2: gdn_conv1d_verify_batch_kernel<2><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        case 3: gdn_conv1d_verify_batch_kernel<3><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        case 4: gdn_conv1d_verify_batch_kernel<4><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        case 5: gdn_conv1d_verify_batch_kernel<5><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        case 6: gdn_conv1d_verify_batch_kernel<6><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        case 7: gdn_conv1d_verify_batch_kernel<7><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        case 8: gdn_conv1d_verify_batch_kernel<8><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gdn_recurrent_verify_batch_fast(
    const uint16_t *qkv_conv, const uint16_t *b, const uint16_t *a,
    const uint16_t *a_log, const uint16_t *dt_bias,
    float *state, uint16_t *core_out,
    uint16_t *spec_qkv_conv, uint16_t *spec_a, uint16_t *spec_b,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    dim3 grid(16, 32);
    switch (B) {
        case 1: gdn_recurrent_verify_batch_kernel<1><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        case 2: gdn_recurrent_verify_batch_kernel<2><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        case 3: gdn_recurrent_verify_batch_kernel<3><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        case 4: gdn_recurrent_verify_batch_kernel<4><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        case 5: gdn_recurrent_verify_batch_large_kernel<5><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        case 6: gdn_recurrent_verify_batch_large_kernel<6><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        case 7: gdn_recurrent_verify_batch_large_kernel<7><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        case 8: gdn_recurrent_verify_batch_large_kernel<8><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gdn_rmsnorm_gated_d128_batch_fast(
    const uint16_t *x, const uint16_t *z, const uint16_t *w, uint16_t *out,
    int B, float eps, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    dim3 grid(32, B);
    gdn_rmsnorm_gated_d128_batch_kernel<<<grid, 32, 0, stream>>>(x, z, w, out, eps);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gdn_commit_all_layers_fast(
    float *const *d_gdn_state_ptrs, uint16_t *const *d_gdn_conv_ptrs,
    const uint16_t *spec_qkv_in_all, const uint16_t *spec_qkv_conv_all,
    const uint16_t *spec_a_all, const uint16_t *spec_b_all,
    const uint16_t *const *d_a_log_ptrs, const uint16_t *const *d_dt_bias_ptrs,
    int n_extra, cudaStream_t stream
) {
    if (n_extra <= 0) return cudaSuccess;
    if (n_extra >= QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    dim3 sgrid(16, 32, 30);
    gdn_commit_all_states_kernel<<<sgrid, 64, 0, stream>>>(
        d_gdn_state_ptrs, spec_qkv_conv_all, spec_a_all, spec_b_all, d_a_log_ptrs, d_dt_bias_ptrs, n_extra);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    dim3 cgrid(8192 / 256, 30);
    gdn_commit_all_convs_kernel<<<cgrid, 256, 0, stream>>>(d_gdn_conv_ptrs, spec_qkv_in_all, n_extra);
    return cudaGetLastError();
}
