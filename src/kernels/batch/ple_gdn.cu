#include "batch_internal.cuh"

/* ======================= 3. BATCHED MULTI-SEQ PLE STEP ======================= */

__global__ void bd_ple_gate_kernel(
    const uint16_t * __restrict__ key_normed,
    const uint16_t * __restrict__ query_normed,
    const uint16_t * __restrict__ val,
    uint16_t * __restrict__ gated_out
) {
    int s = blockIdx.x; /* 0..3 */
    int b = blockIdx.y; /* 0..B-1 */
    int tid = threadIdx.x; /* 0..255 */
    if (s >= 4) return;

    uint4 kv = ((const uint4 *)(key_normed + (size_t)b * 8192u + (size_t)s * 2048u))[tid];
    uint4 qv = ((const uint4 *)(query_normed + (size_t)b * 8192u + (size_t)s * 2048u))[tid];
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
    uint4 vv = ((const uint4 *)(val + (size_t)b * 2048u))[tid];
    uint4 gv;
    gv.x = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.x)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.x)));
    gv.y = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.y)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.y)));
    gv.z = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.z)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.z)));
    gv.w = qw_pack_bf16x2(qw_f32_to_bf16(sig * qw_bf16_lo(vv.w)), qw_f32_to_bf16(sig * qw_bf16_hi(vv.w)));
    ((uint4 *)(gated_out + (size_t)b * 8192u + (size_t)s * 2048u))[tid] = gv;
}

__global__ void bd_ple_dilated_conv_add_kernel(
    const uint16_t * __restrict__ gated,
    const uint16_t * __restrict__ gated_normed,
    const uint16_t * __restrict__ conv_w,
    bd_ptr4_u16 conv_slots,
    const qw_batch_step_desc * __restrict__ d_desc,
    uint16_t * __restrict__ ple_out,
    uint16_t * __restrict__ res_hc,
    int add_to_res_hc
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= 8192) return;

    int slot = d_desc->seq_slot[b];
    uint16_t *st = conv_slots.p[slot] + (size_t)c * 9u;
    uint2 wv = ((const uint2 *)conv_w)[c];
    size_t off = (size_t)b * 8192u + (size_t)c;
    uint16_t cur = gated_normed[off];

    float acc = qw_bf16_lo(wv.x) * qw_bf16_to_f32(st[0]);
    acc = fmaf(qw_bf16_hi(wv.x), qw_bf16_to_f32(st[3]), acc);
    acc = fmaf(qw_bf16_lo(wv.y), qw_bf16_to_f32(st[6]), acc);
    acc = fmaf(qw_bf16_hi(wv.y), qw_bf16_to_f32(cur), acc);

    #pragma unroll
    for (int j = 0; j < 8; j++) st[j] = st[j + 1];
    st[8] = cur;

    uint16_t conv_act = bf16_silu(qw_f32_to_bf16(acc));
    uint16_t out_v = qw_f32_to_bf16(qw_bf16_to_f32(gated[off]) + qw_bf16_to_f32(conv_act));
    if (ple_out) ple_out[off] = out_v;
    if (add_to_res_hc) {
        res_hc[off] = qw_f32_to_bf16(qw_bf16_to_f32(res_hc[off]) + qw_bf16_to_f32(out_v));
    }
}

/* ======================= 4. BATCHED MULTI-SEQ GDN STEP ======================= */

__global__ void bd_gdn_conv1d_step_kernel(
    const uint16_t * __restrict__ qkv_in,
    const uint16_t * __restrict__ conv_w,
    bd_ptr4_u16 conv_slots,
    const qw_batch_step_desc * __restrict__ d_desc,
    uint16_t * __restrict__ qkv_out
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= 8192) return;

    int slot = d_desc->seq_slot[b];
    uint16_t *st = conv_slots.p[slot] + (size_t)c * 3u;
    uint2 wv = ((const uint2 *)conv_w)[c];
    uint16_t s0 = st[0];
    uint16_t s1 = st[1];
    uint16_t s2 = st[2];
    size_t off = (size_t)b * 8192u + (size_t)c;
    uint16_t x = qkv_in[off];

    float acc = qw_bf16_lo(wv.x) * qw_bf16_to_f32(s0);
    acc = fmaf(qw_bf16_hi(wv.x), qw_bf16_to_f32(s1), acc);
    acc = fmaf(qw_bf16_lo(wv.y), qw_bf16_to_f32(s2), acc);
    acc = fmaf(qw_bf16_hi(wv.y), qw_bf16_to_f32(x), acc);

    st[0] = s1;
    st[1] = s2;
    st[2] = x;

    qkv_out[off] = bf16_silu(qw_f32_to_bf16(acc));
}

/*
 * High-occupancy register-tiled multi-seq GDN recurrent step:
 *   grid = (8, 32, B) x 128 threads (16 vd cols/CTA = 64B = 2 sectors, 48 warps/SM = 100% occupancy!).
 *   Halves redundant Q/K L2-norm + expf/log1pf overhead, uses __stcs to prevent 504 MB state L2 thrash,
 *   and preserves exact 0-ULP reduction order vs gdn_fast.cu B=1!
 */
__global__ void bd_gdn_recurrent_step_kernel(
    const uint16_t * __restrict__ qkv_conv_all,
    const uint16_t * __restrict__ b_all,
    const uint16_t * __restrict__ a_all,
    const uint16_t * __restrict__ a_log,
    const uint16_t * __restrict__ dt_bias,
    bd_ptr4_f32 state_slots,
    const qw_batch_step_desc * __restrict__ d_desc,
    uint16_t * __restrict__ core_out_all
) {
    int tile = blockIdx.x; /* 0..7 -> 16 vd cols */
    int vh = blockIdx.y;   /* 0..31 */
    int b_seq = blockIdx.z;/* 0..B-1 */
    int tid = threadIdx.x; /* 0..127 */
    int warp = tid >> 5;   /* 0..3 */
    int lane = tid & 31;   /* 0..31 */

    int slot = d_desc->seq_slot[b_seq];
    float *state = state_slots.p[slot];
    const uint16_t *qkv_conv = qkv_conv_all + (size_t)b_seq * 8192u;
    const uint16_t *b = b_all + (size_t)b_seq * 32u;
    const uint16_t *a = a_all + (size_t)b_seq * 32u;
    uint16_t *core_out = core_out_all + (size_t)b_seq * 4096u;

    int kh = vh >> 1;
    const uint16_t *q_src = qkv_conv + (size_t)kh * 128u;
    const uint16_t *k_src = qkv_conv + 2048u + (size_t)kh * 128u;
    const uint16_t *v_src = qkv_conv + 4096u + (size_t)vh * 128u;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_red[8][16];
    __shared__ float s_delta[16];
    __shared__ float s_decay;
    __shared__ float s_beta;

    float qv = qw_bf16_to_f32(q_src[tid]);
    float kv = qw_bf16_to_f32(k_src[tid]);
    float q1 = __shfl_down_sync(0xFFFFFFFFu, qv, 16);
    float k1 = __shfl_down_sync(0xFFFFFFFFu, kv, 16);
    /* Exact 0-ULP FMUL+FFMA matching B=1 gdn_fast.cu (q0 * q0 + q1 * q1) + off=8,4,2,1! */
    float qsq = fmaf(q1, q1, qv * qv);
    float ksq = fmaf(k1, k1, kv * kv);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        qsq += __shfl_down_sync(0xFFFFFFFFu, qsq, off, 16);
        ksq += __shfl_down_sync(0xFFFFFFFFu, ksq, off, 16);
    }
    if (lane == 0) {
        s_red_q[warp] = qsq;
        s_red_k[warp] = ksq;
    }
    __syncthreads();

    if (tid == 0) {
        float q_tot = s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3];
        float k_tot = s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3];
        s_red_q[0] = rsqrtf(q_tot + 1e-6f) * rsqrtf(128.0f);
        s_red_k[0] = rsqrtf(k_tot + 1e-6f);

        s_beta = qw_bf16_to_f32(bf16_sigmoid(b[vh]));
        float a_plus_dt = qw_bf16_to_f32(a[vh]) + qw_bf16_to_f32(dt_bias[vh]);
        float sp = (a_plus_dt > 20.0f) ? a_plus_dt : log1pf(expf(a_plus_dt));
        float g = -expf(qw_bf16_to_f32(a_log[vh])) * sp;
        s_decay = expf(g);
    }
    __syncthreads();

    s_q[tid] = qv * s_red_q[0];
    s_k[tid] = kv * s_red_k[0];
    __syncthreads();

    float decay = s_decay;
    float beta = s_beta;
    int vd_off = tid & 15;
    int kd_grp = tid >> 4; /* 0..7 */
    int vd = tile * 16 + vd_off;
    float *S = state + (size_t)vh * (128u * 128u) + (size_t)vd;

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
    float out_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int kd = kd_grp + i * 8;
        float sv = fmaf(s_k[kd], delta, r_s[i]);
        __stcs(&S[(size_t)kd * 128u], sv);
        out_part = fmaf(sv, s_q[kd], out_part);
    }

    s_red[kd_grp][vd_off] = out_part;
    __syncthreads();

    if (kd_grp == 0) {
        float out_v = s_red[0][vd_off] + s_red[1][vd_off] + s_red[2][vd_off] + s_red[3][vd_off]
                    + s_red[4][vd_off] + s_red[5][vd_off] + s_red[6][vd_off] + s_red[7][vd_off];
        core_out[(size_t)vh * 128u + (size_t)vd] = qw_f32_to_bf16(out_v);
    }
}

__global__ void bd_gdn_rmsnorm_gated_kernel(
    const uint16_t * __restrict__ x,
    const uint16_t * __restrict__ z,
    const uint16_t * __restrict__ w,
    uint16_t * __restrict__ out,
    float eps
) {
    int h = blockIdx.x; /* 0..31 -> 1 warp per head = 32*B CTAs across SMs */
    int b = blockIdx.y;
    int lane = threadIdx.x & 31;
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

extern "C" cudaError_t qw_batch_ple_step_i8(
    const uint8_t *ple_fp8, uint16_t *res_hc,
    const int8_t *key_proj_q, const float *key_proj_s,
    const int8_t *value_proj_q, const float *value_proj_s,
    const uint16_t *norm_key, const uint16_t *norm_query,
    const uint16_t *norm_conv, const uint16_t *conv1d_w,
    uint16_t *const conv_state_slots[QW_BATCH_MAX],
    const qw_batch_step_desc *d_desc,
    uint16_t *ple_out,
    uint16_t *buf_emb, uint16_t *buf_key, uint16_t *buf_query,
    uint16_t *buf_val, uint16_t *buf_gated, uint16_t *buf_norm_conv,
    int add_to_res_hc, int B, float eps, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !conv_state_slots || !d_desc) return cudaErrorInvalidValue;
    cudaError_t err;
    err = qw_dequant_fp8_to_bf16_naive(ple_fp8, buf_emb, (size_t)B * 2048u, stream);
    if (err != cudaSuccess) return err;
    err = qw_batch_gemv2_i8(key_proj_q, key_proj_s, buf_key, 8192, value_proj_q, value_proj_s, buf_val, 2048, buf_emb, B, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_batch_hc_norm_scatter(buf_key, NULL, NULL, norm_key, buf_key, B, 0, eps, stream);
    if (err != cudaSuccess) return err;
    err = qw_batch_hc_norm_scatter(res_hc, NULL, NULL, norm_query, buf_query, B, 0, eps, stream);
    if (err != cudaSuccess) return err;
    dim3 ggrid(4, B);
    bd_ple_gate_kernel<<<ggrid, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_batch_hc_norm_scatter(buf_gated, NULL, NULL, norm_conv, buf_norm_conv, B, 0, eps, stream);
    if (err != cudaSuccess) return err;

    bd_ptr4_u16 cs;
    for (int i = 0; i < QW_BATCH_MAX; i++) cs.p[i] = conv_state_slots[i];
    dim3 cgrid(8192 / 256, B);
    bd_ple_dilated_conv_add_kernel<<<cgrid, 256, 0, stream>>>(
        buf_gated, buf_norm_conv, conv1d_w, cs, d_desc, ple_out, res_hc, add_to_res_hc);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_gdn_conv1d_step(
    const uint16_t *qkv_in, const uint16_t *conv_w,
    uint16_t *const conv_state_slots[QW_BATCH_MAX],
    const qw_batch_step_desc *d_desc,
    uint16_t *qkv_out, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !conv_state_slots || !d_desc) return cudaErrorInvalidValue;
    bd_ptr4_u16 cs;
    for (int i = 0; i < QW_BATCH_MAX; i++) cs.p[i] = conv_state_slots[i];
    dim3 grid(8192 / 256, B);
    bd_gdn_conv1d_step_kernel<<<grid, 256, 0, stream>>>(qkv_in, conv_w, cs, d_desc, qkv_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_gdn_recurrent_step(
    const uint16_t *qkv_conv, const uint16_t *b_in, const uint16_t *a_in,
    const uint16_t *a_log, const uint16_t *dt_bias,
    float *const state_slots[QW_BATCH_MAX],
    const qw_batch_step_desc *d_desc,
    uint16_t *core_out, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !state_slots || !d_desc) return cudaErrorInvalidValue;
    bd_ptr4_f32 ss;
    for (int i = 0; i < QW_BATCH_MAX; i++) ss.p[i] = state_slots[i];
    dim3 grid(8, 32, B);
    bd_gdn_recurrent_step_kernel<<<grid, 128, 0, stream>>>(
        qkv_conv, b_in, a_in, a_log, dt_bias, ss, d_desc, core_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_gdn_rmsnorm_gated(
    const uint16_t *x, const uint16_t *z, const uint16_t *w,
    uint16_t *out, int B, float eps, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX) return cudaErrorInvalidValue;
    dim3 grid(32, B);
    bd_gdn_rmsnorm_gated_kernel<<<grid, 32, 0, stream>>>(x, z, w, out, eps);
    return cudaGetLastError();
}
