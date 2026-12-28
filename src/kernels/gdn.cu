#include "gdn.h"
#include "common.cuh"

__global__ void gdn_conv1d_step_kernel(
    const uint16_t * __restrict__ qkv_in,
    const uint16_t * __restrict__ conv_w,
    uint16_t * __restrict__ conv_state,
    uint16_t * __restrict__ qkv_out
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    uint16_t *st = conv_state + (size_t)c * 3;
    const uint16_t *w = conv_w + (size_t)c * 4;
    uint16_t x = qkv_in[c];

    float acc = qw_bf16_to_f32(w[0]) * qw_bf16_to_f32(st[0])
              + qw_bf16_to_f32(w[1]) * qw_bf16_to_f32(st[1])
              + qw_bf16_to_f32(w[2]) * qw_bf16_to_f32(st[2])
              + qw_bf16_to_f32(w[3]) * qw_bf16_to_f32(x);

    st[0] = st[1];
    st[1] = st[2];
    st[2] = x;

    qkv_out[c] = bf16_silu(qw_f32_to_bf16(acc));
}

__global__ void gdn_recurrent_step_kernel(
    const uint16_t * __restrict__ qkv_conv,
    const uint16_t * __restrict__ b,
    const uint16_t * __restrict__ a,
    const uint16_t * __restrict__ a_log,
    const uint16_t * __restrict__ dt_bias,
    float * __restrict__ state,
    uint16_t * __restrict__ core_out
) {
    int vh = blockIdx.x;
    int vd = threadIdx.x;
    if (vh >= 32 || vd >= 128) return;

    int kh = vh >> 1;
    const uint16_t *q_src = qkv_conv + (size_t)kh * 128;
    const uint16_t *k_src = qkv_conv + 2048 + (size_t)kh * 128;
    const uint16_t *v_src = qkv_conv + 4096 + (size_t)vh * 128;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float red_q[4];
    __shared__ float red_k[4];
    __shared__ float s_decay;
    __shared__ float s_beta;

    float qv = qw_bf16_to_f32(q_src[vd]);
    float kv = qw_bf16_to_f32(k_src[vd]);
    float qsq = warp_sum_f32(qv * qv);
    float ksq = warp_sum_f32(kv * kv);

    int lane = vd & 31;
    int warp = vd >> 5;
    if (lane == 0) {
        red_q[warp] = qsq;
        red_k[warp] = ksq;
    }
    __syncthreads();

    if (vd == 0) {
        float q_tot = red_q[0] + red_q[1] + red_q[2] + red_q[3];
        float k_tot = red_k[0] + red_k[1] + red_k[2] + red_k[3];
        red_q[0] = rsqrtf(q_tot + 1e-6f) * rsqrtf(128.0f);
        red_k[0] = rsqrtf(k_tot + 1e-6f);

        /* Match modeling_qwen4_moe.py:559-561: beta = b.sigmoid() in BF16 -> fp32; g in fp32. */
        s_beta = qw_bf16_to_f32(bf16_sigmoid(b[vh]));
        float a_plus_dt = qw_bf16_to_f32(a[vh]) + qw_bf16_to_f32(dt_bias[vh]);
        float sp = (a_plus_dt > 20.0f) ? a_plus_dt : log1pf(expf(a_plus_dt));
        float g = -expf(qw_bf16_to_f32(a_log[vh])) * sp;
        s_decay = expf(g);
    }
    __syncthreads();

    s_q[vd] = qv * red_q[0];
    s_k[vd] = kv * red_k[0];
    __syncthreads();

    float decay = s_decay;
    float beta = s_beta;
    float *S = state + (size_t)vh * (128u * 128u);

    float kv_mem = 0.0f;
    for (int kd = 0; kd < 128; kd++) {
        float s_val = S[(size_t)kd * 128u + vd] * decay;
        S[(size_t)kd * 128u + vd] = s_val;
        kv_mem += s_val * s_k[kd];
    }

    float delta = (qw_bf16_to_f32(v_src[vd]) - kv_mem) * beta;

    float out_v = 0.0f;
    for (int kd = 0; kd < 128; kd++) {
        float s_val = S[(size_t)kd * 128u + vd] + s_k[kd] * delta;
        S[(size_t)kd * 128u + vd] = s_val;
        out_v += s_val * s_q[kd];
    }

    core_out[(size_t)vh * 128u + vd] = qw_f32_to_bf16(out_v);
}

extern "C" cudaError_t qw_gdn_conv1d_step_naive(
    const uint16_t *qkv_in,
    const uint16_t *conv_w,
    uint16_t *conv_state,
    uint16_t *qkv_out,
    cudaStream_t stream
) {
    gdn_conv1d_step_kernel<<<32, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gdn_recurrent_step_naive(
    const uint16_t *qkv_conv,
    const uint16_t *b,
    const uint16_t *a,
    const uint16_t *a_log,
    const uint16_t *dt_bias,
    float *state,
    uint16_t *core_out,
    cudaStream_t stream
) {
    gdn_recurrent_step_kernel<<<32, 128, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out);
    return cudaGetLastError();
}
