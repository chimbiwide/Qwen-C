#include "vision_internal.cuh"

/* ======================= 2. POS EMBED, LAYERNORM, 2D AXIAL ROPE ======================= */

/* Vectorized uint4 bilinear pos_embed add: 144 uint4s = 1152 bf16s -> 160 threads/block, 1 load/store each. */
__global__ void vis_pos_embed_add_kernel(
    uint16_t * __restrict__ hidden,        /* [N, 1152] bf16 in-place */
    const uint16_t * __restrict__ pos_emb, /* [2304, 1152] bf16 (48x48) */
    int grid_h,
    int grid_w
) {
    int p = blockIdx.x;
    int i8 = threadIdx.x; /* 0..143 active */
    int N = grid_h * grid_w;
    if (p >= N || i8 >= 144) return;

    const int side = 48;
    const int merge = 2;
    int blocks_w = grid_w / merge;
    int in_col = p % merge;
    int in_row = (p / merge) % merge;
    int blk_col = (p / (merge * merge)) % blocks_w;
    int blk_row = p / (merge * merge * blocks_w);
    int row = blk_row * merge + in_row;
    int col = blk_col * merge + in_col;

    float dh = (grid_h > 1) ? (float)(grid_h - 1) : 1.0f;
    float dw = (grid_w > 1) ? (float)(grid_w - 1) : 1.0f;
    float sh = (float)row * (float)(side - 1) / dh;
    float sw = (float)col * (float)(side - 1) / dw;

    int h0 = (int)floorf(sh);
    int w0 = (int)floorf(sw);
    float wh1 = sh - (float)h0;
    float ww1 = sw - (float)w0;
    float wh0 = 1.0f - wh1;
    float ww0 = 1.0f - ww1;

    int h0c = (h0 < 0) ? 0 : ((h0 >= side) ? (side - 1) : h0);
    int h1c = (h0 + 1 < 0) ? 0 : ((h0 + 1 >= side) ? (side - 1) : (h0 + 1));
    int w0c = (w0 < 0) ? 0 : ((w0 >= side) ? (side - 1) : w0);
    int w1c = (w0 + 1 < 0) ? 0 : ((w0 + 1 >= side) ? (side - 1) : (w0 + 1));

    int idx00 = h0c * side + w0c;
    int idx01 = h0c * side + w1c;
    int idx10 = h1c * side + w0c;
    int idx11 = h1c * side + w1c;

    float k00 = wh0 * ww0, k01 = wh0 * ww1, k10 = wh1 * ww0, k11 = wh1 * ww1;

    uint4 v00 = reinterpret_cast<const uint4 *>(pos_emb + (size_t)idx00 * 1152u)[i8];
    uint4 v01 = reinterpret_cast<const uint4 *>(pos_emb + (size_t)idx01 * 1152u)[i8];
    uint4 v10 = reinterpret_cast<const uint4 *>(pos_emb + (size_t)idx10 * 1152u)[i8];
    uint4 v11 = reinterpret_cast<const uint4 *>(pos_emb + (size_t)idx11 * 1152u)[i8];
    uint4 *hdp = reinterpret_cast<uint4 *>(hidden + (size_t)p * 1152u) + i8;
    uint4 vh = *hdp;

    uint32_t a00[4] = {v00.x, v00.y, v00.z, v00.w};
    uint32_t a01[4] = {v01.x, v01.y, v01.z, v01.w};
    uint32_t a10[4] = {v10.x, v10.y, v10.z, v10.w};
    uint32_t a11[4] = {v11.x, v11.y, v11.z, v11.w};
    uint32_t ah[4]  = {vh.x,  vh.y,  vh.z,  vh.w};
    uint32_t ao[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float pe0 = k00 * qw_bf16_lo(a00[j]) + k01 * qw_bf16_lo(a01[j])
                  + k10 * qw_bf16_lo(a10[j]) + k11 * qw_bf16_lo(a11[j]);
        float pe1 = k00 * qw_bf16_hi(a00[j]) + k01 * qw_bf16_hi(a01[j])
                  + k10 * qw_bf16_hi(a10[j]) + k11 * qw_bf16_hi(a11[j]);
        uint16_t pe16_0 = qw_f32_to_bf16(pe0);
        uint16_t pe16_1 = qw_f32_to_bf16(pe1);
        uint16_t o0 = qw_f32_to_bf16(qw_bf16_lo(ah[j]) + qw_bf16_to_f32(pe16_0));
        uint16_t o1 = qw_f32_to_bf16(qw_bf16_hi(ah[j]) + qw_bf16_to_f32(pe16_1));
        ao[j] = qw_pack_bf16x2(o0, o1);
    }
    *hdp = make_uint4(ao[0], ao[1], ao[2], ao[3]);
}

/* Exact single-pass register-cached nn.LayerNorm(1152, eps=1e-6) in FP32 -> BF16 (128 threads, uint4 IO). */
__global__ void vis_layernorm_1152_kernel(
    const uint16_t * __restrict__ x,
    const uint16_t * __restrict__ w,
    const uint16_t * __restrict__ b,
    uint16_t * __restrict__ out,
    int N,
    float eps
) {
    int p = blockIdx.x;
    if (p >= N) return;
    int tid = threadIdx.x; /* 0..127 */
    int lane = tid & 31, warp = tid >> 5;
    const uint4 *xr4 = reinterpret_cast<const uint4 *>(x + (size_t)p * 1152u);
    uint4 *yr4 = reinterpret_cast<uint4 *>(out + (size_t)p * 1152u);

    uint4 v0 = xr4[tid];
    uint16_t b0[8];
    memcpy(b0, &v0, 16);
    float x0[8];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        x0[j] = qw_bf16_to_f32(b0[j]);
        sum += x0[j];
    }

    float x1[8];
    if (tid < 16) {
        uint4 v1 = xr4[128 + tid];
        uint16_t b1[8];
        memcpy(b1, &v1, 16);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            x1[j] = qw_bf16_to_f32(b1[j]);
            sum += x1[j];
        }
    }

    sum = warp_sum_f32(sum);
    __shared__ float s_red[4];
    __shared__ float s_mean;
    __shared__ float s_inv_std;
    if (lane == 0) s_red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 4) ? s_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0) s_mean = t * (1.0f / 1152.0f);
    }
    __syncthreads();
    float mean = s_mean;

    float var = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float diff = x0[j] - mean;
        x0[j] = diff;
        var = fmaf(diff, diff, var);
    }
    if (tid < 16) {
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float diff = x1[j] - mean;
            x1[j] = diff;
            var = fmaf(diff, diff, var);
        }
    }

    var = warp_sum_f32(var);
    if (lane == 0) s_red[warp] = var;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 4) ? s_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0) s_inv_std = rsqrtf(t * (1.0f / 1152.0f) + eps);
    }
    __syncthreads();
    float inv_std = s_inv_std;

    {
        int base = tid * 8;
        uint16_t o0[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float y = x0[j] * inv_std * qw_bf16_to_f32(w[base + j]) + qw_bf16_to_f32(b[base + j]);
            o0[j] = qw_f32_to_bf16(y);
        }
        uint4 ov0;
        memcpy(&ov0, o0, 16);
        yr4[tid] = ov0;
    }
    if (tid < 16) {
        int base = (128 + tid) * 8;
        uint16_t o1[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float y = x1[j] * inv_std * qw_bf16_to_f32(w[base + j]) + qw_bf16_to_f32(b[base + j]);
            o1[j] = qw_f32_to_bf16(y);
        }
        uint4 ov1;
        memcpy(&ov1, o1, 16);
        yr4[128 + tid] = ov1;
    }
}

/* Precompute 2D axial Vision RoPE (cos, sin) once per image (shared 18 inv_freq avoids redundant powf). */
__global__ void vis_precompute_rope_kernel(
    float2 * __restrict__ rope_cs, /* [N, 36] (x=cos, y=sin) */
    int grid_h,
    int grid_w,
    float rope_theta
) {
    __shared__ float s_inv_freq[18];
    if (threadIdx.x < 18) {
        s_inv_freq[threadIdx.x] = 1.0f / powf(rope_theta, (float)(2 * threadIdx.x) / 36.0f);
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = grid_h * grid_w;
    if (idx >= N * 36) return;
    int p = idx / 36;
    int k = idx - p * 36;

    const int merge = 2;
    int blocks_w = grid_w / merge;
    int in_col = p % merge;
    int in_row = (p / merge) % merge;
    int blk_col = (p / (merge * merge)) % blocks_w;
    int blk_row = p / (merge * merge * blocks_w);
    int row = blk_row * merge + in_row;
    int col = blk_col * merge + in_col;

    int axis_pos = (k < 18) ? row : col;
    int f_idx = (k < 18) ? k : (k - 18);
    float ang = (float)axis_pos * s_inv_freq[f_idx];
    float c, s;
    sincosf(ang, &s, &c);
    rope_cs[idx] = make_float2(c, s);
}

/*
 * Splits qkv[tc, 3, 16, 72] BF16 -> head-major row-normalized FP16 Q/K/V[16, N, 72] + FP32 scales.
 * Normalizing Q/K/V to [-1, 1] FP16 once here lets FlashAttention stream pure FP16 via cp.async at
 * full-rate 142 TFLOPS with 0 overflow risk and 10-bit mantissa (> 7-bit BF16)!
 * Grid: (tc), Block: 256 threads (8 warps, 2 heads per warp).
 */
__global__ void vis_split_qkv_rope_kernel(
    const uint16_t * __restrict__ qkv,   /* [tc, 3456] bf16 */
    const float2 * __restrict__ rope_cs, /* [N, 36] */
    uint16_t * __restrict__ Q_hm,        /* [16, N, 72] fp16 normalized */
    uint16_t * __restrict__ K_hm,        /* [16, N, 72] fp16 normalized */
    uint16_t * __restrict__ V_hm,        /* [16, N, 72] fp16 normalized */
    float * __restrict__ Q_scale,        /* [16, N] f32 (amax * (1/sqrt(72)) * log2(e)) */
    float * __restrict__ K_scale,        /* [16, N] f32 (amax) */
    float * __restrict__ V_scale,        /* [16, N] f32 (amax) */
    int p_offset,
    int tc,
    int N
) {
    int lp = blockIdx.x;
    if (lp >= tc) return;
    int p = p_offset + lp;
    if (p >= N) return;

    __shared__ float2 s_cs[36];
    int tid = threadIdx.x; /* 0..255 */
    int warp = tid >> 5;   /* 0..7 */
    int lane = tid & 31;   /* 0..31 */
    if (tid < 36) s_cs[tid] = rope_cs[(size_t)p * 36u + (size_t)tid];
    __syncthreads();

    const float scale_log2e = 0.11785113019775793f * 1.4426950408889634f;
    const uint16_t *row_qkv = qkv + (size_t)lp * 3456u;
    float2 cs0 = s_cs[lane];
    float2 cs1 = (lane < 4) ? s_cs[32 + lane] : make_float2(1.0f, 0.0f);

    #pragma unroll
    for (int hi = 0; hi < 2; hi++) {
        int h = warp * 2 + hi;
        const uint16_t *q_in = row_qkv + (size_t)h * 72u;
        const uint16_t *k_in = row_qkv + 1152u + (size_t)h * 72u;
        const uint16_t *v_in = row_qkv + 2304u + (size_t)h * 72u;

        float q0 = qw_bf16_to_f32(q_in[lane]), q1 = qw_bf16_to_f32(q_in[lane + 36]);
        float qr0 = q0 * cs0.x - q1 * cs0.y;
        float qr1 = q1 * cs0.x + q0 * cs0.y;
        float k0 = qw_bf16_to_f32(k_in[lane]), k1 = qw_bf16_to_f32(k_in[lane + 36]);
        float kr0 = k0 * cs0.x - k1 * cs0.y;
        float kr1 = k1 * cs0.x + k0 * cs0.y;
        float v0 = qw_bf16_to_f32(v_in[lane]), v1 = qw_bf16_to_f32(v_in[lane + 36]);

        float qm = fmaxf(fabsf(qr0), fabsf(qr1));
        float km = fmaxf(fabsf(kr0), fabsf(kr1));
        float vm = fmaxf(fabsf(v0),  fabsf(v1));

        float qr2 = 0.0f, qr3 = 0.0f, kr2 = 0.0f, kr3 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (lane < 4) {
            int k_hi = 32 + lane;
            float qa = qw_bf16_to_f32(q_in[k_hi]), qb = qw_bf16_to_f32(q_in[k_hi + 36]);
            qr2 = qa * cs1.x - qb * cs1.y;
            qr3 = qb * cs1.x + qa * cs1.y;
            float ka = qw_bf16_to_f32(k_in[k_hi]), kb = qw_bf16_to_f32(k_in[k_hi + 36]);
            kr2 = ka * cs1.x - kb * cs1.y;
            kr3 = kb * cs1.x + ka * cs1.y;
            v2 = qw_bf16_to_f32(v_in[k_hi]);
            v3 = qw_bf16_to_f32(v_in[k_hi + 36]);
            qm = fmaxf(qm, fmaxf(fabsf(qr2), fabsf(qr3)));
            km = fmaxf(km, fmaxf(fabsf(kr2), fabsf(kr3)));
            vm = fmaxf(vm, fmaxf(fabsf(v2),  fabsf(v3)));
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qm = fmaxf(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, off));
            km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, off));
            vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, off));
        }

        int q_ok = (qm >= 1e-35f && isfinite(qm));
        int k_ok = (km >= 1e-35f && isfinite(km));
        int v_ok = (vm >= 1e-35f && isfinite(vm));
        float q_inv = q_ok ? (1.0f / qm) : 0.0f;
        float k_inv = k_ok ? (1.0f / km) : 0.0f;
        float v_inv = v_ok ? (1.0f / vm) : 0.0f;

        size_t hp_idx = (size_t)h * (size_t)N + (size_t)p;
        if (lane == 0) {
            Q_scale[hp_idx] = q_ok ? (qm * scale_log2e) : 0.0f;
            K_scale[hp_idx] = k_ok ? km : 0.0f;
            V_scale[hp_idx] = v_ok ? vm : 0.0f;
        }
        size_t dst_base = hp_idx * 72u;
        Q_hm[dst_base + (size_t)lane]      = __half_as_ushort(__float2half_rn(qr0 * q_inv));
        Q_hm[dst_base + (size_t)lane + 36] = __half_as_ushort(__float2half_rn(qr1 * q_inv));
        K_hm[dst_base + (size_t)lane]      = __half_as_ushort(__float2half_rn(kr0 * k_inv));
        K_hm[dst_base + (size_t)lane + 36] = __half_as_ushort(__float2half_rn(kr1 * k_inv));
        V_hm[dst_base + (size_t)lane]      = __half_as_ushort(__float2half_rn(v0  * v_inv));
        V_hm[dst_base + (size_t)lane + 36] = __half_as_ushort(__float2half_rn(v1  * v_inv));
        if (lane < 4) {
            size_t k_hi = (size_t)(32 + lane);
            Q_hm[dst_base + k_hi]      = __half_as_ushort(__float2half_rn(qr2 * q_inv));
            Q_hm[dst_base + k_hi + 36] = __half_as_ushort(__float2half_rn(qr3 * q_inv));
            K_hm[dst_base + k_hi]      = __half_as_ushort(__float2half_rn(kr2 * k_inv));
            K_hm[dst_base + k_hi + 36] = __half_as_ushort(__float2half_rn(kr3 * k_inv));
            V_hm[dst_base + k_hi]      = __half_as_ushort(__float2half_rn(v2  * v_inv));
            V_hm[dst_base + k_hi + 36] = __half_as_ushort(__float2half_rn(v3  * v_inv));
        }
    }
}

cudaError_t qw_vis_launch_pos_embed_add(
    uint16_t *hidden, const uint16_t *pos_emb, int grid_h, int grid_w, int N, cudaStream_t st
) {
    vis_pos_embed_add_kernel<<<N, 160, 0, st>>>(hidden, pos_emb, grid_h, grid_w);
    return cudaGetLastError();
}

cudaError_t qw_vis_launch_layernorm_1152(
    const uint16_t *x, const uint16_t *w, const uint16_t *b, uint16_t *out, int N, float eps, cudaStream_t st
) {
    vis_layernorm_1152_kernel<<<N, 128, 0, st>>>(x, w, b, out, N, eps);
    return cudaGetLastError();
}

cudaError_t qw_vis_launch_precompute_rope(
    float2 *rope_cs, int grid_h, int grid_w, int N, float rope_theta, cudaStream_t st
) {
    vis_precompute_rope_kernel<<<(N * 36 + 255) / 256, 256, 0, st>>>(rope_cs, grid_h, grid_w, rope_theta);
    return cudaGetLastError();
}

cudaError_t qw_vis_launch_split_qkv_rope(
    const uint16_t *qkv, const float2 *rope_cs,
    uint16_t *Q_hm, uint16_t *K_hm, uint16_t *V_hm,
    float *Q_scale, float *K_scale, float *V_scale,
    int p_offset, int tc, int N, cudaStream_t st
) {
    vis_split_qkv_rope_kernel<<<tc, 256, 0, st>>>(
        qkv, rope_cs, Q_hm, K_hm, V_hm, Q_scale, K_scale, V_scale, p_offset, tc, N);
    return cudaGetLastError();
}
