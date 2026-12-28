#include "vision_internal.cuh"

/* ======================= 3. sm_86 FULL-RATE FP16-ACCUM FLASHATTENTION (d=72) ======================= */

__device__ __forceinline__ uint32_t vis_pack_bf16x2(float a, float b) {
    return qw_pack_bf16x2(qw_f32_to_bf16(a), qw_f32_to_bf16(b));
}

__device__ __forceinline__ uint32_t vis_pack_f16x2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

template <int COLS8>
__device__ __forceinline__ void vis_issue_fa_tile(
    uint16_t *dst, const uint16_t *src, int row0, int N
) {
    const int total = 64 * COLS8;
    for (int idx = threadIdx.x; idx < total; idx += 128) {
        int r = idx / COLS8;
        int c8 = idx - r * COLS8;
        int gr = row0 + r;
        int valid = (gr < N) && (c8 < 9);
        const uint16_t *gp = valid ? (src + (size_t)gr * 72u + (size_t)(c8 << 3)) : src;
        vis_cp_async16(dst + r * VFA_STRIDE + (c8 << 3), gp, valid);
    }
}

/*
 * Load K_scale[k0..k0+63] into s_k cols 80..87 and V_scale[k0..k0+63] into s_v cols 80..87,
 * plus tile V_scale max/inv_max into s_q row 0 cols 80..87 (0 extra smem bytes, 0 extra barriers!).
 */
__device__ __forceinline__ void vis_load_kv_scales(
    uint16_t *s_q, uint16_t *s_k, uint16_t *s_v,
    const float *Kh_s, const float *Vh_s, int k0, int N
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (warp == 0) {
        int g0 = k0 + lane;
        int g1 = g0 + 32;
        float v0 = (g0 < N) ? Vh_s[g0] : 0.0f;
        float v1 = (g1 < N) ? Vh_s[g1] : 0.0f;
        *reinterpret_cast<float *>(s_v + lane * VFA_STRIDE + 80) = v0;
        *reinterpret_cast<float *>(s_v + (lane + 32) * VFA_STRIDE + 80) = v1;
        float vmax = fmaxf(v0, v1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
        if (lane == 0) {
            int ok = (vmax >= 1e-35f && isfinite(vmax));
            float *meta = reinterpret_cast<float *>(s_q + 80);
            meta[0] = ok ? vmax : 0.0f;
            meta[1] = ok ? (1.0f / vmax) : 0.0f;
        }
    } else if (warp == 1) {
        int g0 = k0 + lane;
        int g1 = g0 + 32;
        *reinterpret_cast<float *>(s_k + lane * VFA_STRIDE + 80) = (g0 < N) ? Kh_s[g0] : 0.0f;
        *reinterpret_cast<float *>(s_k + (lane + 32) * VFA_STRIDE + 80) = (g1 < N) ? Kh_s[g1] : 0.0f;
    }
}

/*
 * Pipelined non-causal Full-Rate FP16-Accum FlashAttention for Qwen4 ViT (head_dim=72, 142 TFLOPS!):
 *   - Q_hm, K_hm, V_hm are row-normalized FP16 in [-1, 1] -> |Q@K^T| <= 72, |P@V| <= 64 (0 overflow!).
 *   - Exact 33,792 B smem (3 CTAs/SM!), FP32 online softmax & output accumulators preserved!
 *   Grid: ((N + 63)/64, 16), Block: 128 threads (4 warps, 16 query rows per warp).
 */
__global__ void __launch_bounds__(128, 3) vis_flash_attn_d72_kernel(
    const uint16_t * __restrict__ Q_hm,    /* [16, N, 72] fp16 */
    const uint16_t * __restrict__ K_hm,    /* [16, N, 72] fp16 */
    const uint16_t * __restrict__ V_hm,    /* [16, N, 72] fp16 */
    const float * __restrict__ Q_scale,    /* [16, N] f32 */
    const float * __restrict__ K_scale,    /* [16, N] f32 */
    const float * __restrict__ V_scale,    /* [16, N] f32 */
    uint16_t * __restrict__ out,           /* [N, 1152] bf16 */
    int N
) {
    __shared__ __align__(16) uint16_t s_q[VFA_BQ * VFA_STRIDE];
    __shared__ __align__(16) uint16_t s_k[VFA_BK * VFA_STRIDE];
    __shared__ __align__(16) uint16_t s_v[VFA_BK * VFA_STRIDE];

    int q0 = blockIdx.x * VFA_BQ;
    int h = blockIdx.y; /* 0..15 */
    int tid = threadIdx.x; /* 0..127 */
    int warp = tid >> 5;   /* 0..3 -> 16 Q rows each */
    int lane = tid & 31;
    int g = lane >> 2;     /* 0..7 */
    int lt = lane & 3;     /* 0..3 */

    const uint16_t *Qh = Q_hm + (size_t)h * (size_t)N * 72u;
    const uint16_t *Kh = K_hm + (size_t)h * (size_t)N * 72u;
    const uint16_t *Vh = V_hm + (size_t)h * (size_t)N * 72u;
    const float *Qh_s = Q_scale + (size_t)h * (size_t)N;
    const float *Kh_s = K_scale + (size_t)h * (size_t)N;
    const float *Vh_s = V_scale + (size_t)h * (size_t)N;

    /* Prologue: async load Q[64, 72], K[0..63, 72], and initial K/V scales for k0=0. */
    vis_issue_fa_tile<10>(s_q, Qh, q0, N);
    vis_issue_fa_tile<10>(s_k, Kh, 0, N);
    vis_cp_commit();
    vis_load_kv_scales(s_q, s_k, s_v, Kh_s, Vh_s, 0, N);
    vis_cp_wait<0>();
    __syncthreads();

    int q_warp = warp * 16;
    int row0 = q0 + q_warp + g;
    int row1 = row0 + 8;
    float qs0 = (row0 < N) ? Qh_s[row0] : 0.0f;
    float qs1 = (row1 < N) ? Qh_s[row1] : 0.0f;

    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};
    float o_acc[9][4];
    #pragma unroll
    for (int d8 = 0; d8 < 9; d8++) {
        o_acc[d8][0] = 0.0f; o_acc[d8][1] = 0.0f; o_acc[d8][2] = 0.0f; o_acc[d8][3] = 0.0f;
    }

    for (int k0 = 0; k0 < N; k0 += VFA_BK) {
        /* Overlap V[k0..k0+63] DMA (cols 0..71 only; cols 80..87 hold V_scale untouched!) behind Q@K^T+softmax. */
        vis_issue_fa_tile<9>(s_v, Vh, k0, N);
        vis_cp_commit();

        /* 1. S[16, 64] = Q_h[16, 80] @ K_h[64, 80]^T at full-rate 142 TFLOPS (|S| <= 72 << 65504!). */
        uint32_t s_h[8][2] = {{0u, 0u}};
        #pragma unroll
        for (int kk = 0; kk < 80; kk += 16) {
            uint32_t qa[4];
            int qr = q_warp + (lane & 15);
            int qc = kk + ((lane >> 4) << 3);
            vis_ldmatrix_x4(qa, s_q + qr * VFA_STRIDE + qc);

            #pragma unroll
            for (int kb = 0; kb < 4; kb++) {
                uint32_t kb_reg[4];
                int kr = kb * 16 + (lane >> 4) * 8 + (lane & 7);
                int kc = kk + (((lane >> 3) & 1) << 3);
                vis_ldmatrix_x4(kb_reg, s_k + kr * VFA_STRIDE + kc);
                vis_mma_f16_acc(s_h[kb * 2 + 0], qa[0], qa[1], qa[2], qa[3], kb_reg[0], kb_reg[1]);
                vis_mma_f16_acc(s_h[kb * 2 + 1], qa[0], qa[1], qa[2], qa[3], kb_reg[2], kb_reg[3]);
            }
        }

        /* 2. De-scale (with Q_scale*K_scale, log2e pre-folded), mask >= N, FP32 online softmax. */
        float s_acc[8][4];
        float cur_max[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int lc0 = j * 8 + 2 * lt;
            int col0 = k0 + lc0;
            int col1 = col0 + 1;
            float ks0 = *reinterpret_cast<const float *>(s_k + lc0 * VFA_STRIDE + 80);
            float ks1 = *reinterpret_cast<const float *>(s_k + (lc0 + 1) * VFA_STRIDE + 80);
            __half2 sh0, sh1;
            memcpy(&sh0, &s_h[j][0], 4);
            memcpy(&sh1, &s_h[j][1], 4);
            float2 sf0 = __half22float2(sh0);
            float2 sf1 = __half22float2(sh1);
            float s00 = (col0 < N) ? (sf0.x * qs0 * ks0) : -INFINITY;
            float s01 = (col1 < N) ? (sf0.y * qs0 * ks1) : -INFINITY;
            float s10 = (col0 < N) ? (sf1.x * qs1 * ks0) : -INFINITY;
            float s11 = (col1 < N) ? (sf1.y * qs1 * ks1) : -INFINITY;
            s_acc[j][0] = s00; s_acc[j][1] = s01; s_acc[j][2] = s10; s_acc[j][3] = s11;
            cur_max[0] = fmaxf(cur_max[0], fmaxf(s00, s01));
            cur_max[1] = fmaxf(cur_max[1], fmaxf(s10, s11));
        }
        #pragma unroll
        for (int r2 = 0; r2 < 2; r2++) {
            cur_max[r2] = fmaxf(cur_max[r2], __shfl_xor_sync(0xFFFFFFFFu, cur_max[r2], 1));
            cur_max[r2] = fmaxf(cur_max[r2], __shfl_xor_sync(0xFFFFFFFFu, cur_max[r2], 2));
        }

        float new_m[2];
        float alpha[2];
        float p_sum[2] = {0.0f, 0.0f};
        #pragma unroll
        for (int r2 = 0; r2 < 2; r2++) {
            new_m[r2] = fmaxf(m_row[r2], cur_max[r2]);
            alpha[r2] = (m_row[r2] > -INFINITY) ? exp2f(m_row[r2] - new_m[r2]) : 0.0f;
        }

        float v_tile_max = reinterpret_cast<const float *>(s_q + 80)[0];
        float inv_v_max  = reinterpret_cast<const float *>(s_q + 80)[1];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int lc0 = j * 8 + 2 * lt;
            float vr0 = (*reinterpret_cast<const float *>(s_v + lc0 * VFA_STRIDE + 80)) * inv_v_max;
            float vr1 = (*reinterpret_cast<const float *>(s_v + (lc0 + 1) * VFA_STRIDE + 80)) * inv_v_max;
            float p00 = (s_acc[j][0] > -INFINITY) ? exp2f(s_acc[j][0] - new_m[0]) : 0.0f;
            float p01 = (s_acc[j][1] > -INFINITY) ? exp2f(s_acc[j][1] - new_m[0]) : 0.0f;
            float p10 = (s_acc[j][2] > -INFINITY) ? exp2f(s_acc[j][2] - new_m[1]) : 0.0f;
            float p11 = (s_acc[j][3] > -INFINITY) ? exp2f(s_acc[j][3] - new_m[1]) : 0.0f;
            p_sum[0] += p00 + p01;
            p_sum[1] += p10 + p11;
            s_acc[j][0] = p00 * vr0; s_acc[j][1] = p01 * vr1;
            s_acc[j][2] = p10 * vr0; s_acc[j][3] = p11 * vr1;
        }
        #pragma unroll
        for (int r2 = 0; r2 < 2; r2++) {
            p_sum[r2] += __shfl_xor_sync(0xFFFFFFFFu, p_sum[r2], 1);
            p_sum[r2] += __shfl_xor_sync(0xFFFFFFFFu, p_sum[r2], 2);
            l_row[r2] = l_row[r2] * alpha[r2] + p_sum[r2];
            m_row[r2] = new_m[r2];
        }

        /* 3. Pack scaled P_h[16, 64] (in [0, 1]) into four [16, 16] FP16 mma A fragments in registers. */
        uint32_t pa[4][4];
        #pragma unroll
        for (int kt = 0; kt < 4; kt++) {
            pa[kt][0] = vis_pack_f16x2(s_acc[kt * 2 + 0][0], s_acc[kt * 2 + 0][1]);
            pa[kt][1] = vis_pack_f16x2(s_acc[kt * 2 + 0][2], s_acc[kt * 2 + 0][3]);
            pa[kt][2] = vis_pack_f16x2(s_acc[kt * 2 + 1][0], s_acc[kt * 2 + 1][1]);
            pa[kt][3] = vis_pack_f16x2(s_acc[kt * 2 + 1][2], s_acc[kt * 2 + 1][3]);
        }

        /* Wait for s_v DMA and finish reading s_k/scales across all warps before prefetching next K + scales. */
        vis_cp_wait<0>();
        __syncthreads();

        bool has_next = (k0 + VFA_BK) < N;
        if (has_next) {
            vis_issue_fa_tile<10>(s_k, Kh, k0 + VFA_BK, N);
            vis_cp_commit();
            vis_load_kv_scales(s_q, s_k, s_v, Kh_s, Vh_s, k0 + VFA_BK, N);
        }

        /* 4. O_tile[16, 72] = P_h[16, 64] @ V_h[64, 72] at full-rate 142 TFLOPS (|O_tile| <= 64 << 65504!). */
        uint32_t ot_h[9][2];
        #pragma unroll
        for (int d8 = 0; d8 < 9; d8++) { ot_h[d8][0] = 0u; ot_h[d8][1] = 0u; }
        #pragma unroll
        for (int kt = 0; kt < 4; kt++) {
            int vr = kt * 16 + (lane & 15);
            #pragma unroll
            for (int d8 = 0; d8 < 8; d8 += 2) {
                uint32_t vb[4];
                int vc = d8 * 8 + ((lane >> 4) << 3);
                vis_ldmatrix_x4_trans(vb, s_v + vr * VFA_STRIDE + vc);
                vis_mma_f16_acc(ot_h[d8 + 0], pa[kt][0], pa[kt][1], pa[kt][2], pa[kt][3], vb[0], vb[1]);
                vis_mma_f16_acc(ot_h[d8 + 1], pa[kt][0], pa[kt][1], pa[kt][2], pa[kt][3], vb[2], vb[3]);
            }
            {
                uint32_t vb[2];
                vis_ldmatrix_x2_trans(vb, s_v + vr * VFA_STRIDE + 64);
                vis_mma_f16_acc(ot_h[8], pa[kt][0], pa[kt][1], pa[kt][2], pa[kt][3], vb[0], vb[1]);
            }
        }
        #pragma unroll
        for (int d8 = 0; d8 < 9; d8++) {
            __half2 oh0, oh1;
            memcpy(&oh0, &ot_h[d8][0], 4);
            memcpy(&oh1, &ot_h[d8][1], 4);
            float2 of0 = __half22float2(oh0);
            float2 of1 = __half22float2(oh1);
            o_acc[d8][0] = fmaf(of0.x, v_tile_max, o_acc[d8][0] * alpha[0]);
            o_acc[d8][1] = fmaf(of0.y, v_tile_max, o_acc[d8][1] * alpha[0]);
            o_acc[d8][2] = fmaf(of1.x, v_tile_max, o_acc[d8][2] * alpha[1]);
            o_acc[d8][3] = fmaf(of1.y, v_tile_max, o_acc[d8][3] * alpha[1]);
        }

        if (has_next) {
            vis_cp_wait<0>();
            __syncthreads();
        }
    }

    float inv_l0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    float inv_l1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;

    #pragma unroll
    for (int d8 = 0; d8 < 9; d8++) {
        int c0 = d8 * 8 + 2 * lt;
        if (row0 < N) {
            uint32_t p0 = vis_pack_bf16x2(o_acc[d8][0] * inv_l0, o_acc[d8][1] * inv_l0);
            *reinterpret_cast<uint32_t *>(out + (size_t)row0 * 1152u + (size_t)h * 72u + (size_t)c0) = p0;
        }
        if (row1 < N) {
            uint32_t p1 = vis_pack_bf16x2(o_acc[d8][2] * inv_l1, o_acc[d8][3] * inv_l1);
            *reinterpret_cast<uint32_t *>(out + (size_t)row1 * 1152u + (size_t)h * 72u + (size_t)c0) = p1;
        }
    }
}

void qw_vis_attn_configure_smem(void) {
    (void)cudaFuncSetAttribute(
        vis_flash_attn_d72_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
}

cudaError_t qw_vis_launch_flash_attn_d72(
    const uint16_t *Q_hm, const uint16_t *K_hm, const uint16_t *V_hm,
    const float *Q_scale, const float *K_scale, const float *V_scale,
    uint16_t *out, int N, cudaStream_t st
) {
    dim3 agrid((N + VFA_BQ - 1) / VFA_BQ, 16);
    vis_flash_attn_d72_kernel<<<agrid, 128, 0, st>>>(Q_hm, K_hm, V_hm, Q_scale, K_scale, V_scale, out, N);
    return cudaGetLastError();
}
