#include "vision_internal.cuh"

/* ======================= 1. sm_86 FULL-RATE FP16-ACCUM TENSOR CORE GEMM ======================= */

__device__ __forceinline__ int vis_swiz(int r, int c8) {
    return (r << 6) | ((c8 ^ (r & 7)) << 3);
}

/* Vectorized in-place BF16 -> FP16 converter for streamed ViT 2D weights (|W| <= 1.1875 -> exact normal FP16). */
__global__ void vis_bf16_to_fp16_inplace_kernel(uint4 * __restrict__ data, size_t n8) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n8) return;
    uint4 v = data[i];
    uint32_t a[4] = {v.x, v.y, v.z, v.w};
    uint32_t o[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        float f0 = fmaxf(-65500.0f, fminf(65500.0f, qw_bf16_lo(a[k])));
        float f1 = fmaxf(-65500.0f, fminf(65500.0f, qw_bf16_hi(a[k])));
        __half2 h = __floats2half2_rn(f0, f1);
        memcpy(&o[k], &h, 4);
    }
    data[i] = make_uint4(o[0], o[1], o[2], o[3]);
}

__device__ __forceinline__ void vis_issue_w_f16(
    uint16_t *tile, const uint16_t *src, size_t K, int m0, int M, int k_off
) {
    #pragma unroll
    for (int p = 0; p < 4; p++) {
        int i = p * VIS_THREADS + threadIdx.x; /* 0..1023 -> 128 rows x 8 chunks */
        int r = i >> 3;
        int c8 = i & 7;
        int gr = m0 + r;
        int gk = k_off + (c8 << 3);
        int valid = (gr < M) && (gk < (int)K);
        const uint16_t *gp = valid ? (src + (size_t)gr * K + (size_t)gk) : src;
        vis_cp_async16(tile + vis_swiz(r, c8), gp, valid);
    }
}

__device__ __forceinline__ void vis_fetch_x_bf16(
    uint4 x_raw[2], const uint16_t *src, size_t K, int t0, int T, int k_off
) {
    int r0 = threadIdx.x >> 3; /* 0..31 */
    int c8 = threadIdx.x & 7;  /* 0..7 */
    int gk = k_off + (c8 << 3);
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        int gr = t0 + p * 32 + r0;
        if (gr < T && gk < (int)K) {
            x_raw[p] = *reinterpret_cast<const uint4 *>(src + (size_t)gr * K + (size_t)gk);
        } else {
            x_raw[p] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__device__ __forceinline__ void vis_store_norm_x_f16(
    uint16_t *s_x, float *s_sx, const uint4 x_raw[2]
) {
    int r0 = threadIdx.x >> 3; /* 0..31 */
    int c8 = threadIdx.x & 7;  /* 0..7 */
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        int r = p * 32 + r0;
        uint4 v = x_raw[p];
        float f0 = qw_bf16_lo(v.x), f1 = qw_bf16_hi(v.x);
        float f2 = qw_bf16_lo(v.y), f3 = qw_bf16_hi(v.y);
        float f4 = qw_bf16_lo(v.z), f5 = qw_bf16_hi(v.z);
        float f6 = qw_bf16_lo(v.w), f7 = qw_bf16_hi(v.w);
        float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                           fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        int ok = (amax >= 1e-35f && isfinite(amax));
        float inv = ok ? (1.0f / amax) : 0.0f;
        if (c8 == 0) s_sx[r] = ok ? amax : 0.0f;
        __half2 h0 = __floats2half2_rn(f0 * inv, f1 * inv);
        __half2 h1 = __floats2half2_rn(f2 * inv, f3 * inv);
        __half2 h2 = __floats2half2_rn(f4 * inv, f5 * inv);
        __half2 h3 = __floats2half2_rn(f6 * inv, f7 * inv);
        uint4 out;
        memcpy(&out.x, &h0, 4); memcpy(&out.y, &h1, 4);
        memcpy(&out.z, &h2, 4); memcpy(&out.w, &h3, 4);
        *reinterpret_cast<uint4 *>(s_x + vis_swiz(r, c8)) = out;
    }
}

__device__ __forceinline__ float vis_gelu_tanh(float x) {
    const float c = 0.7978845608028654f; /* sqrt(2/pi) */
    float inner = c * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float vis_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

/*
 * 64x128x64 Full-Rate FP16-Accum ViT GEMM (256 threads, 40.25 KB static smem -> 2 CTAs/SM):
 *   - Pre-converted FP16 W loaded directly via double-buffered cp.async.cg (0 W conversion overhead).
 *   - BF16 X normalized per-row per K=64 tile -> [-1, 1] FP16 (handles |X| up to 10,752+ with 0 overflow!).
 *   - K=64 partial dot (|D| <= 64 * 1.0 * 1.19 = 76 << 65504) accumulated at 142 TFLOPS, de-scaled into FP32!
 */
template <int ACT_MODE, bool HAS_RES>
__global__ void __launch_bounds__(VIS_THREADS, 2) vis_gemm_f16w_bf16x_tc_kernel(
    const uint16_t * __restrict__ W_f16, /* [M, K] fp16 */
    const uint16_t * __restrict__ bias,  /* [M] bf16 or NULL */
    const uint16_t * __restrict__ X,     /* [T, K] bf16 */
    const uint16_t *res,                 /* [T, M] bf16 or NULL (may alias Y) */
    uint16_t *Y,                         /* [T, M] bf16 */
    int T,
    int M,
    int K
) {
    __shared__ __align__(16) uint16_t s_x[VIS_X_ELEMS];      /*  8 KB (single-buffered, register-prefetched) */
    __shared__ __align__(16) uint16_t s_w[2 * VIS_W_ELEMS];  /* 32 KB (double-buffered cp.async) */
    __shared__ float s_sx[VIS_TILE_T];                       /* 256 B */

    int t0 = blockIdx.x * VIS_TILE_T;
    int m0 = blockIdx.y * VIS_TILE_M;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;   /* 0..7 */
    int warp_t = (warp >> 2) * 32; /* 0 or 32 */
    int warp_m = (warp & 3) * 32;  /* 0, 32, 64, 96 */

    int a_row0 = warp_t + (lane & 15);
    int a_row1 = a_row0 + 16;
    int a_c8 = lane >> 4;
    int b_row0 = warp_m + (lane >> 4) * 8 + (lane & 7);
    int b_row1 = b_row0 + 16;
    int b_c8 = (lane >> 3) & 1;
    int g = lane >> 2;
    int lt = lane & 3;

    float acc[2][4][4] = {{{0.0f}}};
    uint4 x_raw[2];

    vis_issue_w_f16(s_w, W_f16, (size_t)K, m0, M, 0);
    vis_cp_commit();
    vis_fetch_x_bf16(x_raw, X, (size_t)K, t0, T, 0);

    int stage = 0;
    for (int k0 = 0; k0 < K; k0 += VIS_TILE_K) {
        int next_stage = stage ^ 1;
        bool has_next = (k0 + VIS_TILE_K) < K;
        uint16_t *w_cur = s_w + stage * VIS_W_ELEMS;

        vis_store_norm_x_f16(s_x, s_sx, x_raw);
        if (has_next) {
            int k_next = k0 + VIS_TILE_K;
            vis_issue_w_f16(s_w + next_stage * VIS_W_ELEMS, W_f16, (size_t)K, m0, M, k_next);
            vis_cp_commit();
            vis_fetch_x_bf16(x_raw, X, (size_t)K, t0, T, k_next);
            vis_cp_wait<1>();
        } else {
            vis_cp_wait<0>();
        }
        __syncthreads();

        uint32_t d_h[2][4][2] = {{{0u, 0u}}};
        #pragma unroll
        for (int kk = 0; kk < VIS_TILE_K; kk += 16) {
            int k8 = kk >> 3;
            uint32_t a[2][4];
            uint32_t b[2][4];
            vis_ldmatrix_x4(a[0], s_x   + vis_swiz(a_row0, k8 + a_c8));
            vis_ldmatrix_x4(a[1], s_x   + vis_swiz(a_row1, k8 + a_c8));
            vis_ldmatrix_x4(b[0], w_cur + vis_swiz(b_row0, k8 + b_c8));
            vis_ldmatrix_x4(b[1], w_cur + vis_swiz(b_row1, k8 + b_c8));
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                vis_mma_f16_acc(d_h[i][0], a[i][0], a[i][1], a[i][2], a[i][3], b[0][0], b[0][1]);
                vis_mma_f16_acc(d_h[i][1], a[i][0], a[i][1], a[i][2], a[i][3], b[0][2], b[0][3]);
                vis_mma_f16_acc(d_h[i][2], a[i][0], a[i][1], a[i][2], a[i][3], b[1][0], b[1][1]);
                vis_mma_f16_acc(d_h[i][3], a[i][0], a[i][1], a[i][2], a[i][3], b[1][2], b[1][3]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            float sx0 = s_sx[warp_t + i * 16 + g];
            float sx1 = s_sx[warp_t + i * 16 + g + 8];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                __half2 h0, h1;
                memcpy(&h0, &d_h[i][j][0], 4);
                memcpy(&h1, &d_h[i][j][1], 4);
                float2 f0 = __half22float2(h0);
                float2 f1 = __half22float2(h1);
                acc[i][j][0] = fmaf(f0.x, sx0, acc[i][j][0]);
                acc[i][j][1] = fmaf(f0.y, sx0, acc[i][j][1]);
                acc[i][j][2] = fmaf(f1.x, sx1, acc[i][j][2]);
                acc[i][j][3] = fmaf(f1.y, sx1, acc[i][j][3]);
            }
        }
        __syncthreads();
        stage = next_stage;
    }

    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int row = m0 + warp_m + j * 8 + 2 * lt;
            float b0 = (bias != NULL && row < M) ? qw_bf16_to_f32(bias[row]) : 0.0f;
            float b1 = (bias != NULL && (row + 1) < M) ? qw_bf16_to_f32(bias[row + 1]) : 0.0f;
            #pragma unroll
            for (int r2 = 0; r2 < 2; r2++) {
                int tok = t0 + warp_t + i * 16 + g + r2 * 8;
                if (tok < T && row < M) {
                    float v0 = acc[i][j][r2 * 2 + 0] + b0;
                    float v1 = acc[i][j][r2 * 2 + 1] + b1;
                    if (ACT_MODE == VIS_ACT_GELU_TANH) {
                        v0 = vis_gelu_tanh(qw_bf16_to_f32(qw_f32_to_bf16(v0)));
                        v1 = vis_gelu_tanh(qw_bf16_to_f32(qw_f32_to_bf16(v1)));
                    } else if (ACT_MODE == VIS_ACT_GELU_EXACT) {
                        v0 = vis_gelu_exact(qw_bf16_to_f32(qw_f32_to_bf16(v0)));
                        v1 = vis_gelu_exact(qw_bf16_to_f32(qw_f32_to_bf16(v1)));
                    }
                    uint16_t y0 = qw_f32_to_bf16(v0);
                    uint16_t y1 = qw_f32_to_bf16(v1);
                    size_t off = (size_t)tok * (size_t)M + (size_t)row;
                    if (row + 1 < M) {
                        if constexpr (HAS_RES) {
                            uint32_t rv = *reinterpret_cast<const uint32_t *>(res + off);
                            y0 = qw_f32_to_bf16(qw_bf16_lo(rv) + qw_bf16_to_f32(y0));
                            y1 = qw_f32_to_bf16(qw_bf16_hi(rv) + qw_bf16_to_f32(y1));
                        }
                        *reinterpret_cast<uint32_t *>(Y + off) = qw_pack_bf16x2(y0, y1);
                    } else {
                        if constexpr (HAS_RES) {
                            y0 = qw_f32_to_bf16(qw_bf16_to_f32(res[off]) + qw_bf16_to_f32(y0));
                        }
                        Y[off] = y0;
                    }
                }
            }
        }
    }
}

void qw_vis_gemm_configure_smem(void) {
    (void)cudaFuncSetAttribute(
        vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_NONE, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(
        vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_NONE, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(
        vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_GELU_TANH, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(
        vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_GELU_EXACT, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
}

cudaError_t qw_vis_convert_weights_f16(uint16_t *w, size_t n_elems, cudaStream_t st) {
    size_t n8 = n_elems >> 3;
    if (n8 == 0) return cudaSuccess;
    int blocks = (int)((n8 + 255u) / 256u);
    vis_bf16_to_fp16_inplace_kernel<<<blocks, 256, 0, st>>>((uint4 *)w, n8);
    return cudaGetLastError();
}

cudaError_t qw_vis_convert_block_weights_f16(uint8_t *base, const qw_vision_weights *vw, cudaStream_t st) {
    cudaError_t err;
    err = qw_vis_convert_weights_f16((uint16_t *)(base + vw->blk_off.qkv_w),  3456u * 1152u, st);
    if (err != cudaSuccess) return err;
    err = qw_vis_convert_weights_f16((uint16_t *)(base + vw->blk_off.proj_w), 1152u * 1152u, st);
    if (err != cudaSuccess) return err;
    err = qw_vis_convert_weights_f16((uint16_t *)(base + vw->blk_off.fc1_w),  4304u * 1152u, st);
    if (err != cudaSuccess) return err;
    return qw_vis_convert_weights_f16((uint16_t *)(base + vw->blk_off.fc2_w), 1152u * 4304u, st);
}

cudaError_t qw_vis_launch_gemm(
    const uint16_t *W_f16, const uint16_t *bias, const uint16_t *X, const uint16_t *res,
    uint16_t *Y, int T, int M, int K, int act_mode, cudaStream_t st
) {
    if (T <= 0 || M <= 0 || K <= 0 || (K & 7) != 0) return cudaErrorInvalidValue;
    dim3 grid((T + VIS_TILE_T - 1) / VIS_TILE_T, (M + VIS_TILE_M - 1) / VIS_TILE_M);
    if (res != NULL) {
        if (act_mode == VIS_ACT_NONE)
            vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_NONE, true><<<grid, VIS_THREADS, 0, st>>>(W_f16, bias, X, res, Y, T, M, K);
        else
            return cudaErrorInvalidValue;
    } else {
        if (act_mode == VIS_ACT_NONE)
            vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_NONE, false><<<grid, VIS_THREADS, 0, st>>>(W_f16, bias, X, NULL, Y, T, M, K);
        else if (act_mode == VIS_ACT_GELU_TANH)
            vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_GELU_TANH, false><<<grid, VIS_THREADS, 0, st>>>(W_f16, bias, X, NULL, Y, T, M, K);
        else
            vis_gemm_f16w_bf16x_tc_kernel<VIS_ACT_GELU_EXACT, false><<<grid, VIS_THREADS, 0, st>>>(W_f16, bias, X, NULL, Y, T, M, K);
    }
    return cudaGetLastError();
}
