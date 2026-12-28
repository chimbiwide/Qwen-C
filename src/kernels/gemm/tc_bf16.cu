#include "gemm_internal.cuh"

/* Full-rate sm_86 FP16-accum 64x128x64 W8A16 Tensor Core GEMM (142 TFLOPS peak, 24.25 KB smem, 2 CTAs/SM!). */
__global__ void __launch_bounds__(256, 2) gemm_tc_i8_f16_64x128x64_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y,
    int T,
    int M,
    int K
) {
    __shared__ __align__(16) uint16_t s_x[64 * 64];   /*  8 KB */
    __shared__ __align__(16) uint16_t s_w[128 * 64];  /* 16 KB */
    __shared__ __align__(16) float s_xs[64];          /* 256 B -> 24.25 KB */

    int t0 = blockIdx.x * 64;
    int m0 = blockIdx.y * 128;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int warp_t = (warp >> 2) * 32;
    int warp_m = (warp & 3) * 32;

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
    uint4 w_raw[2];

    tc_fetch_bf16_rows<256, 64>(x_raw, X, (size_t)K, t0, T, 0);
    tc_fetch_i8_rows<256, 128>(w_raw, W_q, (size_t)K, m0, M, 0);

    for (int k0 = 0; k0 < K; k0 += 64) {
        bool has_next = (k0 + 64) < K;
        tc_store_norm_f16_rows<256, 64>(s_x, s_xs, x_raw);
        tc_store_i8_f16_rows<256, 128>(s_w, w_raw);
        __syncthreads();

        if (has_next) {
            tc_fetch_bf16_rows<256, 64>(x_raw, X, (size_t)K, t0, T, k0 + 64);
            tc_fetch_i8_rows<256, 128>(w_raw, W_q, (size_t)K, m0, M, k0 + 64);
        }

        uint32_t d[2][4][2] = {{{0u, 0u}}};
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            int k8 = kk >> 3;
            uint32_t a[2][4], b[2][4];
            tc_ldmatrix_x4(a[0], s_x + tc_swiz(a_row0, k8 + a_c8));
            tc_ldmatrix_x4(a[1], s_x + tc_swiz(a_row1, k8 + a_c8));
            tc_ldmatrix_x4(b[0], s_w + tc_swiz(b_row0, k8 + b_c8));
            tc_ldmatrix_x4(b[1], s_w + tc_swiz(b_row1, k8 + b_c8));
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                tc_mma_f16_acc(d[i][0], a[i][0], a[i][1], a[i][2], a[i][3], b[0][0], b[0][1]);
                tc_mma_f16_acc(d[i][1], a[i][0], a[i][1], a[i][2], a[i][3], b[0][2], b[0][3]);
                tc_mma_f16_acc(d[i][2], a[i][0], a[i][1], a[i][2], a[i][3], b[1][0], b[1][1]);
                tc_mma_f16_acc(d[i][3], a[i][0], a[i][1], a[i][2], a[i][3], b[1][2], b[1][3]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            float xs0 = s_xs[warp_t + i * 16 + g];
            float xs1 = s_xs[warp_t + i * 16 + g + 8];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                __half2 h0, h1;
                memcpy(&h0, &d[i][j][0], 4);
                memcpy(&h1, &d[i][j][1], 4);
                float2 f0 = __half22float2(h0);
                float2 f1 = __half22float2(h1);
                acc[i][j][0] = fmaf(f0.x, xs0, acc[i][j][0]);
                acc[i][j][1] = fmaf(f0.y, xs0, acc[i][j][1]);
                acc[i][j][2] = fmaf(f1.x, xs1, acc[i][j][2]);
                acc[i][j][3] = fmaf(f1.y, xs1, acc[i][j][3]);
            }
        }
        if (has_next) __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int col0 = m0 + warp_m + j * 8 + 2 * lt;
        if (col0 < M) {
            float ws0 = __ldg(W_s + col0);
            bool has1 = (col0 + 1) < M;
            float ws1 = has1 ? __ldg(W_s + col0 + 1) : 0.0f;
            bool paired = has1 && ((M & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int tok0 = t0 + warp_t + i * 16 + g;
                int tok1 = tok0 + 8;
                if (tok0 < T) {
                    if (paired) {
                        __nv_bfloat162 p = __floats2bfloat162_rn(acc[i][j][0] * ws0, acc[i][j][1] * ws1);
                        uint32_t u; memcpy(&u, &p, 4);
                        *(uint32_t *)(Y + (size_t)tok0 * (size_t)M + (size_t)col0) = u;
                    } else {
                        Y[(size_t)tok0 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][0] * ws0));
                        if (has1) Y[(size_t)tok0 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][1] * ws1));
                    }
                }
                if (tok1 < T) {
                    if (paired) {
                        __nv_bfloat162 p = __floats2bfloat162_rn(acc[i][j][2] * ws0, acc[i][j][3] * ws1);
                        uint32_t u; memcpy(&u, &p, 4);
                        *(uint32_t *)(Y + (size_t)tok1 * (size_t)M + (size_t)col0) = u;
                    } else {
                        Y[(size_t)tok1 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][2] * ws0));
                        if (has1) Y[(size_t)tok1 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][3] * ws1));
                    }
                }
            }
        }
    }
}

/* Full-rate sm_86 FP16-accum 64x64x64 Tensor Core GEMM (W8A16 and BF16, 16.5 KB smem, 3 CTAs/SM!). */
template <bool INT8>
__global__ void __launch_bounds__(TC_THREADS, 3) gemm_tc_64x64_kernel(
    const void * __restrict__ W_ptr,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y,
    int T,
    int M,
    int K
) {
    __shared__ __align__(16) uint16_t s_x[TC_TILE_ELEMS]; /* 8 KB */
    __shared__ __align__(16) uint16_t s_w[TC_TILE_ELEMS]; /* 8 KB */
    __shared__ __align__(16) float s_xs[64];              /* 256 B */
    __shared__ __align__(16) float s_ws[64];              /* 256 B -> 16.5 KB total! */

    int m0 = blockIdx.x * TC_TILE_M;
    int t0 = blockIdx.y * TC_TILE_T;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warp_t = (warp >> 1) * 32;
    int warp_m = (warp & 1) * 32;

    int a_row0 = warp_t + (lane & 15);
    int a_row1 = a_row0 + 16;
    int a_c8 = lane >> 4;
    int b_row0 = warp_m + (lane >> 4) * 8 + (lane & 7);
    int b_row1 = b_row0 + 16;
    int b_c8 = (lane >> 3) & 1;
    int g = lane >> 2;
    int lt = lane & 3;

    float acc[2][4][4] = {{{0.0f}}};
    uint4 x_raw[4];
    uint4 w_raw[INT8 ? 2 : 4];

    tc_fetch_bf16_rows<TC_THREADS, 64>(x_raw, X, (size_t)K, t0, T, 0);
    if constexpr (INT8) {
        tc_fetch_i8_rows<TC_THREADS, 64>(w_raw, (const int8_t *)W_ptr, (size_t)K, m0, M, 0);
    } else {
        tc_fetch_bf16_rows<TC_THREADS, 64>(w_raw, (const uint16_t *)W_ptr, (size_t)K, m0, M, 0);
    }

    for (int k0 = 0; k0 < K; k0 += TC_TILE_K) {
        bool has_next = (k0 + TC_TILE_K) < K;

        tc_store_norm_f16_rows<TC_THREADS, 64>(s_x, s_xs, x_raw);
        if constexpr (INT8) {
            tc_store_i8_f16_rows<TC_THREADS, 64>(s_w, w_raw);
        } else {
            tc_store_norm_f16_rows<TC_THREADS, 64>(s_w, s_ws, w_raw);
        }
        __syncthreads();

        if (has_next) {
            int k_next = k0 + TC_TILE_K;
            tc_fetch_bf16_rows<TC_THREADS, 64>(x_raw, X, (size_t)K, t0, T, k_next);
            if constexpr (INT8) {
                tc_fetch_i8_rows<TC_THREADS, 64>(w_raw, (const int8_t *)W_ptr, (size_t)K, m0, M, k_next);
            } else {
                tc_fetch_bf16_rows<TC_THREADS, 64>(w_raw, (const uint16_t *)W_ptr, (size_t)K, m0, M, k_next);
            }
        }

        uint32_t d[2][4][2] = {{{0u, 0u}}};
        #pragma unroll
        for (int kk = 0; kk < TC_TILE_K; kk += 16) {
            int k8 = kk >> 3;
            uint32_t a[2][4];
            uint32_t b[2][4];
            tc_ldmatrix_x4(a[0], s_x + tc_swiz(a_row0, k8 + a_c8));
            tc_ldmatrix_x4(a[1], s_x + tc_swiz(a_row1, k8 + a_c8));
            tc_ldmatrix_x4(b[0], s_w + tc_swiz(b_row0, k8 + b_c8));
            tc_ldmatrix_x4(b[1], s_w + tc_swiz(b_row1, k8 + b_c8));
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                tc_mma_f16_acc(d[i][0], a[i][0], a[i][1], a[i][2], a[i][3], b[0][0], b[0][1]);
                tc_mma_f16_acc(d[i][1], a[i][0], a[i][1], a[i][2], a[i][3], b[0][2], b[0][3]);
                tc_mma_f16_acc(d[i][2], a[i][0], a[i][1], a[i][2], a[i][3], b[1][0], b[1][1]);
                tc_mma_f16_acc(d[i][3], a[i][0], a[i][1], a[i][2], a[i][3], b[1][2], b[1][3]);
            }
        }

        #pragma unroll
        for (int i = 0; i < 2; i++) {
            float xs0 = s_xs[warp_t + i * 16 + g];
            float xs1 = s_xs[warp_t + i * 16 + g + 8];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                __half2 h0, h1;
                memcpy(&h0, &d[i][j][0], 4);
                memcpy(&h1, &d[i][j][1], 4);
                float2 f0 = __half22float2(h0);
                float2 f1 = __half22float2(h1);
                if constexpr (INT8) {
                    acc[i][j][0] = fmaf(f0.x, xs0, acc[i][j][0]);
                    acc[i][j][1] = fmaf(f0.y, xs0, acc[i][j][1]);
                    acc[i][j][2] = fmaf(f1.x, xs1, acc[i][j][2]);
                    acc[i][j][3] = fmaf(f1.y, xs1, acc[i][j][3]);
                } else {
                    float ws0 = s_ws[warp_m + j * 8 + 2 * lt];
                    float ws1 = s_ws[warp_m + j * 8 + 2 * lt + 1];
                    acc[i][j][0] = fmaf(f0.x, xs0 * ws0, acc[i][j][0]);
                    acc[i][j][1] = fmaf(f0.y, xs0 * ws1, acc[i][j][1]);
                    acc[i][j][2] = fmaf(f1.x, xs1 * ws0, acc[i][j][2]);
                    acc[i][j][3] = fmaf(f1.y, xs1 * ws1, acc[i][j][3]);
                }
            }
        }
        if (has_next) __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int col0 = m0 + warp_m + j * 8 + 2 * lt;
        if (col0 < M) {
            float ws0 = INT8 ? __ldg(W_s + col0) : 1.0f;
            bool has1 = (col0 + 1) < M;
            float ws1 = (INT8 && has1) ? __ldg(W_s + col0 + 1) : 1.0f;
            bool paired = has1 && ((M & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int tok0 = t0 + warp_t + i * 16 + g;
                int tok1 = tok0 + 8;
                if (tok0 < T) {
                    if (paired) {
                        __nv_bfloat162 p = __floats2bfloat162_rn(acc[i][j][0] * ws0, acc[i][j][1] * ws1);
                        uint32_t u; memcpy(&u, &p, 4);
                        *(uint32_t *)(Y + (size_t)tok0 * (size_t)M + (size_t)col0) = u;
                    } else {
                        Y[(size_t)tok0 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][0] * ws0));
                        if (has1) Y[(size_t)tok0 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][1] * ws1));
                    }
                }
                if (tok1 < T) {
                    if (paired) {
                        __nv_bfloat162 p = __floats2bfloat162_rn(acc[i][j][2] * ws0, acc[i][j][3] * ws1);
                        uint32_t u; memcpy(&u, &p, 4);
                        *(uint32_t *)(Y + (size_t)tok1 * (size_t)M + (size_t)col0) = u;
                    } else {
                        Y[(size_t)tok1 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][2] * ws0));
                        if (has1) Y[(size_t)tok1 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][3] * ws1));
                    }
                }
            }
        }
    }
}

/* Full-rate FP16-accum 32x64x64 W8A16 TC GEMM (142 TFLOPS; doubles CTAs for router_gate M=256!). */
__global__ void __launch_bounds__(128, 3) gemm_tc_32x64_i8_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y,
    int T,
    int M,
    int K
) {
    __shared__ __align__(16) uint16_t s_x[32 * 64]; /* 4 KB normalized FP16 [32, 64] */
    __shared__ __align__(16) uint16_t s_w[64 * 64]; /* 8 KB FP16 [64, 64] */
    __shared__ __align__(16) float s_xs[32];        /* 128 B -> 12.1 KB total! */

    int m0 = blockIdx.x * 64;
    int t0 = blockIdx.y * 32;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5; /* 0..3 -> 2x2: warp_t in {0, 16}, warp_m in {0, 32} */
    int warp_t = (warp >> 1) * 16;
    int warp_m = (warp & 1) * 32;

    int a_row0 = warp_t + (lane & 15);
    int a_c8 = lane >> 4;
    int b_row0 = warp_m + (lane >> 4) * 8 + (lane & 7);
    int b_row1 = b_row0 + 16;
    int b_c8 = (lane >> 3) & 1;
    int g = lane >> 2;
    int lt = lane & 3;

    float acc[4][4] = {{0.0f}};
    uint4 x_raw[2];
    uint4 w_raw[TC_I8_PIECES];

    tc_fetch_bf16_rows<128, 32>(x_raw, X, (size_t)K, t0, T, 0);
    tc_fetch_i8_rows<128, 64>(w_raw, W_q, (size_t)K, m0, M, 0);

    for (int k0 = 0; k0 < K; k0 += 64) {
        bool has_next = (k0 + 64) < K;

        tc_store_norm_f16_rows<128, 32>(s_x, s_xs, x_raw);
        tc_store_i8_f16_rows<128, 64>(s_w, w_raw);
        __syncthreads();

        if (has_next) {
            int k_next = k0 + 64;
            tc_fetch_bf16_rows<128, 32>(x_raw, X, (size_t)K, t0, T, k_next);
            tc_fetch_i8_rows<128, 64>(w_raw, W_q, (size_t)K, m0, M, k_next);
        }

        uint32_t d[4][2] = {{0u, 0u}};
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            int k8 = kk >> 3;
            uint32_t a[4], b[2][4];
            tc_ldmatrix_x4(a,    s_x + tc_swiz(a_row0, k8 + a_c8));
            tc_ldmatrix_x4(b[0], s_w + tc_swiz(b_row0, k8 + b_c8));
            tc_ldmatrix_x4(b[1], s_w + tc_swiz(b_row1, k8 + b_c8));
            tc_mma_f16_acc(d[0], a[0], a[1], a[2], a[3], b[0][0], b[0][1]);
            tc_mma_f16_acc(d[1], a[0], a[1], a[2], a[3], b[0][2], b[0][3]);
            tc_mma_f16_acc(d[2], a[0], a[1], a[2], a[3], b[1][0], b[1][1]);
            tc_mma_f16_acc(d[3], a[0], a[1], a[2], a[3], b[1][2], b[1][3]);
        }
        float xs0 = s_xs[warp_t + g];
        float xs1 = s_xs[warp_t + g + 8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            __half2 h0, h1;
            memcpy(&h0, &d[j][0], 4);
            memcpy(&h1, &d[j][1], 4);
            float2 f0 = __half22float2(h0);
            float2 f1 = __half22float2(h1);
            acc[j][0] = fmaf(f0.x, xs0, acc[j][0]);
            acc[j][1] = fmaf(f0.y, xs0, acc[j][1]);
            acc[j][2] = fmaf(f1.x, xs1, acc[j][2]);
            acc[j][3] = fmaf(f1.y, xs1, acc[j][3]);
        }
        if (has_next) __syncthreads();
    }

    int tok0 = t0 + warp_t + g;
    int tok1 = tok0 + 8;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int col0 = m0 + warp_m + j * 8 + 2 * lt;
        if (col0 < M) {
            float ws0 = __ldg(W_s + col0);
            bool has1 = (col0 + 1) < M;
            float ws1 = has1 ? __ldg(W_s + col0 + 1) : 0.0f;
            bool paired = has1 && ((M & 1) == 0) && (((uintptr_t)Y & 3u) == 0u);
            if (tok0 < T) {
                if (paired) {
                    __nv_bfloat162 p = __floats2bfloat162_rn(acc[j][0] * ws0, acc[j][1] * ws1);
                    uint32_t u; memcpy(&u, &p, 4);
                    *(uint32_t *)(Y + (size_t)tok0 * (size_t)M + (size_t)col0) = u;
                } else {
                    Y[(size_t)tok0 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[j][0] * ws0));
                    if (has1) Y[(size_t)tok0 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[j][1] * ws1));
                }
            }
            if (tok1 < T) {
                if (paired) {
                    __nv_bfloat162 p = __floats2bfloat162_rn(acc[j][2] * ws0, acc[j][3] * ws1);
                    uint32_t u; memcpy(&u, &p, 4);
                    *(uint32_t *)(Y + (size_t)tok1 * (size_t)M + (size_t)col0) = u;
                } else {
                    Y[(size_t)tok1 * (size_t)M + (size_t)col0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[j][2] * ws0));
                    if (has1) Y[(size_t)tok1 * (size_t)M + (size_t)(col0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[j][3] * ws1));
                }
            }
        }
    }
}

/* Fast vectorized narrow-M GEMM for M <= 32 (e.g., block_inject M=4, in_proj_a/b M=32, shared_gate_inp M=1). */
template <bool INT8>
__global__ void gemm_narrow_m_kernel(
    const void * __restrict__ W_ptr,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y,
    int T,
    int M,
    int K
) {
    /* 1 block = 4 warps = 4 tokens; fuse up to 4 rows per X pass (4x less X traffic for block_inject M=4). */
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tok = blockIdx.x * 4 + warp;
    if (tok >= T) return;

    const uint4 *x8 = (const uint4 *)(X + (size_t)tok * (size_t)K);
    int k16 = K >> 4;
    for (int m0 = 0; m0 < M; m0 += 4) {
        int mcnt = M - m0;
        if (mcnt > 4) mcnt = 4;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if constexpr (INT8) {
            const uint4 *w0 = (const uint4 *)(((const int8_t *)W_ptr) + (size_t)(m0 + 0) * (size_t)K);
            const uint4 *w1 = (mcnt > 1) ? (const uint4 *)(((const int8_t *)W_ptr) + (size_t)(m0 + 1) * (size_t)K) : NULL;
            const uint4 *w2 = (mcnt > 2) ? (const uint4 *)(((const int8_t *)W_ptr) + (size_t)(m0 + 2) * (size_t)K) : NULL;
            const uint4 *w3 = (mcnt > 3) ? (const uint4 *)(((const int8_t *)W_ptr) + (size_t)(m0 + 3) * (size_t)K) : NULL;
            for (int i = lane; i < k16; i += 32) {
                uint4 xa = x8[i * 2];
                uint4 xb = x8[i * 2 + 1];
                uint4 q0 = w0[i];
                acc0 += tc_dot4_i8_bf16x2(q0.x, xa.x, xa.y) + tc_dot4_i8_bf16x2(q0.y, xa.z, xa.w)
                      + tc_dot4_i8_bf16x2(q0.z, xb.x, xb.y) + tc_dot4_i8_bf16x2(q0.w, xb.z, xb.w);
                if (mcnt > 1) {
                    uint4 q1 = w1[i];
                    acc1 += tc_dot4_i8_bf16x2(q1.x, xa.x, xa.y) + tc_dot4_i8_bf16x2(q1.y, xa.z, xa.w)
                          + tc_dot4_i8_bf16x2(q1.z, xb.x, xb.y) + tc_dot4_i8_bf16x2(q1.w, xb.z, xb.w);
                }
                if (mcnt > 2) {
                    uint4 q2 = w2[i];
                    acc2 += tc_dot4_i8_bf16x2(q2.x, xa.x, xa.y) + tc_dot4_i8_bf16x2(q2.y, xa.z, xa.w)
                          + tc_dot4_i8_bf16x2(q2.z, xb.x, xb.y) + tc_dot4_i8_bf16x2(q2.w, xb.z, xb.w);
                }
                if (mcnt > 3) {
                    uint4 q3 = w3[i];
                    acc3 += tc_dot4_i8_bf16x2(q3.x, xa.x, xa.y) + tc_dot4_i8_bf16x2(q3.y, xa.z, xa.w)
                          + tc_dot4_i8_bf16x2(q3.z, xb.x, xb.y) + tc_dot4_i8_bf16x2(q3.w, xb.z, xb.w);
                }
            }
            acc0 = warp_sum_f32(acc0);
            if (mcnt > 1) acc1 = warp_sum_f32(acc1);
            if (mcnt > 2) acc2 = warp_sum_f32(acc2);
            if (mcnt > 3) acc3 = warp_sum_f32(acc3);
            if (lane == 0) {
                Y[(size_t)tok * (size_t)M + (size_t)(m0 + 0)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc0 * W_s[m0 + 0]));
                if (mcnt > 1) Y[(size_t)tok * (size_t)M + (size_t)(m0 + 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc1 * W_s[m0 + 1]));
                if (mcnt > 2) Y[(size_t)tok * (size_t)M + (size_t)(m0 + 2)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc2 * W_s[m0 + 2]));
                if (mcnt > 3) Y[(size_t)tok * (size_t)M + (size_t)(m0 + 3)] = __bfloat16_as_ushort(__float2bfloat16_rn(acc3 * W_s[m0 + 3]));
            }
        } else {
            int k8 = K >> 3;
            for (int m = m0; m < m0 + mcnt; m++) {
                const uint4 *w8 = (const uint4 *)(((const uint16_t *)W_ptr) + (size_t)m * (size_t)K);
                float acc = 0.0f;
                for (int i = lane; i < k8; i += 32) {
                    uint4 wv = w8[i];
                    uint4 xv = x8[i];
                    acc = fmaf(qw_bf16_lo(wv.x), qw_bf16_lo(xv.x), acc);
                    acc = fmaf(qw_bf16_hi(wv.x), qw_bf16_hi(xv.x), acc);
                    acc = fmaf(qw_bf16_lo(wv.y), qw_bf16_lo(xv.y), acc);
                    acc = fmaf(qw_bf16_hi(wv.y), qw_bf16_hi(xv.y), acc);
                    acc = fmaf(qw_bf16_lo(wv.z), qw_bf16_lo(xv.z), acc);
                    acc = fmaf(qw_bf16_hi(wv.z), qw_bf16_hi(xv.z), acc);
                    acc = fmaf(qw_bf16_lo(wv.w), qw_bf16_lo(xv.w), acc);
                    acc = fmaf(qw_bf16_hi(wv.w), qw_bf16_hi(xv.w), acc);
                }
                acc = warp_sum_f32(acc);
                if (lane == 0) {
                    Y[(size_t)tok * (size_t)M + (size_t)m] = __bfloat16_as_ushort(__float2bfloat16_rn(acc));
                }
            }
        }
    }
}

/* ======================= C EXPORTS ======================= */

extern "C" cudaError_t qw_gemm_i8_tc(
    const int8_t *W_q, const float *W_s, const uint16_t *X, uint16_t *Y,
    int T, int M, int K, cudaStream_t stream
) {
    if (T <= 0 || M <= 0 || K <= 0) return cudaErrorInvalidValue;
    if (T == 1) {
        return qw_gemv_i8_fast(W_q, W_s, X, Y, M, K, stream);
    }
    int aligned16 = (((uintptr_t)W_q & 15u) == 0u) && (((uintptr_t)X & 15u) == 0u);
    if (!aligned16 || (K & 15) != 0) {
        return qw_gemm_i8_naive(W_q, W_s, X, Y, T, M, K, stream);
    }
    if (M <= 16 || (K & 63) != 0) {
        int blocks = (T + 3) / 4;
        gemm_narrow_m_kernel<true><<<blocks, 128, 0, stream>>>(W_q, W_s, X, Y, T, M, K);
        return cudaGetLastError();
    }
    if (qw_tc_use_w8a8_env() >= 2 && T >= 64 && M >= 128 && (K & 127) == 0) {
        return qw_tc_launch_i8_otf_64x128x128(W_q, W_s, X, Y, T, M, K, stream);
    }
    /* High-throughput full-rate FP16-accum 64x128x64 W8A16 kernel when 64x128 fills 82 SMs! */
    int ctas_64x128 = ((T + 63) / 64) * ((M + 127) / 128);
    if (T >= 64 && M >= 128 && ctas_64x128 >= 82) {
        dim3 grid((T + 63) / 64, (M + 127) / 128);
        gemm_tc_i8_f16_64x128x64_kernel<<<grid, 256, 0, stream>>>(W_q, W_s, X, Y, T, M, K);
        return cudaGetLastError();
    }
    /* Use 32x64 tile when 64x64 underfills 82 SMs (e.g., router_gate M=256: 128 CTAs vs 64!). */
    int ctas_64x64 = ((M + 63) / 64) * ((T + 63) / 64);
    if (ctas_64x64 < 82) {
        dim3 grid((M + 63) / 64, (T + 31) / 32);
        gemm_tc_32x64_i8_kernel<<<grid, 128, 0, stream>>>(W_q, W_s, X, Y, T, M, K);
        return cudaGetLastError();
    }
    dim3 grid((M + TC_TILE_M - 1) / TC_TILE_M, (T + TC_TILE_T - 1) / TC_TILE_T);
    gemm_tc_64x64_kernel<true><<<grid, TC_THREADS, 0, stream>>>(W_q, W_s, X, Y, T, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemm_bf16_tc(
    const uint16_t *W, const uint16_t *X, uint16_t *Y,
    int T, int M, int K, cudaStream_t stream
) {
    if (T <= 0 || M <= 0 || K <= 0) return cudaErrorInvalidValue;
    if (T == 1) {
        return qw_gemv_bf16_fast(W, X, Y, M, K, stream);
    }
    int aligned16 = (((uintptr_t)W & 15u) == 0u) && (((uintptr_t)X & 15u) == 0u);
    if (!aligned16 || (K & 15) != 0) {
        return qw_gemm_bf16_naive(W, X, Y, T, M, K, stream);
    }
    if (M <= 16 || (K & 63) != 0) {
        int blocks = (T + 3) / 4;
        gemm_narrow_m_kernel<false><<<blocks, 128, 0, stream>>>(W, NULL, X, Y, T, M, K);
        return cudaGetLastError();
    }
    dim3 grid((M + TC_TILE_M - 1) / TC_TILE_M, (T + TC_TILE_T - 1) / TC_TILE_T);
    gemm_tc_64x64_kernel<false><<<grid, TC_THREADS, 0, stream>>>(W, NULL, X, Y, T, M, K);
    return cudaGetLastError();
}
