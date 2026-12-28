#include "gemm_internal.cuh"

/* Vectorized uint4 HC scatter-add: 1024 uint4s per token -> grid(4, T), block(256). */
__global__ void tc_hc_scatter_add_vec_kernel(
    uint16_t * __restrict__ res_hc,
    const uint16_t * __restrict__ branch,
    const uint16_t * __restrict__ inject,
    int T
) {
    int t = blockIdx.y;
    int i8 = blockIdx.x * blockDim.x + threadIdx.x; /* 0..1023 -> 8192 bf16s */
    if (t >= T || i8 >= 1024) return;

    int s = i8 >> 8;     /* 0..3 stream */
    int d8 = i8 & 255;   /* 0..255 (x8 = 2048 dims) */
    float inj = qw_bf16_to_f32(inject[(size_t)t * 4u + (size_t)s]);

    uint4 *rp = (uint4 *)(res_hc + (size_t)t * 8192u) + i8;
    const uint4 *bp = (const uint4 *)(branch + (size_t)t * 2048u) + d8;
    uint4 rv = *rp;
    uint4 bv = *bp;
    uint32_t rarr[4] = {rv.x, rv.y, rv.z, rv.w};
    uint32_t barr[4] = {bv.x, bv.y, bv.z, bv.w};
    uint32_t oarr[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float b0 = qw_bf16_lo(barr[j]);
        float b1 = qw_bf16_hi(barr[j]);
        float p0 = qw_bf16_to_f32(qw_f32_to_bf16(b0 * inj));
        float p1 = qw_bf16_to_f32(qw_f32_to_bf16(b1 * inj));
        float r0 = qw_bf16_lo(rarr[j]);
        float r1 = qw_bf16_hi(rarr[j]);
        __nv_bfloat162 out_p = __floats2bfloat162_rn(r0 + p0, r1 + p1);
        memcpy(&oarr[j], &out_p, sizeof(uint32_t));
    }
    *rp = make_uint4(oarr[0], oarr[1], oarr[2], oarr[3]);
}

/*
 * Stage 13 fused prefill HC kernel:
 *   tc_hc_rmsnorm_and_inject_i8_kernel<QUANT_G128>: computes 4-stream RMSNorm -> xn_buf,
 *   dots xn in registers against block_inject_i8[4, 8192] + 2*sigmoid(0.25*v), AND when
 *   QUANT_G128=true simultaneously quantizes xn into group-128 INT8 (xq_out, xs_out) in
 *   registers using 16-lane half-warp max reduction (0-ULP bit-exact to qw_quant_bf16_to_i8_g128!).
 */
template <bool QUANT_G128, bool FUSE_SCATTER>
__global__ void tc_hc_rmsnorm_and_inject_i8_kernel(
    uint16_t * __restrict__ res_hc,         /* [T, 8192] bf16 (updated in-place when FUSE_SCATTER) */
    const uint16_t * __restrict__ prev_br,  /* [T, 2048] bf16 (when FUSE_SCATTER) */
    const uint16_t *prev_inj,               /* [T, 4] bf16 (may alias inj_out; when FUSE_SCATTER) */
    const uint16_t * __restrict__ hc_norm,  /* [8192] bf16 */
    const int8_t * __restrict__ inj_q,      /* [4, 8192] i8 (or NULL) */
    const float * __restrict__ inj_s,       /* [4] f32 (or NULL) */
    uint16_t * __restrict__ xn_out,         /* [T, 8192] bf16 */
    uint16_t *inj_out,                      /* [T, 4] bf16 (or NULL; may alias prev_inj) */
    int8_t * __restrict__ xq_out,           /* [T, 8192] i8 (when QUANT_G128) */
    float * __restrict__ xs_out,            /* [T, 64] f32 (when QUANT_G128) */
    int T,
    float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; /* 0..255: 64 threads (2 warps) per stream s=0..3 */
    int s = tid >> 6;      /* 0..3 */
    int ls = tid & 63;     /* 0..63 (handles 4 uint4s = 32 dims of stream s) */
    int warp = tid >> 5;   /* 0..7 */
    int lane = tid & 31;

    uint4 *xv = (uint4 *)(res_hc + (size_t)t * 8192u + (size_t)s * 2048u);
    const uint4 *wv = (const uint4 *)(hc_norm + (size_t)s * 2048u);
    uint4 *ov = (uint4 *)(xn_out + (size_t)t * 8192u + (size_t)s * 2048u);

    /* Read prev_inject into registers BEFORE any writes to inj_out (100% safe when prev_inj == inj_out!). */
    float pinj = 0.0f;
    const uint4 *bv = NULL;
    if constexpr (FUSE_SCATTER) {
        pinj = qw_bf16_to_f32(prev_inj[(size_t)t * 4u + (size_t)s]);
        bv = (const uint4 *)(prev_br + (size_t)t * 2048u);
    }

    uint4 xr[4];
    float sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; p++) {
        int idx = ls + p * 64;
        uint4 rv = xv[idx];
        if constexpr (FUSE_SCATTER) {
            uint4 br = bv[idx];
            uint32_t ra[4] = {rv.x, rv.y, rv.z, rv.w};
            uint32_t ba[4] = {br.x, br.y, br.z, br.w};
            uint32_t na[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float b0 = qw_bf16_lo(ba[j]);
                float b1 = qw_bf16_hi(ba[j]);
                float p0 = qw_bf16_to_f32(qw_f32_to_bf16(b0 * pinj));
                float p1 = qw_bf16_to_f32(qw_f32_to_bf16(b1 * pinj));
                float r0 = qw_bf16_lo(ra[j]);
                float r1 = qw_bf16_hi(ra[j]);
                __nv_bfloat162 out_p = __floats2bfloat162_rn(r0 + p0, r1 + p1);
                memcpy(&na[j], &out_p, 4);
                float v0 = qw_bf16_lo(na[j]);
                float v1 = qw_bf16_hi(na[j]);
                sq += v0 * v0 + v1 * v1;
            }
            xr[p] = make_uint4(na[0], na[1], na[2], na[3]);
            xv[idx] = xr[p];
        } else {
            xr[p] = rv;
            uint32_t a[4] = {rv.x, rv.y, rv.z, rv.w};
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float v0 = qw_bf16_lo(a[j]);
                float v1 = qw_bf16_hi(a[j]);
                sq += v0 * v0 + v1 * v1;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);

    __shared__ float s_sq[8];
    __shared__ float s_inj[4][8];
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();

    float inv_rms = rsqrtf((s_sq[s * 2] + s_sq[s * 2 + 1]) * (1.0f / 2048.0f) + eps);
    int do_inj = (inj_q != NULL && inj_s != NULL && inj_out != NULL);
    float idot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int p = 0; p < 4; p++) {
        int idx = ls + p * 64; /* 0..255 -> 8 dims each; 16 consecutive ls = 128 dims = 1 group! */
        uint4 wr = wv[idx];
        uint32_t xa[4] = {xr[p].x, xr[p].y, xr[p].z, xr[p].w};
        uint32_t wa[4] = {wr.x, wr.y, wr.z, wr.w};
        uint32_t oa[4];
        float of0[4], of1[4];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float x0 = qw_bf16_lo(xa[j]);
            float x1 = qw_bf16_hi(xa[j]);
            float w0 = qw_bf16_lo(wa[j]);
            float w1 = qw_bf16_hi(wa[j]);
            uint16_t y0 = qw_f32_to_bf16((x0 * inv_rms) * (1.0f + w0));
            uint16_t y1 = qw_f32_to_bf16((x1 * inv_rms) * (1.0f + w1));
            oa[j] = qw_pack_bf16x2(y0, y1);
            if constexpr (QUANT_G128) {
                of0[j] = qw_bf16_lo(oa[j]);
                of1[j] = qw_bf16_hi(oa[j]);
                amax = fmaxf(amax, fmaxf(fabsf(of0[j]), fabsf(of1[j])));
            }
        }
        ov[idx] = make_uint4(oa[0], oa[1], oa[2], oa[3]);

        if constexpr (QUANT_G128) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 16));
            float scale = amax * (1.0f / 127.0f);
            float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if ((ls & 15) == 0) {
                xs_out[(size_t)t * 64u + (size_t)s * 16u + (size_t)(idx >> 4)] = scale;
            }
            uint32_t q0 = tc_pack4_s8(of0[0] * inv_s, of1[0] * inv_s, of0[1] * inv_s, of1[1] * inv_s);
            uint32_t q1 = tc_pack4_s8(of0[2] * inv_s, of1[2] * inv_s, of0[3] * inv_s, of1[3] * inv_s);
            ((uint2 *)(xq_out + (size_t)t * 8192u + (size_t)s * 2048u))[idx] = make_uint2(q0, q1);
        }

        if (do_inj) {
            size_t col_off = (size_t)s * 2048u + (size_t)idx * 8u;
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                uint2 qq = *(const uint2 *)(inj_q + (size_t)r * 8192u + col_off);
                idot[r] += tc_dot4_i8_bf16x2(qq.x, oa[0], oa[1])
                         + tc_dot4_i8_bf16x2(qq.y, oa[2], oa[3]);
            }
        }
    }

    if (do_inj) {
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            float d = idot[r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, off);
            if (lane == 0) s_inj[r][warp] = d;
        }
        __syncthreads();
        if (tid < 4) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; w++) tot += s_inj[tid][w];
            uint16_t raw = qw_f32_to_bf16(tot * inj_s[tid]);
            uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(raw) * 0.25f);
            uint16_t sig = bf16_sigmoid(scaled);
            inj_out[(size_t)t * 4u + (size_t)tid] = qw_f32_to_bf16(2.0f * qw_bf16_to_f32(sig));
        }
    }
}

/*
 * Wave 2 Full-Rate FP16-Accum (142 TFLOPS!) 32x128 fused mix_up [8192, 256] + sigmoid(up)*xn +
 * mean(4 streams) + optional group-128 INT8 quant of mixed_out (0-ULP bit-exact!).
 *   Grid = (2048/128 = 16, (T+31)/32), Block = 128 (4 warps), 20.1 KB smem -> 3 CTAs/SM, 0 spills!
 *   Each warp owns 1 complete 128-element row (32 lanes x 4 elems) for coalesced xn reads,
 *   register-only 4-stream FP32 sum, AND warp-only 0-smem group-128 INT8 quant!
 */
template <bool QUANT_G128>
__global__ void __launch_bounds__(128, 3) tc_hc_mix_up_gate_mean_i8_kernel(
    const int8_t * __restrict__ mix_up_q, /* [8192, 256] i8 */
    const float * __restrict__ mix_up_s,  /* [8192] f32 */
    const uint16_t * __restrict__ lo,     /* [T, 256] bf16 */
    const uint16_t * __restrict__ xn,     /* [T, 8192] bf16 */
    uint16_t * __restrict__ mixed_out,    /* [T, 2048] bf16 */
    int8_t * __restrict__ mixed_q_out,    /* [T, 2048] i8 (when QUANT_G128) */
    float * __restrict__ mixed_s_out,     /* [T, 16] f32 (when QUANT_G128) */
    int T
) {
    __shared__ __align__(16) uint16_t s_x[32 * 64];  /*  4 KB: normalized FP16 lo[32,64] */
    __shared__ __align__(16) uint16_t s_w[128 * 64]; /* 16 KB: FP16 W[128,64], reused as up_s[32,128] */
    __shared__ __align__(16) float s_xs[32];         /* 128 B -> 20.1 KB total (3 CTAs/SM!) */

    int d0 = blockIdx.x * 128;
    int t0 = blockIdx.y * 32;
    int tid = threadIdx.x; /* 0..127 */
    int lane = tid & 31;
    int warp = tid >> 5;   /* 0..3 -> 1x4: warp_t = 0 (32 tok), warp_m = warp * 32 */
    int warp_m = warp * 32;

    int a_row0 = lane & 15;
    int a_row1 = a_row0 + 16;
    int a_c8 = lane >> 4;
    int b_row0 = warp_m + (lane >> 4) * 8 + (lane & 7);
    int b_row1 = b_row0 + 16;
    int b_c8 = (lane >> 3) & 1;
    int g = lane >> 2;
    int lt = lane & 3;

    float4 sum[8];
    #pragma unroll
    for (int rb = 0; rb < 8; rb++) sum[rb] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    int col4_c = lane * 4; /* 0..124 -> 32 lanes * 4 = 128 cols = 1 exact group-128! */

    for (int s = 0; s < 4; s++) {
        int m_base = s * 2048 + d0;
        float acc[2][4][4] = {{{0.0f}}};
        uint4 x_raw[2];
        uint4 w_raw[4];
        tc_fetch_bf16_rows<128, 32>(x_raw, lo, 256u, t0, T, 0);
        tc_fetch_i8_rows<128, 128>(w_raw, mix_up_q, 256u, m_base, 8192, 0);

        #pragma unroll 1
        for (int kt = 0; kt < 4; kt++) {
            tc_store_norm_f16_rows<128, 32>(s_x, s_xs, x_raw);
            tc_store_i8_f16_rows<128, 128>(s_w, w_raw);
            __syncthreads();

            if (kt < 3) {
                int k_next = (kt + 1) * 64;
                tc_fetch_bf16_rows<128, 32>(x_raw, lo, 256u, t0, T, k_next);
                tc_fetch_i8_rows<128, 128>(w_raw, mix_up_q, 256u, m_base, 8192, k_next);
            }

            uint32_t d[2][4][2] = {{{0u, 0u}}};
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                int k8 = kk >> 3;
                uint32_t a[4], b[2][4];
                tc_ldmatrix_x4(b[0], s_w + tc_swiz(b_row0, k8 + b_c8));
                tc_ldmatrix_x4(b[1], s_w + tc_swiz(b_row1, k8 + b_c8));
                tc_ldmatrix_x4(a, s_x + tc_swiz(a_row0, k8 + a_c8));
                tc_mma_f16_acc(d[0][0], a[0], a[1], a[2], a[3], b[0][0], b[0][1]);
                tc_mma_f16_acc(d[0][1], a[0], a[1], a[2], a[3], b[0][2], b[0][3]);
                tc_mma_f16_acc(d[0][2], a[0], a[1], a[2], a[3], b[1][0], b[1][1]);
                tc_mma_f16_acc(d[0][3], a[0], a[1], a[2], a[3], b[1][2], b[1][3]);
                tc_ldmatrix_x4(a, s_x + tc_swiz(a_row1, k8 + a_c8));
                tc_mma_f16_acc(d[1][0], a[0], a[1], a[2], a[3], b[0][0], b[0][1]);
                tc_mma_f16_acc(d[1][1], a[0], a[1], a[2], a[3], b[0][2], b[0][3]);
                tc_mma_f16_acc(d[1][2], a[0], a[1], a[2], a[3], b[1][0], b[1][1]);
                tc_mma_f16_acc(d[1][3], a[0], a[1], a[2], a[3], b[1][2], b[1][3]);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                float xs0 = s_xs[i * 16 + g];
                float xs1 = s_xs[i * 16 + g + 8];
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
            __syncthreads();
        }

        /* Reuse s_w[16 KB] as up_s[32, 128] BF16 (8 KB; s_w is dead after kt=3 __syncthreads!). */
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col0 = warp_m + j * 8 + 2 * lt;
            float ws0 = __ldg(mix_up_s + (size_t)(m_base + col0));
            float ws1 = __ldg(mix_up_s + (size_t)(m_base + col0 + 1));
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int r0 = i * 16 + g;
                int r1 = r0 + 8;
                __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[i][j][0] * ws0, acc[i][j][1] * ws1);
                __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[i][j][2] * ws0, acc[i][j][3] * ws1);
                uint32_t u0, u1;
                memcpy(&u0, &p0, 4);
                memcpy(&u1, &p1, 4);
                *(uint32_t *)(s_w + r0 * 128 + col0) = u0;
                *(uint32_t *)(s_w + r1 * 128 + col0) = u1;
            }
        }
        __syncthreads();

        /* 100% coalesced 256B warp reads of xn[tok, s, d0..d0+127] -> gate & accumulate in registers! */
        #pragma unroll
        for (int rb = 0; rb < 8; rb++) {
            int r = rb * 4 + warp;
            int tok = t0 + r;
            if (tok < T) {
                uint2 xv = *(const uint2 *)(xn + (size_t)tok * 8192u + (size_t)s * 2048u + (size_t)(d0 + col4_c));
                uint2 uv = *(const uint2 *)(s_w + r * 128 + col4_c);
                uint16_t g0 = bf16_sigmoid((uint16_t)(uv.x & 0xFFFFu));
                uint16_t g1 = bf16_sigmoid((uint16_t)(uv.x >> 16));
                uint16_t g2 = bf16_sigmoid((uint16_t)(uv.y & 0xFFFFu));
                uint16_t g3 = bf16_sigmoid((uint16_t)(uv.y >> 16));
                sum[rb].x += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(g0) * qw_bf16_lo(xv.x)));
                sum[rb].y += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(g1) * qw_bf16_hi(xv.x)));
                sum[rb].z += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(g2) * qw_bf16_lo(xv.y)));
                sum[rb].w += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(g3) * qw_bf16_hi(xv.y)));
            }
        }
        if (s < 3) __syncthreads();
    }

    #pragma unroll
    for (int rb = 0; rb < 8; rb++) {
        int r = rb * 4 + warp;
        int tok = t0 + r;
        if (tok < T) {
            __nv_bfloat162 p0 = __floats2bfloat162_rn(sum[rb].x * 0.25f, sum[rb].y * 0.25f);
            __nv_bfloat162 p1 = __floats2bfloat162_rn(sum[rb].z * 0.25f, sum[rb].w * 0.25f);
            uint32_t u0, u1;
            memcpy(&u0, &p0, 4);
            memcpy(&u1, &p1, 4);
            *(uint2 *)(mixed_out + (size_t)tok * 2048u + (size_t)(d0 + col4_c)) = make_uint2(u0, u1);
            if constexpr (QUANT_G128) {
                float f0 = qw_bf16_lo(u0);
                float f1 = qw_bf16_hi(u0);
                float f2 = qw_bf16_lo(u1);
                float f3 = qw_bf16_hi(u1);
                float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                }
                float scale = amax * (1.0f / 127.0f);
                float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                if (lane == 0) {
                    mixed_s_out[(size_t)tok * 16u + (size_t)blockIdx.x] = scale;
                }
                ((uint32_t *)(mixed_q_out + (size_t)tok * 2048u + (size_t)d0))[lane] =
                    tc_pack4_s8(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s);
            }
        }
    }
}

/* Split-K=4 reduction + scale + silu(0.25*x) epilogue for HC mix_down [T, 256]. */
__global__ void tc_splitk4_hc_down_act_kernel(
    const float * __restrict__ part,  /* [4, T, 256] */
    const float * __restrict__ W_s,   /* [256] */
    uint16_t * __restrict__ lo_out,   /* [T, 256] */
    int T
) {
    int t = blockIdx.x;
    int r = threadIdx.x; /* 0..255 */
    if (t >= T) return;
    size_t stride = (size_t)T * 256u;
    size_t off = (size_t)t * 256u + (size_t)r;
    float sum = part[off] + part[stride + off] + part[2u * stride + off] + part[3u * stride + off];
    uint16_t raw = __bfloat16_as_ushort(__float2bfloat16_rn(sum * W_s[r]));
    uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(raw) * 0.25f);
    lo_out[off] = bf16_silu(scaled);
}

/* Chunk elementwise HC helpers (vectorized for fast prefill). */
__global__ void tc_hc_down_act_chunk_kernel(uint16_t *lo, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(lo[i]) * 0.25f);
    lo[i] = bf16_silu(scaled);
}

__global__ void tc_hc_inject_act_chunk_kernel(uint16_t *inj, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(inj[i]) * 0.25f);
    uint16_t sig = bf16_sigmoid(scaled);
    inj[i] = qw_f32_to_bf16(2.0f * qw_bf16_to_f32(sig));
}

__global__ void tc_hc_gate_mean_chunk_kernel(
    const uint16_t * __restrict__ up,
    const uint16_t * __restrict__ xn,
    uint16_t * __restrict__ mixed_out,
    int T
) {
    /* Vectorized uint4: 256 threads per token handle all 2048 dims (8 dims/thread). */
    int t = blockIdx.y;
    int d8 = threadIdx.x; /* 0..255 */
    if (t >= T) return;
    const uint4 *up_t = (const uint4 *)(up + (size_t)t * 8192u);
    const uint4 *xn_t = (const uint4 *)(xn + (size_t)t * 8192u);
    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        uint4 uv = up_t[s * 256 + d8];
        uint4 xv = xn_t[s * 256 + d8];
        uint32_t uarr[4] = {uv.x, uv.y, uv.z, uv.w};
        uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            uint16_t u0 = (uint16_t)(uarr[j] & 0xFFFFu);
            uint16_t u1 = (uint16_t)(uarr[j] >> 16);
            uint16_t x0 = (uint16_t)(xarr[j] & 0xFFFFu);
            uint16_t x1 = (uint16_t)(xarr[j] >> 16);
            uint16_t g0 = bf16_sigmoid(u0);
            uint16_t g1 = bf16_sigmoid(u1);
            sum[2 * j + 0] += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(g0) * qw_bf16_to_f32(x0)));
            sum[2 * j + 1] += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(g1) * qw_bf16_to_f32(x1)));
        }
    }
    uint32_t out_w[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        __nv_bfloat162 p = __floats2bfloat162_rn(sum[2 * j + 0] * 0.25f, sum[2 * j + 1] * 0.25f);
        memcpy(&out_w[j], &p, sizeof(uint32_t));
    }
    *((uint4 *)(mixed_out + (size_t)t * 2048u) + d8) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
}

__global__ void tc_hc_gate_mean_chunk_scalar_kernel(
    const uint16_t * __restrict__ up,
    const uint16_t * __restrict__ xn,
    uint16_t * __restrict__ mixed_out,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 2048) return;
    int t = idx >> 11;
    int d = idx & 2047;
    const uint16_t *up_t = up + (size_t)t * 8192u;
    const uint16_t *xn_t = xn + (size_t)t * 8192u;
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        uint16_t g = bf16_sigmoid(up_t[s * 2048 + d]);
        sum += qw_bf16_to_f32(qw_f32_to_bf16(qw_bf16_to_f32(g) * qw_bf16_to_f32(xn_t[s * 2048 + d])));
    }
    mixed_out[idx] = qw_f32_to_bf16(sum * 0.25f);
}

/* ======================= C EXPORTS ======================= */

extern "C" cudaError_t qw_hc_scatter_add_chunk_fast(
    uint16_t *res_hc, const uint16_t *branch, const uint16_t *inject,
    int T, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    if ((((uintptr_t)res_hc & 15u) != 0u) || (((uintptr_t)branch & 15u) != 0u)) {
        return qw_hc_scatter_add_chunk_naive(res_hc, branch, inject, T, stream);
    }
    dim3 grid(4, T);
    tc_hc_scatter_add_vec_kernel<<<grid, 256, 0, stream>>>(res_hc, branch, inject, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_mix_chunk_i8_fused(
    uint16_t *res_hc,
    const uint16_t *prev_branch,
    const uint16_t *prev_inject,
    const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out,
    uint16_t *xn_buf, uint16_t *lo_buf, uint16_t *up_buf,
    int8_t *mixed_q_out, float *mixed_s_out,
    int T, float eps, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    int do_scatter = (prev_branch != NULL && prev_inject != NULL);
    int do_quant_out = (mixed_q_out != NULL && mixed_s_out != NULL);
    int aligned_xn = ((((uintptr_t)res_hc & 15u) == 0u) &&
                      (((uintptr_t)hc_norm & 15u) == 0u) &&
                      (((uintptr_t)xn_buf & 15u) == 0u) &&
                      (!do_scatter || (((uintptr_t)prev_branch & 15u) == 0u)));
    int use_w8a8 = (T >= 64 && qw_gemm_i8_tc_use_w8a8());

    int8_t *xq = (int8_t *)up_buf;
    size_t xs_off = (((size_t)T * 8192u + 255u) & ~(size_t)255u);
    float *xs = (float *)((uint8_t *)up_buf + xs_off);

    if (aligned_xn && use_w8a8) {
        /* 1. Fused [optional scatter-add] + RMSNorm + block_inject + group-128 INT8 quant in ONE pass! */
        if (do_scatter) {
            tc_hc_rmsnorm_and_inject_i8_kernel<true, true><<<T, 256, 0, stream>>>(
                res_hc, prev_branch, prev_inject, hc_norm, block_inject_q, block_inject_s,
                xn_buf, inject_out, xq, xs, T, eps);
        } else {
            tc_hc_rmsnorm_and_inject_i8_kernel<true, false><<<T, 256, 0, stream>>>(
                res_hc, NULL, NULL, hc_norm, block_inject_q, block_inject_s,
                xn_buf, inject_out, xq, xs, T, eps);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    } else if (aligned_xn) {
        if (do_scatter) {
            tc_hc_rmsnorm_and_inject_i8_kernel<false, true><<<T, 256, 0, stream>>>(
                res_hc, prev_branch, prev_inject, hc_norm, block_inject_q, block_inject_s,
                xn_buf, inject_out, NULL, NULL, T, eps);
        } else {
            tc_hc_rmsnorm_and_inject_i8_kernel<false, false><<<T, 256, 0, stream>>>(
                res_hc, NULL, NULL, hc_norm, block_inject_q, block_inject_s,
                xn_buf, inject_out, NULL, NULL, T, eps);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    } else {
        if (do_scatter) {
            err = qw_hc_scatter_add_chunk_fast(res_hc, prev_branch, prev_inject, T, stream);
            if (err != cudaSuccess) return err;
        }
        err = qw_rmsnorm_bf16_chunk_fast(res_hc, hc_norm, xn_buf, T, 4, 2048, 0, eps, stream);
        if (err != cudaSuccess) return err;
        if (block_inject_q != NULL && block_inject_s != NULL && inject_out != NULL) {
            err = qw_gemm_i8_tc(block_inject_q, block_inject_s, xn_buf, inject_out, T, 4, 8192, stream);
            if (err != cudaSuccess) return err;
            tc_hc_inject_act_chunk_kernel<<<(T * 4 + 31) / 32, 32, 0, stream>>>(inject_out, T * 4);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
        if (use_w8a8) {
            err = qw_quant_bf16_to_i8_g128(xn_buf, xq, xs, T, 8192, stream);
            if (err != cudaSuccess) return err;
        }
    }

    if (use_w8a8) {
        /* 2. Split-K=4 64x64x128 mix_down (3 CTAs/SM w/ carveout=100!) + fused reduce & silu(0.25*x). */
        size_t part_off = ((xs_off + (size_t)T * 64u * sizeof(float) + 255u) & ~(size_t)255u);
        float *part_buf = (float *)((uint8_t *)up_buf + part_off);
        err = qw_tc_launch_i8_preq_64x64x128_splitk4(
            mix_down_q, mix_down_s, xq, xs, part_buf, T, 256, 8192, stream);
        if (err != cudaSuccess) return err;
        tc_splitk4_hc_down_act_kernel<<<T, 256, 0, stream>>>(part_buf, mix_down_s, lo_buf, T);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    } else {
        err = qw_gemm_i8_tc(mix_down_q, mix_down_s, xn_buf, lo_buf, T, 256, 8192, stream);
        if (err != cudaSuccess) return err;
        tc_hc_down_act_chunk_kernel<<<(T * 256 + 255) / 256, 256, 0, stream>>>(lo_buf, T * 256);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    /* 3. Fused full-rate FP16-TC 32x128 mix_up + sigmoid(up)*xn + mean(4 streams) [+ group-128 quant]! */
    int aligned_up = ((((uintptr_t)mix_up_q & 15u) == 0u) &&
                      (((uintptr_t)lo_buf & 15u) == 0u) &&
                      (((uintptr_t)xn_buf & 15u) == 0u) &&
                      (((uintptr_t)mixed_out & 15u) == 0u) &&
                      (!do_quant_out || (((uintptr_t)mixed_q_out & 3u) == 0u)));
    if (T >= 16 && aligned_up) {
        dim3 up_grid(2048 / 128, (T + 31) / 32);
        if (do_quant_out) {
            tc_hc_mix_up_gate_mean_i8_kernel<true><<<up_grid, 128, 0, stream>>>(
                mix_up_q, mix_up_s, lo_buf, xn_buf, mixed_out, mixed_q_out, mixed_s_out, T);
        } else {
            tc_hc_mix_up_gate_mean_i8_kernel<false><<<up_grid, 128, 0, stream>>>(
                mix_up_q, mix_up_s, lo_buf, xn_buf, mixed_out, NULL, NULL, T);
        }
        return cudaGetLastError();
    }

    err = qw_gemm_i8_tc(mix_up_q, mix_up_s, lo_buf, up_buf, T, 8192, 256, stream);
    if (err != cudaSuccess) return err;
    if ((((uintptr_t)up_buf & 15u) == 0u) && (((uintptr_t)xn_buf & 15u) == 0u) && (((uintptr_t)mixed_out & 15u) == 0u)) {
        dim3 gm_grid(1, T);
        tc_hc_gate_mean_chunk_kernel<<<gm_grid, 256, 0, stream>>>(up_buf, xn_buf, mixed_out, T);
    } else {
        tc_hc_gate_mean_chunk_scalar_kernel<<<(T * 2048 + 255) / 256, 256, 0, stream>>>(up_buf, xn_buf, mixed_out, T);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    if (do_quant_out) {
        return qw_quant_bf16_to_i8_g128(mixed_out, mixed_q_out, mixed_s_out, T, 2048, stream);
    }
    return cudaSuccess;
}

extern "C" cudaError_t qw_hc_mix_chunk_i8_fast(
    const uint16_t *res_hc, const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out,
    uint16_t *xn_buf, uint16_t *lo_buf, uint16_t *up_buf,
    int T, float eps, cudaStream_t stream
) {
    return qw_hc_mix_chunk_i8_fused(
        (uint16_t *)res_hc, NULL, NULL, hc_norm,
        mix_down_q, mix_down_s, mix_up_q, mix_up_s, block_inject_q, block_inject_s,
        mixed_out, inject_out, xn_buf, lo_buf, up_buf, NULL, NULL, T, eps, stream);
}

extern "C" cudaError_t qw_hc_mix_chunk_bf16_fast(
    const uint16_t *res_hc, const uint16_t *hc_norm,
    const uint16_t *mix_down, const uint16_t *mix_up, const uint16_t *block_inject,
    uint16_t *mixed_out, uint16_t *inject_out,
    uint16_t *xn_buf, uint16_t *lo_buf, uint16_t *up_buf,
    int T, float eps, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err = qw_rmsnorm_bf16_chunk_fast(res_hc, hc_norm, xn_buf, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;

    err = qw_gemm_bf16_tc(mix_down, xn_buf, lo_buf, T, 256, 8192, stream);
    if (err != cudaSuccess) return err;
    tc_hc_down_act_chunk_kernel<<<(T * 256 + 255) / 256, 256, 0, stream>>>(lo_buf, T * 256);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (block_inject != NULL && inject_out != NULL) {
        err = qw_gemm_bf16_tc(block_inject, xn_buf, inject_out, T, 4, 8192, stream);
        if (err != cudaSuccess) return err;
        tc_hc_inject_act_chunk_kernel<<<(T * 4 + 31) / 32, 32, 0, stream>>>(inject_out, T * 4);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    err = qw_gemm_bf16_tc(mix_up, lo_buf, up_buf, T, 8192, 256, stream);
    if (err != cudaSuccess) return err;
    if ((((uintptr_t)up_buf & 15u) == 0u) && (((uintptr_t)xn_buf & 15u) == 0u) && (((uintptr_t)mixed_out & 15u) == 0u)) {
        dim3 gm_grid(1, T);
        tc_hc_gate_mean_chunk_kernel<<<gm_grid, 256, 0, stream>>>(up_buf, xn_buf, mixed_out, T);
    } else {
        tc_hc_gate_mean_chunk_scalar_kernel<<<(T * 2048 + 255) / 256, 256, 0, stream>>>(up_buf, xn_buf, mixed_out, T);
    }
    return cudaGetLastError();
}
