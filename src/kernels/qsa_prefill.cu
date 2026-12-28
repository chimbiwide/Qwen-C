#include "qsa_prefill.h"
#include "common.cuh"
#include "qsa.h"
#include "qsa_i8.h"

#include <atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <string.h>

#define QPF_EQ_SMEM_CAP 4096
#define QPF_FUSED_EQ_CAP 2048

/* Exact FP64 1.0 / pow(10000000.0, 2*j / 64.0) for Qwen4 rope_theta=1e7 (0-ULP vs pow()). */
__constant__ double k_qpf_inv_freq_1e7[32] = {
    1.00000000000000000e+00, 6.04296390238132752e-01, 3.65174127254837666e-01, 2.20673406908458991e-01,
    1.33352143216332403e-01, 8.05842187761481865e-02, 4.86967525165863113e-02, 2.94272717620928173e-02,
    1.77827941003892293e-02, 1.07460782832131743e-02, 6.49381631576211385e-03, 3.92418975848453627e-03,
    2.37137370566165495e-03, 1.43301257023696268e-03, 8.65964323360065387e-04, 5.23299114681494734e-04,
    3.16227766016837939e-04, 1.91095297497044048e-04, 1.15478198468945822e-04, 6.97830584859866353e-05,
    4.21696503428582292e-05, 2.54829674797934675e-05, 1.53992652605949219e-05, 9.30572040929699043e-06,
    5.62341325190349121e-06, 3.39820832894255927e-06, 2.05352502645714607e-06, 1.24093776075171953e-06,
    7.49894209332455848e-07, 4.53158363760081793e-07, 2.73841963426436139e-07, 1.65481709994318162e-07
};

__device__ __forceinline__ void qpf_mma_f16_acc(
    uint32_t d[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* Exact 2-instruction INT8x4 -> two packed FP16x2 (half2) using magic bias 1024+128=1152.0h (0x6480). */
__device__ __forceinline__ void qpf_i8x4_to_f16x4(uint32_t word, uint32_t &h01, uint32_t &h23) {
    uint32_t biased = word ^ 0x80808080u;
    uint32_t p01 = __byte_perm(biased, 0x64006400u, 0x5150u);
    uint32_t p23 = __byte_perm(biased, 0x64006400u, 0x5352u);
    const uint32_t c_sub = 0xE480E480u; /* -1152.0h packed in half2 */
    asm("add.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(p01), "r"(c_sub));
    asm("add.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(p23), "r"(c_sub));
}

__device__ __forceinline__ void qpf_mma_bf16(
    float *d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void qpf_mma_s8(
    int32_t *d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int qpf_swiz128_i8(int row, int c16) {
    return row * 128 + ((c16 ^ (row & 7)) * 16);
}

__device__ __forceinline__ void qpf_ldmatrix_x4(uint32_t r[4], const uint16_t *p) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(p);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
}

__device__ __forceinline__ void qpf_ldmatrix_x4_trans(uint32_t r[4], const uint16_t *p) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(p);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
}

__device__ __forceinline__ void qpf_ldmatrix_x2(uint32_t r[2], const uint16_t *p) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(p);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(addr));
}

__device__ __forceinline__ int qpf_swiz256_bf16(int row, int c8) {
    return (row << 8) + ((c8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ void qpf_cp_async16(void *smem, const void *gmem, bool valid) {
    unsigned dst = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(gmem), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void qpf_cp_commit(void) {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void qpf_cp_wait(void) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ int qpf_swiz64(int row, int chunk8) {
    return row * 64 + ((chunk8 ^ (row & 7)) * 8);
}

__device__ __forceinline__ uint32_t qpf_i8_pair_to_bf16(uint32_t word, int shift) {
    uint32_t biased = word ^ 0x80808080u;
    float lo = __int_as_float(__byte_perm(biased, 0x4B000000u, 0x7650u | (uint32_t)shift)) - 8388736.0f;
    float hi = __int_as_float(__byte_perm(biased, 0x4B000000u, 0x7650u | (uint32_t)(shift + 1))) - 8388736.0f;
    return __byte_perm(__float_as_uint(lo), __float_as_uint(hi), 0x7632u);
}

__device__ __forceinline__ void qpf_unpack4_i8(uint32_t q32, float &w0, float &w1, float &w2, float &w3) {
    uint32_t u = q32 ^ 0x80808080u;
    w0 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u)) - 8388736.0f;
    w1 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7651u)) - 8388736.0f;
    w2 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652u)) - 8388736.0f;
    w3 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653u)) - 8388736.0f;
}

__device__ __forceinline__ int8_t qpf_quant_scalar(float v, float inv_scale) {
    if (!isfinite(v) || inv_scale == 0.0f) return (int8_t)0;
    float qf = rintf(v * inv_scale);
    if (qf > 127.0f) qf = 127.0f;
    if (qf < -127.0f) qf = -127.0f;
    return (int8_t)((int)qf);
}

__device__ __forceinline__ uint32_t qpf_nonneg_f32_to_key(float x) {
    return (x > 0.0f) ? qw_f32_to_bits(x) : 0u;
}

__device__ __forceinline__ int qpf_mrope_pick(int j, int pt, int ph, int pw) {
    int r = j % 3;
    return (r == 1) ? ph : ((r == 2) ? pw : pt);
}

__device__ __forceinline__ void qpf_apply_rope_pair_bf16(
    uint16_t x0_b, uint16_t x1_b, int j, int pos, float rope_theta,
    uint16_t *out0, uint16_t *out1
) {
    double inv_freq = (rope_theta == 10000000.0f)
        ? k_qpf_inv_freq_1e7[j]
        : (1.0 / pow((double)rope_theta, (double)(2 * j) / 64.0));
    double angle = (double)pos * inv_freq;
    double s_d, c_d;
    sincos(angle, &s_d, &c_d);
    float cf = qw_bf16_to_f32(qw_f32_to_bf16((float)c_d));
    float sf = qw_bf16_to_f32(qw_f32_to_bf16((float)s_d));
    float x0 = qw_bf16_to_f32(x0_b);
    float x1 = qw_bf16_to_f32(x1_b);

    float p0 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * cf));
    float p1 = qw_bf16_to_f32(qw_f32_to_bf16((-x1) * sf));
    float q0 = qw_bf16_to_f32(qw_f32_to_bf16(x1 * cf));
    float q1 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * sf));
    *out0 = qw_f32_to_bf16(p0 + p1);
    *out1 = qw_f32_to_bf16(q0 + q1);
}

/* ======================= 1. PARALLEL INDEXER Q + K POOLING ======================= */

__global__ void qpf_prep_iq_i8_chunk_kernel(
    const uint16_t * __restrict__ idx_qk,
    const uint16_t * __restrict__ idx_q_norm,
    int start_pos,
    int rope_offset,
    const int32_t * __restrict__ d_pos3d,
    int T,
    float eps,
    float rope_theta,
    int8_t * __restrict__ iq_q_out,  /* [T, 4, 128] i8 */
    float * __restrict__ iq_s_out    /* [T, 4] f32 (scale * rsqrt(128)) */
) {
    int t = blockIdx.y;
    int ih = blockIdx.x; /* 0..3 */
    int tid = threadIdx.x; /* 0..127 */
    if (t >= T || ih >= 4) return;

    __shared__ float s_red[4];
    __shared__ uint16_t s_vec[128];
    __shared__ float s_rot[128];

    const uint16_t *src = idx_qk + (size_t)t * 640u + (size_t)ih * 128u;
    float vf = qw_bf16_to_f32(src[tid]);
    float wsum = warp_sum_f32(vf * vf);
    if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    s_vec[tid] = qw_f32_to_bf16((vf * s_red[0]) * (1.0f + qw_bf16_to_f32(idx_q_norm[tid])));
    __syncthreads();

    if (tid < 32) {
        int rpos;
        if (d_pos3d != NULL) {
            int pt = d_pos3d[(size_t)t * 3u + 0u];
            int ph = d_pos3d[(size_t)t * 3u + 1u];
            int pw = d_pos3d[(size_t)t * 3u + 2u];
            rpos = qpf_mrope_pick(tid, pt, ph, pw);
        } else {
            rpos = start_pos + t + rope_offset;
        }
        uint16_t r0, r1;
        qpf_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta, &r0, &r1);
        s_rot[tid] = qw_bf16_to_f32(r0);
        s_rot[tid + 32] = qw_bf16_to_f32(r1);
    } else if (tid >= 64) {
        s_rot[tid] = qw_bf16_to_f32(s_vec[tid]);
    }
    __syncthreads();

    float v = s_rot[tid];
    float amax = warp_max_f32(fabsf(v));
    if ((tid & 31) == 0) s_red[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float gm = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        int ok = (gm >= 1e-35f && isfinite(gm));
        s_red[0] = ok ? (127.0f / gm) : 0.0f;
        iq_s_out[(size_t)t * 4u + (size_t)ih] = ok ? (gm * (1.0f / 127.0f) * rsqrtf(128.0f)) : 0.0f;
    }
    __syncthreads();
    iq_q_out[(size_t)t * 512u + (size_t)ih * 128u + (size_t)tid] = qpf_quant_scalar(v, s_red[0]);
}

/*
 * Parallel pooling of all 4-token blocks closed within [start_pos, start_pos + T - 1].
 * Reads pre-existing tail_buf (and d_tail_pos3d) for the first closed block (if start_pos % 4 != 0)
 * before a separate tail update kernel overwrites tail_buf, guaranteeing zero read/write races.
 */
__global__ void qpf_pool_k_closed_blocks_kernel(
    const uint16_t * __restrict__ idx_qk,
    const uint16_t * __restrict__ idx_k_norm,
    const uint16_t * __restrict__ tail_buf,
    const int32_t * __restrict__ d_pos3d,
    const int32_t * __restrict__ d_tail_pos3d,
    const int32_t * __restrict__ d_blk_table,
    int start_pos,
    int rope_offset,
    int T,
    int first_closed_b,
    int num_closed,
    float eps,
    float rope_theta,
    int8_t * __restrict__ pooled_k_q,
    float * __restrict__ pooled_k_s
) {
    int bi = blockIdx.x;
    if (bi >= num_closed) return;
    int tid = threadIdx.x; /* 0..127 */
    int b = first_closed_b + bi;
    int pb = (d_blk_table != NULL) ? d_blk_table[b] : b;
    int b_pos = b * 4;

    __shared__ float s_red[4];
    __shared__ uint16_t s_vec[128];
    __shared__ float s_rot[128];

    float sum = 0.0f;
    #pragma unroll
    for (int off = 0; off < 4; off++) {
        int p = b_pos + off;
        uint16_t val;
        if (p < start_pos) {
            val = tail_buf[(size_t)off * 128u + (size_t)tid];
        } else {
            val = idx_qk[(size_t)(p - start_pos) * 640u + 512u + (size_t)tid];
        }
        sum += qw_bf16_to_f32(val);
    }
    float mf = qw_bf16_to_f32(qw_f32_to_bf16(0.25f * sum));
    float wsum = warp_sum_f32(mf * mf);
    if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    s_vec[tid] = qw_f32_to_bf16((mf * s_red[0]) * (1.0f + qw_bf16_to_f32(idx_k_norm[tid])));
    __syncthreads();

    if (tid < 32) {
        uint16_t r0, r1;
        int rpos;
        if (b_pos < start_pos) {
            if (d_tail_pos3d != NULL) {
                rpos = qpf_mrope_pick(tid, d_tail_pos3d[0], d_tail_pos3d[1], d_tail_pos3d[2]);
            } else {
                rpos = b_pos + rope_offset;
            }
        } else {
            if (d_pos3d != NULL) {
                int ti = b_pos - start_pos;
                rpos = qpf_mrope_pick(tid, d_pos3d[(size_t)ti * 3u + 0u],
                                      d_pos3d[(size_t)ti * 3u + 1u], d_pos3d[(size_t)ti * 3u + 2u]);
            } else {
                rpos = b_pos + rope_offset;
            }
        }
        qpf_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta, &r0, &r1);
        s_rot[tid] = qw_bf16_to_f32(r0);
        s_rot[tid + 32] = qw_bf16_to_f32(r1);
    } else if (tid >= 64) {
        s_rot[tid] = qw_bf16_to_f32(s_vec[tid]);
    }
    __syncthreads();

    float v = s_rot[tid];
    float amax = warp_max_f32(fabsf(v));
    if ((tid & 31) == 0) s_red[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float gm = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        int ok = (gm >= 1e-35f && isfinite(gm));
        float sc = ok ? (gm * (1.0f / 127.0f)) : 1.0f;
        s_red[0] = sc;
        s_red[1] = ok ? (127.0f / gm) : 0.0f;
        pooled_k_s[pb] = sc;
    }
    __syncthreads();
    pooled_k_q[(size_t)pb * 128u + (size_t)tid] = qpf_quant_scalar(v, s_red[1]);
}

__global__ void qpf_update_tail_buf_kernel(
    const uint16_t * __restrict__ idx_qk,
    const int32_t * __restrict__ d_pos3d,
    int start_pos,
    int rope_offset,
    int T,
    uint16_t * __restrict__ tail_buf,
    int32_t * __restrict__ d_tail_pos3d
) {
    int tid = threadIdx.x; /* 0..127 */
    int end_pos = start_pos + T;
    int tail_len = end_pos & 3;
    int tail_base = end_pos - tail_len;
    for (int off = 0; off < tail_len; off++) {
        int p = tail_base + off;
        if (p >= start_pos) {
            tail_buf[(size_t)off * 128u + (size_t)tid] =
                idx_qk[(size_t)(p - start_pos) * 640u + 512u + (size_t)tid];
        }
    }
    if (tid == 0 && tail_len > 0 && tail_base >= start_pos && d_tail_pos3d != NULL) {
        if (d_pos3d != NULL) {
            int ti = tail_base - start_pos;
            d_tail_pos3d[0] = d_pos3d[(size_t)ti * 3u + 0u];
            d_tail_pos3d[1] = d_pos3d[(size_t)ti * 3u + 1u];
            d_tail_pos3d[2] = d_pos3d[(size_t)ti * 3u + 2u];
        } else {
            int rp = tail_base + rope_offset;
            d_tail_pos3d[0] = rp;
            d_tail_pos3d[1] = rp;
            d_tail_pos3d[2] = rp;
        }
    }
}

/* ======================= 2. TENSOR CORE 1M INDEXER & BATCHED TOP-512 ======================= */

__global__ void qpf_idx_short_topk_kernel(
    int start_pos,
    int T,
    const int32_t * __restrict__ d_blk_table,
    int32_t * __restrict__ topk_out
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    if (t >= T) return;
    int pos = start_pos + t;
    int num_comp = (pos + 1) >> 2;
    int32_t *out = topk_out + (size_t)t * (size_t)QW_QSA_TOPK_LEN;
    for (int s = tid; s < 2048; s += blockDim.x) {
        int lb = s >> 2;
        if (lb < num_comp) {
            int pb = (d_blk_table != NULL) ? d_blk_table[lb] : lb;
            out[s] = pb * 4 + (s & 3);
        } else {
            out[s] = -1;
        }
    }
    if (tid < 3) {
        int tp = num_comp * 4 + tid;
        if (tp <= pos) {
            int pb_tail = (d_blk_table != NULL) ? d_blk_table[num_comp] : num_comp;
            out[2048 + tid] = pb_tail * 4 + tid;
        } else {
            out[2048 + tid] = -1;
        }
    }
}

__device__ __forceinline__ uint16_t qpf_nonneg_f32_to_key16(float x) {
    if (!(x > 0.0f)) return 0u;
    uint32_t u = qw_f32_to_bits(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    uint32_t k = u >> 16;
    return (uint16_t)(k > 0x7F7Fu ? 0x7F7Fu : k);
}

/*
 * Stage 9B+: Native INT8 Tensor Core indexer scorer (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32):
 *   Loads [64, 128] INT8 pooled_k_q ONCE per CTA into 8 KB swizzled smem and reuses it across
 *   tiles_per_cta x 16 tokens (up to 7x pooled_k_q HBM reuse at 1M context!). Dedicated 2 KB s_out
 *   eliminates the pre-epilogue __syncthreads() while preserving 5 CTAs/SM = 20 warps/SM.
 */
template <bool PAGED>
__global__ void __launch_bounds__(128, 5) qpf_idx_score_tc_i8_u16_kernel(
    const int8_t * __restrict__ iq_q_sub,     /* [sub_n * 4, 128] i8 */
    const float * __restrict__ iq_s_sub,      /* [sub_n * 4] f32 (includes rsqrt(128)) */
    const int8_t * __restrict__ pooled_k_q,   /* [max_blocks, 128] i8 */
    const float * __restrict__ pooled_k_s,    /* [max_blocks] f32 */
    const int32_t * __restrict__ d_blk_table, /* [max_blocks] when PAGED, else NULL */
    int sub_start_pos,
    int sub_n,
    int max_comp,
    int score_stride_u16,                     /* multiple of 64 */
    int tiles_per_cta,
    uint16_t * __restrict__ scores_u16        /* [sub_n, score_stride_u16] u16 */
) {
    __shared__ __align__(16) int8_t s_k[64 * 128];   /* 8 KB (persistent across t_tile loop) */
    __shared__ __align__(16) int8_t s_q[64 * 128];   /* 8 KB (aliased as s_pb during init) */
    __shared__ __align__(16) uint16_t s_out[16 * 64]; /* 2 KB (dedicated epilogue buffer -> 1 fewer barrier!) */
    __shared__ float s_ks[64];
    __shared__ float s_qs[64];

    int b0 = blockIdx.y * 64;
    int q_rows = sub_n * 4;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int warp_q = (warp >> 1) * 32;
    int warp_b = (warp & 1) * 32;

    /* Load [64, 128] INT8 pooled_k_q and pooled_k_s[64] ONCE per CTA. */
    if (PAGED) {
        int32_t *s_pb = (int32_t *)s_q;
        if (tid < 64) {
            int lb = b0 + tid;
            int pb = (lb < max_comp) ? d_blk_table[lb] : -1;
            s_pb[tid] = pb;
            s_ks[tid] = (pb >= 0) ? pooled_k_s[pb] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            int i = tid + p * 128; /* 0..511 */
            int r = i >> 3;        /* 0..63 */
            int c16 = i & 7;       /* 0..7 */
            int pb = s_pb[r];
            bool vk = (pb >= 0);
            const int8_t *ksrc = vk ? (pooled_k_q + (size_t)pb * 128u + (size_t)(c16 << 4)) : pooled_k_q;
            qpf_cp_async16(s_k + qpf_swiz128_i8(r, c16), ksrc, vk);
        }
        qpf_cp_commit();
        qpf_cp_wait<0>();
        __syncthreads();
    } else {
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            int i = tid + p * 128; /* 0..511 */
            int r = i >> 3;        /* 0..63 */
            int c16 = i & 7;       /* 0..7 */
            bool vk = (b0 + r) < max_comp;
            const int8_t *ksrc = vk ? (pooled_k_q + (size_t)(b0 + r) * 128u + (size_t)(c16 << 4)) : pooled_k_q;
            qpf_cp_async16(s_k + qpf_swiz128_i8(r, c16), ksrc, vk);
        }
        qpf_cp_commit();
        if (tid < 64) {
            s_ks[tid] = (b0 + tid < max_comp) ? pooled_k_s[b0 + tid] : 0.0f;
        }
        qpf_cp_wait<0>();
        __syncthreads();
    }

    int a_row0 = warp_q + (lane & 15);
    int a_row1 = a_row0 + 16;
    int a_c16 = lane >> 4;
    int b_row0 = warp_b + (lane >> 4) * 8 + (lane & 7);
    int b_row1 = b_row0 + 16;
    int b_c16 = (lane >> 3) & 1;
    int g = lane >> 2;
    int lt = lane & 3;

    auto issue_q_tile = [&](int t_tile0) {
        int q0 = t_tile0 * 4;
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            int i = tid + p * 128;
            int r = i >> 3;
            int c16 = i & 7;
            bool vq = (q0 + r) < q_rows;
            const int8_t *qsrc = vq ? (iq_q_sub + (size_t)(q0 + r) * 128u + (size_t)(c16 << 4)) : iq_q_sub;
            qpf_cp_async16(s_q + qpf_swiz128_i8(r, c16), qsrc, vq);
        }
        qpf_cp_commit();
        if (tid < 64) {
            s_qs[tid] = (q0 + tid < q_rows) ? iq_s_sub[q0 + tid] : 0.0f;
        }
    };

    int t0_init = blockIdx.x * tiles_per_cta * 16;
    if (t0_init < sub_n) {
        issue_q_tile(t0_init);
        qpf_cp_wait<0>();
        __syncthreads();
    }

    int lt_out = tid >> 3; /* 0..15 */
    int c8 = tid & 7;      /* 0..7 -> 8 u16 each */

    for (int ti = 0; ti < tiles_per_cta; ti++) {
        int t0 = (blockIdx.x * tiles_per_cta + ti) * 16;
        if (t0 >= sub_n) break;

        int32_t acc[2][4][4] = {{{0}}};

        /* Software-pipelined ldmatrix.x4 across k32=0..3 to hide shared-memory load latency behind INT8 MMAs. */
        uint32_t a[2][4], bf0[2][4], bf1[2][4];
        qpf_ldmatrix_x4(a[0],   (const uint16_t *)(s_q + qpf_swiz128_i8(a_row0, a_c16)));
        qpf_ldmatrix_x4(a[1],   (const uint16_t *)(s_q + qpf_swiz128_i8(a_row1, a_c16)));
        qpf_ldmatrix_x4(bf0[0], (const uint16_t *)(s_k + qpf_swiz128_i8(b_row0, b_c16)));
        qpf_ldmatrix_x4(bf0[1], (const uint16_t *)(s_k + qpf_swiz128_i8(b_row1, b_c16)));
        #pragma unroll
        for (int k32 = 0; k32 < 4; k32++) {
            uint32_t (&bc)[2][4] = (k32 & 1) ? bf1 : bf0;
            uint32_t (&bn)[2][4] = (k32 & 1) ? bf0 : bf1;
            if (k32 < 3) {
                int kn = (k32 + 1) << 1;
                qpf_ldmatrix_x4(bn[0], (const uint16_t *)(s_k + qpf_swiz128_i8(b_row0, kn + b_c16)));
                qpf_ldmatrix_x4(bn[1], (const uint16_t *)(s_k + qpf_swiz128_i8(b_row1, kn + b_c16)));
            }
            qpf_mma_s8(acc[0][0], a[0][0], a[0][1], a[0][2], a[0][3], bc[0][0], bc[0][1]);
            qpf_mma_s8(acc[0][1], a[0][0], a[0][1], a[0][2], a[0][3], bc[0][2], bc[0][3]);
            qpf_mma_s8(acc[0][2], a[0][0], a[0][1], a[0][2], a[0][3], bc[1][0], bc[1][1]);
            qpf_mma_s8(acc[0][3], a[0][0], a[0][1], a[0][2], a[0][3], bc[1][2], bc[1][3]);
            if (k32 < 3) {
                qpf_ldmatrix_x4(a[0], (const uint16_t *)(s_q + qpf_swiz128_i8(a_row0, ((k32 + 1) << 1) + a_c16)));
            }
            qpf_mma_s8(acc[1][0], a[1][0], a[1][1], a[1][2], a[1][3], bc[0][0], bc[0][1]);
            qpf_mma_s8(acc[1][1], a[1][0], a[1][1], a[1][2], a[1][3], bc[0][2], bc[0][3]);
            qpf_mma_s8(acc[1][2], a[1][0], a[1][1], a[1][2], a[1][3], bc[1][0], bc[1][1]);
            qpf_mma_s8(acc[1][3], a[1][0], a[1][1], a[1][2], a[1][3], bc[1][2], bc[1][3]);
            if (k32 < 3) {
                qpf_ldmatrix_x4(a[1], (const uint16_t *)(s_q + qpf_swiz128_i8(a_row1, ((k32 + 1) << 1) + a_c16)));
            }
        }

        float qs0_lo = s_qs[warp_q + g];
        float qs0_hi = s_qs[warp_q + g + 8];
        float qs1_lo = s_qs[warp_q + 16 + g];
        float qs1_hi = s_qs[warp_q + 16 + g + 8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int loc_b0 = warp_b + j * 8 + 2 * lt;
            float ks0 = s_ks[loc_b0];
            float ks1 = s_ks[loc_b0 + 1];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                float qs_lo = (i == 0) ? qs0_lo : qs1_lo;
                float qs_hi = (i == 0) ? qs0_hi : qs1_hi;
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    float qs = (k < 2) ? qs_lo : qs_hi;
                    float v = fmaxf((float)acc[i][j][k] * qs, 0.0f);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                    if ((g & 3) == 0) {
                        int loc_t = (warp_q >> 2) + i * 4 + (k >> 1) * 2 + (g >> 2);
                        int loc_b = loc_b0 + (k & 1);
                        int sub_t = t0 + loc_t;
                        int blk = b0 + loc_b;
                        uint16_t key16 = 0u;
                        if (sub_t < sub_n) {
                            int num_comp = (sub_start_pos + sub_t + 1) >> 2;
                            if (blk < num_comp) {
                                key16 = qpf_nonneg_f32_to_key16(v * ((k & 1) ? ks1 : ks0));
                            }
                        }
                        s_out[loc_t * 64 + loc_b] = key16;
                    }
                }
            }
        }
        __syncthreads();

        /* Overlap next Q tile cp.async with streaming __stcs output store (s_q & s_qs are dead now!). */
        int t_next = (blockIdx.x * tiles_per_cta + ti + 1) * 16;
        bool has_next = (ti + 1 < tiles_per_cta) && (t_next < sub_n);
        if (has_next) {
            issue_q_tile(t_next);
        }

        /* 1 coalesced streaming 128-bit store per thread (avoids L2 eviction of iq_q/pooled_k_q!). */
        int sub_t = t0 + lt_out;
        if (sub_t < sub_n) {
            int num_comp = (sub_start_pos + sub_t + 1) >> 2;
            if (num_comp > QW_QSA_BUDGET_BLOCKS) {
                uint4 vout = ((const uint4 *)s_out)[tid];
                __stcs((uint4 *)(scores_u16 + (size_t)sub_t * (size_t)score_stride_u16 + (size_t)b0) + c8, vout);
            }
        }
        if (has_next) {
            qpf_cp_wait<0>();
            __syncthreads();
        }
    }
}

/*
 * Stage 2a: 2-copy privatized 16 KB smem (6 CTAs/SM = 48 warps/SM w/ carveout=100!) 11-bit histogram.
 * Halves smem atomic bank contention (4 warps/copy) with ZERO __match_any_sync overhead + 2x-unrolled __ldcs!
 */
__global__ void __launch_bounds__(256, 6) qpf_idx_hist11_batch_u16_kernel(
    const uint16_t * __restrict__ scores_u16,
    int sub_start_pos,
    int sub_n,
    int score_stride_u16,
    uint32_t * __restrict__ hist_batch /* [sub_n, 2048] */
) {
    int sub_t = blockIdx.y;
    if (sub_t >= sub_n) return;
    int num_comp = (sub_start_pos + sub_t + 1) >> 2;
    if (num_comp <= QW_QSA_BUDGET_BLOCKS) return;

    __shared__ uint32_t s_hist[2][2048];
    int tid = threadIdx.x;
    int copy = (tid >> 5) & 1;
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) {
        s_hist[0][i] = 0u;
        s_hist[1][i] = 0u;
    }
    __syncthreads();

    uint32_t *my_h = s_hist[copy];
    auto accum_vec = [&](uint4 v) {
        uint32_t b0 = (v.x & 0xFFFFu) >> 4;
        uint32_t b1 = (v.x >> 20) & 0x7FFu;
        uint32_t b2 = (v.y & 0xFFFFu) >> 4;
        uint32_t b3 = (v.y >> 20) & 0x7FFu;
        uint32_t b4 = (v.z & 0xFFFFu) >> 4;
        uint32_t b5 = (v.z >> 20) & 0x7FFu;
        uint32_t b6 = (v.w & 0xFFFFu) >> 4;
        uint32_t b7 = (v.w >> 20) & 0x7FFu;
        if (b0) atomicAdd(&my_h[b0], 1u);
        if (b1) atomicAdd(&my_h[b1], 1u);
        if (b2) atomicAdd(&my_h[b2], 1u);
        if (b3) atomicAdd(&my_h[b3], 1u);
        if (b4) atomicAdd(&my_h[b4], 1u);
        if (b5) atomicAdd(&my_h[b5], 1u);
        if (b6) atomicAdd(&my_h[b6], 1u);
        if (b7) atomicAdd(&my_h[b7], 1u);
    };

    const uint16_t *sc = scores_u16 + (size_t)sub_t * (size_t)score_stride_u16;
    const uint4 *sc_v = (const uint4 *)sc;
    int num_vec = num_comp >> 3;
    int gid = blockIdx.x * 256 + tid;
    int gstride = gridDim.x * 256;
    int iv = gid;
    for (; iv + gstride < num_vec; iv += gstride * 2) {
        uint4 v0 = __ldcs(sc_v + iv);
        uint4 v1 = __ldcs(sc_v + iv + gstride);
        accum_vec(v0);
        accum_vec(v1);
    }
    if (iv < num_vec) {
        accum_vec(__ldcs(sc_v + iv));
    }
    if (blockIdx.x == 0) {
        int b = (num_vec << 3) + tid;
        if (b < num_comp) {
            uint32_t bn = (uint32_t)sc[b] >> 4;
            if (bn) atomicAdd(&my_h[bn], 1u);
        }
    }
    __syncthreads();

    uint32_t *dst = hist_batch + (size_t)sub_t * 2048u;
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) {
        uint32_t c = s_hist[0][i] + s_hist[1][i];
        if (c > 0u) atomicAdd(&dst[i], c);
    }
}

/*
 * Stage 12+ multi-CTA high-occupancy 2-stage top-512 selector (for max_comp > 8192):
 *   Partitions upper scores_buf (0 B extra VRAM!) to support widened dynamic sub_n (up to 114 at 1M,
 *   352 at 256K, 512 at 64K) with 100% SM occupancy and exact overflow fallback.
 */
#define QPF_MC_EQ_CAP 8192
#define QPF_MC_META_STRIDE 20 /* [0]=out_cnt [1]=eq_wr [2]=win_bin [3]=rem [4..19]=sub_hist[16] */

__global__ void qpf_idx_select_scan_u16_kernel(
    const uint16_t * __restrict__ scores_u16,
    const uint32_t * __restrict__ hist_batch,
    int sub_start_pos,
    int sub_n,
    int score_stride_u16,
    int32_t * __restrict__ strict_blk_all, /* [sub_n, 512] */
    int32_t * __restrict__ eq_blk_all,     /* [sub_n, QPF_MC_EQ_CAP] */
    uint16_t * __restrict__ eq_key_all,    /* [sub_n, QPF_MC_EQ_CAP] */
    uint32_t * __restrict__ meta_all       /* [sub_n, 20] (must be zeroed before launch) */
) {
    int sub_t = blockIdx.y;
    if (sub_t >= sub_n) return;
    int pos = sub_start_pos + sub_t;
    int num_comp = (pos + 1) >> 2;
    if (num_comp <= QW_QSA_BUDGET_BLOCKS) return;

    int tid = threadIdx.x; /* 0..255 */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ uint32_t s_warp_sum[8];
    __shared__ uint32_t s_win_bin;
    __shared__ uint32_t s_sub_hist[16];
    __shared__ uint32_t s_local_strict[QW_QSA_BUDGET_BLOCKS];
    __shared__ uint32_t s_ls_cnt;
    __shared__ int32_t  s_eq_blk[256];
    __shared__ uint16_t s_eq_key[256];
    __shared__ uint32_t s_eq_cnt;

    /* Parallel descending 2048-bin prefix sum across 8 warps (256 bins per warp, bin 0 derived analytically). */
    const uint32_t *h11 = hist_batch + (size_t)sub_t * 2048u;
    uint32_t wsum = 0u;
    int base_bin = 2047 - warp * 256;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int b = base_bin - k * 32 - lane;
        wsum += (b > 0) ? h11[b] : 0u;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
    if (lane == 0) s_warp_sum[warp] = wsum;
    if (tid < 16) s_sub_hist[tid] = 0u;
    if (tid == 0) s_ls_cnt = 0u;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t win = 0u;
        int target_w = -1;
        for (int w = 0; w < 8; w++) {
            if (acc + s_warp_sum[w] >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                target_w = w;
                break;
            }
            acc += s_warp_sum[w];
        }
        if (target_w >= 0) {
            int start_b = 2047 - target_w * 256;
            int end_b = start_b - 255;
            if (end_b < 1) end_b = 1;
            for (int b = start_b; b >= end_b; b--) {
                uint32_t c = h11[b];
                if (acc + c >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                    win = (uint32_t)b;
                    break;
                }
                acc += c;
            }
        }
        s_win_bin = win;
        s_eq_cnt = 0u;
        if (blockIdx.x == 0) {
            uint32_t *meta = meta_all + (size_t)sub_t * QPF_MC_META_STRIDE;
            meta[2] = win;
            meta[3] = (uint32_t)(QW_QSA_BUDGET_BLOCKS - (int)acc);
        }
    }
    __syncthreads();

    uint32_t win_bin = s_win_bin;
    uint32_t win_k_lo = win_bin << 4;
    uint32_t win_k_hi = win_k_lo + 16u;
    const uint16_t *sc = scores_u16 + (size_t)sub_t * (size_t)score_stride_u16;
    const uint4 *sc_v = (const uint4 *)sc;
    int32_t *eq_blk = eq_blk_all + (size_t)sub_t * QPF_MC_EQ_CAP;
    uint16_t *eq_key = eq_key_all + (size_t)sub_t * QPF_MC_EQ_CAP;
    uint32_t *meta = meta_all + (size_t)sub_t * QPF_MC_META_STRIDE;

    auto record_hit = [&](uint32_t k, int blk) {
        if (k >= win_k_hi) {
            uint32_t s = atomicAdd(&s_ls_cnt, 1u);
            if (s < (uint32_t)QW_QSA_BUDGET_BLOCKS) s_local_strict[s] = (uint32_t)blk;
        } else {
            atomicAdd(&s_sub_hist[k & 15u], 1u);
            uint32_t es = atomicAdd(&s_eq_cnt, 1u);
            if (es < 256u) {
                s_eq_blk[es] = blk;
                s_eq_key[es] = (uint16_t)k;
            } else {
                uint32_t ges = atomicAdd(&meta[1], 1u);
                if (ges < (uint32_t)QPF_MC_EQ_CAP) {
                    eq_blk[ges] = blk;
                    eq_key[ges] = (uint16_t)k;
                }
            }
        }
    };

    auto scan_vec = [&](uint4 v, int base_b) {
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            uint32_t k0 = w[q] & 0xFFFFu;
            if (k0 >= win_k_lo) record_hit(k0, base_b + q * 2);
            uint32_t k1 = w[q] >> 16;
            if (k1 >= win_k_lo) record_hit(k1, base_b + q * 2 + 1);
        }
    };

    int num_vec = num_comp >> 3;
    int gid = blockIdx.x * 256 + tid;
    int gstride = gridDim.x * 256;
    int iv = gid;
    for (; iv + gstride < num_vec; iv += gstride * 2) {
        uint4 v0 = __ldcs(sc_v + iv);
        uint4 v1 = __ldcs(sc_v + iv + gstride);
        scan_vec(v0, iv << 3);
        scan_vec(v1, (iv + gstride) << 3);
    }
    if (iv < num_vec) {
        scan_vec(__ldcs(sc_v + iv), iv << 3);
    }
    if (blockIdx.x == 0) {
        int b = (num_vec << 3) + tid;
        if (b < num_comp) {
            uint32_t k = (uint32_t)sc[b];
            if (k >= win_k_lo) record_hit(k, b);
        }
    }
    __syncthreads();

    /* Flush local strict winners, buffered win_bin hits, & sub-histogram to global meta once per CTA. */
    __shared__ uint32_t s_gbase;
    __shared__ uint32_t s_eq_gbase;
    if (tid == 0) {
        uint32_t lc = s_ls_cnt;
        if (lc > (uint32_t)QW_QSA_BUDGET_BLOCKS) lc = (uint32_t)QW_QSA_BUDGET_BLOCKS;
        s_gbase = (lc > 0u) ? atomicAdd(&meta[0], lc) : 0u;
        uint32_t ec = s_eq_cnt;
        if (ec > 256u) ec = 256u;
        s_eq_gbase = (ec > 0u) ? atomicAdd(&meta[1], ec) : 0u;
    }
    if (tid < 16) {
        uint32_t c = s_sub_hist[tid];
        if (c > 0u) atomicAdd(&meta[4 + tid], c);
    }
    __syncthreads();

    uint32_t lc = s_ls_cnt;
    if (lc > (uint32_t)QW_QSA_BUDGET_BLOCKS) lc = (uint32_t)QW_QSA_BUDGET_BLOCKS;
    int32_t *strict_dst = strict_blk_all + (size_t)sub_t * QW_QSA_BUDGET_BLOCKS;
    for (uint32_t i = (uint32_t)tid; i < lc; i += 256u) {
        uint32_t dst_i = s_gbase + i;
        if (dst_i < (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_dst[dst_i] = (int32_t)s_local_strict[i];
    }
    uint32_t ec = s_eq_cnt;
    if (ec > 256u) ec = 256u;
    if ((uint32_t)tid < ec) {
        uint32_t dst_i = s_eq_gbase + (uint32_t)tid;
        if (dst_i < (uint32_t)QPF_MC_EQ_CAP) {
            eq_blk[dst_i] = s_eq_blk[tid];
            eq_key[dst_i] = s_eq_key[tid];
        }
    }
}

__global__ void qpf_idx_select_fin_u16_kernel(
    const uint16_t * __restrict__ scores_u16,
    uint32_t * __restrict__ hist_batch,
    const int32_t * __restrict__ strict_blk_all,
    const int32_t * __restrict__ eq_blk_all,
    const uint16_t * __restrict__ eq_key_all,
    uint32_t * __restrict__ meta_all,
    const int32_t * __restrict__ d_blk_table,
    int sub_start_pos,
    int sub_n,
    int score_stride_u16,
    int32_t * __restrict__ topk_out
) {
    int sub_t = blockIdx.x;
    if (sub_t >= sub_n) return;
    int tid = threadIdx.x;
    int pos = sub_start_pos + sub_t;
    int num_comp = (pos + 1) >> 2;
    int32_t *out = topk_out + (size_t)sub_t * (size_t)QW_QSA_TOPK_LEN;

    if (num_comp <= QW_QSA_BUDGET_BLOCKS) {
        for (int s = tid; s < 2048; s += 256) {
            int lb = s >> 2;
            if (lb < num_comp) {
                int pb = (d_blk_table != NULL) ? d_blk_table[lb] : lb;
                out[s] = pb * 4 + (s & 3);
            } else {
                out[s] = -1;
            }
        }
        if (tid < 3) {
            int tp = num_comp * 4 + tid;
            if (tp <= pos) {
                int pb_tail = (d_blk_table != NULL) ? d_blk_table[num_comp] : num_comp;
                out[2048 + tid] = pb_tail * 4 + tid;
            } else {
                out[2048 + tid] = -1;
            }
        }
        return;
    }

    /* Clear hist_batch slice for next sub-batch. */
    uint32_t *h11 = hist_batch + (size_t)sub_t * 2048u;
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) h11[i] = 0u;

    __shared__ int32_t s_blocks[QW_QSA_BUDGET_BLOCKS];
    __shared__ int32_t s_tie_blk[QPF_EQ_SMEM_CAP];
    __shared__ uint32_t s_thresh;
    __shared__ int s_out_cnt;
    __shared__ uint32_t s_tie_cnt;
    __shared__ int s_warp_cnt[8];
    __shared__ int s_warp_off[8];

    uint32_t *meta = meta_all + (size_t)sub_t * QPF_MC_META_STRIDE;
    const int32_t *strict_src = strict_blk_all + (size_t)sub_t * QW_QSA_BUDGET_BLOCKS;
    const int32_t *eq_blk = eq_blk_all + (size_t)sub_t * QPF_MC_EQ_CAP;
    const uint16_t *eq_key = eq_key_all + (size_t)sub_t * QPF_MC_EQ_CAP;

    int init_out = (int)meta[0];
    if (init_out > QW_QSA_BUDGET_BLOCKS) init_out = QW_QSA_BUDGET_BLOCKS;
    for (int i = tid; i < init_out; i += 256) s_blocks[i] = strict_src[i];

    uint32_t eq_wr = meta[1];
    uint32_t win_bin = meta[2];
    int rem = (int)meta[3];

    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t win_sub = 0u;
        for (int sb = 15; sb >= 0; sb--) {
            uint32_t c = meta[4 + sb];
            if (acc + c >= (uint32_t)rem) {
                win_sub = (uint32_t)sb;
                break;
            }
            acc += c;
        }
        s_thresh = (win_bin << 4) | win_sub;
        s_out_cnt = init_out;
        s_tie_cnt = 0u;
    }
    __syncthreads();

    uint32_t thresh = s_thresh;
    int use_compact = (eq_wr <= (uint32_t)QPF_MC_EQ_CAP);

    if (use_compact) {
        for (uint32_t i = (uint32_t)tid; i < eq_wr; i += 256u) {
            uint32_t k = (uint32_t)eq_key[i];
            if (k > thresh) {
                int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = eq_blk[i];
            } else if (k == thresh) {
                uint32_t ts = atomicAdd(&s_tie_cnt, 1u);
                if (ts < (uint32_t)QPF_EQ_SMEM_CAP) s_tie_blk[ts] = eq_blk[i];
            }
        }
        __syncthreads();
        int need = QW_QSA_BUDGET_BLOCKS - s_out_cnt;
        if (need > 0 && s_tie_cnt <= (uint32_t)QPF_EQ_SMEM_CAP) {
            uint32_t n_tie = s_tie_cnt;
            uint32_t p2 = 1u;
            while (p2 < n_tie) p2 <<= 1;
            for (uint32_t i = n_tie + (uint32_t)tid; i < p2; i += 256u) s_tie_blk[i] = 0x7FFFFFFF;
            __syncthreads();
            for (uint32_t k = 2u; k <= p2; k <<= 1) {
                for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                    for (uint32_t idx = (uint32_t)tid; idx < p2; idx += 256u) {
                        uint32_t ixj = idx ^ j;
                        if (ixj > idx) {
                            int32_t a = s_tie_blk[idx];
                            int32_t b = s_tie_blk[ixj];
                            int asc = ((idx & k) == 0u);
                            if ((a > b) == asc) {
                                s_tie_blk[idx] = b;
                                s_tie_blk[ixj] = a;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
            int base_slot = s_out_cnt;
            for (int i = tid; i < need && (uint32_t)i < n_tie; i += 256) {
                s_blocks[base_slot + i] = s_tie_blk[i];
            }
            __syncthreads();
            if (tid == 0) {
                int add = ((uint32_t)need < n_tie) ? need : (int)n_tie;
                s_out_cnt = base_slot + add;
            }
            __syncthreads();
        } else if (need > 0) {
            /* Deterministic lowest-ID fallback over scores_u16 if ties exceeded 4096. */
            const uint16_t *sc = scores_u16 + (size_t)sub_t * (size_t)score_stride_u16;
            int warp = tid >> 5;
            int lane = tid & 31;
            for (int base = 0; base < num_comp && s_out_cnt < QW_QSA_BUDGET_BLOCKS; base += 256) {
                int b = base + tid;
                int hit = (b < num_comp && (uint32_t)sc[b] == thresh) ? 1 : 0;
                if (!__syncthreads_or(hit)) continue;
                uint32_t wmask = __ballot_sync(0xFFFFFFFFu, hit);
                if (lane == 0) s_warp_cnt[warp] = __popc(wmask);
                __syncthreads();
                if (tid == 0) {
                    int acc = 0;
                    for (int w = 0; w < 8; w++) { s_warp_off[w] = acc; acc += s_warp_cnt[w]; }
                }
                __syncthreads();
                int cur = s_out_cnt;
                if (hit) {
                    int rank = s_warp_off[warp] + __popc(wmask & ((1u << lane) - 1u));
                    if (cur + rank < QW_QSA_BUDGET_BLOCKS) s_blocks[cur + rank] = b;
                }
                __syncthreads();
                if (tid == 0) {
                    int total = s_warp_off[7] + s_warp_cnt[7];
                    int next = cur + total;
                    s_out_cnt = (next < QW_QSA_BUDGET_BLOCKS) ? next : QW_QSA_BUDGET_BLOCKS;
                }
                __syncthreads();
            }
        }
    } else {
        /* Overflow fallback (> 16,384 blocks in win_bin): vectorized scan for > thresh + tie-break. */
        const uint16_t *sc = scores_u16 + (size_t)sub_t * (size_t)score_stride_u16;
        const uint4 *sc_v = (const uint4 *)sc;
        int num_vec = num_comp >> 3;
        for (int iv = tid; iv < num_vec; iv += 256) {
            uint4 v = __ldcs(sc_v + iv);
            uint32_t w[4] = {v.x, v.y, v.z, v.w};
            int base_b = iv << 3;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t k0 = w[q] & 0xFFFFu;
                if ((k0 >> 4) == win_bin && k0 > thresh) {
                    int slot = atomicAdd(&s_out_cnt, 1);
                    if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2;
                }
                uint32_t k1 = w[q] >> 16;
                if ((k1 >> 4) == win_bin && k1 > thresh) {
                    int slot = atomicAdd(&s_out_cnt, 1);
                    if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2 + 1;
                }
            }
        }
        int tb = (num_vec << 3) + tid;
        if (tb < num_comp) {
            uint32_t k = (uint32_t)sc[tb];
            if ((k >> 4) == win_bin && k > thresh) {
                int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = tb;
            }
        }
        __syncthreads();
        int warp = tid >> 5;
        int lane = tid & 31;
        for (int base = 0; base < num_comp && s_out_cnt < QW_QSA_BUDGET_BLOCKS; base += 256) {
            int b = base + tid;
            int hit = (b < num_comp && (uint32_t)sc[b] == thresh) ? 1 : 0;
            if (!__syncthreads_or(hit)) continue;
            uint32_t wmask = __ballot_sync(0xFFFFFFFFu, hit);
            if (lane == 0) s_warp_cnt[warp] = __popc(wmask);
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int w = 0; w < 8; w++) { s_warp_off[w] = acc; acc += s_warp_cnt[w]; }
            }
            __syncthreads();
            int cur = s_out_cnt;
            if (hit) {
                int rank = s_warp_off[warp] + __popc(wmask & ((1u << lane) - 1u));
                if (cur + rank < QW_QSA_BUDGET_BLOCKS) s_blocks[cur + rank] = b;
            }
            __syncthreads();
            if (tid == 0) {
                int total = s_warp_off[7] + s_warp_cnt[7];
                int next = cur + total;
                s_out_cnt = (next < QW_QSA_BUDGET_BLOCKS) ? next : QW_QSA_BUDGET_BLOCKS;
            }
            __syncthreads();
        }
    }

    /* Bitonic sort of s_blocks[512] ascending and expand to 2048 tokens + 3 tail tokens. */
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int idx = tid; idx < 512; idx += 256) {
                int ixj = idx ^ j;
                if (ixj > idx) {
                    int32_t a = s_blocks[idx];
                    int32_t b = s_blocks[ixj];
                    int asc = ((idx & k) == 0);
                    if ((a > b) == asc) {
                        s_blocks[idx] = b;
                        s_blocks[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < 512; i += 256) {
        int32_t lb = s_blocks[i];
        int32_t pb = (d_blk_table != NULL) ? d_blk_table[lb] : lb;
        int32_t base_t = pb * 4;
        out[i * 4 + 0] = base_t + 0;
        out[i * 4 + 1] = base_t + 1;
        out[i * 4 + 2] = base_t + 2;
        out[i * 4 + 3] = base_t + 3;
    }
    if (tid < 3) {
        int tp = num_comp * 4 + tid;
        if (tp <= pos) {
            int32_t pb_tail = (d_blk_table != NULL) ? d_blk_table[num_comp] : num_comp;
            out[2048 + tid] = pb_tail * 4 + tid;
        } else {
            out[2048 + tid] = -1;
        }
    }
}

/* Stage 2b: Single-pass vectorized uint4 exact top-512 selection on 16-bit ordered keys! */
__global__ void qpf_idx_select_batch_u16_kernel(
    const uint16_t * __restrict__ scores_u16,
    uint32_t * __restrict__ hist_batch,
    const int32_t * __restrict__ d_blk_table,
    int sub_start_pos,
    int sub_n,
    int score_stride_u16,
    int32_t * __restrict__ topk_out
) {
    int sub_t = blockIdx.x;
    if (sub_t >= sub_n) return;
    int tid = threadIdx.x; /* 0..255 */

    int pos = sub_start_pos + sub_t;
    int num_comp = (pos + 1) >> 2;
    int32_t *out = topk_out + (size_t)sub_t * (size_t)QW_QSA_TOPK_LEN;

    if (num_comp <= QW_QSA_BUDGET_BLOCKS) {
        for (int s = tid; s < 2048; s += 256) {
            int lb = s >> 2;
            if (lb < num_comp) {
                int pb = (d_blk_table != NULL) ? d_blk_table[lb] : lb;
                out[s] = pb * 4 + (s & 3);
            } else {
                out[s] = -1;
            }
        }
        if (tid < 3) {
            int tp = num_comp * 4 + tid;
            if (tp <= pos) {
                int pb_tail = (d_blk_table != NULL) ? d_blk_table[num_comp] : num_comp;
                out[2048 + tid] = pb_tail * 4 + tid;
            } else {
                out[2048 + tid] = -1;
            }
        }
        return;
    }

    __shared__ int32_t s_blocks[QW_QSA_BUDGET_BLOCKS];
    __shared__ int32_t s_eq_blk[QPF_EQ_SMEM_CAP];   /* 16 KB */
    __shared__ uint16_t s_eq_key[QPF_EQ_SMEM_CAP];  /*  8 KB */
    __shared__ int32_t s_tie_blk[QPF_EQ_SMEM_CAP];  /* 16 KB (in-smem deterministic lowest-ID tie sort) */
    __shared__ uint32_t s_sub_hist[16];
    __shared__ uint32_t s_win_bin;
    __shared__ uint32_t s_win_cnt;
    __shared__ uint32_t s_eq_wr;
    __shared__ uint32_t s_tie_cnt;
    __shared__ uint32_t s_thresh;
    __shared__ int s_rem;
    __shared__ int s_out_cnt;
    __shared__ int s_warp_cnt[8];
    __shared__ int s_warp_off[8];

    uint32_t *h11 = hist_batch + (size_t)sub_t * 2048u;
    __shared__ uint32_t s_wsum[8];
    {
        int warp = tid >> 5;
        int lane = tid & 31;
        uint32_t wsum = 0u;
        int base_bin = 2047 - warp * 256;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int b = base_bin - k * 32 - lane;
            wsum += (b > 0) ? h11[b] : 0u;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
        if (lane == 0) s_wsum[warp] = wsum;
    }
    if (tid < 16) s_sub_hist[tid] = 0u;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t win = 0u;
        uint32_t wcnt = 0u;
        int target_w = -1;
        for (int w = 0; w < 8; w++) {
            if (acc + s_wsum[w] >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                target_w = w;
                break;
            }
            acc += s_wsum[w];
        }
        if (target_w >= 0) {
            int start_b = 2047 - target_w * 256;
            int end_b = start_b - 255;
            if (end_b < 1) end_b = 1;
            for (int bin = start_b; bin >= end_b; bin--) {
                uint32_t c = h11[bin];
                if (acc + c >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                    win = (uint32_t)bin;
                    wcnt = c;
                    break;
                }
                acc += c;
            }
        } else {
            win = 0u;
            wcnt = (uint32_t)num_comp - acc;
        }
        s_win_bin = win;
        s_win_cnt = wcnt;
        s_rem = QW_QSA_BUDGET_BLOCKS - (int)acc;
        s_out_cnt = 0;
        s_eq_wr = 0u;
        s_tie_cnt = 0u;
    }
    __syncthreads();

    /* Clear hist_batch slice for next sub-batch. */
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) h11[i] = 0u;

    const uint16_t *sc = scores_u16 + (size_t)sub_t * (size_t)score_stride_u16;
    const uint4 *sc_v = (const uint4 *)sc;
    uint32_t win_bin = s_win_bin;
    int use_compact = (s_win_cnt <= (uint32_t)QPF_EQ_SMEM_CAP);

    /* Single vectorized uint4 scan: collect strict winners (> win_bin), build 16-bin sub-hist, and compact win_bin. */
    int num_vec = num_comp >> 3;
    for (int iv = tid; iv < num_vec; iv += 256) {
        uint4 v = __ldcs(sc_v + iv);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base_b = iv << 3;
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            uint32_t k0 = w[q] & 0xFFFFu;
            uint32_t b0 = k0 >> 4;
            if (b0 > win_bin) {
                int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2;
            } else if (b0 == win_bin) {
                atomicAdd(&s_sub_hist[k0 & 15u], 1u);
                if (use_compact) {
                    uint32_t es = atomicAdd(&s_eq_wr, 1u);
                    if (es < (uint32_t)QPF_EQ_SMEM_CAP) {
                        s_eq_blk[es] = base_b + q * 2;
                        s_eq_key[es] = (uint16_t)k0;
                    }
                }
            }
            uint32_t k1 = w[q] >> 16;
            uint32_t b1 = k1 >> 4;
            if (b1 > win_bin) {
                int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2 + 1;
            } else if (b1 == win_bin) {
                atomicAdd(&s_sub_hist[k1 & 15u], 1u);
                if (use_compact) {
                    uint32_t es = atomicAdd(&s_eq_wr, 1u);
                    if (es < (uint32_t)QPF_EQ_SMEM_CAP) {
                        s_eq_blk[es] = base_b + q * 2 + 1;
                        s_eq_key[es] = (uint16_t)k1;
                    }
                }
            }
        }
    }
    if (tid < 8) {
        int b = (num_vec << 3) + tid;
        if (b < num_comp) {
            uint32_t k = sc[b];
            uint32_t bin = k >> 4;
            if (bin > win_bin) {
                int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
            } else if (bin == win_bin) {
                atomicAdd(&s_sub_hist[k & 15u], 1u);
                if (use_compact) {
                    uint32_t es = atomicAdd(&s_eq_wr, 1u);
                    if (es < (uint32_t)QPF_EQ_SMEM_CAP) {
                        s_eq_blk[es] = b;
                        s_eq_key[es] = (uint16_t)k;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (s_out_cnt > QW_QSA_BUDGET_BLOCKS) s_out_cnt = QW_QSA_BUDGET_BLOCKS;
        s_rem = QW_QSA_BUDGET_BLOCKS - s_out_cnt;
        uint32_t acc = 0u;
        uint32_t sub_win = 0u;
        for (int sb = 15; sb >= 0; sb--) {
            uint32_t c = s_sub_hist[sb];
            if (acc + c >= (uint32_t)s_rem) {
                sub_win = (uint32_t)sb;
                break;
            }
            acc += c;
        }
        s_thresh = (win_bin << 4) | sub_win;
    }
    __syncthreads();

    if (s_rem > 0) {
        uint32_t thresh = s_thresh;
        int eq_n = (int)s_eq_wr;
        if (eq_n > QPF_EQ_SMEM_CAP) use_compact = 0;

        if (use_compact) {
            /* Zero extra global scans: resolve BOTH (> thresh) AND deterministic lowest-ID (== thresh) in smem! */
            for (int i = tid; i < eq_n; i += 256) {
                uint32_t k = s_eq_key[i];
                if (k > thresh) {
                    int slot = atomicAdd(&s_out_cnt, 1);
                    if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = s_eq_blk[i];
                } else if (k == thresh) {
                    uint32_t ts = atomicAdd(&s_tie_cnt, 1u);
                    if (ts < (uint32_t)QPF_EQ_SMEM_CAP) s_tie_blk[ts] = s_eq_blk[i];
                }
            }
            __syncthreads();

            int need = QW_QSA_BUDGET_BLOCKS - s_out_cnt;
            int tn = (int)s_tie_cnt;
            if (tn > QPF_EQ_SMEM_CAP) tn = QPF_EQ_SMEM_CAP;
            if (need > 0 && tn > 0) {
                if (tn > need) {
                    /* Pad to power-of-2 <= QPF_EQ_SMEM_CAP and bitonic-sort ascending for lowest-ID ties. */
                    int p2 = 1;
                    while (p2 < tn) p2 <<= 1;
                    for (int i = tn + tid; i < p2; i += 256) s_tie_blk[i] = 0x7FFFFFFF;
                    __syncthreads();
                    int half = p2 >> 1;
                    for (int k = 2; k <= p2; k <<= 1) {
                        for (int j = k >> 1; j > 0; j >>= 1) {
                            for (int idx = tid; idx < half; idx += 256) {
                                int i = ((idx & ~(j - 1)) << 1) | (idx & (j - 1));
                                int ixj = i | j;
                                int32_t a = s_tie_blk[i];
                                int32_t b = s_tie_blk[ixj];
                                int asc = ((i & k) == 0);
                                if ((asc && a > b) || (!asc && a < b)) {
                                    s_tie_blk[i] = b;
                                    s_tie_blk[ixj] = a;
                                }
                            }
                            __syncthreads();
                        }
                    }
                }
                int base_out = s_out_cnt;
                int take = (tn < need) ? tn : need;
                for (int i = tid; i < take; i += 256) {
                    s_blocks[base_out + i] = s_tie_blk[i];
                }
                __syncthreads();
            }
        } else {
            /* Fallback when s_win_cnt > 4096: 1 vectorized scan for (> thresh), then early-exit tie scan. */
            for (int iv = tid; iv < num_vec; iv += 256) {
                uint4 v = __ldcs(sc_v + iv);
                uint32_t w[4] = {v.x, v.y, v.z, v.w};
                int base_b = iv << 3;
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t k0 = w[q] & 0xFFFFu;
                    if ((k0 >> 4) == win_bin && k0 > thresh) {
                        int slot = atomicAdd(&s_out_cnt, 1);
                        if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2;
                    }
                    uint32_t k1 = w[q] >> 16;
                    if ((k1 >> 4) == win_bin && k1 > thresh) {
                        int slot = atomicAdd(&s_out_cnt, 1);
                        if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2 + 1;
                    }
                }
            }
            if (tid < 8) {
                int b = (num_vec << 3) + tid;
                if (b < num_comp) {
                    uint32_t k = sc[b];
                    if ((k >> 4) == win_bin && k > thresh) {
                        int slot = atomicAdd(&s_out_cnt, 1);
                        if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
                    }
                }
            }
            __syncthreads();

            if (s_out_cnt < QW_QSA_BUDGET_BLOCKS) {
                int lane = tid & 31;
                int warp = tid >> 5;
                for (int base = 0; base < num_comp && s_out_cnt < QW_QSA_BUDGET_BLOCKS; base += 256) {
                    int b = base + tid;
                    int hit = (b < num_comp) && ((uint32_t)sc[b] == thresh);
                    if (!__syncthreads_or(hit)) continue;
                    uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
                    int wcnt = __popc(mask);
                    if (lane == 0) s_warp_cnt[warp] = wcnt;
                    __syncthreads();
                    if (tid == 0) {
                        int off = s_out_cnt;
                        for (int w = 0; w < 8; w++) {
                            s_warp_off[w] = off;
                            off += s_warp_cnt[w];
                        }
                        s_out_cnt = (off < QW_QSA_BUDGET_BLOCKS) ? off : QW_QSA_BUDGET_BLOCKS;
                    }
                    __syncthreads();
                    if (hit) {
                        int rank = __popc(mask & ((1u << lane) - 1u));
                        int slot = s_warp_off[warp] + rank;
                        if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
                    }
                    __syncthreads();
                }
            }
        }
    }

    /* Bitonic sort 512 selected block IDs ascending. */
    for (int k = 2; k <= QW_QSA_BUDGET_BLOCKS; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            int ixj = i | j;
            int32_t a = s_blocks[i];
            int32_t b = s_blocks[ixj];
            int asc = ((i & k) == 0);
            if ((asc && a > b) || (!asc && a < b)) {
                s_blocks[i] = b;
                s_blocks[ixj] = a;
            }
            __syncthreads();
        }
    }

    if (d_blk_table != NULL) {
        for (int i = tid; i < QW_QSA_BUDGET_BLOCKS; i += 256) {
            s_blocks[i] = d_blk_table[s_blocks[i]];
        }
        __syncthreads();
    }
    for (int s = tid; s < 2048; s += 256) {
        out[s] = s_blocks[s >> 2] * 4 + (s & 3);
    }
    if (tid < 3) {
        int tp = num_comp * 4 + tid;
        if (tp <= pos) {
            int32_t pb_tail = (d_blk_table != NULL) ? d_blk_table[num_comp] : num_comp;
            out[2048 + tid] = pb_tail * 4 + tid;
        } else {
            out[2048 + tid] = -1;
        }
    }
}

/*
 * Stage 13 single-launch fused 11-bit histogram + exact top-512 selector (for max_comp <= 8192):
 *   - Runs across ALL dynamic sub_n tokens (up to full T=1024 CTAs!) in ONE kernel launch!
 *   - Uses L1-cached __ldg reads over compact scores_u16 (1.5-16 KB/CTA) + 8-warp smem prefix sum
 *     + zero-contention win_bin==0 fast path; 30.9 KB smem -> 3 CTAs/SM = 24 warps/SM on sm_86.
 */
__global__ void __launch_bounds__(256, 3) qpf_idx_select_fused_u16_kernel(
    const uint16_t * __restrict__ scores_u16,
    const int32_t * __restrict__ d_blk_table,
    int sub_start_pos,
    int sub_n,
    int score_stride_u16,
    int32_t * __restrict__ topk_out
) {
    int sub_t = blockIdx.x;
    if (sub_t >= sub_n) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int pos = sub_start_pos + sub_t;
    int num_comp = (pos + 1) >> 2;
    int32_t *out = topk_out + (size_t)sub_t * (size_t)QW_QSA_TOPK_LEN;

    if (num_comp <= QW_QSA_BUDGET_BLOCKS) {
        for (int s = tid; s < 2048; s += 256) {
            int lb = s >> 2;
            if (lb < num_comp) {
                int pb = (d_blk_table != NULL) ? d_blk_table[lb] : lb;
                out[s] = pb * 4 + (s & 3);
            } else {
                out[s] = -1;
            }
        }
        if (tid < 3) {
            int tp = num_comp * 4 + tid;
            if (tp <= pos) {
                int pb_tail = (d_blk_table != NULL) ? d_blk_table[num_comp] : num_comp;
                out[2048 + tid] = pb_tail * 4 + tid;
            } else {
                out[2048 + tid] = -1;
            }
        }
        return;
    }

    __shared__ uint32_t s_hist[2048];                  /*  8 KB */
    __shared__ int32_t s_blocks[QW_QSA_BUDGET_BLOCKS]; /*  2 KB */
    __shared__ int32_t s_eq_blk[QPF_FUSED_EQ_CAP];     /*  8 KB */
    __shared__ uint16_t s_eq_key[QPF_FUSED_EQ_CAP];    /*  4 KB */
    __shared__ int32_t s_tie_blk[QPF_FUSED_EQ_CAP];    /*  8 KB */
    __shared__ uint32_t s_sub_hist[16];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_win_bin;
    __shared__ uint32_t s_win_cnt;
    __shared__ uint32_t s_eq_wr;
    __shared__ uint32_t s_tie_cnt;
    __shared__ uint32_t s_thresh;
    __shared__ int s_rem;
    __shared__ int s_out_cnt;
    __shared__ int s_warp_cnt[8];
    __shared__ int s_warp_off[8];

    #pragma unroll
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    if (tid < 16) s_sub_hist[tid] = 0u;
    __syncthreads();

    const uint16_t *sc = scores_u16 + (size_t)sub_t * (size_t)score_stride_u16;
    const uint4 *sc_v = (const uint4 *)sc;
    int num_vec = num_comp >> 3;

    /* Pass 1: Build 11-bit histogram in smem (L1-cached __ldg keeps sc hot for Pass 2!). */
    for (int iv = tid; iv < num_vec; iv += 256) {
        uint4 v = __ldg(sc_v + iv);
        uint32_t b0 = (v.x & 0xFFFFu) >> 4;
        uint32_t b1 = (v.x >> 20) & 0x7FFu;
        uint32_t b2 = (v.y & 0xFFFFu) >> 4;
        uint32_t b3 = (v.y >> 20) & 0x7FFu;
        uint32_t b4 = (v.z & 0xFFFFu) >> 4;
        uint32_t b5 = (v.z >> 20) & 0x7FFu;
        uint32_t b6 = (v.w & 0xFFFFu) >> 4;
        uint32_t b7 = (v.w >> 20) & 0x7FFu;
        if (b0) atomicAdd(&s_hist[b0], 1u);
        if (b1) atomicAdd(&s_hist[b1], 1u);
        if (b2) atomicAdd(&s_hist[b2], 1u);
        if (b3) atomicAdd(&s_hist[b3], 1u);
        if (b4) atomicAdd(&s_hist[b4], 1u);
        if (b5) atomicAdd(&s_hist[b5], 1u);
        if (b6) atomicAdd(&s_hist[b6], 1u);
        if (b7) atomicAdd(&s_hist[b7], 1u);
    }
    if (tid < 8) {
        int b = (num_vec << 3) + tid;
        if (b < num_comp) {
            uint32_t bn = (uint32_t)__ldg(sc + b) >> 4;
            if (bn) atomicAdd(&s_hist[bn], 1u);
        }
    }
    __syncthreads();

    /* 8-warp parallel descending prefix sum over s_hist[2047..1] in smem. */
    uint32_t wsum = 0u;
    int base_bin = 2047 - warp * 256;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int b = base_bin - k * 32 - lane;
        wsum += (b > 0) ? s_hist[b] : 0u;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
    if (lane == 0) s_wsum[warp] = wsum;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t win = 0u;
        uint32_t wcnt = 0u;
        int target_w = -1;
        for (int w = 0; w < 8; w++) {
            if (acc + s_wsum[w] >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                target_w = w;
                break;
            }
            acc += s_wsum[w];
        }
        if (target_w >= 0) {
            int start_b = 2047 - target_w * 256;
            int end_b = start_b - 255;
            if (end_b < 1) end_b = 1;
            for (int bin = start_b; bin >= end_b; bin--) {
                uint32_t c = s_hist[bin];
                if (acc + c >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                    win = (uint32_t)bin;
                    wcnt = c;
                    break;
                }
                acc += c;
            }
        } else {
            win = 0u;
            wcnt = (uint32_t)num_comp - acc;
        }
        s_win_bin = win;
        s_win_cnt = wcnt;
        s_rem = QW_QSA_BUDGET_BLOCKS - (int)acc;
        s_out_cnt = 0;
        s_eq_wr = 0u;
        s_tie_cnt = 0u;
    }
    __syncthreads();

    uint32_t win_bin = s_win_bin;
    int use_compact = (win_bin > 0u && s_win_cnt <= (uint32_t)QPF_FUSED_EQ_CAP);

    /* Pass 2: Collect strict winners (> win_bin), build 16-bin sub-hist (zero-contention for win_bin==0). */
    for (int iv = tid; iv < num_vec; iv += 256) {
        uint4 v = __ldg(sc_v + iv);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base_b = iv << 3;
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            uint32_t k0 = w[q] & 0xFFFFu;
            uint32_t b0 = k0 >> 4;
            if (b0 > win_bin) {
                int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2;
            } else if (b0 == win_bin) {
                if (win_bin > 0u || k0 > 0u) atomicAdd(&s_sub_hist[k0 & 15u], 1u);
                if (use_compact) {
                    uint32_t es = atomicAdd(&s_eq_wr, 1u);
                    if (es < (uint32_t)QPF_FUSED_EQ_CAP) {
                        s_eq_blk[es] = base_b + q * 2;
                        s_eq_key[es] = (uint16_t)k0;
                    }
                }
            }
            uint32_t k1 = w[q] >> 16;
            uint32_t b1 = k1 >> 4;
            if (b1 > win_bin) {
                int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2 + 1;
            } else if (b1 == win_bin) {
                if (win_bin > 0u || k1 > 0u) atomicAdd(&s_sub_hist[k1 & 15u], 1u);
                if (use_compact) {
                    uint32_t es = atomicAdd(&s_eq_wr, 1u);
                    if (es < (uint32_t)QPF_FUSED_EQ_CAP) {
                        s_eq_blk[es] = base_b + q * 2 + 1;
                        s_eq_key[es] = (uint16_t)k1;
                    }
                }
            }
        }
    }
    if (tid < 8) {
        int b = (num_vec << 3) + tid;
        if (b < num_comp) {
            uint32_t k = __ldg(sc + b);
            uint32_t bin = k >> 4;
            if (bin > win_bin) {
                int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
            } else if (bin == win_bin) {
                if (win_bin > 0u || k > 0u) atomicAdd(&s_sub_hist[k & 15u], 1u);
                if (use_compact) {
                    uint32_t es = atomicAdd(&s_eq_wr, 1u);
                    if (es < (uint32_t)QPF_FUSED_EQ_CAP) {
                        s_eq_blk[es] = b;
                        s_eq_key[es] = (uint16_t)k;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (s_out_cnt > QW_QSA_BUDGET_BLOCKS) s_out_cnt = QW_QSA_BUDGET_BLOCKS;
        s_rem = QW_QSA_BUDGET_BLOCKS - s_out_cnt;
        uint32_t acc = 0u;
        uint32_t sub_win = 0u;
        int min_sb = (win_bin == 0u) ? 1 : 0;
        for (int sb = 15; sb >= min_sb; sb--) {
            uint32_t c = s_sub_hist[sb];
            if (acc + c >= (uint32_t)s_rem) {
                sub_win = (uint32_t)sb;
                break;
            }
            acc += c;
        }
        s_thresh = (win_bin << 4) | sub_win;
    }
    __syncthreads();

    if (s_rem > 0) {
        uint32_t thresh = s_thresh;
        int eq_n = (int)s_eq_wr;
        if (eq_n > QPF_FUSED_EQ_CAP) use_compact = 0;

        if (use_compact) {
            for (int i = tid; i < eq_n; i += 256) {
                uint32_t k = s_eq_key[i];
                if (k > thresh) {
                    int slot = atomicAdd(&s_out_cnt, 1);
                    if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = s_eq_blk[i];
                } else if (k == thresh) {
                    uint32_t ts = atomicAdd(&s_tie_cnt, 1u);
                    if (ts < (uint32_t)QPF_FUSED_EQ_CAP) s_tie_blk[ts] = s_eq_blk[i];
                }
            }
            __syncthreads();

            int need = QW_QSA_BUDGET_BLOCKS - s_out_cnt;
            int tn = (int)s_tie_cnt;
            if (tn > QPF_FUSED_EQ_CAP) tn = QPF_FUSED_EQ_CAP;
            if (need > 0 && tn > 0) {
                if (tn > need) {
                    int p2 = 1;
                    while (p2 < tn) p2 <<= 1;
                    for (int i = tn + tid; i < p2; i += 256) s_tie_blk[i] = 0x7FFFFFFF;
                    __syncthreads();
                    int half = p2 >> 1;
                    for (int k = 2; k <= p2; k <<= 1) {
                        for (int j = k >> 1; j > 0; j >>= 1) {
                            for (int idx = tid; idx < half; idx += 256) {
                                int i = ((idx & ~(j - 1)) << 1) | (idx & (j - 1));
                                int ixj = i | j;
                                int32_t a = s_tie_blk[i];
                                int32_t b = s_tie_blk[ixj];
                                int asc = ((i & k) == 0);
                                if ((asc && a > b) || (!asc && a < b)) {
                                    s_tie_blk[i] = b;
                                    s_tie_blk[ixj] = a;
                                }
                            }
                            __syncthreads();
                        }
                    }
                }
                int base_out = s_out_cnt;
                int take = (tn < need) ? tn : need;
                for (int i = tid; i < take; i += 256) s_blocks[base_out + i] = s_tie_blk[i];
                __syncthreads();
            }
        } else {
            /* Non-compact (incl. win_bin==0): skip >thresh scan if no sub-bins above thresh exist! */
            int need_gt = (win_bin > 0u) ? ((thresh & 15u) < 15u) : 1;
            if (need_gt) {
                for (int iv = tid; iv < num_vec; iv += 256) {
                    uint4 v = __ldg(sc_v + iv);
                    uint32_t w[4] = {v.x, v.y, v.z, v.w};
                    int base_b = iv << 3;
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        uint32_t k0 = w[q] & 0xFFFFu;
                        if ((k0 >> 4) == win_bin && k0 > thresh) {
                            int slot = atomicAdd(&s_out_cnt, 1);
                            if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2;
                        }
                        uint32_t k1 = w[q] >> 16;
                        if ((k1 >> 4) == win_bin && k1 > thresh) {
                            int slot = atomicAdd(&s_out_cnt, 1);
                            if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2 + 1;
                        }
                    }
                }
                if (tid < 8) {
                    int b = (num_vec << 3) + tid;
                    if (b < num_comp) {
                        uint32_t k = __ldg(sc + b);
                        if ((k >> 4) == win_bin && k > thresh) {
                            int slot = atomicAdd(&s_out_cnt, 1);
                            if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
                        }
                    }
                }
                __syncthreads();
            }

            if (s_out_cnt < QW_QSA_BUDGET_BLOCKS) {
                for (int base = 0; base < num_comp && s_out_cnt < QW_QSA_BUDGET_BLOCKS; base += 256) {
                    int b = base + tid;
                    int hit = (b < num_comp) && ((uint32_t)__ldg(sc + b) == thresh);
                    if (!__syncthreads_or(hit)) continue;
                    uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
                    int wcnt = __popc(mask);
                    if (lane == 0) s_warp_cnt[warp] = wcnt;
                    __syncthreads();
                    if (tid == 0) {
                        int off = s_out_cnt;
                        for (int w = 0; w < 8; w++) {
                            s_warp_off[w] = off;
                            off += s_warp_cnt[w];
                        }
                        s_out_cnt = (off < QW_QSA_BUDGET_BLOCKS) ? off : QW_QSA_BUDGET_BLOCKS;
                    }
                    __syncthreads();
                    if (hit) {
                        int rank = __popc(mask & ((1u << lane) - 1u));
                        int slot = s_warp_off[warp] + rank;
                        if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
                    }
                    __syncthreads();
                }
            }
        }
    }

    /* Bitonic sort 512 selected logical block IDs ascending. */
    for (int k = 2; k <= QW_QSA_BUDGET_BLOCKS; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            int ixj = i | j;
            int32_t a = s_blocks[i];
            int32_t b = s_blocks[ixj];
            int asc = ((i & k) == 0);
            if ((asc && a > b) || (!asc && a < b)) {
                s_blocks[i] = b;
                s_blocks[ixj] = a;
            }
            __syncthreads();
        }
    }

    if (d_blk_table != NULL) {
        for (int i = tid; i < QW_QSA_BUDGET_BLOCKS; i += 256) {
            s_blocks[i] = d_blk_table[s_blocks[i]];
        }
        __syncthreads();
    }
    for (int s = tid; s < 2048; s += 256) {
        out[s] = s_blocks[s >> 2] * 4 + (s & 3);
    }
    if (tid < 3) {
        int tp = num_comp * 4 + tid;
        if (tp <= pos) {
            int32_t pb_tail = (d_blk_table != NULL) ? d_blk_table[num_comp] : num_comp;
            out[2048 + tid] = pb_tail * 4 + tid;
        } else {
            out[2048 + tid] = -1;
        }
    }
}

/* ======================= 3. PARALLEL Q / KV PREP ======================= */

__global__ void qpf_vram_slot_advance_kernel(
    int b_open_first,
    int num_open,
    int hot_blocks,
    int32_t * __restrict__ vram_slot
) {
    /* First evict old ring entries, then claim new slots (safe when num_open <= hot_blocks). */
    for (int i = threadIdx.x; i < num_open; i += blockDim.x) {
        int b = b_open_first + i;
        if (b >= hot_blocks) {
            vram_slot[b - hot_blocks] = -1;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < num_open; i += blockDim.x) {
        int b = b_open_first + i;
        vram_slot[b] = b % hot_blocks;
    }
}

__global__ void qpf_prep_qkv_chunk_i8_kernel(
    const uint16_t * __restrict__ qg,
    const uint16_t * __restrict__ k_raw,
    const uint16_t * __restrict__ v_raw,
    const uint16_t * __restrict__ q_norm,
    const uint16_t * __restrict__ k_norm,
    int start_pos,
    int rope_offset,
    const int32_t * __restrict__ d_pos3d,
    const int32_t * __restrict__ d_blk_table,
    int T,
    int hot_blocks,
    float eps,
    float rope_theta,
    uint16_t * __restrict__ q_out,
    uint16_t * __restrict__ gate_out,
    qw_kv_block_i8 * __restrict__ vram_kv,
    qw_kv_block_i8 * __restrict__ host_kv_dev,
    const int32_t * __restrict__ vram_slot
) {
    int bid = blockIdx.x; /* 0..15 = Q heads, 16..17 = KV heads */
    int t = blockIdx.y;
    int tid = threadIdx.x; /* 0..255 */
    if (t >= T) return;

    int pos = start_pos + t;
    int pt, ph, pw;
    if (d_pos3d != NULL) {
        pt = d_pos3d[(size_t)t * 3u + 0u];
        ph = d_pos3d[(size_t)t * 3u + 1u];
        pw = d_pos3d[(size_t)t * 3u + 2u];
    } else {
        pt = ph = pw = pos + rope_offset;
    }
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ float s_red[8];
    __shared__ uint16_t s_vec[256];
    __shared__ float s_rot[256];

    if (qg != NULL && bid < 16) {
        int h = bid;
        const uint16_t *qg_h = qg + (size_t)t * 8192u + (size_t)h * 512u;
        gate_out[(size_t)t * 4096u + (size_t)h * 256u + (size_t)tid] = qg_h[256u + (size_t)tid];

        float vf = qw_bf16_to_f32(qg_h[tid]);
        float wsum = warp_sum_f32(vf * vf);
        if (lane == 0) s_red[warp] = wsum;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_f32(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
        }
        __syncthreads();
        s_vec[tid] = qw_f32_to_bf16((vf * s_red[0]) * (1.0f + qw_bf16_to_f32(q_norm[tid])));
        __syncthreads();

        uint16_t *dst = q_out + (size_t)t * 4096u + (size_t)h * 256u;
        if (tid < 32) {
            int rpos = qpf_mrope_pick(tid, pt, ph, pw);
            qpf_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta,
                                     dst + tid, dst + tid + 32);
        } else if (tid >= 64) {
            dst[tid] = s_vec[tid];
        }
    } else {
        int kvh = (qg != NULL) ? (bid - 16) : bid; /* 0..1 */
        int b = pos >> 2;
        int off = pos & 3;
        int pb = (d_blk_table != NULL) ? d_blk_table[b] : b;
        int slot = vram_slot[pb];
        int write_vram = (vram_kv != NULL && slot >= 0 && slot < hot_blocks);

        /* V: per-(token, head) symmetric INT8 */
        float vf = qw_bf16_to_f32(v_raw[(size_t)t * 512u + (size_t)kvh * 256u + (size_t)tid]);
        float vm = warp_max_f32(fabsf(vf));
        if (lane == 0) s_red[warp] = vm;
        __syncthreads();
        if (warp == 0) {
            float gm = (lane < 8) ? s_red[lane] : 0.0f;
            gm = warp_max_f32(gm);
            if (lane == 0) {
                int ok = (gm >= 1e-35f && isfinite(gm));
                s_red[0] = ok ? (gm * (1.0f / 127.0f)) : 1.0f;
                s_red[1] = ok ? (127.0f / gm) : 0.0f;
            }
        }
        __syncthreads();
        int8_t vq = qpf_quant_scalar(vf, s_red[1]);
        if (write_vram) {
            vram_kv[slot].v[off][kvh][tid] = vq;
            if (tid == 0) vram_kv[slot].v_scale[off][kvh] = s_red[0];
        }
        if (host_kv_dev != NULL) {
            host_kv_dev[pb].v[off][kvh][tid] = vq;
            if (tid == 0) host_kv_dev[pb].v_scale[off][kvh] = s_red[0];
        }
        __syncthreads();

        /* K: k_norm + RoPE + per-(token, head) symmetric INT8 */
        float kf = qw_bf16_to_f32(k_raw[(size_t)t * 512u + (size_t)kvh * 256u + (size_t)tid]);
        float wsum = warp_sum_f32(kf * kf);
        if (lane == 0) s_red[warp] = wsum;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_f32(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
        }
        __syncthreads();
        s_vec[tid] = qw_f32_to_bf16((kf * s_red[0]) * (1.0f + qw_bf16_to_f32(k_norm[tid])));
        __syncthreads();

        if (tid < 32) {
            uint16_t r0, r1;
            int rpos = qpf_mrope_pick(tid, pt, ph, pw);
            qpf_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta, &r0, &r1);
            s_rot[tid] = qw_bf16_to_f32(r0);
            s_rot[tid + 32] = qw_bf16_to_f32(r1);
        } else if (tid >= 64) {
            s_rot[tid] = qw_bf16_to_f32(s_vec[tid]);
        }
        __syncthreads();

        float kv_f = s_rot[tid];
        float km = warp_max_f32(fabsf(kv_f));
        if (lane == 0) s_red[warp] = km;
        __syncthreads();
        if (warp == 0) {
            float gm = (lane < 8) ? s_red[lane] : 0.0f;
            gm = warp_max_f32(gm);
            if (lane == 0) {
                int ok = (gm >= 1e-35f && isfinite(gm));
                s_red[0] = ok ? (gm * (1.0f / 127.0f)) : 1.0f;
                s_red[1] = ok ? (127.0f / gm) : 0.0f;
            }
        }
        __syncthreads();
        int8_t kq = qpf_quant_scalar(kv_f, s_red[1]);
        if (write_vram) {
            vram_kv[slot].k[off][kvh][tid] = kq;
            if (tid == 0) vram_kv[slot].k_scale[off][kvh] = s_red[0];
        }
        if (host_kv_dev != NULL) {
            host_kv_dev[pb].k[off][kvh][tid] = kq;
            if (tid == 0) host_kv_dev[pb].k_scale[off][kvh] = s_red[0];
        }
    }
}

/* ======================= 4. DEDUPLICATED COLD-KV GATHER & TC SPARSE ATTENTION ======================= */

#define QPF_COLD_FETCH_FLAG 0x40000000
#define QPF_COLD_EVICT_THRESH 3072u

__device__ __forceinline__ uint32_t qpf_warp_sum_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__global__ void qpf_cold_dedup_mark_kernel(
    const int32_t * __restrict__ topk_indices,
    const int32_t * __restrict__ vram_slot,
    int T,
    uint32_t * __restrict__ cold_seen,
    int32_t * __restrict__ cold_map,
    int32_t * __restrict__ cold_list,
    uint32_t * __restrict__ cold_cnt
) {
    /* Scan every block entry (512 block starts + 3 tail entries = 515 checks per token). */
    int total = T * 515;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < total; i += stride) {
        int t = i / 515;
        int k = i - t * 515;
        int idx = (k < 512) ? (k * 4) : (2048 + (k - 512));
        int32_t tk = topk_indices[(size_t)t * (size_t)QW_QSA_TOPK_LEN + (size_t)idx];
        if (tk < 0) continue;
        int b = tk >> 2;
        if (vram_slot[b] >= 0) continue;
        uint32_t bit = 1u << (b & 31);
        uint32_t old = atomicOr(&cold_seen[b >> 5], bit);
        if ((old & bit) == 0u) {
            uint32_t slot = atomicAdd(cold_cnt, 1u);
            if (slot < (uint32_t)QW_KV_COLD_STAGE_CAP) {
                cold_list[slot] = b | QPF_COLD_FETCH_FLAG;
                cold_map[b] = (int32_t)slot;
            }
        }
    }
}

/* Carry-over Step 2: mark cold blocks needed by the current sub-batch in cold_seen. */
__global__ void qpf_cold_mark_sub_seen_kernel(
    const int32_t * __restrict__ topk_indices,
    const int32_t * __restrict__ vram_slot,
    int T,
    uint32_t * __restrict__ cold_seen
) {
    int total = T * 515;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < total; i += stride) {
        int t = i / 515;
        int k = i - t * 515;
        int idx = (k < 512) ? (k * 4) : (2048 + (k - 512));
        int32_t tk = topk_indices[(size_t)t * (size_t)QW_QSA_TOPK_LEN + (size_t)idx];
        if (tk < 0) continue;
        int b = tk >> 2;
        if (vram_slot[b] >= 0) continue;
        atomicOr(&cold_seen[b >> 5], 1u << (b & 31));
    }
}

/*
 * Carry-over Step 3 (1 CTA, 0 host sync): retain ALL overlapping staged blocks across sub-batches;
 * if occupancy > QPF_COLD_EVICT_THRESH, evict only unneeded slots while keeping hits in cold_stage!
 */
__global__ void qpf_cold_evict_prepare_kernel(
    const uint32_t * __restrict__ cold_seen,
    int32_t * __restrict__ cold_map,
    int32_t * __restrict__ cold_list,
    uint32_t * __restrict__ cold_cnt,
    int is_first_carry
) {
    int tid = threadIdx.x;
    __shared__ uint32_t s_init_cnt;
    __shared__ uint32_t s_live;
    if (tid == 0) {
        uint32_t c = *cold_cnt;
        if (c > (uint32_t)QW_KV_COLD_STAGE_CAP) c = (uint32_t)QW_KV_COLD_STAGE_CAP;
        s_init_cnt = c;
        s_live = 0u;
    }
    __syncthreads();

    uint32_t init_cnt = s_init_cnt;
    int do_evict = (init_cnt > QPF_COLD_EVICT_THRESH);
    uint32_t local_live = 0u;
    for (int s = tid; s < QW_KV_COLD_STAGE_CAP; s += 256) {
        if (is_first_carry && (uint32_t)s >= init_cnt) {
            cold_list[s] = -1;
            continue;
        }
        int32_t entry = cold_list[s];
        if (entry >= 0) {
            int32_t b = entry & ~QPF_COLD_FETCH_FLAG;
            if (do_evict && ((cold_seen[b >> 5] & (1u << (b & 31))) == 0u)) {
                cold_map[b] = -1;
                cold_list[s] = -1;
            } else {
                local_live++;
            }
        }
    }
    local_live = qpf_warp_sum_u32(local_live);
    if ((tid & 31) == 0 && local_live > 0u) atomicAdd(&s_live, local_live);
    __syncthreads();
    if (tid == 0) *cold_cnt = s_live;
}

/* Carry-over Step 4: allocate free (-1) cold_list slots ONLY for newly needed cold blocks. */
__global__ void qpf_cold_alloc_new_kernel(
    const int32_t * __restrict__ topk_indices,
    const int32_t * __restrict__ vram_slot,
    int T,
    uint32_t * __restrict__ cold_seen,
    int32_t * __restrict__ cold_map,
    int32_t * __restrict__ cold_list,
    uint32_t * __restrict__ cold_cnt
) {
    int total = T * 515;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < total; i += stride) {
        int t = i / 515;
        int k = i - t * 515;
        int idx = (k < 512) ? (k * 4) : (2048 + (k - 512));
        int32_t tk = topk_indices[(size_t)t * (size_t)QW_QSA_TOPK_LEN + (size_t)idx];
        if (tk < 0) continue;
        int b = tk >> 2;
        if (vram_slot[b] >= 0) continue;
        if (cold_map[b] >= 0) continue; /* Already resident in cold_stage: 0 PCIe re-fetch! */
        uint32_t bit = 1u << (b & 31);
        uint32_t old = atomicAnd(&cold_seen[b >> 5], ~bit);
        if ((old & bit) != 0u) {
            uint32_t prev = atomicAdd(cold_cnt, 1u);
            if (prev < (uint32_t)QW_KV_COLD_STAGE_CAP) {
                int32_t val = b | QPF_COLD_FETCH_FLAG;
                uint32_t start = prev & (uint32_t)(QW_KV_COLD_STAGE_CAP - 1);
                for (uint32_t step = 0; step < (uint32_t)QW_KV_COLD_STAGE_CAP; step++) {
                    uint32_t s = (start + step) & (uint32_t)(QW_KV_COLD_STAGE_CAP - 1);
                    if (cold_list[s] == -1 && atomicCAS(&cold_list[s], -1, val) == -1) {
                        cold_map[b] = (int32_t)s;
                        break;
                    }
                }
            }
        }
    }
}

__global__ void qpf_cold_gather_stage_kernel(
    const qw_kv_block_i8 * __restrict__ host_kv_dev,
    int32_t * __restrict__ cold_list,
    const uint32_t * __restrict__ cold_cnt,
    qw_kv_block_i8 * __restrict__ cold_stage,
    int scan_all
) {
    uint32_t slot = blockIdx.x;
    if (!scan_all) {
        uint32_t n = *cold_cnt;
        if (n > (uint32_t)QW_KV_COLD_STAGE_CAP) n = (uint32_t)QW_KV_COLD_STAGE_CAP;
        if (slot >= n) return;
    } else {
        if (slot >= (uint32_t)QW_KV_COLD_STAGE_CAP) return;
    }
    int32_t entry = cold_list[slot];
    if (entry < 0 || (entry & QPF_COLD_FETCH_FLAG) == 0) return;
    int32_t b = entry & ~QPF_COLD_FETCH_FLAG;
    const uint4 *src = (const uint4 *)(host_kv_dev + (size_t)b);
    uint4 *dst = (uint4 *)(cold_stage + (size_t)slot);
    /* sizeof(qw_kv_block_i8) == 4160 bytes == 260 uint4s. */
    for (int i = threadIdx.x; i < (int)(sizeof(qw_kv_block_i8) / sizeof(uint4)); i += blockDim.x) {
        dst[i] = __ldcs(src + i);
    }
    if (threadIdx.x == 0) cold_list[slot] = b;
}

__global__ void qpf_cold_dedup_clear_kernel(
    const int32_t * __restrict__ cold_list,
    const uint32_t * __restrict__ cold_cnt,
    int32_t * __restrict__ cold_map,
    int scan_all
) {
    uint32_t n = (uint32_t)QW_KV_COLD_STAGE_CAP;
    if (!scan_all) {
        uint32_t c = *cold_cnt;
        if (c < n) n = c;
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (uint32_t i = (uint32_t)tid; i < n; i += (uint32_t)stride) {
        int32_t entry = cold_list[i];
        if (entry >= 0) {
            cold_map[entry & ~QPF_COLD_FETCH_FLAG] = -1;
        }
    }
}

__device__ __forceinline__ uint32_t qpf_pack4_s8(float f0, float f1, float f2, float f3) {
    int32_t q0 = __float2int_rn(f0);
    int32_t q1 = __float2int_rn(f1);
    int32_t q2 = __float2int_rn(f2);
    int32_t q3 = __float2int_rn(f3);
    uint32_t r23, r;
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, 0;" : "=r"(r23) : "r"(q3), "r"(q2));
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(q1), "r"(q0), "r"(r23));
    return r;
}

/*
 * Stage 13+ head_dim=256 8:1 GQA Sparse Tensor Core FlashAttention V4+ (100% lossless full-rate FP16 TC):
 *   Grid = (T, 2), Block = 256 (8 warps), TILE_N = 32 KV tokens (25.8 KB smem -> 3 CTAs/SM = 24 warps/SM):
 *     - Full-rate mma.m16n8k16.f16.f16.f16.f16 for both Q@K^T and P@V with FP32 online softmax.
 *     - Coalesced epilogue via dead s_kv staging; when FUSE_QUANT=true also emits exact group-128 INT8
 *       (out_q, out_s) for o_proj W8A8 (skipping attn_gated_out BF16 write when attn_gated_out == NULL!).
 */
template <bool FUSE_QUANT>
__global__ void __launch_bounds__(256, 3) qpf_attn_chunk_i8_tc_kernel(
    const uint16_t * __restrict__ q,
    const uint16_t * __restrict__ gate,
    const qw_kv_block_i8 * __restrict__ vram_kv,
    const qw_kv_block_i8 * __restrict__ cold_stage,
    const qw_kv_block_i8 * __restrict__ host_kv_dev,
    const int32_t * __restrict__ vram_slot,
    const int32_t * __restrict__ cold_map,
    const int32_t * __restrict__ topk_indices,
    uint16_t * __restrict__ attn_gated_out,
    int8_t * __restrict__ out_q,
    float * __restrict__ out_s,
    int T
) {
    int t = blockIdx.x;
    int kvh = blockIdx.y; /* 0..1 */
    if (t >= T) return;

    int tid = threadIdx.x; /* 0..255 */
    int warp = tid >> 5;   /* 0..7 */
    int lane = tid & 31;   /* 0..31 */
    int g = lane >> 2;     /* 0..7 */
    int lt = lane & 3;     /* 0..3 */

    __shared__ __align__(16) uint16_t s_q[8 * 256];      /*  4,096 B (XOR-swizzled FP16 normalized Q) */
    __shared__ __align__(16) uint16_t s_kv[32 * 256];    /* 16,384 B (XOR-swizzled FP16 K then V) */
    __shared__ float s_qk_part[4][32][8];                /*  4,096 B */
    __shared__ __align__(16) uint16_t s_p[8][34];        /*    544 B (stride 34 -> 0 bank conflicts) */
    __shared__ const qw_kv_block_i8 *s_blk[32];          /*    256 B (NULL iff invalid token) */
    __shared__ float s_ks[32];                           /*    128 B */
    __shared__ float s_vs[32];                           /*    128 B */
    __shared__ uint8_t s_off[32];                        /*     32 B */
    __shared__ float s_q_scale[8];                       /*     32 B */
    __shared__ float s_l[8];                             /*     32 B */
    __shared__ float s_alpha[8];                         /*     32 B */
    __shared__ float s_vs_max;                           /*      4 B */
    __shared__ float s_inv_vs_max;                       /*      4 B */

    /* Load Q[8, 256] BF16 -> per-head normalized FP16 (1 warp per Q head!). */
    {
        int h = warp;
        const uint4 *q8 = (const uint4 *)(q + (size_t)t * 4096u + (size_t)(kvh * 8 + h) * 256u);
        uint4 qv = q8[lane];
        uint32_t w[4] = {qv.x, qv.y, qv.z, qv.w};
        float f[8];
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            f[2 * k + 0] = __uint_as_float(w[k] << 16);
            f[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u);
            amax = fmaxf(amax, fmaxf(fabsf(f[2 * k + 0]), fabsf(f[2 * k + 1])));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float qsc = (amax >= 1e-35f && isfinite(amax)) ? amax : 1.0f;
        float inv = (amax >= 1e-35f && isfinite(amax)) ? (1.0f / amax) : 0.0f;
        if (lane == 0) {
            s_q_scale[h] = qsc * 0.0625f; /* fold 1/sqrt(256) into per-head Q scale */
            s_l[h] = 0.0f;
        }
        uint32_t out_h[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            __half2 hp = __floats2half2_rn(f[2 * k + 0] * inv, f[2 * k + 1] * inv);
            memcpy(&out_h[k], &hp, 4);
        }
        *(uint4 *)(s_q + qpf_swiz256_bf16(h, lane)) = make_uint4(out_h[0], out_h[1], out_h[2], out_h[3]);
    }
    __syncthreads();

    float my_m = -INFINITY;
    float my_l = 0.0f;
    float my_qsc = s_q_scale[warp];
    float ro[2][4] = {{0.0f}};
    const int32_t *idx_t = topk_indices + (size_t)t * (size_t)QW_QSA_TOPK_LEN;

    int wg = warp >> 2; /* 0..1: 16-token half in Q@K^T */
    int wk = warp & 3;  /* 0..3: 64-dim K-slice in Q@K^T */
    int k_ld_row = wg * 16 + (lane & 15);
    int k_ld_c8_off = (lane >> 4);
    int q_ld_row = lane & 7;
    int q_ld_c8_off = (lane >> 3) & 1;

    int d_base = warp * 32;
    int v_ld_row_off = ((lane >> 4) << 3) + (lane & 7);
    int v_ld_c8_off = (lane >> 3) & 1;

    int j0_p = tid >> 4;
    int j1_p = (tid + 256) >> 4;
    int c16_p = (tid & 15) << 4;
    int c8_p = (tid & 15) << 1;

    for (int base = 0; base < QW_QSA_TOPK_LEN; base += 32) {
        if (base < 2048 && idx_t[base] < 0) {
            base = 2016; /* loop increment advances directly to 2048 (tail) */
            continue;
        }
        if (base == 2048 && idx_t[2048] < 0) break;

        if (tid < 32) {
            int pos_i = base + tid;
            int32_t tk = (pos_i < QW_QSA_TOPK_LEN) ? idx_t[pos_i] : -1;
            float vs = 0.0f;
            if (tk >= 0) {
                int b = tk >> 2;
                int off = tk & 3;
                int32_t sl = vram_slot[b];
                const qw_kv_block_i8 *blk;
                if (sl >= 0) {
                    blk = vram_kv + (size_t)sl;
                } else if (cold_map != NULL && cold_map[b] >= 0) {
                    blk = cold_stage + (size_t)cold_map[b];
                } else {
                    blk = host_kv_dev + (size_t)b;
                }
                s_blk[tid] = blk;
                s_off[tid] = (uint8_t)off;
                s_ks[tid] = blk->k_scale[off][kvh];
                vs = blk->v_scale[off][kvh];
                s_vs[tid] = vs;
            } else {
                s_blk[tid] = NULL;
                s_off[tid] = 0u;
                s_ks[tid] = 0.0f;
                s_vs[tid] = 0.0f;
            }
            float vmax = vs;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, o));
            if (tid == 0) {
                float vm = (vmax >= 1e-35f && isfinite(vmax)) ? vmax : 1.0f;
                s_vs_max = vm;
                s_inv_vs_max = (vmax >= 1e-35f && isfinite(vmax)) ? (1.0f / vm) : 0.0f;
            }
        }
        __syncthreads();

        /* Load & unpack K[32,256] INT8 -> FP16 into XOR-swizzled s_kv (2 instructions per 2 INT8s!). */
        const qw_kv_block_i8 *blk0 = s_blk[j0_p];
        const qw_kv_block_i8 *blk1 = s_blk[j1_p];
        int off0 = (int)s_off[j0_p];
        int off1 = (int)s_off[j1_p];
        uint4 kq0 = blk0 ? __ldg((const uint4 *)(blk0->k[off0][kvh] + c16_p)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 kq1 = blk1 ? __ldg((const uint4 *)(blk1->k[off1][kvh] + c16_p)) : make_uint4(0u, 0u, 0u, 0u);
        if (blk0) {
            uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
            qpf_i8x4_to_f16x4(kq0.x, h0, h1); qpf_i8x4_to_f16x4(kq0.y, h2, h3);
            qpf_i8x4_to_f16x4(kq0.z, h4, h5); qpf_i8x4_to_f16x4(kq0.w, h6, h7);
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j0_p, c8_p))     = make_uint4(h0, h1, h2, h3);
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j0_p, c8_p + 1)) = make_uint4(h4, h5, h6, h7);
        } else {
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j0_p, c8_p))     = make_uint4(0u, 0u, 0u, 0u);
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j0_p, c8_p + 1)) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (blk1) {
            uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
            qpf_i8x4_to_f16x4(kq1.x, h0, h1); qpf_i8x4_to_f16x4(kq1.y, h2, h3);
            qpf_i8x4_to_f16x4(kq1.z, h4, h5); qpf_i8x4_to_f16x4(kq1.w, h6, h7);
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j1_p, c8_p))     = make_uint4(h0, h1, h2, h3);
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j1_p, c8_p + 1)) = make_uint4(h4, h5, h6, h7);
        } else {
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j1_p, c8_p))     = make_uint4(0u, 0u, 0u, 0u);
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j1_p, c8_p + 1)) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        /* 1. Q@K_q^T [32 KV tokens, 8 Q heads] via full-rate FP16-accum TC (|part| <= 64*1*127 = 8128 < 65504!). */
        uint32_t qk_h[2] = {0u, 0u};
        int k8_base = wk * 8;
        #pragma unroll
        for (int ks8 = 0; ks8 < 8; ks8 += 2) {
            int k8 = k8_base + ks8;
            uint32_t a[4], b[2];
            qpf_ldmatrix_x4(a, s_kv + qpf_swiz256_bf16(k_ld_row, k8 + k_ld_c8_off));
            qpf_ldmatrix_x2(b, s_q  + qpf_swiz256_bf16(q_ld_row, k8 + q_ld_c8_off));
            qpf_mma_f16_acc(qk_h, a[0], a[1], a[2], a[3], b[0], b[1]);
        }
        /* Prefetch L1-cached raw INT8 V into registers to overlap with Barrier #2 + Softmax. */
        uint4 vq0 = blk0 ? __ldg((const uint4 *)(blk0->v[off0][kvh] + c16_p)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 vq1 = blk1 ? __ldg((const uint4 *)(blk1->v[off1][kvh] + c16_p)) : make_uint4(0u, 0u, 0u, 0u);

        __half2 qh0, qh1;
        memcpy(&qh0, &qk_h[0], 4);
        memcpy(&qh1, &qk_h[1], 4);
        float2 qf0 = __half22float2(qh0);
        float2 qf1 = __half22float2(qh1);
        int j_out0 = wg * 16 + g;
        s_qk_part[wk][j_out0    ][2 * lt + 0] = qf0.x;
        s_qk_part[wk][j_out0    ][2 * lt + 1] = qf0.y;
        s_qk_part[wk][j_out0 + 8][2 * lt + 0] = qf1.x;
        s_qk_part[wk][j_out0 + 8][2 * lt + 1] = qf1.y;
        __syncthreads();

        /* 2a. Full-warp register-resident online FP32 softmax using hardware MUFU.EX2 (__expf). */
        float vs_max = s_vs_max;
        float inv_vs_max = s_inv_vs_max;
        {
            int h = warp;
            int j = lane;
            float sc = -INFINITY;
            if (s_blk[j] != NULL) {
                sc = (s_qk_part[0][j][h] + s_qk_part[1][j][h] +
                      s_qk_part[2][j][h] + s_qk_part[3][j][h]) * (s_ks[j] * my_qsc);
                if (!isfinite(sc)) sc = -INFINITY;
            }
            float tile_max = sc;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, off));
            }
            float m_new = fmaxf(my_m, tile_max);
            float alpha = (my_l > 0.0f && isfinite(m_new)) ? __expf(my_m - m_new) : 0.0f;
            float p = (isfinite(sc) && isfinite(m_new)) ? __expf(sc - m_new) : 0.0f;
            float p_sum = p;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, off);
            }
            __half ph = __float2half_rn(p * (s_vs[j] * inv_vs_max));
            uint16_t phu;
            memcpy(&phu, &ph, 2);
            s_p[h][j] = phu;
            my_m = m_new;
            my_l = my_l * alpha + p_sum;
            if (j == 0) s_alpha[h] = alpha;
        }

        /* 2b. Unpack prefetched INT8 V -> XOR-swizzled FP16 s_kv. */
        if (blk0) {
            uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
            qpf_i8x4_to_f16x4(vq0.x, h0, h1); qpf_i8x4_to_f16x4(vq0.y, h2, h3);
            qpf_i8x4_to_f16x4(vq0.z, h4, h5); qpf_i8x4_to_f16x4(vq0.w, h6, h7);
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j0_p, c8_p))     = make_uint4(h0, h1, h2, h3);
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j0_p, c8_p + 1)) = make_uint4(h4, h5, h6, h7);
        } else {
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j0_p, c8_p))     = make_uint4(0u, 0u, 0u, 0u);
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j0_p, c8_p + 1)) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (blk1) {
            uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
            qpf_i8x4_to_f16x4(vq1.x, h0, h1); qpf_i8x4_to_f16x4(vq1.y, h2, h3);
            qpf_i8x4_to_f16x4(vq1.z, h4, h5); qpf_i8x4_to_f16x4(vq1.w, h6, h7);
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j1_p, c8_p))     = make_uint4(h0, h1, h2, h3);
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j1_p, c8_p + 1)) = make_uint4(h4, h5, h6, h7);
        } else {
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j1_p, c8_p))     = make_uint4(0u, 0u, 0u, 0u);
            *(uint4 *)(s_kv + qpf_swiz256_bf16(j1_p, c8_p + 1)) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        /* 3. O[8, 256] = alpha * O + vs_max * (P_norm[8, 32] @ V_q[32, 256]) via full-rate FP16-accum TC
         *    (|tile| <= 32 * 1.0 * 127.0 = 4064 < 65504 -> 0 overflow; FP32 online softmax accum preserved!). */
        float a_even = s_alpha[2 * lt + 0];
        float a_odd  = s_alpha[2 * lt + 1];
        uint32_t to_h[2][2] = {{0u, 0u}, {0u, 0u}};
        #pragma unroll
        for (int j16 = 0; j16 < 2; j16++) {
            int j_off = j16 * 16;
            uint32_t pb0 = *reinterpret_cast<const uint32_t *>(&s_p[g][j_off + 2 * lt]);
            uint32_t pb1 = *reinterpret_cast<const uint32_t *>(&s_p[g][j_off + 8 + 2 * lt]);
            int v_row = j_off + v_ld_row_off;
            #pragma unroll
            for (int dt = 0; dt < 2; dt++) {
                int d8 = (d_base + dt * 16) >> 3;
                uint32_t va[4];
                qpf_ldmatrix_x4_trans(va, s_kv + qpf_swiz256_bf16(v_row, d8 + v_ld_c8_off));
                qpf_mma_f16_acc(to_h[dt], va[0], va[1], va[2], va[3], pb0, pb1);
            }
        }
        #pragma unroll
        for (int dt = 0; dt < 2; dt++) {
            __half2 th0, th1;
            memcpy(&th0, &to_h[dt][0], 4);
            memcpy(&th1, &to_h[dt][1], 4);
            float2 tf0 = __half22float2(th0);
            float2 tf1 = __half22float2(th1);
            ro[dt][0] = fmaf(tf0.x, vs_max, ro[dt][0] * a_even);
            ro[dt][1] = fmaf(tf0.y, vs_max, ro[dt][1] * a_odd);
            ro[dt][2] = fmaf(tf1.x, vs_max, ro[dt][2] * a_even);
            ro[dt][3] = fmaf(tf1.y, vs_max, ro[dt][3] * a_odd);
        }
        __syncthreads();
    }

    if (lane == 0) s_l[warp] = my_l;
    __syncthreads();

    /* Epilogue: divide by s_l[h], multiply by sigmoid(gate), stage into dead s_kv[8*256] for
     * 100% coalesced uint4 BF16 output AND optional 0-ULP exact group-128 INT8 quantization! */
    float inv_l_even = (s_l[2 * lt + 0] > 0.0f) ? (1.0f / s_l[2 * lt + 0]) : 0.0f;
    float inv_l_odd  = (s_l[2 * lt + 1] > 0.0f) ? (1.0f / s_l[2 * lt + 1]) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < 2; dt++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int d = d_base + dt * 16 + g + (k >> 1) * 8;
            int h = 2 * lt + (k & 1);
            int qh = kvh * 8 + h;
            size_t off = (size_t)t * 4096u + (size_t)qh * 256u + (size_t)d;
            float inv_l = (k & 1) ? inv_l_odd : inv_l_even;
            float ov = qw_bf16_to_f32(qw_f32_to_bf16(ro[dt][k] * inv_l));
            float sg = qw_bf16_to_f32(bf16_sigmoid(gate[off]));
            s_kv[h * 256 + d] = __bfloat16_as_ushort(__float2bfloat16_rn(ov * sg));
        }
    }
    __syncthreads();

    {
        int h = warp;
        int qh = kvh * 8 + h;
        uint4 ov = ((const uint4 *)(s_kv + h * 256))[lane];
        size_t head_off = (size_t)t * 4096u + (size_t)qh * 256u;
        if (attn_gated_out != NULL) {
            ((uint4 *)(attn_gated_out + head_off))[lane] = ov;
        }
        if constexpr (FUSE_QUANT) {
            /* 16 consecutive lanes hold 128 dims = 1 exact group-128 quantization group! */
            float f0 = __uint_as_float(ov.x << 16), f1 = __uint_as_float(ov.x & 0xFFFF0000u);
            float f2 = __uint_as_float(ov.y << 16), f3 = __uint_as_float(ov.y & 0xFFFF0000u);
            float f4 = __uint_as_float(ov.z << 16), f5 = __uint_as_float(ov.z & 0xFFFF0000u);
            float f6 = __uint_as_float(ov.w << 16), f7 = __uint_as_float(ov.w & 0xFFFF0000u);
            float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                               fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 16));
            float scale = amax * (1.0f / 127.0f);
            float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if ((lane & 15) == 0) {
                out_s[(size_t)t * 32u + (size_t)qh * 2u + (size_t)(lane >> 4)] = scale;
            }
            uint32_t q0 = qpf_pack4_s8(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s);
            uint32_t q1 = qpf_pack4_s8(f4 * inv_s, f5 * inv_s, f6 * inv_s, f7 * inv_s);
            ((uint2 *)(out_q + head_off))[lane] = make_uint2(q0, q1);
        }
    }
}

static std::atomic<uint64_t> g_qpf_attn_carveout_mask{0};
static std::atomic<uint64_t> g_qpf_idx_carveout_mask{0};

/* ======================= C EXPORTS ======================= */

extern "C" cudaError_t qw_qsa_indexer_chunk_i8_paged_mrope(
    const uint16_t *idx_qk, const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    int start_pos, int rope_offset, const int32_t *d_pos3d, int32_t *d_tail_pos3d,
    const int32_t *d_blk_table,
    int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s,
    uint16_t *iq_buf, float *scores_buf, uint32_t *idx_hist_batch,
    int32_t *topk_indices_out, cudaStream_t stream
) {
    if (T <= 0 || start_pos < 0 || max_blocks <= 0 || ((start_pos + T) >> 2) > max_blocks) {
        return cudaErrorInvalidValue;
    }
    cudaError_t err;

    /* 1. Prepare quantized INT8 iq_q[T, 4, 128] + iq_s[T, 4] in parallel (packed inside iq_buf!). */
    int8_t *iq_q = (int8_t *)iq_buf;
    float *iq_s = (float *)((uint8_t *)iq_buf + (size_t)T * 512u);
    dim3 iq_grid(4, T);
    qpf_prep_iq_i8_chunk_kernel<<<iq_grid, 128, 0, stream>>>(
        idx_qk, idx_q_norm, start_pos, rope_offset, d_pos3d, T, eps, rope_theta, iq_q, iq_s);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* 2. Pool all 4-token blocks closed during [start_pos, start_pos + T - 1] in parallel, then update tail_buf. */
    int first_closed_b = start_pos >> 2;
    int last_closed_b = ((start_pos + T) >> 2) - 1;
    int num_closed = last_closed_b - first_closed_b + 1;
    if (num_closed > 0) {
        qpf_pool_k_closed_blocks_kernel<<<num_closed, 128, 0, stream>>>(
            idx_qk, idx_k_norm, tail_buf, d_pos3d, d_tail_pos3d, d_blk_table, start_pos, rope_offset, T,
            first_closed_b, num_closed, eps, rope_theta, pooled_k_q, pooled_k_s);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    qpf_update_tail_buf_kernel<<<1, 128, 0, stream>>>(
        idx_qk, d_pos3d, start_pos, rope_offset, T, tail_buf, d_tail_pos3d);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* Ensure 100 KB smem partition so 18.9 KB qpf_idx_score_tc_i8_u16_kernel runs 5 CTAs/SM (vs 3)! */
    {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            uint64_t dev_bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
            if (dev_bit == 0ULL || (g_qpf_idx_carveout_mask.load(std::memory_order_acquire) & dev_bit) == 0ULL) {
                cudaFuncSetAttribute(qpf_idx_score_tc_i8_u16_kernel<false>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(qpf_idx_score_tc_i8_u16_kernel<true>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(qpf_idx_hist11_batch_u16_kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                if (dev_bit != 0ULL) g_qpf_idx_carveout_mask.fetch_or(dev_bit, std::memory_order_release);
            }
        }
    }

    /* 3. Short-context bypass when total completed blocks <= 512. */
    int max_complete_all = (start_pos + T) >> 2;
    if (max_complete_all <= QW_QSA_BUDGET_BLOCKS) {
        qpf_idx_short_topk_kernel<<<T, 256, 0, stream>>>(start_pos, T, d_blk_table, topk_indices_out);
        return cudaGetLastError();
    }

    /* 4. Tensor Core scoring (uint16 BF16 keys) + exact top-512 selection.
     *    Fast fused path for <= 32K context (max_complete_all <= 8192): uses tight stride
     *    ((max_complete_all+63)&~63) so up to all T=1024 tokens run in ONE score + ONE fused
     *    hist+select launch (100% SM saturation, L1/L2 cached scores_u16, 0 idx_hist_batch traffic!).
     */
    uint16_t *scores_u16 = (uint16_t *)scores_buf;
    if (max_complete_all <= 8192) {
        int dyn_stride = (max_complete_all + 63) & ~63;
        size_t scores_cap_u16 =
            (size_t)(T < QW_KV_IDX_BATCH_MAX ? T : QW_KV_IDX_BATCH_MAX) * (size_t)max_blocks * 2u;
        int dyn_sub = (int)(scores_cap_u16 / (size_t)dyn_stride);
        if (dyn_sub >= T) {
            dyn_sub = T;
        } else {
            dyn_sub = (dyn_sub & ~15);
            if (dyn_sub < 16) dyn_sub = QW_KV_IDX_BATCH_MAX;
        }
        for (int sub = 0; sub < T; sub += dyn_sub) {
            int sub_n = T - sub;
            if (sub_n > dyn_sub) sub_n = dyn_sub;
            int sub_pos = start_pos + sub;
            int max_comp = (sub_pos + sub_n) >> 2;
            int32_t *topk_sub = topk_indices_out + (size_t)sub * (size_t)QW_QSA_TOPK_LEN;

            if (max_comp <= QW_QSA_BUDGET_BLOCKS) {
                qpf_idx_short_topk_kernel<<<sub_n, 256, 0, stream>>>(sub_pos, sub_n, d_blk_table, topk_sub);
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;
                continue;
            }

            int num_t16 = (sub_n + 15) / 16;
            int y_blks = (max_comp + 63) / 64;
            int want_x = (246 + y_blks - 1) / y_blks;
            if (want_x < 1) want_x = 1;
            if (want_x > num_t16) want_x = num_t16;
            int tiles_per_cta = (num_t16 + want_x - 1) / want_x;
            dim3 sc_grid((num_t16 + tiles_per_cta - 1) / tiles_per_cta, y_blks);
            if (d_blk_table != NULL) {
                qpf_idx_score_tc_i8_u16_kernel<true><<<sc_grid, 128, 0, stream>>>(
                    iq_q + (size_t)sub * 512u, iq_s + (size_t)sub * 4u, pooled_k_q, pooled_k_s, d_blk_table,
                    sub_pos, sub_n, max_comp, dyn_stride, tiles_per_cta, scores_u16);
            } else {
                qpf_idx_score_tc_i8_u16_kernel<false><<<sc_grid, 128, 0, stream>>>(
                    iq_q + (size_t)sub * 512u, iq_s + (size_t)sub * 4u, pooled_k_q, pooled_k_s, NULL,
                    sub_pos, sub_n, max_comp, dyn_stride, tiles_per_cta, scores_u16);
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            qpf_idx_select_fused_u16_kernel<<<sub_n, 256, 0, stream>>>(
                scores_u16, d_blk_table, sub_pos, sub_n, dyn_stride, topk_sub);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
        return cudaSuccess;
    }

    /*
     * Long-context path (max_complete_all > 8192, up to 1M):
     *   - Uses tight dyn_stride = (max_complete_all + 63) & ~63 and widens sub_n into available
     *     scores_buf capacity (up to 114 at 1M -> 5 passes @ T=512 / 9 passes @ T=1024; 352 @ 256K!).
     *   - Runs pure 284 TOPS INT8 TC scorer + warp-coalesced 2-copy smem histogram (zero TC stalls!).
     */
    int dyn_stride = (max_complete_all + 63) & ~63;
    size_t scores_cap_bytes =
        (size_t)(T < QW_KV_IDX_BATCH_MAX ? T : QW_KV_IDX_BATCH_MAX) * (size_t)max_blocks * sizeof(float);
    size_t per_tok_mc_base = (size_t)dyn_stride * sizeof(uint16_t)
                           + (size_t)QW_QSA_BUDGET_BLOCKS * sizeof(int32_t)
                           + (size_t)QPF_MC_META_STRIDE * sizeof(uint32_t)
                           + (size_t)QPF_MC_EQ_CAP * (sizeof(int32_t) + sizeof(uint16_t));
    size_t per_tok_mc_hist = per_tok_mc_base + 2048u * sizeof(uint32_t);

    int max_mc_sub = 0;
    if (scores_cap_bytes > 2048u) {
        int s_with_hist = (int)((scores_cap_bytes - 2048u) / per_tok_mc_hist);
        if (s_with_hist > QW_KV_IDX_BATCH_MAX) {
            max_mc_sub = s_with_hist;
        } else {
            int s_no_hist = (int)((scores_cap_bytes - 2048u) / per_tok_mc_base);
            max_mc_sub = (s_no_hist > QW_KV_IDX_BATCH_MAX) ? QW_KV_IDX_BATCH_MAX : s_no_hist;
        }
    }

    int use_mc = (max_mc_sub >= 16);
    int dyn_sub = QW_KV_IDX_BATCH_MAX;
    int32_t *strict_blk_all = NULL;
    uint32_t *meta_all = NULL;
    int32_t *eq_blk_all = NULL;
    uint16_t *eq_key_all = NULL;
    uint32_t *hist_ptr = idx_hist_batch;

    if (use_mc) {
        if (max_mc_sub >= T) {
            dyn_sub = T;
        } else {
            int n_passes = (T + max_mc_sub - 1) / max_mc_sub;
            int min_sub = (T + n_passes - 1) / n_passes;
            int r16 = (min_sub + 15) & ~15;
            dyn_sub = (r16 <= max_mc_sub) ? r16 : max_mc_sub;
        }
        auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~(size_t)255u; };
        uint8_t *base_u8 = (uint8_t *)scores_buf;
        size_t off = align256((size_t)dyn_sub * (size_t)dyn_stride * sizeof(uint16_t));
        strict_blk_all = (int32_t *)(base_u8 + off);
        off = align256(off + (size_t)dyn_sub * (size_t)QW_QSA_BUDGET_BLOCKS * sizeof(int32_t));
        meta_all = (uint32_t *)(base_u8 + off);
        size_t meta_bytes_all = (size_t)dyn_sub * (size_t)QPF_MC_META_STRIDE * sizeof(uint32_t);
        off = align256(off + meta_bytes_all);
        eq_blk_all = (int32_t *)(base_u8 + off);
        off = align256(off + (size_t)dyn_sub * (size_t)QPF_MC_EQ_CAP * sizeof(int32_t));
        eq_key_all = (uint16_t *)(base_u8 + off);
        off = align256(off + (size_t)dyn_sub * (size_t)QPF_MC_EQ_CAP * sizeof(uint16_t));
        if (dyn_sub > QW_KV_IDX_BATCH_MAX) {
            hist_ptr = (uint32_t *)(base_u8 + off);
            err = cudaMemsetAsync(hist_ptr, 0, (size_t)dyn_sub * 2048u * sizeof(uint32_t), stream);
            if (err != cudaSuccess) return err;
        }
    }

    for (int sub = 0; sub < T; sub += dyn_sub) {
        int sub_n = T - sub;
        if (sub_n > dyn_sub) sub_n = dyn_sub;
        int sub_pos = start_pos + sub;
        int max_comp = (sub_pos + sub_n) >> 2;
        int32_t *topk_sub = topk_indices_out + (size_t)sub * (size_t)QW_QSA_TOPK_LEN;

        if (max_comp <= QW_QSA_BUDGET_BLOCKS) {
            qpf_idx_short_topk_kernel<<<sub_n, 256, 0, stream>>>(sub_pos, sub_n, d_blk_table, topk_sub);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            continue;
        }

        int num_t16 = (sub_n + 15) / 16;
        int y_blks = (max_comp + 63) / 64;
        int want_x = (y_blks >= 410) ? 1 : ((410 + y_blks - 1) / y_blks);
        if (want_x > num_t16) want_x = num_t16;
        int tiles_per_cta = (num_t16 + want_x - 1) / want_x;
        dim3 sc_grid((num_t16 + tiles_per_cta - 1) / tiles_per_cta, y_blks);
        if (d_blk_table != NULL) {
            qpf_idx_score_tc_i8_u16_kernel<true><<<sc_grid, 128, 0, stream>>>(
                iq_q + (size_t)sub * 512u, iq_s + (size_t)sub * 4u, pooled_k_q, pooled_k_s, d_blk_table,
                sub_pos, sub_n, max_comp, dyn_stride, tiles_per_cta, scores_u16);
        } else {
            qpf_idx_score_tc_i8_u16_kernel<false><<<sc_grid, 128, 0, stream>>>(
                iq_q + (size_t)sub * 512u, iq_s + (size_t)sub * 4u, pooled_k_q, pooled_k_s, NULL,
                sub_pos, sub_n, max_comp, dyn_stride, tiles_per_cta, scores_u16);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        int h_x = (sub_n <= 64) ? 6 : ((sub_n >= 256) ? 2 : 4);
        dim3 h_grid(h_x, sub_n);
        qpf_idx_hist11_batch_u16_kernel<<<h_grid, 256, 0, stream>>>(
            scores_u16, sub_pos, sub_n, dyn_stride, hist_ptr);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        if (use_mc) {
            size_t meta_bytes = (size_t)sub_n * (size_t)QPF_MC_META_STRIDE * sizeof(uint32_t);
            err = cudaMemsetAsync(meta_all, 0, meta_bytes, stream);
            if (err != cudaSuccess) return err;

            int s_x = (sub_n <= 64) ? 6 : ((sub_n >= 256) ? 2 : 4);
            dim3 s_grid(s_x, sub_n);
            qpf_idx_select_scan_u16_kernel<<<s_grid, 256, 0, stream>>>(
                scores_u16, hist_ptr, sub_pos, sub_n, dyn_stride,
                strict_blk_all, eq_blk_all, eq_key_all, meta_all);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            qpf_idx_select_fin_u16_kernel<<<sub_n, 256, 0, stream>>>(
                scores_u16, hist_ptr, strict_blk_all, eq_blk_all, eq_key_all, meta_all, d_blk_table,
                sub_pos, sub_n, dyn_stride, topk_sub);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        } else {
            qpf_idx_select_batch_u16_kernel<<<sub_n, 256, 0, stream>>>(
                scores_u16, hist_ptr, d_blk_table, sub_pos, sub_n, dyn_stride, topk_sub);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
    }
    return cudaSuccess;
}

extern "C" cudaError_t qw_qsa_indexer_chunk_i8_fast_mrope(
    const uint16_t *idx_qk, const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    int start_pos, int rope_offset, const int32_t *d_pos3d, int32_t *d_tail_pos3d,
    int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s,
    uint16_t *iq_buf, float *scores_buf, uint32_t *idx_hist_batch,
    int32_t *topk_indices_out, cudaStream_t stream
) {
    return qw_qsa_indexer_chunk_i8_paged_mrope(
        idx_qk, idx_q_norm, idx_k_norm, start_pos, rope_offset, d_pos3d, d_tail_pos3d, NULL,
        T, max_blocks, eps, rope_theta, tail_buf, pooled_k_q, pooled_k_s,
        iq_buf, scores_buf, idx_hist_batch, topk_indices_out, stream);
}

extern "C" cudaError_t qw_qsa_indexer_chunk_i8_fast_ex(
    const uint16_t *idx_qk, const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    int start_pos, int rope_offset, int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s,
    uint16_t *iq_buf, float *scores_buf, uint32_t *idx_hist_batch,
    int32_t *topk_indices_out, cudaStream_t stream
) {
    return qw_qsa_indexer_chunk_i8_paged_mrope(
        idx_qk, idx_q_norm, idx_k_norm, start_pos, rope_offset, NULL, NULL, NULL,
        T, max_blocks, eps, rope_theta, tail_buf, pooled_k_q, pooled_k_s,
        iq_buf, scores_buf, idx_hist_batch, topk_indices_out, stream);
}

extern "C" cudaError_t qw_qsa_indexer_chunk_i8_fast(
    const uint16_t *idx_qk, const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    int start_pos, int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s,
    uint16_t *iq_buf, float *scores_buf, uint32_t *idx_hist_batch,
    int32_t *topk_indices_out, cudaStream_t stream
) {
    return qw_qsa_indexer_chunk_i8_paged_mrope(
        idx_qk, idx_q_norm, idx_k_norm, start_pos, 0, NULL, NULL, NULL,
        T, max_blocks, eps, rope_theta, tail_buf, pooled_k_q, pooled_k_s,
        iq_buf, scores_buf, idx_hist_batch, topk_indices_out, stream);
}

extern "C" cudaError_t qw_qsa_pool_only_chunk_i8_paged_mrope(
    const uint16_t *idx_qk, const uint16_t *idx_k_norm,
    int start_pos, int rope_offset, const int32_t *d_pos3d, int32_t *d_tail_pos3d,
    const int32_t *d_blk_table,
    int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s, cudaStream_t stream
) {
    if (T <= 0 || start_pos < 0 || max_blocks <= 0 || ((start_pos + T) >> 2) > max_blocks) {
        return cudaErrorInvalidValue;
    }
    int first_closed_b = start_pos >> 2;
    int last_closed_b = ((start_pos + T) >> 2) - 1;
    int num_closed = last_closed_b - first_closed_b + 1;
    if (num_closed > 0) {
        qpf_pool_k_closed_blocks_kernel<<<num_closed, 128, 0, stream>>>(
            idx_qk, idx_k_norm, tail_buf, d_pos3d, d_tail_pos3d, d_blk_table, start_pos, rope_offset, T,
            first_closed_b, num_closed, eps, rope_theta, pooled_k_q, pooled_k_s);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    qpf_update_tail_buf_kernel<<<1, 128, 0, stream>>>(
        idx_qk, d_pos3d, start_pos, rope_offset, T, tail_buf, d_tail_pos3d);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_pool_only_chunk_i8_fast_mrope(
    const uint16_t *idx_qk, const uint16_t *idx_k_norm,
    int start_pos, int rope_offset, const int32_t *d_pos3d, int32_t *d_tail_pos3d,
    int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s, cudaStream_t stream
) {
    return qw_qsa_pool_only_chunk_i8_paged_mrope(
        idx_qk, idx_k_norm, start_pos, rope_offset, d_pos3d, d_tail_pos3d, NULL,
        T, max_blocks, eps, rope_theta, tail_buf, pooled_k_q, pooled_k_s, stream);
}

extern "C" cudaError_t qw_qsa_pool_only_chunk_i8_fast(
    const uint16_t *idx_qk, const uint16_t *idx_k_norm,
    int start_pos, int rope_offset, int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s, cudaStream_t stream
) {
    return qw_qsa_pool_only_chunk_i8_paged_mrope(
        idx_qk, idx_k_norm, start_pos, rope_offset, NULL, NULL, NULL,
        T, max_blocks, eps, rope_theta, tail_buf, pooled_k_q, pooled_k_s, stream);
}

extern "C" cudaError_t qw_qsa_prep_kv_chunk_i8_paged_mrope(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *q_norm, const uint16_t *k_norm,
    int start_pos, int rope_offset, const int32_t *d_pos3d,
    const int32_t *d_blk_table,
    int T, int hot_blocks, float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, const int32_t *vram_slot,
    cudaStream_t stream
) {
    if (T <= 0 || start_pos < 0 || hot_blocks <= 0 || vram_slot == NULL) return cudaErrorInvalidValue;
    dim3 grid(qg_interleaved != NULL ? 18 : 2, T);
    qpf_prep_qkv_chunk_i8_kernel<<<grid, 256, 0, stream>>>(
        qg_interleaved, k_raw, v_raw, q_norm, k_norm, start_pos, rope_offset, d_pos3d, d_blk_table,
        T, hot_blocks, eps, rope_theta, q_out, gate_out, vram_kv, host_kv_dev, vram_slot);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_prep_kv_chunk_i8_fast_mrope(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *q_norm, const uint16_t *k_norm,
    int start_pos, int rope_offset, const int32_t *d_pos3d,
    int T, int hot_blocks, float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, int32_t *vram_slot,
    cudaStream_t stream
) {
    if (T <= 0 || start_pos < 0 || hot_blocks <= 0) return cudaErrorInvalidValue;
    int b_open_first = (start_pos + 3) >> 2;
    int b_open_last = (start_pos + T - 1) >> 2;
    int num_open = b_open_last - b_open_first + 1;

    /* If chunk spans more newly opened blocks than hot_blocks, fall back to sequential naive eviction (1D only). */
    if (num_open > hot_blocks) {
        if (d_pos3d != NULL) return cudaErrorInvalidValue;
        return qw_qsa_prep_kv_chunk_i8_naive_ex(
            qg_interleaved, k_raw, v_raw, q_norm, k_norm, start_pos, rope_offset, T, hot_blocks,
            eps, rope_theta, q_out, gate_out, vram_kv, host_kv_dev, vram_slot, stream);
    }

    if (num_open > 0) {
        qpf_vram_slot_advance_kernel<<<1, 256, 0, stream>>>(b_open_first, num_open, hot_blocks, vram_slot);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    dim3 grid(qg_interleaved != NULL ? 18 : 2, T);
    qpf_prep_qkv_chunk_i8_kernel<<<grid, 256, 0, stream>>>(
        qg_interleaved, k_raw, v_raw, q_norm, k_norm, start_pos, rope_offset, d_pos3d, NULL,
        T, hot_blocks, eps, rope_theta, q_out, gate_out, vram_kv, host_kv_dev, vram_slot);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_prep_kv_chunk_i8_fast_ex(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *q_norm, const uint16_t *k_norm,
    int start_pos, int rope_offset, int T, int hot_blocks, float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, int32_t *vram_slot,
    cudaStream_t stream
) {
    return qw_qsa_prep_kv_chunk_i8_fast_mrope(
        qg_interleaved, k_raw, v_raw, q_norm, k_norm, start_pos, rope_offset, NULL, T, hot_blocks,
        eps, rope_theta, q_out, gate_out, vram_kv, host_kv_dev, vram_slot, stream);
}

extern "C" cudaError_t qw_qsa_prep_kv_chunk_i8_fast(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *q_norm, const uint16_t *k_norm,
    int start_pos, int T, int hot_blocks, float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, int32_t *vram_slot,
    cudaStream_t stream
) {
    return qw_qsa_prep_kv_chunk_i8_fast_ex(
        qg_interleaved, k_raw, v_raw, q_norm, k_norm, start_pos, 0, T, hot_blocks, eps, rope_theta,
        q_out, gate_out, vram_kv, host_kv_dev, vram_slot, stream);
}

extern "C" cudaError_t qw_qsa_attn_chunk_i8_paged_quant(
    const uint16_t *q, const uint16_t *gate,
    qw_kv_tiered *kv, int qsa_layer_idx,
    const int32_t *topk_indices, uint16_t *attn_gated_out,
    int8_t *out_q, float *out_s,
    int start_pos, int T, int force_cold_stage, cudaStream_t stream
) {
    int max_nl = (kv && kv->num_layers > 0 && kv->num_layers <= QW_KV_MAX_QSA_LAYERS)
                     ? kv->num_layers : QW_KV_NUM_QSA_LAYERS;
    int do_quant = (out_q != NULL && out_s != NULL);
    if (T <= 0 || start_pos < 0 || !kv || qsa_layer_idx < 0 || qsa_layer_idx >= max_nl ||
        (!do_quant && attn_gated_out == NULL)) {
        return cudaErrorInvalidValue;
    }
    const qw_kv_block_i8 *vram_kv = kv->vram_kv[qsa_layer_idx];
    const qw_kv_block_i8 *host_kv_dev = kv->host_kv_dev[qsa_layer_idx];
    const int32_t *vram_slot = kv->vram_slot[qsa_layer_idx];

    /* Deduplicated unique cold-block PCIe gather when context has spilled past hot_blocks (or paged cold blocks exist). */
    int use_cold_stage = (kv->has_host_tier && host_kv_dev != NULL &&
                          kv->cold_seen != NULL && kv->cold_map != NULL &&
                          kv->cold_list != NULL && kv->cold_cnt != NULL &&
                          kv->cold_stage != NULL &&
                          (force_cold_stage || ((start_pos + T + 3) >> 2) > kv->hot_blocks));
    const int attn_sub_max = use_cold_stage ? 82 : T;
    const int multi_sub_cold = (use_cold_stage && T > attn_sub_max);
    size_t seen_bytes = (((size_t)kv->max_blocks + 31u) / 32u) * sizeof(uint32_t);
    cudaError_t err;
    for (int sub = 0; sub < T; sub += attn_sub_max) {
        int sub_t = T - sub;
        if (sub_t > attn_sub_max) sub_t = attn_sub_max;
        const int32_t *topk_sub = topk_indices + (size_t)sub * (size_t)QW_QSA_TOPK_LEN;
        const uint16_t *q_sub = q + (size_t)sub * 4096u;
        const uint16_t *gate_sub = gate + (size_t)sub * 4096u;
        uint16_t *out_sub = (attn_gated_out != NULL) ? (attn_gated_out + (size_t)sub * 4096u) : NULL;
        int8_t *oq_sub = do_quant ? (out_q + (size_t)sub * 4096u) : NULL;
        float *os_sub = do_quant ? (out_s + (size_t)sub * 32u) : NULL;

        if (use_cold_stage) {
            int dedup_blocks = (sub_t * 515 + 255) / 256;
            if (dedup_blocks > 512) dedup_blocks = 512;
            if (sub == 0) {
                qpf_cold_dedup_mark_kernel<<<dedup_blocks, 256, 0, stream>>>(
                    topk_sub, vram_slot, sub_t, kv->cold_seen, kv->cold_map, kv->cold_list, kv->cold_cnt);
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;

                int gather_blocks = sub_t * 515;
                if (gather_blocks > QW_KV_COLD_STAGE_CAP) gather_blocks = QW_KV_COLD_STAGE_CAP;
                qpf_cold_gather_stage_kernel<<<gather_blocks, 256, 0, stream>>>(
                    host_kv_dev, kv->cold_list, kv->cold_cnt, kv->cold_stage, 0);
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;
            } else {
                /* Retain overlapping staged cold blocks across sub-batches (0 PCIe re-fetch on hits!). */
                err = cudaMemsetAsync(kv->cold_seen, 0, seen_bytes, stream);
                if (err != cudaSuccess) return err;
                qpf_cold_mark_sub_seen_kernel<<<dedup_blocks, 256, 0, stream>>>(
                    topk_sub, vram_slot, sub_t, kv->cold_seen);
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;

                int is_first_carry = (sub == attn_sub_max) ? 1 : 0;
                qpf_cold_evict_prepare_kernel<<<1, 256, 0, stream>>>(
                    kv->cold_seen, kv->cold_map, kv->cold_list, kv->cold_cnt, is_first_carry);
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;

                qpf_cold_alloc_new_kernel<<<dedup_blocks, 256, 0, stream>>>(
                    topk_sub, vram_slot, sub_t, kv->cold_seen, kv->cold_map, kv->cold_list, kv->cold_cnt);
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;

                qpf_cold_gather_stage_kernel<<<QW_KV_COLD_STAGE_CAP, 256, 0, stream>>>(
                    host_kv_dev, kv->cold_list, kv->cold_cnt, kv->cold_stage, 1);
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;
            }
        }

        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            uint64_t dev_bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
            if (dev_bit == 0ULL || (g_qpf_attn_carveout_mask.load(std::memory_order_acquire) & dev_bit) == 0ULL) {
                cudaFuncSetAttribute(qpf_attn_chunk_i8_tc_kernel<false>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(qpf_attn_chunk_i8_tc_kernel<true>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                if (dev_bit != 0ULL) g_qpf_attn_carveout_mask.fetch_or(dev_bit, std::memory_order_release);
            }
        }
        dim3 attn_grid(sub_t, 2);
        if (do_quant) {
            qpf_attn_chunk_i8_tc_kernel<true><<<attn_grid, 256, 0, stream>>>(
                q_sub, gate_sub, vram_kv,
                use_cold_stage ? kv->cold_stage : NULL,
                host_kv_dev, vram_slot,
                use_cold_stage ? kv->cold_map : NULL,
                topk_sub, out_sub, oq_sub, os_sub, sub_t);
        } else {
            qpf_attn_chunk_i8_tc_kernel<false><<<attn_grid, 256, 0, stream>>>(
                q_sub, gate_sub, vram_kv,
                use_cold_stage ? kv->cold_stage : NULL,
                host_kv_dev, vram_slot,
                use_cold_stage ? kv->cold_map : NULL,
                topk_sub, out_sub, NULL, NULL, sub_t);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    if (use_cold_stage) {
        err = cudaMemsetAsync(kv->cold_seen, 0, seen_bytes, stream);
        if (err != cudaSuccess) return err;
        qpf_cold_dedup_clear_kernel<<<QW_KV_COLD_STAGE_CAP / 256, 256, 0, stream>>>(
            kv->cold_list, kv->cold_cnt, kv->cold_map, multi_sub_cold ? 1 : 0);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        err = cudaMemsetAsync(kv->cold_cnt, 0, sizeof(uint32_t), stream);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

extern "C" cudaError_t qw_qsa_attn_chunk_i8_paged(
    const uint16_t *q, const uint16_t *gate,
    qw_kv_tiered *kv, int qsa_layer_idx,
    const int32_t *topk_indices, uint16_t *attn_gated_out,
    int start_pos, int T, int force_cold_stage, cudaStream_t stream
) {
    return qw_qsa_attn_chunk_i8_paged_quant(
        q, gate, kv, qsa_layer_idx, topk_indices, attn_gated_out, NULL, NULL,
        start_pos, T, force_cold_stage, stream);
}

extern "C" cudaError_t qw_qsa_attn_chunk_i8_fast(
    const uint16_t *q, const uint16_t *gate,
    qw_kv_tiered *kv, int qsa_layer_idx,
    const int32_t *topk_indices, uint16_t *attn_gated_out,
    int start_pos, int T, cudaStream_t stream
) {
    return qw_qsa_attn_chunk_i8_paged(
        q, gate, kv, qsa_layer_idx, topk_indices, attn_gated_out, start_pos, T, 0, stream);
}
