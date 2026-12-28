#include "moe_tc.h"
#include "common.cuh"

#include <atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <string.h>

#define MOE_THREADS 256
#define MOE_K_TILE 128
#define MOE_STAGES 2
#define MOE_ENTRIES QW_MOE_TC_TILE_ENTRIES
#define MOE_WARP_ENTRIES (MOE_ENTRIES / 2)
#define MOE_WARP_ET (MOE_WARP_ENTRIES / 8)
#define MOE_EPI_STRIDE 65
#define MOE_DN_EPI_STRIDE 136

/* Full-rate sm_86 FP16 Tensor Core MMA (142 TFLOPS, 2.25x faster than f32.bf16!). */
__device__ __forceinline__ void moe_mma_f16_acc(
    uint32_t d[2], const uint32_t a[4], uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void moe_ldmatrix_x2(uint32_t b[2], const uint16_t *p) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(p);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(b[0]), "=r"(b[1])
        : "r"(addr));
}

template <int BYTES>
__device__ __forceinline__ void moe_cp_async(void *smem, const void *gmem, bool valid) {
    unsigned dst = (unsigned)__cvta_generic_to_shared(smem);
    int sz = valid ? BYTES : 0;
    if constexpr (BYTES == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(gmem), "r"(sz));
    } else if constexpr (BYTES == 8) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(dst), "l"(gmem), "r"(sz));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(gmem), "r"(sz));
    }
}

__device__ __forceinline__ void moe_cp_commit(void) {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void moe_cp_wait(void) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

/* Bank-conflict-free XOR swizzle for [64, 128] FP16 X tile (16-byte chunk c8 in 0..15). */
__device__ __forceinline__ int moe_x_swiz128(int row, int c8) {
    return (row << 7) + ((c8 ^ (row & 7)) << 3);
}

/* XOR swizzle for [R, 64] NVFP4 weight byte tile (16-byte chunk c16 in 0..3). */
__device__ __forceinline__ int moe_w_swiz64(int row, int c16) {
    return (row << 6) + ((c16 ^ (row & 3)) << 4);
}

/*
 * Pack OCP FP8-E4M3FN scale * 0.25 into FP16x2 (half2).
 * Max |e4m3| = 448 -> *0.25 = 112.0; min nonzero = 2^-9 -> *0.25 = 2^-11 (exact normal FP16!).
 * With |fp4| <= 6.0 and |X_norm| <= 1.0, K=64 FP16 sum is bounded by 64*6*112 = 43008 < 65504 (0 overflow!).
 */
__device__ __forceinline__ uint32_t moe_pack_e4m3_qtr_h2(uint8_t scale_code) {
    float sc = qw_fp8_e4m3_to_f32(scale_code);
    float q = isfinite(sc) ? (sc * 0.25f) : 0.0f;
    __half2 h2 = __float2half2_rn(q);
    uint32_t u;
    memcpy(&u, &h2, sizeof(uint32_t));
    return u;
}

/*
 * Register-only exact NVFP4 -> scaled FP16x2 decode (0 smem LUT reads!).
 * All 8 FP4-E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} have FP16 low byte 0x00 and
 * high byte in {0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46}, exact in FP16.
 */
__device__ __forceinline__ void moe_decode_nvfp4_quad_f16(
    uint32_t c0, uint32_t c1, uint32_t scale_h2, uint32_t &out0, uint32_t &out1
) {
    uint32_t pair2 = (c0 & 0xFFu) | ((c1 & 0xFFu) << 8);
    uint32_t hi4 = __byte_perm(0x3E3C3800u, 0x46444240u, pair2 & 0x7777u);
    uint32_t s4  = __byte_perm(pair2 << 4, pair2, 0x5140u);
    uint32_t hs  = hi4 | (s4 & 0x80808080u);
    uint32_t v0  = __byte_perm(hs, 0u, 0x1404u);
    uint32_t v1  = __byte_perm(hs, 0u, 0x3424u);
    asm("mul.f16x2 %0, %1, %2;" : "=r"(out0) : "r"(v0), "r"(scale_h2));
    asm("mul.f16x2 %0, %1, %2;" : "=r"(out1) : "r"(v1), "r"(scale_h2));
}

/* Pre-normalize BF16 x[T, 2048] -> per-64-elem normalized FP16 x_f16[T, 2048] + x_scale[T, 32] once! */
__global__ void moe_norm_bf16_to_f16_g64_kernel(
    const uint16_t * __restrict__ x,
    uint16_t * __restrict__ x_f16,
    float * __restrict__ x_scale,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; /* 0..255 -> 32 groups of 8 lanes (64 elems/group) */
    int grp = tid >> 3;
    int l8 = tid & 7;

    uint4 v = ((const uint4 *)(x + (size_t)t * 2048u))[tid];
    float f0 = __uint_as_float(v.x << 16), f1 = __uint_as_float(v.x & 0xFFFF0000u);
    float f2 = __uint_as_float(v.y << 16), f3 = __uint_as_float(v.y & 0xFFFF0000u);
    float f4 = __uint_as_float(v.z << 16), f5 = __uint_as_float(v.z & 0xFFFF0000u);
    float f6 = __uint_as_float(v.w << 16), f7 = __uint_as_float(v.w & 0xFFFF0000u);

    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                       fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    int ok = (amax >= 1e-35f && isfinite(amax));
    float inv = ok ? (1.0f / amax) : 0.0f;
    if (l8 == 0) x_scale[(size_t)t * 32u + (size_t)grp] = ok ? amax : 0.0f;

    __half2 h0 = __floats2half2_rn(f0 * inv, f1 * inv);
    __half2 h1 = __floats2half2_rn(f2 * inv, f3 * inv);
    __half2 h2 = __floats2half2_rn(f4 * inv, f5 * inv);
    __half2 h3 = __floats2half2_rn(f6 * inv, f7 * inv);
    uint4 out;
    memcpy(&out.x, &h0, 4); memcpy(&out.y, &h1, 4);
    memcpy(&out.z, &h2, 4); memcpy(&out.w, &h3, 4);
    ((uint4 *)(x_f16 + (size_t)t * 2048u))[tid] = out;
}

/* 1 warp per token register-only top-8 softmax router (NaN/-INF safe, lowest-index tie-break). */
__global__ void moe_router_topk_chunk_fast_kernel(
    const uint16_t * __restrict__ router_logits,
    int32_t * __restrict__ top_idx_out,
    uint16_t * __restrict__ top_w_out,
    int T
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tok = blockIdx.x * 4 + warp;
    if (tok >= T) return;

    const uint16_t *rt = router_logits + (size_t)tok * 256u;
    float p[8];
    float local_max = -INFINITY;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        float v = qw_bf16_to_f32(rt[lane + k * 32]);
        p[k] = v;
        if (v > local_max) local_max = v;
    }
    float gmax = warp_max_f32(local_max);
    gmax = __shfl_sync(0xFFFFFFFFu, gmax, 0);

    float local_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        float d = p[k] - gmax;
        float e = isfinite(d) ? expf(d) : 0.0f;
        p[k] = e;
        local_sum += e;
    }
    float gsum = warp_sum_f32(local_sum);
    gsum = __shfl_sync(0xFFFFFFFFu, gsum, 0);
    float inv_sum = (gsum > 0.0f && isfinite(gsum)) ? (1.0f / gsum) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) p[k] = (inv_sum > 0.0f) ? (p[k] * inv_sum) : 0.0f;

    uint32_t used_mask = 0u;
    int32_t sel_idx[8];
    float sel_val[8];
    float top_sum = 0.0f;

    #pragma unroll
    for (int pick = 0; pick < 8; pick++) {
        float best_v = -INFINITY;
        int best_i = 256;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            if ((used_mask & (1u << k)) == 0u) {
                int idx = lane + k * 32;
                float v = p[k];
                if (best_i == 256 || v > best_v || (v == best_v && idx < best_i)) {
                    best_v = v;
                    best_i = idx;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (oi < 256 && (best_i == 256 || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        best_v = __shfl_sync(0xFFFFFFFFu, best_v, 0);
        best_i = __shfl_sync(0xFFFFFFFFu, best_i, 0);
        if (best_i >= 256) { best_i = 0; best_v = 0.0f; }

        if ((best_i & 31) == lane) {
            used_mask |= (1u << (best_i >> 5));
        }
        sel_idx[pick] = best_i;
        sel_val[pick] = best_v;
        top_sum += best_v;
    }

    if (lane == 0) {
        int32_t *oi = top_idx_out + (size_t)tok * 8u;
        uint16_t *ow = top_w_out + (size_t)tok * 8u;
        float inv_top = (top_sum > 0.0f && isfinite(top_sum)) ? (1.0f / top_sum) : 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            oi[k] = sel_idx[k];
            ow[k] = qw_f32_to_bf16((inv_top > 0.0f) ? (sel_val[k] * inv_top) : 0.0f);
        }
    }
}

/* Single-CTA grouping + work-item list builder (256 threads, zero host sync). */
__global__ void moe_group_work_kernel(
    const int32_t * __restrict__ top_idx,
    int T,
    int max_work,
    int32_t * __restrict__ exp_counts,
    int32_t * __restrict__ exp_offsets,
    int32_t * __restrict__ sorted_tok,
    int32_t * __restrict__ sorted_slot,
    int32_t * __restrict__ work_items
) {
    int tid = threadIdx.x; /* 0..255 */
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[257];
    __shared__ int32_t s_cur[256];

    s_cnt[tid] = 0;
    __syncthreads();

    int n_pairs = T * 8;
    for (int i = tid; i < n_pairs; i += 256) {
        int e = top_idx[i];
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int w = 0;
        for (int e = 0; e < 256; e++) {
            int c = s_cnt[e];
            s_off[e] = acc;
            s_cur[e] = acc;
            for (int off = 0; off < c && w < max_work; off += MOE_ENTRIES) {
                work_items[2 * w + 0] = e;
                work_items[2 * w + 1] = acc + off;
                w++;
            }
            acc += c;
        }
        s_off[256] = acc;
        while (w < max_work) {
            work_items[2 * w + 0] = -1;
            work_items[2 * w + 1] = 0;
            w++;
        }
    }
    __syncthreads();

    exp_counts[tid] = s_cnt[tid];
    exp_offsets[tid] = s_off[tid];
    if (tid == 0) exp_offsets[256] = s_off[256];

    for (int i = tid; i < n_pairs; i += 256) {
        int e = top_idx[i];
        int dst = atomicAdd(&s_cur[e], 1);
        sorted_tok[dst] = i >> 3;
        sorted_slot[dst] = i & 7;
    }
}

/*
 * Wave 2 Fused NVFP4 gate_up + SwiGLU + per-64 FP16 norm (MOE_K_TILE=128, 142 TFLOPS sm_86 TC):
 *   - 4 consecutive threads/row -> 64B coalesced weight cp.async.cg + 8B scale cp.async.ca (2x wider bursts, 16 iters!).
 *   - Consumes pre-normalized x_f16 via cp.async.cg into XOR-swizzled s_x (0 in-loop X norm, 0 bank conflicts!).
 *   - Emits per-64-col normalized FP16 exp_act + exp_act_scale directly into moe_down (10-bit FP16 precision, 0 extra pass!).
 */
struct gu_w_stage_t {
    uint8_t g_codes[64 * (MOE_K_TILE / 2)];   /* 4096 B (XOR-swizzled 16B chunks) */
    uint8_t u_codes[64 * (MOE_K_TILE / 2)];   /* 4096 B */
    uint8_t g_scales[64 * (MOE_K_TILE / 16)]; /*  512 B (8 scales/row) */
    uint8_t u_scales[64 * (MOE_K_TILE / 16)]; /*  512 B */
};

__device__ __forceinline__ void gu_issue_w_stage(
    gu_w_stage_t *st,
    const uint8_t *gu_qdata,
    const uint8_t *gu_scales,
    int expert,
    int row0,
    int k0
) {
    const size_t exp_q_base = (size_t)expert * (1024u * 1024u);
    const size_t exp_s_base = (size_t)expert * (1024u * 128u);

    int r = threadIdx.x >> 2;  /* 0..63 */
    int c16 = threadIdx.x & 3; /* 0..3 */
    int dst_off = moe_w_swiz64(r, c16);
    size_t g_off = exp_q_base + (size_t)(row0 + r) * 1024u + (size_t)(k0 >> 1) + (size_t)(c16 << 4);
    size_t u_off = exp_q_base + (size_t)(row0 + 512 + r) * 1024u + (size_t)(k0 >> 1) + (size_t)(c16 << 4);
    moe_cp_async<16>(st->g_codes + dst_off, gu_qdata + g_off, true);
    moe_cp_async<16>(st->u_codes + dst_off, gu_qdata + u_off, true);

    if (threadIdx.x < 128) {
        int is_up = threadIdx.x >> 6;
        int sr = threadIdx.x & 63;
        size_t s_off = exp_s_base + (size_t)(row0 + (is_up ? 512 : 0) + sr) * 128u + (size_t)(k0 >> 4);
        uint8_t *dst = is_up ? (st->u_scales + sr * 8) : (st->g_scales + sr * 8);
        moe_cp_async<8>(dst, gu_scales + s_off, true);
    }
    moe_cp_commit();
}

__device__ __forceinline__ void gu_issue_x_stage(
    uint16_t *s_x,
    float *s_x_scale,
    const int32_t *s_tok,
    const uint16_t *x_f16,
    const float *x_scale,
    int active_entries,
    int k0
) {
    #pragma unroll
    for (int p = 0; p < 4; p++) {
        int i = threadIdx.x + p * MOE_THREADS;
        int r = i >> 4;
        if (r < active_entries) {
            int c8 = i & 15;
            int tok = s_tok[r];
            bool valid = (tok >= 0);
            const uint16_t *src = valid ? (x_f16 + (size_t)tok * 2048u + (size_t)(k0 + (c8 << 3))) : x_f16;
            moe_cp_async<16>(s_x + moe_x_swiz128(r, c8), src, valid);
        }
    }
    if (threadIdx.x < active_entries) {
        int tok = s_tok[threadIdx.x];
        bool valid = (tok >= 0);
        const float *src = valid ? (x_scale + (size_t)tok * 32u + (size_t)(k0 >> 6)) : x_scale;
        moe_cp_async<8>(s_x_scale + threadIdx.x * 2, src, valid);
    }
    moe_cp_commit();
}

__global__ void __launch_bounds__(MOE_THREADS, 2) moe_gate_up_swiglu_nvfp4_tc_kernel(
    const uint16_t * __restrict__ x_f16,
    const float * __restrict__ x_scale,
    const int32_t * __restrict__ exp_offsets,
    const int32_t * __restrict__ sorted_tok,
    const int32_t * __restrict__ work_items,
    const uint8_t * __restrict__ gu_qdata,
    const uint8_t * __restrict__ gu_scales,
    const float * __restrict__ gu_tscale,
    uint16_t * __restrict__ exp_act_f16,
    float * __restrict__ exp_act_scale
) {
    int expert = work_items[2 * blockIdx.y + 0];
    if (expert < 0) return;

    __shared__ __align__(16) uint32_t s_e4m3_h2[256]; /* 1024 B */
    __shared__ __align__(16) int32_t s_tok[MOE_ENTRIES]; /* 256 B */
    __shared__ __align__(16) union {
        struct {
            gu_w_stage_t stages[MOE_STAGES];      /* 18,432 B */
            uint16_t x[MOE_ENTRIES * MOE_K_TILE]; /* 16,384 B (XOR-swizzled) */
            float x_scale[MOE_ENTRIES * 2];       /*    512 B */
        } run;
        float epi[MOE_ENTRIES * MOE_EPI_STRIDE];  /* 16,640 B */
    } smem;

    int row0 = blockIdx.x * 64;
    int e0 = work_items[2 * blockIdx.y + 1];
    int last = exp_offsets[expert + 1];
    if (last > e0 + MOE_ENTRIES) last = e0 + MOE_ENTRIES;
    int n_entries = last - e0;
    int active_entries = (n_entries + 7) & ~7;

    gu_issue_w_stage(&smem.run.stages[0], gu_qdata, gu_scales, expert, row0, 0);
    s_e4m3_h2[threadIdx.x] = moe_pack_e4m3_qtr_h2((uint8_t)threadIdx.x);
    if (threadIdx.x < MOE_ENTRIES) {
        int e = e0 + threadIdx.x;
        s_tok[threadIdx.x] = (e < last) ? sorted_tok[e] : -1;
    }
    __syncthreads();
    gu_issue_x_stage(smem.run.x, smem.run.x_scale, s_tok, x_f16, x_scale, active_entries, 0);

    int warp = threadIdx.x >> 5;   /* 0..7 */
    int mw = warp >> 1;            /* 0..3 */
    int ew = warp & 1;             /* 0..1 */
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int lt = lane & 3;
    int r_lo = mw * 16 + g;
    int r_hi = r_lo + 8;
    int b_er_off = lane & 7;
    int b_c8 = (lane >> 3) & 1;

    int total_et = (n_entries + 7) >> 3;
    int my_et = (total_et > ew) ? (((total_et - 1 - ew) >> 1) + 1) : 0;

    float g_acc[MOE_WARP_ET][4] = {{0.0f}};
    float u_acc[MOE_WARP_ET][4] = {{0.0f}};

    int st_idx = 0;
    for (int k0 = 0; k0 < 2048; k0 += MOE_K_TILE) {
        int next_idx = st_idx ^ 1;
        bool has_next = (k0 + MOE_K_TILE) < 2048;

        moe_cp_wait<0>();
        __syncthreads();

        if (has_next) {
            gu_issue_w_stage(&smem.run.stages[next_idx], gu_qdata, gu_scales, expert, row0, k0 + MOE_K_TILE);
        }

        if (my_et > 0) {
            const gu_w_stage_t *cur = &smem.run.stages[st_idx];
            #pragma unroll
            for (int kh = 0; kh < 2; kh++) {
                uint32_t gd[MOE_WARP_ET][2] = {{0u, 0u}};
                uint32_t ud[MOE_WARP_ET][2] = {{0u, 0u}};
                #pragma unroll
                for (int ks_sub = 0; ks_sub < 4; ks_sub++) {
                    int ks = (kh << 2) + ks_sub;
                    int c16 = ks >> 1;
                    int h8 = (ks & 1) << 3;
                    int lo_off = moe_w_swiz64(r_lo, c16) + h8 + lt;
                    int hi_off = moe_w_swiz64(r_hi, c16) + h8 + lt;
                    uint32_t ag[4], au[4];

                    uint32_t sg_lo = s_e4m3_h2[cur->g_scales[r_lo * 8 + ks]];
                    uint32_t sg_hi = s_e4m3_h2[cur->g_scales[r_hi * 8 + ks]];
                    moe_decode_nvfp4_quad_f16(cur->g_codes[lo_off], cur->g_codes[lo_off + 4], sg_lo, ag[0], ag[2]);
                    moe_decode_nvfp4_quad_f16(cur->g_codes[hi_off], cur->g_codes[hi_off + 4], sg_hi, ag[1], ag[3]);

                    uint32_t su_lo = s_e4m3_h2[cur->u_scales[r_lo * 8 + ks]];
                    uint32_t su_hi = s_e4m3_h2[cur->u_scales[r_hi * 8 + ks]];
                    moe_decode_nvfp4_quad_f16(cur->u_codes[lo_off], cur->u_codes[lo_off + 4], su_lo, au[0], au[2]);
                    moe_decode_nvfp4_quad_f16(cur->u_codes[hi_off], cur->u_codes[hi_off + 4], su_hi, au[1], au[3]);

                    int k_c8 = (ks << 1) + b_c8;
                    #pragma unroll
                    for (int et = 0; et < MOE_WARP_ET; et++) {
                        if (et >= my_et) break;
                        int e_tile = et * 2 + ew;
                        uint32_t b[2];
                        moe_ldmatrix_x2(b, smem.run.x + moe_x_swiz128(e_tile * 8 + b_er_off, k_c8));
                        moe_mma_f16_acc(gd[et], ag, b[0], b[1]);
                        moe_mma_f16_acc(ud[et], au, b[0], b[1]);
                    }
                }
                #pragma unroll
                for (int et = 0; et < MOE_WARP_ET; et++) {
                    if (et >= my_et) break;
                    int e_base = (et * 2 + ew) * 8 + 2 * lt;
                    float xs0 = smem.run.x_scale[e_base * 2 + kh];
                    float xs1 = smem.run.x_scale[(e_base + 1) * 2 + kh];
                    __half2 gh0, gh1, uh0, uh1;
                    memcpy(&gh0, &gd[et][0], 4); memcpy(&gh1, &gd[et][1], 4);
                    memcpy(&uh0, &ud[et][0], 4); memcpy(&uh1, &ud[et][1], 4);
                    float2 gf0 = __half22float2(gh0), gf1 = __half22float2(gh1);
                    float2 uf0 = __half22float2(uh0), uf1 = __half22float2(uh1);
                    g_acc[et][0] = fmaf(gf0.x, xs0, g_acc[et][0]);
                    g_acc[et][1] = fmaf(gf0.y, xs1, g_acc[et][1]);
                    g_acc[et][2] = fmaf(gf1.x, xs0, g_acc[et][2]);
                    g_acc[et][3] = fmaf(gf1.y, xs1, g_acc[et][3]);
                    u_acc[et][0] = fmaf(uf0.x, xs0, u_acc[et][0]);
                    u_acc[et][1] = fmaf(uf0.y, xs1, u_acc[et][1]);
                    u_acc[et][2] = fmaf(uf1.x, xs0, u_acc[et][2]);
                    u_acc[et][3] = fmaf(uf1.y, xs1, u_acc[et][3]);
                }
            }
        }
        __syncthreads();
        if (has_next) {
            gu_issue_x_stage(smem.run.x, smem.run.x_scale, s_tok, x_f16, x_scale, active_entries, k0 + MOE_K_TILE);
        }
        st_idx = next_idx;
    }

    if (my_et > 0) {
        float scale_out = 4.0f * gu_tscale[expert];
        #pragma unroll
        for (int et = 0; et < MOE_WARP_ET; et++) {
            if (et >= my_et) break;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int local_e = (et * 2 + ew) * 8 + 2 * lt + (k & 1);
                if (local_e < n_entries) {
                    int row_local = mw * 16 + g + (k >> 1) * 8;
                    float gv = g_acc[et][k] * scale_out;
                    float uv = u_acc[et][k] * scale_out;
                    smem.epi[local_e * MOE_EPI_STRIDE + row_local] = f32_silu(gv) * uv;
                }
            }
        }
    }
    __syncthreads();

    for (int er = warp; er < n_entries; er += 8) {
        float f0 = smem.epi[er * MOE_EPI_STRIDE + lane * 2 + 0];
        float f1 = smem.epi[er * MOE_EPI_STRIDE + lane * 2 + 1];
        float amax = fmaxf(fabsf(f0), fabsf(f1));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        int ok = (amax >= 1e-35f && isfinite(amax));
        float inv = ok ? (1.0f / amax) : 0.0f;
        if (lane == 0) {
            exp_act_scale[(size_t)(e0 + er) * 8u + (size_t)blockIdx.x] = ok ? amax : 0.0f;
        }
        __half2 h2 = __floats2half2_rn(f0 * inv, f1 * inv);
        uint32_t u;
        memcpy(&u, &h2, 4);
        ((uint32_t *)(exp_act_f16 + (size_t)(e0 + er) * 512u + (size_t)row0))[lane] = u;
    }
}

/*
 * Wave 2 NVFP4 down_proj Full-Rate FP16-Accum TC kernel (MOE_K_TILE=128, 4 iters, 142 TFLOPS):
 *   - 4 consecutive threads/row -> 64B coalesced dn_qdata cp.async.cg (2x wider bursts, half the iterations!).
 *   - Preloads all K=512 dn_scales (4 KB) AND all 64x8 exp_act_scale (2 KB) once in prologue!
 *   - Streams exp_out stores with __stcs so 16 MB writes don't thrash L2 for active weight CTAs.
 */
struct dn_w_stage_t {
    uint8_t codes[128 * (MOE_K_TILE / 2)]; /* 8192 B (XOR-swizzled 16B chunks) */
};

__device__ __forceinline__ void dn_issue_w_stage(
    dn_w_stage_t *st,
    const uint8_t *dn_qdata,
    int expert,
    int row0,
    int k0
) {
    const size_t exp_q_base = (size_t)expert * (2048u * 256u);
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        int i = threadIdx.x + p * MOE_THREADS;
        int r = i >> 2;
        int c16 = i & 3;
        size_t off = exp_q_base + (size_t)(row0 + r) * 256u + (size_t)(k0 >> 1) + (size_t)(c16 << 4);
        moe_cp_async<16>(st->codes + moe_w_swiz64(r, c16), dn_qdata + off, true);
    }
    moe_cp_commit();
}

__device__ __forceinline__ void dn_issue_x_stage(
    uint16_t *s_x,
    const uint16_t *exp_act_f16,
    int e0,
    int last,
    int active_entries,
    int k0
) {
    #pragma unroll
    for (int p = 0; p < 4; p++) {
        int i = threadIdx.x + p * MOE_THREADS;
        int r = i >> 4;
        if (r < active_entries) {
            int c8 = i & 15;
            int entry = e0 + r;
            bool valid = (entry < last);
            const uint16_t *src = valid ? (exp_act_f16 + (size_t)entry * 512u + (size_t)(k0 + (c8 << 3))) : exp_act_f16;
            moe_cp_async<16>(s_x + moe_x_swiz128(r, c8), src, valid);
        }
    }
    moe_cp_commit();
}

__global__ void __launch_bounds__(MOE_THREADS, 2) moe_down_nvfp4_tc_kernel(
    const uint16_t * __restrict__ exp_act_f16,
    const float * __restrict__ exp_act_scale,
    const int32_t * __restrict__ exp_offsets,
    const int32_t * __restrict__ sorted_tok,
    const int32_t * __restrict__ sorted_slot,
    const int32_t * __restrict__ work_items,
    const uint8_t * __restrict__ dn_qdata,
    const uint8_t * __restrict__ dn_scales,
    const float * __restrict__ dn_tscale,
    uint16_t * __restrict__ exp_out
) {
    int expert = work_items[2 * blockIdx.y + 0];
    if (expert < 0) return;

    __shared__ __align__(16) uint32_t s_e4m3_h2[256]; /* 1024 B */
    __shared__ __align__(16) union {
        struct {
            uint8_t dn_scales[128 * 32];             /*  4,096 B */
            dn_w_stage_t stages[MOE_STAGES];         /* 16,384 B */
            uint16_t x[MOE_ENTRIES * MOE_K_TILE];    /* 16,384 B */
            float x_scale[MOE_ENTRIES * 8];          /*  2,048 B */
        } run;
        struct {
            uint16_t epi[MOE_ENTRIES * MOE_DN_EPI_STRIDE];
            int32_t pair[MOE_ENTRIES];
        } out;
    } smem;

    int row0 = blockIdx.x * 128;
    int e0 = work_items[2 * blockIdx.y + 1];
    int last = exp_offsets[expert + 1];
    if (last > e0 + MOE_ENTRIES) last = e0 + MOE_ENTRIES;
    int n_entries = last - e0;
    int active_entries = (n_entries + 7) & ~7;

    {
        const size_t exp_s_base = (size_t)expert * (2048u * 32u);
        int r = threadIdx.x >> 1;
        int p = (threadIdx.x & 1) * 16;
        moe_cp_async<16>(smem.run.dn_scales + r * 32 + p,
                         dn_scales + exp_s_base + (size_t)(row0 + r) * 32u + (size_t)p, true);
    }
    if (threadIdx.x < 128) {
        int r = threadIdx.x >> 1;
        int h = (threadIdx.x & 1) * 4;
        bool valid = (e0 + r) < last;
        const float *src = valid ? (exp_act_scale + (size_t)(e0 + r) * 8u + (size_t)h) : exp_act_scale;
        moe_cp_async<16>(smem.run.x_scale + r * 8 + h, src, valid);
    }
    dn_issue_w_stage(&smem.run.stages[0], dn_qdata, expert, row0, 0);
    dn_issue_x_stage(smem.run.x, exp_act_f16, e0, last, active_entries, 0);
    s_e4m3_h2[threadIdx.x] = moe_pack_e4m3_qtr_h2((uint8_t)threadIdx.x);

    int warp = threadIdx.x >> 5;
    int mw = warp >> 1;
    int ew = warp & 1;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int lt = lane & 3;
    int b_er_off = lane & 7;
    int b_c8 = (lane >> 3) & 1;

    int r0_lo = mw * 32 + g;
    int r0_hi = r0_lo + 8;
    int r1_lo = r0_lo + 16;
    int r1_hi = r1_lo + 8;

    int total_et = (n_entries + 7) >> 3;
    int my_et = (total_et > ew) ? (((total_et - 1 - ew) >> 1) + 1) : 0;

    float acc[2][MOE_WARP_ET][4] = {{{0.0f}}};

    int st_idx = 0;
    for (int k0 = 0; k0 < 512; k0 += MOE_K_TILE) {
        int next_idx = st_idx ^ 1;
        bool has_next = (k0 + MOE_K_TILE) < 512;

        moe_cp_wait<0>();
        __syncthreads();

        if (has_next) {
            dn_issue_w_stage(&smem.run.stages[next_idx], dn_qdata, expert, row0, k0 + MOE_K_TILE);
        }

        if (my_et > 0) {
            const dn_w_stage_t *cur = &smem.run.stages[st_idx];
            int sc_base = k0 >> 4;
            int xsc_base = k0 >> 6;
            #pragma unroll
            for (int kh = 0; kh < 2; kh++) {
                uint32_t d0[MOE_WARP_ET][2] = {{0u, 0u}};
                uint32_t d1[MOE_WARP_ET][2] = {{0u, 0u}};
                #pragma unroll
                for (int ks_sub = 0; ks_sub < 4; ks_sub++) {
                    int ks = (kh << 2) + ks_sub;
                    int c16 = ks >> 1;
                    int h8 = (ks & 1) << 3;
                    int sc_c = sc_base + ks;
                    int off0_lo = moe_w_swiz64(r0_lo, c16) + h8 + lt;
                    int off0_hi = moe_w_swiz64(r0_hi, c16) + h8 + lt;
                    int off1_lo = moe_w_swiz64(r1_lo, c16) + h8 + lt;
                    int off1_hi = moe_w_swiz64(r1_hi, c16) + h8 + lt;
                    uint32_t a0[4], a1[4];

                    moe_decode_nvfp4_quad_f16(cur->codes[off0_lo], cur->codes[off0_lo + 4],
                                              s_e4m3_h2[smem.run.dn_scales[r0_lo * 32 + sc_c]], a0[0], a0[2]);
                    moe_decode_nvfp4_quad_f16(cur->codes[off0_hi], cur->codes[off0_hi + 4],
                                              s_e4m3_h2[smem.run.dn_scales[r0_hi * 32 + sc_c]], a0[1], a0[3]);
                    moe_decode_nvfp4_quad_f16(cur->codes[off1_lo], cur->codes[off1_lo + 4],
                                              s_e4m3_h2[smem.run.dn_scales[r1_lo * 32 + sc_c]], a1[0], a1[2]);
                    moe_decode_nvfp4_quad_f16(cur->codes[off1_hi], cur->codes[off1_hi + 4],
                                              s_e4m3_h2[smem.run.dn_scales[r1_hi * 32 + sc_c]], a1[1], a1[3]);

                    int k_c8 = (ks << 1) + b_c8;
                    #pragma unroll
                    for (int et = 0; et < MOE_WARP_ET; et++) {
                        if (et >= my_et) break;
                        int e_tile = et * 2 + ew;
                        uint32_t b[2];
                        moe_ldmatrix_x2(b, smem.run.x + moe_x_swiz128(e_tile * 8 + b_er_off, k_c8));
                        moe_mma_f16_acc(d0[et], a0, b[0], b[1]);
                        moe_mma_f16_acc(d1[et], a1, b[0], b[1]);
                    }
                }
                int xsc_c = xsc_base + kh;
                #pragma unroll
                for (int et = 0; et < MOE_WARP_ET; et++) {
                    if (et >= my_et) break;
                    int e_base = (et * 2 + ew) * 8 + 2 * lt;
                    float xs0 = smem.run.x_scale[e_base * 8 + xsc_c];
                    float xs1 = smem.run.x_scale[(e_base + 1) * 8 + xsc_c];
                    __half2 h00, h01, h10, h11;
                    memcpy(&h00, &d0[et][0], 4); memcpy(&h01, &d0[et][1], 4);
                    memcpy(&h10, &d1[et][0], 4); memcpy(&h11, &d1[et][1], 4);
                    float2 f00 = __half22float2(h00), f01 = __half22float2(h01);
                    float2 f10 = __half22float2(h10), f11 = __half22float2(h11);
                    acc[0][et][0] = fmaf(f00.x, xs0, acc[0][et][0]);
                    acc[0][et][1] = fmaf(f00.y, xs1, acc[0][et][1]);
                    acc[0][et][2] = fmaf(f01.x, xs0, acc[0][et][2]);
                    acc[0][et][3] = fmaf(f01.y, xs1, acc[0][et][3]);
                    acc[1][et][0] = fmaf(f10.x, xs0, acc[1][et][0]);
                    acc[1][et][1] = fmaf(f10.y, xs1, acc[1][et][1]);
                    acc[1][et][2] = fmaf(f11.x, xs0, acc[1][et][2]);
                    acc[1][et][3] = fmaf(f11.y, xs1, acc[1][et][3]);
                }
            }
        }
        __syncthreads();
        if (has_next) {
            dn_issue_x_stage(smem.run.x, exp_act_f16, e0, last, active_entries, k0 + MOE_K_TILE);
        }
        st_idx = next_idx;
    }

    if (threadIdx.x < n_entries) {
        int entry = e0 + threadIdx.x;
        smem.out.pair[threadIdx.x] = sorted_tok[entry] * 8 + sorted_slot[entry];
    }
    if (my_et > 0) {
        float scale_out = 4.0f * dn_tscale[expert];
        #pragma unroll
        for (int rt = 0; rt < 2; rt++) {
            #pragma unroll
            for (int et = 0; et < MOE_WARP_ET; et++) {
                if (et >= my_et) break;
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    int local_e = (et * 2 + ew) * 8 + 2 * lt + (k & 1);
                    if (local_e < n_entries) {
                        int row_local = mw * 32 + rt * 16 + g + (k >> 1) * 8;
                        smem.out.epi[local_e * MOE_DN_EPI_STRIDE + row_local] =
                            __bfloat16_as_ushort(__float2bfloat16_rn(acc[rt][et][k] * scale_out));
                    }
                }
            }
        }
    }
    __syncthreads();

    int total_v = n_entries * 16;
    for (int i = threadIdx.x; i < total_v; i += MOE_THREADS) {
        int er = i >> 4;
        int c8 = (i & 15) << 3;
        size_t pair_idx = (size_t)smem.out.pair[er];
        uint4 v = *reinterpret_cast<const uint4 *>(smem.out.epi + er * MOE_DN_EPI_STRIDE + c8);
        __stcs(reinterpret_cast<uint4 *>(exp_out + pair_idx * 2048u + (size_t)(row0 + c8)), v);
    }
}

__global__ void moe_weighted_reduce_tc_kernel(
    const uint16_t * __restrict__ exp_out,
    const uint16_t * __restrict__ top_w,
    uint16_t * __restrict__ moe_out,
    int T
) {
    int t = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 -> 8 bf16 each = 2048 */
    if (t >= T) return;

    __shared__ float s_w[8];
    if (tid < 8) s_w[tid] = qw_bf16_to_f32(top_w[(size_t)t * 8u + (size_t)tid]);
    __syncthreads();

    const uint4 *src = reinterpret_cast<const uint4 *>(exp_out + (size_t)t * 8u * 2048u) + tid;
    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 8; s++) {
        float w = s_w[s];
        uint4 v = __ldcs(src + (size_t)s * 256u);
        sum[0] = fmaf(w, __uint_as_float(v.x << 16), sum[0]);
        sum[1] = fmaf(w, __uint_as_float(v.x & 0xFFFF0000u), sum[1]);
        sum[2] = fmaf(w, __uint_as_float(v.y << 16), sum[2]);
        sum[3] = fmaf(w, __uint_as_float(v.y & 0xFFFF0000u), sum[3]);
        sum[4] = fmaf(w, __uint_as_float(v.z << 16), sum[4]);
        sum[5] = fmaf(w, __uint_as_float(v.z & 0xFFFF0000u), sum[5]);
        sum[6] = fmaf(w, __uint_as_float(v.w << 16), sum[6]);
        sum[7] = fmaf(w, __uint_as_float(v.w & 0xFFFF0000u), sum[7]);
    }
    uint4 out;
    __nv_bfloat162 p0 = __floats2bfloat162_rn(sum[0], sum[1]);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(sum[2], sum[3]);
    __nv_bfloat162 p2 = __floats2bfloat162_rn(sum[4], sum[5]);
    __nv_bfloat162 p3 = __floats2bfloat162_rn(sum[6], sum[7]);
    memcpy(&out.x, &p0, sizeof(uint32_t));
    memcpy(&out.y, &p1, sizeof(uint32_t));
    memcpy(&out.z, &p2, sizeof(uint32_t));
    memcpy(&out.w, &p3, sizeof(uint32_t));
    reinterpret_cast<uint4 *>(moe_out + (size_t)t * 2048u)[tid] = out;
}

static std::atomic<uint64_t> g_moe_tc_carveout_mask{0};

/* ======================= C EXPORTS ======================= */

extern "C" cudaError_t qw_moe_router_topk_chunk_fast(
    const uint16_t *router_logits, int32_t *top_idx_out, uint16_t *top_w_out,
    int T, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    int blocks = (T + 3) / 4;
    moe_router_topk_chunk_fast_kernel<<<blocks, 128, 0, stream>>>(router_logits, top_idx_out, top_w_out, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_experts_nvfp4_chunk_tc(
    const uint16_t *x, const int32_t *top_idx, const uint16_t *top_w,
    const uint8_t *gu_qdata, const uint8_t *gu_scales, const float *gu_tscale,
    const uint8_t *dn_qdata, const uint8_t *dn_scales, const float *dn_tscale,
    int32_t *exp_counts, int32_t *exp_offsets, int32_t *sorted_tok, int32_t *sorted_slot,
    int32_t *work_items, uint16_t *exp_act, uint16_t *exp_out, uint16_t *moe_out,
    int T, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;

    /* Ensure 100 KB shared memory partition so 36.6 KB / 39.9 KB kernels hit 2 CTAs/SM on sm_86. */
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        uint64_t dev_bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
        if (dev_bit == 0ULL || (g_moe_tc_carveout_mask.load(std::memory_order_acquire) & dev_bit) == 0ULL) {
            cudaFuncSetAttribute(moe_gate_up_swiglu_nvfp4_tc_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_down_nvfp4_tc_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            if (dev_bit != 0ULL) g_moe_tc_carveout_mask.fetch_or(dev_bit, std::memory_order_release);
        }
    }

    int max_work = QW_MOE_TC_MAX_WORK(T);
    moe_group_work_kernel<<<1, 256, 0, stream>>>(
        top_idx, T, max_work, exp_counts, exp_offsets, sorted_tok, sorted_slot, work_items);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* Park pre-normalized x_f16 [T, 2048] + x_scale [T, 32] in dead exp_out (alias-safe!). */
    uint16_t *x_f16 = ((const void *)x != (const void *)exp_out)
        ? exp_out
        : (exp_out + (size_t)T * 2048u);
    size_t x_scale_off = (((size_t)T * 2048u * sizeof(uint16_t) + 255u) & ~(size_t)255u);
    float *x_scale = (float *)((uint8_t *)x_f16 + x_scale_off);
    moe_norm_bf16_to_f16_g64_kernel<<<T, 256, 0, stream>>>(x, x_f16, x_scale, T);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* Park exp_act_scale [T*8, 8] FP32 (256*T B << 4096*T B) in dead moe_out during gate_up -> down! */
    float *exp_act_scale = (float *)moe_out;

    dim3 gu_grid(512 / 64, max_work);
    moe_gate_up_swiglu_nvfp4_tc_kernel<<<gu_grid, MOE_THREADS, 0, stream>>>(
        x_f16, x_scale, exp_offsets, sorted_tok, work_items,
        gu_qdata, gu_scales, gu_tscale, exp_act, exp_act_scale);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    dim3 dn_grid(2048 / 128, max_work);
    moe_down_nvfp4_tc_kernel<<<dn_grid, MOE_THREADS, 0, stream>>>(
        exp_act, exp_act_scale, exp_offsets, sorted_tok, sorted_slot, work_items,
        dn_qdata, dn_scales, dn_tscale, exp_out);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    moe_weighted_reduce_tc_kernel<<<T, 256, 0, stream>>>(exp_out, top_w, moe_out, T);
    return cudaGetLastError();
}
