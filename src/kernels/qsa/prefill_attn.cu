#include "qsa_internal.cuh"

#include <atomic>

/* ======================= DEDUPLICATED COLD-KV GATHER & TC SPARSE ATTENTION ======================= */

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
            f[2 * k + 0] = qw_bf16_lo(w[k]);
            f[2 * k + 1] = qw_bf16_hi(w[k]);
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
            float f0 = qw_bf16_lo(ov.x), f1 = qw_bf16_hi(ov.x);
            float f2 = qw_bf16_lo(ov.y), f3 = qw_bf16_hi(ov.y);
            float f4 = qw_bf16_lo(ov.z), f5 = qw_bf16_hi(ov.z);
            float f6 = qw_bf16_lo(ov.w), f7 = qw_bf16_hi(ov.w);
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

/* ======================= C EXPORTS ======================= */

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
