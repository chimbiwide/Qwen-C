#include "qsa_internal.cuh"

/*
 * Stage 12+ multi-CTA high-occupancy 2-stage top-512 selector (for max_comp > 8192):
 *   Partitions upper scores_buf (0 B extra VRAM!) to support widened dynamic sub_n (up to 114 at 1M,
 *   352 at 256K, 512 at 64K) with 100% SM occupancy and exact overflow fallback.
 */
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

/* ======================= INTERNAL LAUNCH HELPER ======================= */

cudaError_t qw_qpf_launch_select_mc_u16(
    const uint16_t *scores_u16, uint32_t *hist_batch,
    int32_t *strict_blk_all, int32_t *eq_blk_all, uint16_t *eq_key_all, uint32_t *meta_all,
    const int32_t *d_blk_table,
    int sub_start_pos, int sub_n, int score_stride_u16,
    int32_t *topk_out, cudaStream_t stream
) {
    size_t meta_bytes = (size_t)sub_n * (size_t)QPF_MC_META_STRIDE * sizeof(uint32_t);
    cudaError_t err = cudaMemsetAsync(meta_all, 0, meta_bytes, stream);
    if (err != cudaSuccess) return err;

    int s_x = (sub_n <= 64) ? 6 : ((sub_n >= 256) ? 2 : 4);
    dim3 s_grid(s_x, sub_n);
    qpf_idx_select_scan_u16_kernel<<<s_grid, 256, 0, stream>>>(
        scores_u16, hist_batch, sub_start_pos, sub_n, score_stride_u16,
        strict_blk_all, eq_blk_all, eq_key_all, meta_all);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    qpf_idx_select_fin_u16_kernel<<<sub_n, 256, 0, stream>>>(
        scores_u16, hist_batch, strict_blk_all, eq_blk_all, eq_key_all, meta_all, d_blk_table,
        sub_start_pos, sub_n, score_stride_u16, topk_out);
    return cudaGetLastError();
}
