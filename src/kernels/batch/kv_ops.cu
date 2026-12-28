#include "batch_internal.cuh"

/* ======================= 7. PAGED-KV HELPER KERNELS ======================= */

__global__ void bd_kv_paged_set_vram_slots_kernel(
    int32_t *const * __restrict__ d_vram_slot_ptrs,
    const int32_t * __restrict__ d_phys_blks,
    const int32_t * __restrict__ d_new_slots,
    const int32_t * __restrict__ d_evict_blks,
    int n_ops,
    int num_layers
) {
    int l = blockIdx.x;
    if (l >= num_layers) return;
    int32_t *vs = d_vram_slot_ptrs[l];
    if (!vs) return;

    /* Phase 1: evict old physical blocks -> -1. */
    if (d_evict_blks != NULL) {
        for (int i = threadIdx.x; i < n_ops; i += blockDim.x) {
            int32_t ev = d_evict_blks[i];
            if (ev >= 0) vs[ev] = -1;
        }
    }
    __syncthreads();

    /* Phase 2: assign new hot slots (or -1 if d_new_slots == NULL). */
    if (d_phys_blks != NULL) {
        for (int i = threadIdx.x; i < n_ops; i += blockDim.x) {
            int32_t pb = d_phys_blks[i];
            if (pb >= 0) {
                vs[pb] = (d_new_slots != NULL) ? d_new_slots[i] : -1;
            }
        }
    }
}

__global__ void bd_kv_paged_gather_pooled_kernel(
    const int8_t * __restrict__ pooled_k_q,
    const float * __restrict__ pooled_k_s,
    const int32_t * __restrict__ d_blk_table,
    int start_lb,
    int n_blocks,
    int8_t * __restrict__ out_q,
    float * __restrict__ out_s
) {
    int bi = blockIdx.x * 32 + (threadIdx.x >> 3); /* 32 blocks per 256-thread CTA (8 threads/blk = 128B) */
    int lane8 = threadIdx.x & 7;
    if (bi >= n_blocks) return;
    int32_t pb = d_blk_table[start_lb + bi];
    if (pb < 0) return;
    ((uint4 *)(out_q + (size_t)bi * 128u))[lane8] = ((const uint4 *)(pooled_k_q + (size_t)pb * 128u))[lane8];
    if (lane8 == 0) out_s[bi] = pooled_k_s[pb];
}

__global__ void bd_kv_paged_scatter_pooled_kernel(
    const int8_t * __restrict__ in_q,
    const float * __restrict__ in_s,
    const int32_t * __restrict__ d_blk_table,
    int start_lb,
    int n_blocks,
    int8_t * __restrict__ pooled_k_q,
    float * __restrict__ pooled_k_s
) {
    int bi = blockIdx.x * 32 + (threadIdx.x >> 3);
    int lane8 = threadIdx.x & 7;
    if (bi >= n_blocks) return;
    int32_t pb = d_blk_table[start_lb + bi];
    if (pb < 0) return;
    ((uint4 *)(pooled_k_q + (size_t)pb * 128u))[lane8] = ((const uint4 *)(in_q + (size_t)bi * 128u))[lane8];
    if (lane8 == 0) pooled_k_s[pb] = in_s[bi];
}

__global__ void bd_kv_paged_gather_vram_kernel(
    const qw_kv_block_i8 * __restrict__ vram_kv,
    const int32_t * __restrict__ vram_slot,
    const int32_t * __restrict__ d_blk_table,
    int start_lb,
    int n_blocks,
    qw_kv_block_i8 * __restrict__ out_kv
) {
    int bi = blockIdx.x;
    if (bi >= n_blocks) return;
    int32_t pb = d_blk_table[start_lb + bi];
    if (pb < 0) return;
    int32_t sl = vram_slot[pb];
    if (sl < 0) return;
    const uint4 *src = (const uint4 *)(vram_kv + (size_t)sl);
    uint4 *dst = (uint4 *)(out_kv + (size_t)bi);
    for (int i = threadIdx.x; i < (int)(sizeof(qw_kv_block_i8) / sizeof(uint4)); i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void bd_kv_paged_scatter_vram_kernel(
    const qw_kv_block_i8 * __restrict__ in_kv,
    const int32_t * __restrict__ vram_slot,
    const int32_t * __restrict__ d_blk_table,
    int start_lb,
    int n_blocks,
    qw_kv_block_i8 * __restrict__ vram_kv
) {
    int bi = blockIdx.x;
    if (bi >= n_blocks) return;
    int32_t pb = d_blk_table[start_lb + bi];
    if (pb < 0) return;
    int32_t sl = vram_slot[pb];
    if (sl < 0) return;
    const uint4 *src = (const uint4 *)(in_kv + (size_t)bi);
    uint4 *dst = (uint4 *)(vram_kv + (size_t)sl);
    for (int i = threadIdx.x; i < (int)(sizeof(qw_kv_block_i8) / sizeof(uint4)); i += blockDim.x) {
        dst[i] = src[i];
    }
}

extern "C" cudaError_t qw_kv_paged_set_vram_slots(
    int32_t *const *d_vram_slot_ptrs,
    const int32_t *d_phys_blks,
    const int32_t *d_new_slots,
    const int32_t *d_evict_blks,
    int n_ops,
    int num_layers,
    cudaStream_t stream
) {
    if (n_ops <= 0 || num_layers <= 0) return cudaSuccess;
    if (!d_vram_slot_ptrs) return cudaErrorInvalidValue;
    bd_kv_paged_set_vram_slots_kernel<<<num_layers, 256, 0, stream>>>(
        d_vram_slot_ptrs, d_phys_blks, d_new_slots, d_evict_blks, n_ops, num_layers);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_kv_paged_gather_pooled(
    const int8_t *pooled_k_q, const float *pooled_k_s,
    const int32_t *d_blk_table, int start_lb, int n_blocks,
    int8_t *out_q, float *out_s, cudaStream_t stream
) {
    if (n_blocks <= 0) return cudaSuccess;
    if (!pooled_k_q || !pooled_k_s || !d_blk_table || !out_q || !out_s || start_lb < 0) {
        return cudaErrorInvalidValue;
    }
    int blocks = (n_blocks + 31) / 32;
    bd_kv_paged_gather_pooled_kernel<<<blocks, 256, 0, stream>>>(
        pooled_k_q, pooled_k_s, d_blk_table, start_lb, n_blocks, out_q, out_s);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_kv_paged_scatter_pooled(
    const int8_t *in_q, const float *in_s,
    const int32_t *d_blk_table, int start_lb, int n_blocks,
    int8_t *pooled_k_q, float *pooled_k_s, cudaStream_t stream
) {
    if (n_blocks <= 0) return cudaSuccess;
    if (!in_q || !in_s || !d_blk_table || !pooled_k_q || !pooled_k_s || start_lb < 0) {
        return cudaErrorInvalidValue;
    }
    int blocks = (n_blocks + 31) / 32;
    bd_kv_paged_scatter_pooled_kernel<<<blocks, 256, 0, stream>>>(
        in_q, in_s, d_blk_table, start_lb, n_blocks, pooled_k_q, pooled_k_s);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_kv_paged_gather_vram(
    const qw_kv_block_i8 *vram_kv, const int32_t *vram_slot,
    const int32_t *d_blk_table, int start_lb, int n_blocks,
    qw_kv_block_i8 *out_kv, cudaStream_t stream
) {
    if (n_blocks <= 0) return cudaSuccess;
    if (!vram_kv || !vram_slot || !d_blk_table || !out_kv || start_lb < 0) {
        return cudaErrorInvalidValue;
    }
    bd_kv_paged_gather_vram_kernel<<<n_blocks, 256, 0, stream>>>(
        vram_kv, vram_slot, d_blk_table, start_lb, n_blocks, out_kv);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_kv_paged_scatter_vram(
    const qw_kv_block_i8 *in_kv, const int32_t *vram_slot,
    const int32_t *d_blk_table, int start_lb, int n_blocks,
    qw_kv_block_i8 *vram_kv, cudaStream_t stream
) {
    if (n_blocks <= 0) return cudaSuccess;
    if (!in_kv || !vram_slot || !d_blk_table || !vram_kv || start_lb < 0) {
        return cudaErrorInvalidValue;
    }
    bd_kv_paged_scatter_vram_kernel<<<n_blocks, 256, 0, stream>>>(
        in_kv, vram_slot, d_blk_table, start_lb, n_blocks, vram_kv);
    return cudaGetLastError();
}
