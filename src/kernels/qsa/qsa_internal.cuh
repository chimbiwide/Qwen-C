#ifndef QWEN_KERNELS_QSA_INTERNAL_CUH
#define QWEN_KERNELS_QSA_INTERNAL_CUH

#include "qsa_prefill.h"
#include "qsa_i8.h"
#include "qsa.h"
#include "qsa_fast.h"
#include "common.cuh"
#include "common/bf16.cuh"
#include "common/quant_i8.cuh"
#include "common/rope.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Shared prefill top-k selection buffer capacities */
#define QPF_EQ_SMEM_CAP 4096
#define QPF_FUSED_EQ_CAP 2048
#define QPF_MC_EQ_CAP 8192
#define QPF_MC_META_STRIDE 20 /* [0]=out_cnt [1]=eq_wr [2]=win_bin [3]=rem [4..19]=sub_hist[16] */

/* Shared sm_86 Tensor Core / cp.async / swizzle helpers for prefill indexer & sparse attention */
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

/* Internal cross-TU launch helpers for prefill indexer pipeline */
cudaError_t qw_qpf_launch_prep_iq_and_pool(
    const uint16_t *idx_qk, const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    int start_pos, int rope_offset, const int32_t *d_pos3d, int32_t *d_tail_pos3d,
    const int32_t *d_blk_table, int T, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s,
    int8_t *iq_q, float *iq_s, cudaStream_t stream
);

cudaError_t qw_qpf_launch_select_fused_u16(
    const uint16_t *scores_u16, const int32_t *d_blk_table,
    int sub_start_pos, int sub_n, int score_stride_u16,
    int32_t *topk_out, cudaStream_t stream
);

cudaError_t qw_qpf_launch_select_batch_u16(
    const uint16_t *scores_u16, uint32_t *hist_batch, const int32_t *d_blk_table,
    int sub_start_pos, int sub_n, int score_stride_u16,
    int32_t *topk_out, cudaStream_t stream
);

cudaError_t qw_qpf_launch_select_mc_u16(
    const uint16_t *scores_u16, uint32_t *hist_batch,
    int32_t *strict_blk_all, int32_t *eq_blk_all, uint16_t *eq_key_all, uint32_t *meta_all,
    const int32_t *d_blk_table,
    int sub_start_pos, int sub_n, int score_stride_u16,
    int32_t *topk_out, cudaStream_t stream
);

#endif
