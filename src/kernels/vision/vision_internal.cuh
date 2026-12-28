#ifndef QWEN_KERNELS_VISION_INTERNAL_CUH
#define QWEN_KERNELS_VISION_INTERNAL_CUH

#include "vision.h"
#include "common.cuh"
#include "common/bf16.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* GEMM tiling and activation pool limits */
#define VIS_TILE_T 64
#define VIS_TILE_M 128
#define VIS_TILE_K 64
#define VIS_X_ELEMS (VIS_TILE_T * VIS_TILE_K)
#define VIS_W_ELEMS (VIS_TILE_M * VIS_TILE_K)
#define VIS_THREADS 256
#define VIS_ACT_POOL_MAX_BYTES (128u * 1024u * 1024u)
#define VIS_VRAM_POOL_CAP_BYTES ((size_t)(23.25 * 1024.0 * 1024.0 * 1024.0))

/* FlashAttention d=72 tiling */
#define VFA_BQ 64
#define VFA_BK 64
#define VFA_STRIDE 88 /* 176B = 44 banks -> 0 bank conflicts; cols 80..87 hold per-row FP32 scales! */

enum {
    VIS_ACT_NONE = 0,
    VIS_ACT_GELU_TANH = 1,
    VIS_ACT_GELU_EXACT = 2
};

/* Shared sm_86 PTX async copy / ldmatrix / FP16-accum MMA helpers */
__device__ __forceinline__ void vis_cp_async16(void *smem_ptr, const void *gmem_ptr, int valid) {
    unsigned int smem_addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void vis_cp_commit(void) {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N_WAIT>
__device__ __forceinline__ void vis_cp_wait(void) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

__device__ __forceinline__ void vis_ldmatrix_x4(uint32_t d[4], const uint16_t *smem_ptr) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}

__device__ __forceinline__ void vis_ldmatrix_x2(uint32_t d[2], const uint16_t *smem_ptr) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}

__device__ __forceinline__ void vis_ldmatrix_x4_trans(uint32_t d[4], const uint16_t *smem_ptr) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}

__device__ __forceinline__ void vis_ldmatrix_x2_trans(uint32_t d[2], const uint16_t *smem_ptr) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}

/* Full-rate sm_86 FP16-accum Tensor Core MMA (142 TFLOPS, 2.25x faster than f32.bf16!). */
__device__ __forceinline__ void vis_mma_f16_acc(
    uint32_t d[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* Internal cross-TU launch helpers */
void qw_vis_gemm_configure_smem(void);
cudaError_t qw_vis_convert_weights_f16(uint16_t *w, size_t n_elems, cudaStream_t st);
cudaError_t qw_vis_convert_block_weights_f16(uint8_t *base, const qw_vision_weights *vw, cudaStream_t st);
cudaError_t qw_vis_launch_gemm(
    const uint16_t *W_f16, const uint16_t *bias, const uint16_t *X, const uint16_t *res,
    uint16_t *Y, int T, int M, int K, int act_mode, cudaStream_t st
);

cudaError_t qw_vis_launch_pos_embed_add(
    uint16_t *hidden, const uint16_t *pos_emb, int grid_h, int grid_w, int N, cudaStream_t st
);
cudaError_t qw_vis_launch_layernorm_1152(
    const uint16_t *x, const uint16_t *w, const uint16_t *b, uint16_t *out, int N, float eps, cudaStream_t st
);
cudaError_t qw_vis_launch_precompute_rope(
    float2 *rope_cs, int grid_h, int grid_w, int N, float rope_theta, cudaStream_t st
);
cudaError_t qw_vis_launch_split_qkv_rope(
    const uint16_t *qkv, const float2 *rope_cs,
    uint16_t *Q_hm, uint16_t *K_hm, uint16_t *V_hm,
    float *Q_scale, float *K_scale, float *V_scale,
    int p_offset, int tc, int N, cudaStream_t st
);

void qw_vis_attn_configure_smem(void);
cudaError_t qw_vis_launch_flash_attn_d72(
    const uint16_t *Q_hm, const uint16_t *K_hm, const uint16_t *V_hm,
    const float *Q_scale, const float *K_scale, const float *V_scale,
    uint16_t *out, int N, cudaStream_t st
);

#endif
