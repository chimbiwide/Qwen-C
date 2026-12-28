#ifndef QWEN_KERNELS_GEMM_TC_H
#define QWEN_KERNELS_GEMM_TC_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Stage 6 sm_86 Tensor Core GEMMs (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32):
 *   Y[t, m] = sum_k W[m, k] * X[t, k]
 *   X: [T, K] bf16, Y: [T, M] bf16.
 * For INT8 weights, W_q is [M, K] int8 (exact in BF16) and W_s is [M] fp32 row scale.
 */
cudaError_t qw_gemm_i8_tc(
    const int8_t *W_q,
    const float *W_s,
    const uint16_t *X,
    uint16_t *Y,
    int T,
    int M,
    int K,
    cudaStream_t stream
);

/* Returns 1 unless QWEN_GEMM_W8A8=0 is set in the environment. */
int qw_gemm_i8_tc_use_w8a8(void);

/* Dynamic group-128 INT8xINT8 Tensor Core GEMM (mma.m16n8k32.s8) using caller-provided scratch. */
cudaError_t qw_quant_bf16_to_i8_g128(
    const uint16_t *X,
    int8_t *X_q,
    float *X_s,
    int T,
    int K,
    cudaStream_t stream
);

cudaError_t qw_gemm_i8_tc_preq(
    const int8_t *W_q,
    const float *W_s,
    const int8_t *X_q,
    const float *X_s,
    uint16_t *Y,
    int T,
    int M,
    int K,
    cudaStream_t stream
);

cudaError_t qw_gemm_bf16_tc(
    const uint16_t *W,
    const uint16_t *X,
    uint16_t *Y,
    int T,
    int M,
    int K,
    cudaStream_t stream
);

/* Fast vectorized chunked RMSNorm (1+w) and HC scatter-add for Stage 6 prefill. */
cudaError_t qw_rmsnorm_bf16_chunk_fast(
    const uint16_t *x,
    const uint16_t *w,
    uint16_t *out,
    int T,
    int groups,
    int dim,
    int weight_shared,
    float eps,
    cudaStream_t stream
);

cudaError_t qw_hc_scatter_add_chunk_fast(
    uint16_t *res_hc,
    const uint16_t *branch,
    const uint16_t *inject,
    int T,
    cudaStream_t stream
);

/* Fast vectorized chunked GDN gated RMSNorm ([T, 32, 128]) and 4x HC embed broadcast. */
cudaError_t qw_rmsnorm_gated_chunk_fast(
    const uint16_t *x,
    const uint16_t *z,
    const uint16_t *w,
    uint16_t *out,
    int T,
    float eps,
    cudaStream_t stream
);

/* Fused GDN gated RMSNorm + group-128 INT8 quant (0-ULP bit-exact!).
 * out_bf16 may be NULL to skip writing [T, 4096] bf16 when feeding out_proj W8A8 directly. */
cudaError_t qw_rmsnorm_gated_quant_g128_chunk_fast(
    const uint16_t *x,
    const uint16_t *z,
    const uint16_t *w,
    uint16_t *out_bf16,              /* optional [T, 4096] bf16 (NULL = skip BF16 store) */
    int8_t *out_q,                   /* [T, 4096] i8 */
    float *out_s,                    /* [T, 32] f32 */
    int T,
    float eps,
    cudaStream_t stream
);

cudaError_t qw_embed_repeat_hc_chunk_fast(
    const uint16_t *embed_in, /* [T, 2048] bf16 */
    uint16_t *res_hc_out,     /* [T, 8192] bf16 */
    int T,
    cudaStream_t stream
);

/* Fast Stage 6 chunked HC, PLE, and MoE-shared wrappers backed by Tensor Core GEMMs. */
cudaError_t qw_hc_mix_chunk_i8_fast(
    const uint16_t *res_hc,
    const uint16_t *hc_norm,
    const int8_t *mix_down_q,
    const float *mix_down_s,
    const int8_t *mix_up_q,
    const float *mix_up_s,
    const int8_t *block_inject_q,
    const float *block_inject_s,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    uint16_t *xn_buf,
    uint16_t *lo_buf,
    uint16_t *up_buf,
    int T,
    float eps,
    cudaStream_t stream
);

/* Fused prev_branch*prev_inject scatter-add into HC RMSNorm+inject AND optional fused group-128
 * INT8 quant of mixed_out into (mixed_q_out, mixed_s_out).
 * - prev_branch/prev_inject may be NULL to skip scatter-add (e.g. layer 0 / PLE layer).
 * - prev_inject MAY alias inject_out (in-place: read at top, written after __syncthreads).
 * - mixed_q_out/mixed_s_out MAY alias up_buf (up_buf is dead before mix_up_gate_mean runs). */
cudaError_t qw_hc_mix_chunk_i8_fused(
    uint16_t *res_hc,
    const uint16_t *prev_branch,     /* optional [T, 2048] bf16; NULL = skip scatter-add */
    const uint16_t *prev_inject,     /* optional [T, 4] bf16 (may alias inject_out); NULL = skip */
    const uint16_t *hc_norm,
    const int8_t *mix_down_q,
    const float *mix_down_s,
    const int8_t *mix_up_q,
    const float *mix_up_s,
    const int8_t *block_inject_q,
    const float *block_inject_s,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    uint16_t *xn_buf,
    uint16_t *lo_buf,
    uint16_t *up_buf,
    int8_t *mixed_q_out,             /* optional [T, 2048] i8 (may alias up_buf); NULL = skip quant */
    float *mixed_s_out,              /* optional [T, 16] f32 (may alias up_buf); NULL = skip quant */
    int T,
    float eps,
    cudaStream_t stream
);

cudaError_t qw_hc_mix_chunk_bf16_fast(
    const uint16_t *res_hc,
    const uint16_t *hc_norm,
    const uint16_t *mix_down,
    const uint16_t *mix_up,
    const uint16_t *block_inject,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    uint16_t *xn_buf,
    uint16_t *lo_buf,
    uint16_t *up_buf,
    int T,
    float eps,
    cudaStream_t stream
);

cudaError_t qw_ple_chunk_i8_fast(
    const uint16_t *ple_emb,
    const uint16_t *res_hc,
    const int8_t *key_proj_q,
    const float *key_proj_s,
    const int8_t *value_proj_q,
    const float *value_proj_s,
    const uint16_t *norm_key,
    const uint16_t *norm_query,
    const uint16_t *norm_conv,
    const uint16_t *conv1d_w,
    uint16_t *conv_state,
    uint16_t *ple_out,
    uint16_t *buf_key,
    uint16_t *buf_query,
    uint16_t *buf_val,
    uint16_t *buf_gated,
    uint16_t *buf_norm_conv,
    int T,
    float eps,
    cudaStream_t stream
);

cudaError_t qw_ple_chunk_bf16_fast(
    const uint16_t *ple_emb,
    const uint16_t *res_hc,
    const uint16_t *key_proj,
    const uint16_t *value_proj,
    const uint16_t *norm_key,
    const uint16_t *norm_query,
    const uint16_t *norm_conv,
    const uint16_t *conv1d_w,
    uint16_t *conv_state,
    uint16_t *ple_out,
    uint16_t *buf_key,
    uint16_t *buf_query,
    uint16_t *buf_val,
    uint16_t *buf_gated,
    uint16_t *buf_norm_conv,
    int T,
    float eps,
    cudaStream_t stream
);

cudaError_t qw_moe_shared_and_add_chunk_i8_fast(
    const uint16_t *cur,
    const uint16_t *moe_out,
    const int8_t *shared_gate_q,
    const float *shared_gate_s,
    const int8_t *shared_up_q,
    const float *shared_up_s,
    const int8_t *shared_down_q,
    const float *shared_down_s,
    const int8_t *shared_gate_inp_q,
    const float *shared_gate_inp_s,
    uint16_t *sh_gate,
    uint16_t *sh_up,
    uint16_t *sh_down,
    uint16_t *sh_scalar,
    uint16_t *branch_out,
    int T,
    cudaStream_t stream
);

/* Reuse pre-quantized (cur_q, cur_s) from mlp_hc in shared expert! */
cudaError_t qw_moe_shared_and_add_chunk_i8_preq(
    const uint16_t *cur,             /* [T, 2048] bf16 (for shared_gate_inp M=1) */
    const int8_t *cur_q,             /* [T, 2048] i8 */
    const float *cur_s,              /* [T, 16] f32 */
    const uint16_t *moe_out,
    const int8_t *shared_gate_q,
    const float *shared_gate_s,
    const int8_t *shared_up_q,
    const float *shared_up_s,
    const int8_t *shared_down_q,
    const float *shared_down_s,
    const int8_t *shared_gate_inp_q,
    const float *shared_gate_inp_s,
    uint16_t *sh_gate,
    uint16_t *sh_up,
    uint16_t *sh_down,
    uint16_t *sh_scalar,
    uint16_t *branch_out,
    int T,
    cudaStream_t stream
);

cudaError_t qw_moe_shared_and_add_chunk_bf16_fast(
    const uint16_t *cur,
    const uint16_t *moe_out,
    const uint16_t *shared_gate,
    const uint16_t *shared_up,
    const uint16_t *shared_down,
    const uint16_t *shared_gate_inp,
    uint16_t *sh_gate,
    uint16_t *sh_up,
    uint16_t *sh_down,
    uint16_t *sh_scalar,
    uint16_t *branch_out,
    int T,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
