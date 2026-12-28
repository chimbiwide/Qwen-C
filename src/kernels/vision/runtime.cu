#include "vision_internal.cuh"

#include <stdio.h>

/* ======================= 4. RUNTIME LIFECYCLE & DOUBLE-BUFFERED ENCODE ======================= */

extern "C" int qw_vision_runtime_init(qw_vision_runtime *rt, const qw_vision_weights *vw) {
    if (!rt || !vw || !vw->loaded) return -1;
    if (vw->block_stride == 0 || vw->block_stride > (SIZE_MAX / 2u) || vw->pre_bytes > vw->block_stride) {
        return -1;
    }
    memset(rt, 0, sizeof(*rt));
    size_t need = 2u * vw->block_stride;
    if (vw->merger_bytes > need) need = vw->merger_bytes;
    if (vw->pre_bytes > need) need = vw->pre_bytes;
    if (cudaStreamCreateWithFlags(&rt->copy_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&rt->dma_done[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&rt->dma_done[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&rt->comp_done[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&rt->comp_done[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc((void **)&rt->d_stage, need) != cudaSuccess) {
        qw_vision_runtime_free(rt);
        return -1;
    }
    rt->stage_bytes = need;
    rt->initialized = 1;
    qw_vis_attn_configure_smem();
    qw_vis_gemm_configure_smem();
    return 0;
}

extern "C" void qw_vision_runtime_free(qw_vision_runtime *rt) {
    if (!rt) return;
    if (rt->d_act_pool) cudaFree(rt->d_act_pool);
    if (rt->d_stage) cudaFree(rt->d_stage);
    for (int i = 0; i < 2; i++) {
        if (rt->dma_done[i]) cudaEventDestroy(rt->dma_done[i]);
        if (rt->comp_done[i]) cudaEventDestroy(rt->comp_done[i]);
    }
    if (rt->copy_stream) cudaStreamDestroy(rt->copy_stream);
    memset(rt, 0, sizeof(*rt));
}

extern "C" int qw_vision_encode_bf16(
    qw_vision_runtime *rt,
    const qw_vision_weights *vw,
    const uint16_t *h_patches_bf16,
    int grid_h,
    int grid_w,
    uint16_t *h_out_embeds_bf16,
    uint16_t *h_out_last_h_opt,
    cudaStream_t stream
) {
    if (!rt || !rt->initialized || !vw || !vw->loaded || !h_patches_bf16 || !h_out_embeds_bf16) return -1;
    if (grid_h <= 0 || grid_w <= 0 || (grid_h & 1) != 0 || (grid_w & 1) != 0) return -1;
    int64_t N64 = (int64_t)grid_h * (int64_t)grid_w;
    if (N64 <= 0 || N64 > 65536) return -1;
    int N = (int)N64;
    int N_merged = N / 4;
    const float eps = 1e-6f;
    const int tile_chunk = (N < 2048) ? N : 2048;

    /* Activation workspace (lazily pooled up to 128 MiB within strict VRAM headroom):
     *   - d_hidden [N, 1152] + d_norm [N, 1152] (aliased with d_attn_out once QKV completes!)
     *   - Phase B (attn): d_Q/K/V [16, N, 72] fp16 + d_Qs/Ks/Vs [16, N] f32 + d_qkv [<=2048, 3456]
     *   - Phase C (mlp): tiled d_mlp [<=2048, 4304] (17 MiB)
     *   Peak for 1080p (N=8160) = 109 MiB; peak for 4K (N=32640) = 381 MiB (transient).
     */
    uint16_t *d_patches = NULL, *d_hidden = NULL, *d_norm = NULL;
    uint16_t *d_qkv = NULL, *d_Q = NULL, *d_K = NULL, *d_V = NULL;
    float *d_Qs = NULL, *d_Ks = NULL, *d_Vs = NULL;
    uint16_t *d_attn_out = NULL, *d_mlp = NULL, *d_m1 = NULL, *d_out = NULL;
    float2 *d_rope_cs = NULL;

    size_t sz_patches  = (size_t)N * 1536u * 2u;
    size_t sz_h        = (size_t)N * 1152u * 2u;
    size_t sz_qkv_s    = (size_t)N * 16u * sizeof(float);
    size_t sz_rope     = (size_t)N * 36u * sizeof(float2);
    size_t sz_qkv_tile = (size_t)tile_chunk * 3456u * 2u;
    size_t sz_mlp      = (size_t)tile_chunk * 4304u * 2u;
    size_t sz_m1       = (size_t)N_merged * 4608u * 2u;
    size_t sz_out      = (size_t)N_merged * 2048u * 2u;

    /* Alias mutually exclusive phases into one single workspace buffer. */
    size_t off = 0;
    auto take = [&](size_t bytes) -> size_t {
        size_t cur = (off + 255u) & ~(size_t)255u;
        off = cur + bytes;
        return cur;
    };
    size_t o_hidden   = take(sz_h);
    size_t o_norm     = take(sz_h);
    size_t o_rope     = take(sz_rope);
    size_t o_phase = (off + 255u) & ~(size_t)255u;
    size_t p_attn_end = o_phase;
    size_t o_Q   = p_attn_end; p_attn_end = ((o_Q   + sz_h)        + 255u) & ~(size_t)255u;
    size_t o_K   = p_attn_end; p_attn_end = ((o_K   + sz_h)        + 255u) & ~(size_t)255u;
    size_t o_V   = p_attn_end; p_attn_end = ((o_V   + sz_h)        + 255u) & ~(size_t)255u;
    size_t o_Qs  = p_attn_end; p_attn_end = ((o_Qs  + sz_qkv_s)    + 255u) & ~(size_t)255u;
    size_t o_Ks  = p_attn_end; p_attn_end = ((o_Ks  + sz_qkv_s)    + 255u) & ~(size_t)255u;
    size_t o_Vs  = p_attn_end; p_attn_end = ((o_Vs  + sz_qkv_s)    + 255u) & ~(size_t)255u;
    size_t o_qkv = p_attn_end; p_attn_end = ((o_qkv + sz_qkv_tile) + 255u) & ~(size_t)255u;

    size_t p_mrg_end = o_phase;
    size_t o_m1  = p_mrg_end; p_mrg_end = ((o_m1  + sz_m1)  + 255u) & ~(size_t)255u;
    size_t o_out = p_mrg_end; p_mrg_end = ((o_out + sz_out) + 255u) & ~(size_t)255u;

    size_t total_act = p_attn_end;
    if (o_phase + sz_patches > total_act) total_act = o_phase + sz_patches;
    if (o_phase + sz_mlp > total_act) total_act = o_phase + sz_mlp;
    if (p_mrg_end > total_act) total_act = p_mrg_end;

    /* Smart activation pool: reuse cached buffer when large enough; lazily grow up to 128 MiB
     * ONLY when total device VRAM stays safely <= 23.25 GiB; fall back to transient alloc for 4K. */
    uint8_t *d_act = NULL;
    int free_d_act = 0;
    if (rt->d_act_pool != NULL && rt->act_pool_bytes >= total_act) {
        d_act = rt->d_act_pool;
    } else {
        int can_pool = 0;
        if (total_act <= VIS_ACT_POOL_MAX_BYTES) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                size_t used_b = total_b - free_b;
                size_t projected = (used_b > rt->act_pool_bytes ? (used_b - rt->act_pool_bytes) : 0u) + total_act;
                if (projected <= VIS_VRAM_POOL_CAP_BYTES) can_pool = 1;
            }
        }
        if (rt->d_act_pool != NULL) {
            cudaFree(rt->d_act_pool);
            rt->d_act_pool = NULL;
            rt->act_pool_bytes = 0;
        }
        if (cudaMalloc((void **)&d_act, total_act) != cudaSuccess) {
            fprintf(stderr, "qw_vision_encode_bf16: cudaMalloc(%zu) failed for grid (%d,%d)\n", total_act, grid_h, grid_w);
            return -1;
        }
        if (can_pool) {
            rt->d_act_pool = d_act;
            rt->act_pool_bytes = total_act;
        } else {
            free_d_act = 1;
        }
    }

    d_hidden   = (uint16_t *)(d_act + o_hidden);
    d_norm     = (uint16_t *)(d_act + o_norm);
    d_rope_cs  = (float2 *)(d_act + o_rope);
    d_attn_out = d_norm; /* d_norm is dead after tiled QKV+RoPE finishes! */
    d_patches  = (uint16_t *)(d_act + o_phase);
    d_Q        = (uint16_t *)(d_act + o_Q);
    d_K        = (uint16_t *)(d_act + o_K);
    d_V        = (uint16_t *)(d_act + o_V);
    d_Qs       = (float *)(d_act + o_Qs);
    d_Ks       = (float *)(d_act + o_Ks);
    d_Vs       = (float *)(d_act + o_Vs);
    d_qkv      = (uint16_t *)(d_act + o_qkv);
    d_mlp      = (uint16_t *)(d_act + o_phase);
    d_m1       = (uint16_t *)(d_act + o_m1);
    d_out      = (uint16_t *)(d_act + o_out);

    int rc = 0;
    uint8_t *d_blk[2] = { rt->d_stage, rt->d_stage + vw->block_stride };

    /* Stage 0: Upload pre-block weights (patch_embed + pos_embed) + patches into slot 0. */
    if (cudaMemcpyAsync(d_blk[0], vw->host_blob, vw->pre_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_patches, h_patches_bf16, sz_patches, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        rc = -1;
    }

    /* Prefetch block 0 into slot 1 & convert its 2D weights to FP16 on copy_stream concurrently! */
    int depth = vw->cfg.depth;
    if (rc == 0 && depth > 0) {
        if (cudaMemcpyAsync(d_blk[1], vw->host_blob + vw->blocks_base_offset, vw->block_stride,
                            cudaMemcpyHostToDevice, rt->copy_stream) != cudaSuccess ||
            qw_vis_convert_block_weights_f16(d_blk[1], vw, rt->copy_stream) != cudaSuccess ||
            cudaEventRecord(rt->dma_done[1], rt->copy_stream) != cudaSuccess) {
            rc = -1;
        }
    }

    if (rc == 0) {
        uint16_t *pe_w = (uint16_t *)(d_blk[0] + vw->patch_embed_w_off);
        const uint16_t *pe_b = (const uint16_t *)(d_blk[0] + vw->patch_embed_b_off);
        const uint16_t *pos_e = (const uint16_t *)(d_blk[0] + vw->pos_embed_off);
        if (qw_vis_convert_weights_f16(pe_w, 1152u * 1536u, stream) != cudaSuccess ||
            qw_vis_launch_gemm(pe_w, pe_b, d_patches, NULL, d_hidden, N, 1152, 1536, VIS_ACT_NONE, stream) != cudaSuccess ||
            qw_vis_launch_pos_embed_add(d_hidden, pos_e, grid_h, grid_w, N, stream) != cudaSuccess ||
            qw_vis_launch_precompute_rope(d_rope_cs, grid_h, grid_w, N, vw->cfg.rope_theta, stream) != cudaSuccess ||
            cudaEventRecord(rt->comp_done[0], stream) != cudaSuccess) {
            rc = -1;
        }
    }

    /* 27 ViT blocks with double-buffered async PCIe streaming + overlapped FP16 weight conversion! */
    for (int l = 0; l < depth && rc == 0; l++) {
        int slot = (l + 1) & 1;       /* block 0 is in slot 1, block 1 in slot 0, ... */
        int next_slot = slot ^ 1;

        if (l + 1 < depth) {
            const uint8_t *h_next = vw->host_blob + vw->blocks_base_offset + (size_t)(l + 1) * vw->block_stride;
            if (cudaStreamWaitEvent(rt->copy_stream, rt->comp_done[next_slot], 0) != cudaSuccess ||
                cudaMemcpyAsync(d_blk[next_slot], h_next, vw->block_stride,
                                cudaMemcpyHostToDevice, rt->copy_stream) != cudaSuccess ||
                qw_vis_convert_block_weights_f16(d_blk[next_slot], vw, rt->copy_stream) != cudaSuccess ||
                cudaEventRecord(rt->dma_done[next_slot], rt->copy_stream) != cudaSuccess) {
                rc = -1;
                break;
            }
        }

        if (cudaStreamWaitEvent(stream, rt->dma_done[slot], 0) != cudaSuccess) {
            rc = -1;
            break;
        }

        const uint8_t *base = d_blk[slot];
        const uint16_t *n1_w  = (const uint16_t *)(base + vw->blk_off.norm1_w);
        const uint16_t *n1_b  = (const uint16_t *)(base + vw->blk_off.norm1_b);
        const uint16_t *qkv_w = (const uint16_t *)(base + vw->blk_off.qkv_w);
        const uint16_t *qkv_b = (const uint16_t *)(base + vw->blk_off.qkv_b);
        const uint16_t *prj_w = (const uint16_t *)(base + vw->blk_off.proj_w);
        const uint16_t *prj_b = (const uint16_t *)(base + vw->blk_off.proj_b);
        const uint16_t *n2_w  = (const uint16_t *)(base + vw->blk_off.norm2_w);
        const uint16_t *n2_b  = (const uint16_t *)(base + vw->blk_off.norm2_b);
        const uint16_t *fc1_w = (const uint16_t *)(base + vw->blk_off.fc1_w);
        const uint16_t *fc1_b = (const uint16_t *)(base + vw->blk_off.fc1_b);
        const uint16_t *fc2_w = (const uint16_t *)(base + vw->blk_off.fc2_w);
        const uint16_t *fc2_b = (const uint16_t *)(base + vw->blk_off.fc2_b);

        /* Attention branch (tiled QKV GEMM + normalized FP16 split/RoPE keeps peak QKV scratch <= 13.5 MiB) */
        if (qw_vis_launch_layernorm_1152(d_hidden, n1_w, n1_b, d_norm, N, eps, stream) != cudaSuccess) {
            rc = -1;
            break;
        }
        for (int p0 = 0; p0 < N && rc == 0; p0 += tile_chunk) {
            int tc = N - p0;
            if (tc > tile_chunk) tc = tile_chunk;
            if (qw_vis_launch_gemm(qkv_w, qkv_b, d_norm + (size_t)p0 * 1152u, NULL,
                                   d_qkv, tc, 3456, 1152, VIS_ACT_NONE, stream) != cudaSuccess ||
                qw_vis_launch_split_qkv_rope(d_qkv, d_rope_cs, d_Q, d_K, d_V, d_Qs, d_Ks, d_Vs,
                                             p0, tc, N, stream) != cudaSuccess) {
                rc = -1;
                break;
            }
        }
        if (rc != 0) break;
        if (qw_vis_launch_flash_attn_d72(d_Q, d_K, d_V, d_Qs, d_Ks, d_Vs, d_attn_out, N, stream) != cudaSuccess ||
            qw_vis_launch_gemm(prj_w, prj_b, d_attn_out, d_hidden, d_hidden, N, 1152, 1152, VIS_ACT_NONE, stream) != cudaSuccess) {
            rc = -1;
            break;
        }

        /* MLP branch (chunked along N so peak MLP scratch stays <= 17 MiB) */
        if (qw_vis_launch_layernorm_1152(d_hidden, n2_w, n2_b, d_norm, N, eps, stream) != cudaSuccess) {
            rc = -1;
            break;
        }
        for (int p0 = 0; p0 < N && rc == 0; p0 += tile_chunk) {
            int tc = N - p0;
            if (tc > tile_chunk) tc = tile_chunk;
            if (qw_vis_launch_gemm(fc1_w, fc1_b, d_norm + (size_t)p0 * 1152u, NULL,
                                   d_mlp, tc, 4304, 1152, VIS_ACT_GELU_TANH, stream) != cudaSuccess ||
                qw_vis_launch_gemm(fc2_w, fc2_b, d_mlp, d_hidden + (size_t)p0 * 1152u,
                                   d_hidden + (size_t)p0 * 1152u, tc, 1152, 4304, VIS_ACT_NONE, stream) != cudaSuccess) {
                rc = -1;
            }
        }
        if (rc == 0 && cudaEventRecord(rt->comp_done[slot], stream) != cudaSuccess) {
            rc = -1;
            break;
        }
    }

    if (rc == 0 && h_out_last_h_opt != NULL) {
        if (cudaMemcpyAsync(h_out_last_h_opt, d_hidden, sz_h, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            rc = -1;
        }
    }

    /* Post-block Merger (streamed into rt->d_stage after final block finishes). */
    if (rc == 0) {
        if (cudaMemcpyAsync(rt->d_stage, vw->host_blob + vw->merger_base_offset, vw->merger_bytes,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            rc = -1;
        } else {
            const uint16_t *mn_w  = (const uint16_t *)(rt->d_stage + vw->merger_norm_w_rel);
            const uint16_t *mn_b  = (const uint16_t *)(rt->d_stage + vw->merger_norm_b_rel);
            uint16_t *mf1_w       = (uint16_t *)(rt->d_stage + vw->merger_fc1_w_rel);
            const uint16_t *mf1_b = (const uint16_t *)(rt->d_stage + vw->merger_fc1_b_rel);
            uint16_t *mf2_w       = (uint16_t *)(rt->d_stage + vw->merger_fc2_w_rel);
            const uint16_t *mf2_b = (const uint16_t *)(rt->d_stage + vw->merger_fc2_b_rel);

            /* Pre-shuffle LayerNorm on [N, 1152], then view as [N/4, 4608] -> fc1+GELU -> fc2 -> [N/4, 2048]. */
            if (qw_vis_launch_layernorm_1152(d_hidden, mn_w, mn_b, d_norm, N, eps, stream) != cudaSuccess ||
                qw_vis_convert_weights_f16(mf1_w, 4608u * 4608u, stream) != cudaSuccess ||
                qw_vis_convert_weights_f16(mf2_w, 2048u * 4608u, stream) != cudaSuccess ||
                qw_vis_launch_gemm(mf1_w, mf1_b, d_norm, NULL, d_m1, N_merged, 4608, 4608, VIS_ACT_GELU_EXACT, stream) != cudaSuccess ||
                qw_vis_launch_gemm(mf2_w, mf2_b, d_m1, NULL, d_out, N_merged, 2048, 4608, VIS_ACT_NONE, stream) != cudaSuccess ||
                cudaMemcpyAsync(h_out_embeds_bf16, d_out, sz_out, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                rc = -1;
            }
        }
    }

    /* Always synchronize both streams before returning/freeing so copy_stream never races. */
    if (cudaStreamSynchronize(rt->copy_stream) != cudaSuccess) rc = -1;
    if (cudaStreamSynchronize(stream) != cudaSuccess) rc = -1;
    if (free_d_act) cudaFree(d_act);
    return rc;
}
