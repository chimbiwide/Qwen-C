#define _DEFAULT_SOURCE
#include "weights_internal.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static size_t dtype_elem_size(const char *dtype) {
    if (strcmp(dtype, "bf16") == 0) return 2;
    if (strcmp(dtype, "f32") == 0) return 4;
    if (strcmp(dtype, "i64") == 0) return 8;
    if (strcmp(dtype, "fp8_e4m3") == 0 || strcmp(dtype, "nvfp4_u8") == 0 ||
        strcmp(dtype, "u8") == 0 || strcmp(dtype, "i8") == 0) return 1;
    return 0;
}

static const void *require_tensor(
    const qw_weights *w,
    const char *name,
    const char *dtype,
    int ndim,
    int64_t d0,
    int64_t d1,
    int64_t d2
) {
    const qw_tensor_desc *d = qw_weights_find(w, name);
    if (!d) {
        fprintf(stderr, "qw_weights: missing tensor '%s'\n", name);
        return NULL;
    }
    if (strcmp(d->dtype, dtype) != 0 || d->ndim != ndim) {
        fprintf(stderr, "qw_weights: tensor '%s' dtype/ndim mismatch (got %s ndim %d, want %s ndim %d)\n",
                name, d->dtype, d->ndim, dtype, ndim);
        return NULL;
    }
    int64_t want[3] = {d0, d1, d2};
    uint64_t elems = 1;
    for (int i = 0; i < ndim; i++) {
        if (want[i] >= 0 && d->shape[i] != want[i]) {
            fprintf(stderr, "qw_weights: tensor '%s' shape[%d] mismatch (got %lld, want %lld)\n",
                    name, i, (long long)d->shape[i], (long long)want[i]);
            return NULL;
        }
        elems *= (uint64_t)d->shape[i];
    }
    size_t esz = dtype_elem_size(dtype);
    if (esz == 0 || d->nbytes != elems * (uint64_t)esz) {
        fprintf(stderr, "qw_weights: tensor '%s' nbytes mismatch (got %llu, want %llu)\n",
                name, (unsigned long long)d->nbytes, (unsigned long long)(elems * (uint64_t)esz));
        return NULL;
    }
    const void *ptr = qw_weights_ptr(w, d);
    if (!ptr) {
        fprintf(stderr, "qw_weights: tensor '%s' out of bounds in '%s'\n", name, d->file);
    }
    return ptr;
}

static int read_dense_host_i64_async(const qw_weights *w, const char *name, int64_t *dst, size_t count) {
    const qw_tensor_desc *d = qw_weights_find(w, name);
    if (!d || strcmp(d->dtype, "i64") != 0 || d->nbytes != count * sizeof(int64_t)) {
        fprintf(stderr, "qw_weights: bad i64 metadata tensor '%s'\n", name);
        return -1;
    }
    const void *ptr = qw_weights_ptr(w, d);
    if (!ptr) return -1;
    if (w->on_gpu) {
        if (cudaMemcpyAsync(dst, ptr, d->nbytes, cudaMemcpyDeviceToHost, 0) != cudaSuccess) return -1;
    } else {
        memcpy(dst, ptr, d->nbytes);
    }
    return 0;
}

static int require_dense_mat(
    const qw_weights *w,
    const char *name,
    int64_t m,
    int64_t k,
    const uint16_t **bf16_out,
    qw_i8_mat *i8_out
) {
    if (!w->dense_is_int8) {
        *bf16_out = (const uint16_t *)require_tensor(w, name, "bf16", 2, m, k, -1);
        i8_out->q = NULL;
        i8_out->scale = NULL;
        return (*bf16_out != NULL) ? 0 : -1;
    }
    char sbuf[224];
    snprintf(sbuf, sizeof(sbuf), "%s.scale", name);
    *bf16_out = NULL;
    i8_out->q = (const int8_t *)require_tensor(w, name, "i8", 2, m, k, -1);
    i8_out->scale = (const float *)require_tensor(w, sbuf, "f32", 1, m, -1, -1);
    return (i8_out->q != NULL && i8_out->scale != NULL) ? 0 : -1;
}

static int bind_hc(const qw_weights *w, const char *prefix, int has_inject, qw_hc_weights *hc) {
    char buf[160];
    snprintf(buf, sizeof(buf), "%s.hc_norm.weight", prefix);
    hc->hc_norm = (const uint16_t *)require_tensor(w, buf, "bf16", 1, 8192, -1, -1);
    if (!hc->hc_norm) return -1;
    snprintf(buf, sizeof(buf), "%s.input_mix_weight_down.weight", prefix);
    if (require_dense_mat(w, buf, 256, 8192, &hc->mix_down, &hc->mix_down_i8) != 0) return -1;
    snprintf(buf, sizeof(buf), "%s.input_mix_weight_up.weight", prefix);
    if (require_dense_mat(w, buf, 8192, 256, &hc->mix_up, &hc->mix_up_i8) != 0) return -1;

    if (has_inject) {
        snprintf(buf, sizeof(buf), "%s.block_inject_weight.weight", prefix);
        if (require_dense_mat(w, buf, 4, 8192, &hc->block_inject, &hc->block_inject_i8) != 0) return -1;
    } else {
        hc->block_inject = NULL;
        hc->block_inject_i8.q = NULL;
        hc->block_inject_i8.scale = NULL;
    }
    return 0;
}

static int bind_nvfp4(const qw_weights *w, const char *prefix, int64_t n, int64_t k, qw_nvfp4_experts *ex) {
    char buf[160];
    snprintf(buf, sizeof(buf), "%s.qdata", prefix);
    ex->qdata = (const uint8_t *)require_tensor(w, buf, "nvfp4_u8", 3, 256, n, k / 2);
    snprintf(buf, sizeof(buf), "%s.scales", prefix);
    ex->scales = (const uint8_t *)require_tensor(w, buf, "fp8_e4m3", 3, 256, n, k / 16);
    snprintf(buf, sizeof(buf), "%s.tensor_scale", prefix);
    ex->tensor_scale = (const float *)require_tensor(w, buf, "f32", 1, 256, -1, -1);
    return (ex->qdata && ex->scales && ex->tensor_scale) ? 0 : -1;
}

QW_WINT_HIDDEN int qw_wint_bind_all(qw_weights *w) {
    w->host_embed_tokens = (const uint16_t *)require_tensor(
        w, "embed_tokens.weight", "bf16", 2, w->cfg.vocab_size, w->cfg.hidden_size, -1);
    if (!w->host_embed_tokens) return -1;
    if (require_dense_mat(w, "lm_head.weight", w->cfg.vocab_size, w->cfg.hidden_size,
                          &w->lm_head, &w->lm_head_i8) != 0) {
        return -1;
    }

    const qw_tensor_desc *ple_d = qw_weights_find(w, "layers.1.ple.ple_embedding.ngram_embedding.weight");
    if (!ple_d || strcmp(ple_d->dtype, "fp8_e4m3") != 0 || ple_d->ndim != 2 ||
        ple_d->shape[0] <= 0 || ple_d->shape[1] != 128 ||
        ple_d->nbytes != (uint64_t)ple_d->shape[0] * 128u) {
        fprintf(stderr, "qw_weights: bad PLE table descriptor\n");
        return -1;
    }
    w->ple_table_rows = ple_d->shape[0];
    w->host_ple_table = (const uint8_t *)qw_weights_ptr(w, ple_d);
    if (!w->host_ple_table) return -1;

    if (read_dense_host_i64_async(w, "layers.1.ple.ple_embedding.layer_multipliers",
                                  w->ple_multipliers, QW_PLE_NGRAM_SIZE) != 0 ||
        read_dense_host_i64_async(w, "layers.1.ple.ple_embedding.ngram_heads_offsets",
                                  w->ple_head_offsets, QW_PLE_NUM_HEADS) != 0 ||
        read_dense_host_i64_async(w, "layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
                                  w->ple_head_vocab_sizes, QW_PLE_NUM_HEADS) != 0) {
        return -1;
    }
    if (w->on_gpu && cudaStreamSynchronize(0) != cudaSuccess) {
        return -1;
    }
    for (int h = 0; h < QW_PLE_NUM_HEADS; h++) {
        if (w->ple_head_vocab_sizes[h] <= 0 || w->ple_head_offsets[h] < 0 ||
            w->ple_head_offsets[h] + w->ple_head_vocab_sizes[h] > w->ple_table_rows) {
            fprintf(stderr, "qw_weights: invalid PLE head %d range\n", h);
            return -1;
        }
    }
    qw_ple_div_init(w->ple_head_vocab_sizes, w->ple_head_div);

    if (require_dense_mat(w, "layers.1.ple.key_proj.weight", 8192, 2048,
                          &w->ple.key_proj, &w->ple.key_proj_i8) != 0 ||
        require_dense_mat(w, "layers.1.ple.value_proj.weight", 2048, 2048,
                          &w->ple.value_proj, &w->ple.value_proj_i8) != 0) {
        return -1;
    }
    w->ple.norm_key   = (const uint16_t *)require_tensor(w, "layers.1.ple.norm_key.weight", "bf16", 1, 8192, -1, -1);
    w->ple.norm_query = (const uint16_t *)require_tensor(w, "layers.1.ple.norm_query.weight", "bf16", 1, 8192, -1, -1);
    w->ple.norm_conv  = (const uint16_t *)require_tensor(w, "layers.1.ple.norm_conv.weight", "bf16", 1, 8192, -1, -1);
    w->ple.conv1d     = (const uint16_t *)require_tensor(w, "layers.1.ple.conv1d.weight", "bf16", 3, 8192, 1, 4);
    if (!w->ple.norm_key || !w->ple.norm_query || !w->ple.norm_conv || !w->ple.conv1d) {
        return -1;
    }

    if (bind_hc(w, "hyper_connection_mixer", 0, &w->final_hc) != 0) return -1;

    char pfx[160];
    char buf[192];
    for (int l = 0; l < QW_MAX_LAYERS; l++) {
        qw_layer_weights *lw = &w->layers[l];
        lw->is_qsa = ((l % 4) == 3);

        snprintf(pfx, sizeof(pfx), "layers.%d.attn_hyper_connection", l);
        if (bind_hc(w, pfx, 1, &lw->attn_hc) != 0) return -1;
        snprintf(pfx, sizeof(pfx), "layers.%d.mlp_hyper_connection", l);
        if (bind_hc(w, pfx, 1, &lw->mlp_hc) != 0) return -1;

        if (lw->is_qsa) {
            snprintf(buf, sizeof(buf), "layers.%d.self_attn.q_proj.weight", l);
            if (require_dense_mat(w, buf, 8192, 2048, &lw->qsa.q_proj, &lw->qsa.q_proj_i8) != 0) return -1;
            snprintf(buf, sizeof(buf), "layers.%d.self_attn.k_proj.weight", l);
            if (require_dense_mat(w, buf, 512, 2048, &lw->qsa.k_proj, &lw->qsa.k_proj_i8) != 0) return -1;
            snprintf(buf, sizeof(buf), "layers.%d.self_attn.v_proj.weight", l);
            if (require_dense_mat(w, buf, 512, 2048, &lw->qsa.v_proj, &lw->qsa.v_proj_i8) != 0) return -1;
            snprintf(buf, sizeof(buf), "layers.%d.self_attn.o_proj.weight", l);
            if (require_dense_mat(w, buf, 2048, 4096, &lw->qsa.o_proj, &lw->qsa.o_proj_i8) != 0) return -1;
            snprintf(buf, sizeof(buf), "layers.%d.self_attn.q_norm.weight", l);
            lw->qsa.q_norm = (const uint16_t *)require_tensor(w, buf, "bf16", 1, 256, -1, -1);
            snprintf(buf, sizeof(buf), "layers.%d.self_attn.k_norm.weight", l);
            lw->qsa.k_norm = (const uint16_t *)require_tensor(w, buf, "bf16", 1, 256, -1, -1);
            snprintf(buf, sizeof(buf), "layers.%d.self_attn.indexer.index_qk_proj.weight", l);
            if (require_dense_mat(w, buf, 640, 2048, &lw->qsa.idx_qk_proj, &lw->qsa.idx_qk_proj_i8) != 0) return -1;
            snprintf(buf, sizeof(buf), "layers.%d.self_attn.indexer.q_layernorm.weight", l);
            lw->qsa.idx_q_norm = (const uint16_t *)require_tensor(w, buf, "bf16", 1, 128, -1, -1);
            snprintf(buf, sizeof(buf), "layers.%d.self_attn.indexer.k_layernorm.weight", l);
            lw->qsa.idx_k_norm = (const uint16_t *)require_tensor(w, buf, "bf16", 1, 128, -1, -1);
            if (!lw->qsa.q_norm || !lw->qsa.k_norm || !lw->qsa.idx_q_norm || !lw->qsa.idx_k_norm) {
                return -1;
            }
        } else {
            snprintf(buf, sizeof(buf), "layers.%d.linear_attn.in_proj_qkv.weight", l);
            if (require_dense_mat(w, buf, 8192, 2048, &lw->gdn.in_proj_qkv, &lw->gdn.in_proj_qkv_i8) != 0) return -1;
            snprintf(buf, sizeof(buf), "layers.%d.linear_attn.in_proj_z.weight", l);
            if (require_dense_mat(w, buf, 4096, 2048, &lw->gdn.in_proj_z, &lw->gdn.in_proj_z_i8) != 0) return -1;
            snprintf(buf, sizeof(buf), "layers.%d.linear_attn.out_proj.weight", l);
            if (require_dense_mat(w, buf, 2048, 4096, &lw->gdn.out_proj, &lw->gdn.out_proj_i8) != 0) return -1;
            snprintf(buf, sizeof(buf), "layers.%d.linear_attn.in_proj_a.weight", l);
            if (require_dense_mat(w, buf, 32, 2048, &lw->gdn.in_proj_a, &lw->gdn.in_proj_a_i8) != 0) return -1;
            snprintf(buf, sizeof(buf), "layers.%d.linear_attn.in_proj_b.weight", l);
            if (require_dense_mat(w, buf, 32, 2048, &lw->gdn.in_proj_b, &lw->gdn.in_proj_b_i8) != 0) return -1;
            snprintf(buf, sizeof(buf), "layers.%d.linear_attn.conv1d.weight", l);
            lw->gdn.conv1d = (const uint16_t *)require_tensor(w, buf, "bf16", 3, 8192, 1, 4);
            snprintf(buf, sizeof(buf), "layers.%d.linear_attn.norm.weight", l);
            lw->gdn.norm = (const uint16_t *)require_tensor(w, buf, "bf16", 1, 128, -1, -1);
            snprintf(buf, sizeof(buf), "layers.%d.linear_attn.A_log", l);
            lw->gdn.a_log = (const uint16_t *)require_tensor(w, buf, "bf16", 1, 32, -1, -1);
            snprintf(buf, sizeof(buf), "layers.%d.linear_attn.dt_bias", l);
            lw->gdn.dt_bias = (const uint16_t *)require_tensor(w, buf, "bf16", 1, 32, -1, -1);
            if (!lw->gdn.conv1d || !lw->gdn.norm || !lw->gdn.a_log || !lw->gdn.dt_bias) {
                return -1;
            }
        }

        snprintf(buf, sizeof(buf), "layers.%d.mlp.gate.weight", l);
        if (require_dense_mat(w, buf, 256, 2048, &lw->moe.router_gate, &lw->moe.router_gate_i8) != 0) return -1;
        snprintf(pfx, sizeof(pfx), "layers.%d.mlp.experts.gate_up_proj", l);
        if (bind_nvfp4(w, pfx, 1024, 2048, &lw->moe.gate_up) != 0) return -1;
        snprintf(pfx, sizeof(pfx), "layers.%d.mlp.experts.down_proj", l);
        if (bind_nvfp4(w, pfx, 2048, 512, &lw->moe.down) != 0) return -1;

        snprintf(buf, sizeof(buf), "layers.%d.mlp.shared_expert.gate_proj.weight", l);
        if (require_dense_mat(w, buf, 512, 2048, &lw->moe.shared_gate, &lw->moe.shared_gate_i8) != 0) return -1;
        snprintf(buf, sizeof(buf), "layers.%d.mlp.shared_expert.up_proj.weight", l);
        if (require_dense_mat(w, buf, 512, 2048, &lw->moe.shared_up, &lw->moe.shared_up_i8) != 0) return -1;
        snprintf(buf, sizeof(buf), "layers.%d.mlp.shared_expert.down_proj.weight", l);
        if (require_dense_mat(w, buf, 2048, 512, &lw->moe.shared_down, &lw->moe.shared_down_i8) != 0) return -1;
        snprintf(buf, sizeof(buf), "layers.%d.mlp.shared_expert_gate.weight", l);
        if (require_dense_mat(w, buf, 1, 2048, &lw->moe.shared_gate_inp, &lw->moe.shared_gate_inp_i8) != 0) return -1;
    }
    return 0;
}

static int require_i8_mat(const qw_weights *w, const char *name, int64_t m, int64_t k, qw_i8_mat *out) {
    char sbuf[224];
    snprintf(sbuf, sizeof(sbuf), "%s.scale", name);
    out->q = (const int8_t *)require_tensor(w, name, "i8", 2, m, k, -1);
    out->scale = (const float *)require_tensor(w, sbuf, "f32", 1, m, -1, -1);
    return (out->q != NULL && out->scale != NULL) ? 0 : -1;
}

static int bind_hc_i8(const qw_weights *w, const char *prefix, int has_inject, qw_hc_weights *hc) {
    char buf[192];
    memset(hc, 0, sizeof(*hc));
    snprintf(buf, sizeof(buf), "%s.hc_norm.weight", prefix);
    hc->hc_norm = (const uint16_t *)require_tensor(w, buf, "bf16", 1, 8192, -1, -1);
    if (!hc->hc_norm) return -1;
    snprintf(buf, sizeof(buf), "%s.input_mix_weight_down.weight", prefix);
    if (require_i8_mat(w, buf, 256, 8192, &hc->mix_down_i8) != 0) return -1;
    snprintf(buf, sizeof(buf), "%s.input_mix_weight_up.weight", prefix);
    if (require_i8_mat(w, buf, 8192, 256, &hc->mix_up_i8) != 0) return -1;
    if (has_inject) {
        snprintf(buf, sizeof(buf), "%s.block_inject_weight.weight", prefix);
        if (require_i8_mat(w, buf, 4, 8192, &hc->block_inject_i8) != 0) return -1;
    }
    return 0;
}

QW_WINT_HIDDEN void qw_wint_free_mtp_storage(qw_weights *w) {
    if (w->mtp_descs) {
        for (size_t i = 0; i < w->n_mtp_descs; i++) {
            free(w->mtp_descs[i].name);
            free(w->mtp_descs[i].file);
        }
        free(w->mtp_descs);
        w->mtp_descs = NULL;
        w->n_mtp_descs = 0;
    }
    if (w->mtp_dense_map && w->mtp_dense_map != MAP_FAILED) munmap(w->mtp_dense_map, w->mtp_dense_map_size);
    if (w->mtp_experts_map && w->mtp_experts_map != MAP_FAILED) munmap(w->mtp_experts_map, w->mtp_experts_map_size);
    if (w->draft_lmhead_map && w->draft_lmhead_map != MAP_FAILED) munmap(w->draft_lmhead_map, w->draft_lmhead_map_size);
    if (w->mtp_dense_gpu) cudaFree(w->mtp_dense_gpu);
    if (w->mtp_experts_gpu) cudaFree(w->mtp_experts_gpu);
    if (w->draft_lmhead_gpu) cudaFree(w->draft_lmhead_gpu);
    w->mtp_dense_map = NULL; w->mtp_dense_map_size = 0;
    w->mtp_experts_map = NULL; w->mtp_experts_map_size = 0;
    w->draft_lmhead_map = NULL; w->draft_lmhead_map_size = 0;
    w->mtp_dense_gpu = NULL; w->mtp_dense_gpu_size = 0;
    w->mtp_experts_gpu = NULL; w->mtp_experts_gpu_size = 0;
    w->draft_lmhead_gpu = NULL; w->draft_lmhead_gpu_size = 0;
    memset(&w->mtp, 0, sizeof(w->mtp));
}

static void load_optional_draft_lmhead(qw_weights *w, const char *weights_dir) {
    char path[512];
    if (qw_wint_join_path(path, sizeof(path), weights_dir, "manifest_draft_lmhead.json") != 0) return;
    if (access(path, R_OK) != 0) return;

    size_t text_len = 0;
    char *text = qw_wint_read_text_file(path, &text_len);
    if (!text) return;
    qw_json *root = qw_json_parse(text, text_len);
    free(text);
    if (!root || root->type != QW_JSON_OBJECT) {
        qw_json_free(root);
        return;
    }

    int fmt_ver = 0, grp = 0;
    qw_tensor_desc *descs = NULL;
    size_t n_descs = 0;
    int ok = (qw_wint_req_i64(root, "format_version", &fmt_ver) == 0 && fmt_ver == 1 &&
              qw_wint_req_i64(root, "nvfp4_group_size", &grp) == 0 && grp == 16 &&
              qw_wint_parse_descs_into(root, &descs, &n_descs) == 0);
    qw_json_free(root);

    const qw_tensor_desc *dq = NULL, *ds = NULL, *dt = NULL;
    if (ok) {
        for (size_t i = 0; i < n_descs; i++) {
            if (strcmp(descs[i].file, "lm_head_draft_nvfp4.bin") != 0) continue;
            if (strcmp(descs[i].name, "lm_head.weight.qdata") == 0) dq = &descs[i];
            else if (strcmp(descs[i].name, "lm_head.weight.scales") == 0) ds = &descs[i];
            else if (strcmp(descs[i].name, "lm_head.weight.tensor_scale") == 0) dt = &descs[i];
        }
        int64_t V = w->cfg.vocab_size;
        int64_t H = w->cfg.hidden_size;
        ok = (V > 0 && H > 0 && (H % 16) == 0 && dq && ds && dt &&
              strcmp(dq->dtype, "nvfp4_u8") == 0 && dq->ndim == 2 && dq->shape[0] == V && dq->shape[1] == H / 2 &&
              dq->nbytes == (uint64_t)V * (uint64_t)(H / 2) && (dq->offset & 15u) == 0u &&
              strcmp(ds->dtype, "fp8_e4m3") == 0 && ds->ndim == 2 && ds->shape[0] == V && ds->shape[1] == H / 16 &&
              ds->nbytes == (uint64_t)V * (uint64_t)(H / 16) && (ds->offset & 3u) == 0u &&
              strcmp(dt->dtype, "f32") == 0 && dt->ndim == 1 && dt->shape[0] == 1 &&
              dt->nbytes == sizeof(float) && (dt->offset & 3u) == 0u);
    }

    if (ok) {
        char bin_path[512];
        if (qw_wint_join_path(bin_path, sizeof(bin_path), weights_dir, "lm_head_draft_nvfp4.bin") != 0) {
            ok = 0;
        } else if (w->on_gpu) {
            if (qw_wint_upload_file_to_gpu_ex(bin_path, &w->draft_lmhead_gpu, &w->draft_lmhead_gpu_size, 0) != 0) ok = 0;
        } else {
            if (qw_wint_mmap_readonly(bin_path, &w->draft_lmhead_map, &w->draft_lmhead_map_size) != 0) ok = 0;
        }
    }

    const uint8_t *base = NULL;
    size_t bsize = 0;
    if (ok) {
        base = w->on_gpu ? (const uint8_t *)w->draft_lmhead_gpu : (const uint8_t *)w->draft_lmhead_map;
        bsize = w->on_gpu ? w->draft_lmhead_gpu_size : w->draft_lmhead_map_size;
        if (!base ||
            dq->offset > bsize || dq->nbytes > bsize - dq->offset ||
            ds->offset > bsize || ds->nbytes > bsize - ds->offset ||
            dt->offset > bsize || dt->nbytes > bsize - dt->offset) {
            ok = 0;
        }
    }

    if (ok) {
        w->mtp.lm_head_draft.qdata = base + dq->offset;
        w->mtp.lm_head_draft.scales = base + ds->offset;
        w->mtp.lm_head_draft.tensor_scale = (const float *)(base + dt->offset);
        w->mtp.has_draft_lmhead = 1;
    } else {
        if (w->draft_lmhead_map && w->draft_lmhead_map != MAP_FAILED) munmap(w->draft_lmhead_map, w->draft_lmhead_map_size);
        if (w->draft_lmhead_gpu) {
            (void)qw_wint_upload_ring_sync();
            cudaFree(w->draft_lmhead_gpu);
        }
        w->draft_lmhead_map = NULL; w->draft_lmhead_map_size = 0;
        w->draft_lmhead_gpu = NULL; w->draft_lmhead_gpu_size = 0;
        (void)cudaGetLastError();
        fprintf(stderr, "qw_weights: ignoring invalid optional manifest_draft_lmhead.json (falling back to INT8 draft lm_head)\n");
    }

    if (descs) {
        for (size_t i = 0; i < n_descs; i++) {
            free(descs[i].name);
            free(descs[i].file);
        }
        free(descs);
    }
}

int qw_weights_load_mtp(qw_weights *w, const char *weights_dir) {
    if (!w || !weights_dir) return -1;
    if (w->mtp.loaded) return 0;

    char path[512];
    if (qw_wint_join_path(path, sizeof(path), weights_dir, "manifest_mtp.json") != 0) return -1;
    size_t text_len = 0;
    char *text = qw_wint_read_text_file(path, &text_len);
    if (!text) {
        fprintf(stderr, "qw_weights: failed to read %s (run tools/pack_weights.py --pack-mtp)\n", path);
        return -1;
    }
    qw_json *root = qw_json_parse(text, text_len);
    free(text);
    if (!root || root->type != QW_JSON_OBJECT) {
        qw_json_free(root);
        return -1;
    }
    int fmt_ver = 0;
    double mtp_theta = (double)w->cfg.rope_theta;
    if (qw_wint_req_i64(root, "format_version", &fmt_ver) != 0 || fmt_ver != 1 ||
        qw_wint_parse_descs_into(root, &w->mtp_descs, &w->n_mtp_descs) != 0) {
        qw_json_free(root);
        qw_wint_free_mtp_storage(w);
        return -1;
    }
    (void)qw_json_as_f64(qw_json_get(root, "mtp_rope_theta"), &mtp_theta);
    qw_json_free(root);

    if (w->on_gpu) {
        if (qw_wint_join_path(path, sizeof(path), weights_dir, "mtp_dense_int8.bin") != 0 ||
            qw_wint_upload_file_to_gpu_ex(path, &w->mtp_dense_gpu, &w->mtp_dense_gpu_size, 0) != 0 ||
            qw_wint_join_path(path, sizeof(path), weights_dir, "mtp_experts_nvfp4.bin") != 0 ||
            qw_wint_upload_file_to_gpu_ex(path, &w->mtp_experts_gpu, &w->mtp_experts_gpu_size, 0) != 0) {
            qw_weights_release_upload_ring();
            qw_wint_free_mtp_storage(w);
            return -1;
        }
    } else {
        if (qw_wint_join_path(path, sizeof(path), weights_dir, "mtp_dense_int8.bin") != 0 ||
            qw_wint_mmap_readonly(path, &w->mtp_dense_map, &w->mtp_dense_map_size) != 0 ||
            qw_wint_join_path(path, sizeof(path), weights_dir, "mtp_experts_nvfp4.bin") != 0 ||
            qw_wint_mmap_readonly(path, &w->mtp_experts_map, &w->mtp_experts_map_size) != 0) {
            qw_wint_free_mtp_storage(w);
            return -1;
        }
    }

    qw_mtp_weights *m = &w->mtp;
    m->rope_theta = (float)mtp_theta;
    m->pre_fc_norm_embed = (const uint16_t *)require_tensor(w, "mtp.pre_fc_norm_embedding.weight", "bf16", 1, 2048, -1, -1);
    m->pre_fc_norm_hidden = (const uint16_t *)require_tensor(w, "mtp.pre_fc_norm_hidden.weight", "bf16", 1, 8192, -1, -1);
    if (!m->pre_fc_norm_embed || !m->pre_fc_norm_hidden ||
        require_i8_mat(w, "mtp.fc_embedding.weight", 2048, 2048, &m->fc_embedding_i8) != 0 ||
        require_i8_mat(w, "mtp.fc_hidden.weight", 2048, 2048, &m->fc_hidden_i8) != 0 ||
        bind_hc_i8(w, "mtp.hyper_connection_mixer", 0, &m->final_hc) != 0) {
        goto fail_mtp;
    }

    qw_layer_weights *lw = &m->layer;
    lw->is_qsa = 1;
    if (bind_hc_i8(w, "mtp.layers.0.attn_hyper_connection", 1, &lw->attn_hc) != 0 ||
        bind_hc_i8(w, "mtp.layers.0.mlp_hyper_connection", 1, &lw->mlp_hc) != 0 ||
        require_i8_mat(w, "mtp.layers.0.self_attn.q_proj.weight", 8192, 2048, &lw->qsa.q_proj_i8) != 0 ||
        require_i8_mat(w, "mtp.layers.0.self_attn.k_proj.weight", 512, 2048, &lw->qsa.k_proj_i8) != 0 ||
        require_i8_mat(w, "mtp.layers.0.self_attn.v_proj.weight", 512, 2048, &lw->qsa.v_proj_i8) != 0 ||
        require_i8_mat(w, "mtp.layers.0.self_attn.o_proj.weight", 2048, 4096, &lw->qsa.o_proj_i8) != 0 ||
        require_i8_mat(w, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", 640, 2048, &lw->qsa.idx_qk_proj_i8) != 0) {
        goto fail_mtp;
    }
    lw->qsa.q_norm = (const uint16_t *)require_tensor(w, "mtp.layers.0.self_attn.q_norm.weight", "bf16", 1, 256, -1, -1);
    lw->qsa.k_norm = (const uint16_t *)require_tensor(w, "mtp.layers.0.self_attn.k_norm.weight", "bf16", 1, 256, -1, -1);
    lw->qsa.idx_q_norm = (const uint16_t *)require_tensor(w, "mtp.layers.0.self_attn.indexer.q_layernorm.weight", "bf16", 1, 128, -1, -1);
    lw->qsa.idx_k_norm = (const uint16_t *)require_tensor(w, "mtp.layers.0.self_attn.indexer.k_layernorm.weight", "bf16", 1, 128, -1, -1);
    if (!lw->qsa.q_norm || !lw->qsa.k_norm || !lw->qsa.idx_q_norm || !lw->qsa.idx_k_norm ||
        require_i8_mat(w, "mtp.layers.0.mlp.gate.weight", 256, 2048, &lw->moe.router_gate_i8) != 0 ||
        bind_nvfp4(w, "mtp.layers.0.mlp.experts.gate_up_proj", 1024, 2048, &lw->moe.gate_up) != 0 ||
        bind_nvfp4(w, "mtp.layers.0.mlp.experts.down_proj", 2048, 512, &lw->moe.down) != 0 ||
        require_i8_mat(w, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", 512, 2048, &lw->moe.shared_gate_i8) != 0 ||
        require_i8_mat(w, "mtp.layers.0.mlp.shared_expert.up_proj.weight", 512, 2048, &lw->moe.shared_up_i8) != 0 ||
        require_i8_mat(w, "mtp.layers.0.mlp.shared_expert.down_proj.weight", 2048, 512, &lw->moe.shared_down_i8) != 0 ||
        require_i8_mat(w, "mtp.layers.0.mlp.shared_expert_gate.weight", 1, 2048, &lw->moe.shared_gate_inp_i8) != 0) {
        goto fail_mtp;
    }
    load_optional_draft_lmhead(w, weights_dir);
    if (w->on_gpu) {
        if (qw_wint_upload_ring_sync() != 0) {
            goto fail_mtp;
        }
        qw_weights_release_upload_ring();
    }
    m->loaded = 1;
    return 0;

fail_mtp:
    if (w->on_gpu) {
        qw_weights_release_upload_ring();
    }
    qw_wint_free_mtp_storage(w);
    return -1;
}
