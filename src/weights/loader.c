#define _DEFAULT_SOURCE
#include "weights_internal.h"

#include <cuda_runtime.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define PREFAULT_THREADS 8
#define PREFAULT_BG_THREADS 2
#define PREFAULT_BG_CHUNK_BYTES (8ULL * 1024u * 1024u)

typedef struct {
    const uint8_t *base;
    size_t bytes;
} prefault_slice;

static void *prefault_slice_worker(void *arg) {
    prefault_slice *s = (prefault_slice *)arg;
    if (s->bytes == 0) return NULL;
    /* Pipeline MADV_WILLNEED(c+1) ahead of MADV_POPULATE_READ(c) in 8 MiB chunks. */
    size_t step = PREFAULT_BG_CHUNK_BYTES;
    size_t first_len = (s->bytes < step) ? s->bytes : step;
#ifdef MADV_WILLNEED
    (void)madvise((void *)s->base, first_len, MADV_WILLNEED);
#endif
    for (size_t off = 0; off < s->bytes; off += step) {
        size_t len = s->bytes - off;
        if (len > step) len = step;
        size_t nxt = off + step;
        if (nxt < s->bytes) {
            size_t nlen = s->bytes - nxt;
            if (nlen > step) nlen = step;
#ifdef MADV_WILLNEED
            (void)madvise((void *)(s->base + nxt), nlen, MADV_WILLNEED);
#endif
        }
        if (madvise((void *)(s->base + off), len, MADV_POPULATE_READ) != 0) {
            volatile uint8_t sink = 0;
            for (size_t p = 0; p < len; p += 4096u) {
                sink ^= s->base[off + p];
            }
            (void)sink;
        }
    }
    return NULL;
}

typedef struct {
    void *embed_map;
    size_t embed_size;
    void *ple_map;
    size_t ple_size;
} prefault_bg_job;

static void prefault_region_mt(void *addr, size_t bytes) {
    if (!addr || bytes == 0) return;
    (void)posix_madvise(addr, bytes, POSIX_MADV_SEQUENTIAL);
    pthread_t th[PREFAULT_THREADS];
    prefault_slice slices[PREFAULT_THREADS];
    int started[PREFAULT_THREADS];
    size_t part = (bytes + PREFAULT_THREADS - 1u) / PREFAULT_THREADS;
    part = (part + 4095u) & ~(size_t)4095u;
    size_t off = 0;
    for (int i = 0; i < PREFAULT_THREADS; i++) {
        size_t rem = bytes - off;
        size_t len = (rem < part) ? rem : part;
        slices[i].base = (const uint8_t *)addr + off;
        slices[i].bytes = len;
        off += len;
        started[i] = 0;
        if (i > 0 && len > 0) {
            started[i] = (pthread_create(&th[i], NULL, prefault_slice_worker, &slices[i]) == 0);
        }
    }
    if (slices[0].bytes > 0) prefault_slice_worker(&slices[0]);
    for (int i = 1; i < PREFAULT_THREADS; i++) {
        if (started[i]) {
            pthread_join(th[i], NULL);
        } else if (slices[i].bytes > 0) {
            prefault_slice_worker(&slices[i]);
        }
    }
}

static void *prefault_bg_worker(void *arg) {
    prefault_bg_job *j = (prefault_bg_job *)arg;
    prefault_region_mt(j->embed_map, j->embed_size);
    prefault_region_mt(j->ple_map, j->ple_size);
    (void)posix_madvise(j->ple_map, j->ple_size, POSIX_MADV_RANDOM);
    return NULL;
}

/*
 * Non-blocking, cancellable background prefault context:
 *   Warms embed_tokens (0.95 GiB) then ple_fp8 (19.07 GiB) in 8 MiB chunks without blocking
 *   startup or contending with GPU weight uploads / KV pinning. Checks atomic cancel before
 *   every chunk so qw_weights_close() drains in < 5 ms cleanly before munmap().
 */
struct qw_prefault_ctx {
    uint8_t *embed_map;
    size_t embed_size;
    uint8_t *ple_map;
    size_t ple_size;
    _Atomic int cancel;
    _Atomic size_t embed_cursor;
    _Atomic size_t ple_cursor;
    pthread_t th[PREFAULT_BG_THREADS];
    int started[PREFAULT_BG_THREADS];
};

static int prefault_mode_from_env(void) {
    const char *env = getenv("QWEN_PREFAULT_MODE");
    if (!env || !*env) return 1; /* default: non-blocking async background prefault */
    return atoi(env);
}

static int prefault_claim_next(qw_prefault_ctx *ctx, uint8_t **out_base, size_t *out_len) {
    if (atomic_load_explicit(&ctx->cancel, memory_order_acquire)) return 0;
    size_t off = atomic_fetch_add_explicit(&ctx->embed_cursor, PREFAULT_BG_CHUNK_BYTES, memory_order_relaxed);
    if (off < ctx->embed_size) {
        size_t len = ctx->embed_size - off;
        if (len > PREFAULT_BG_CHUNK_BYTES) len = PREFAULT_BG_CHUNK_BYTES;
        *out_base = ctx->embed_map + off;
        *out_len = len;
        return 1;
    }
    off = atomic_fetch_add_explicit(&ctx->ple_cursor, PREFAULT_BG_CHUNK_BYTES, memory_order_relaxed);
    if (off < ctx->ple_size) {
        size_t len = ctx->ple_size - off;
        if (len > PREFAULT_BG_CHUNK_BYTES) len = PREFAULT_BG_CHUNK_BYTES;
        *out_base = ctx->ple_map + off;
        *out_len = len;
        return 1;
    }
    return 0;
}

static void prefault_populate_cancellable(uint8_t *base, size_t len, _Atomic int *cancel) {
    if (!base || len == 0 || atomic_load_explicit(cancel, memory_order_acquire)) return;
    if (madvise(base, len, MADV_POPULATE_READ) == 0) return;
    volatile uint8_t sink = 0;
    for (size_t off = 0; off < len; off += 4096u) {
        if ((off & ((4u << 20) - 1u)) == 0u &&
            atomic_load_explicit(cancel, memory_order_acquire)) {
            break;
        }
        sink ^= base[off];
    }
    (void)sink;
}

static void *prefault_async_worker(void *arg) {
    qw_prefault_ctx *ctx = (qw_prefault_ctx *)arg;
    uint8_t *cur_base = NULL;
    size_t cur_len = 0;
    if (!prefault_claim_next(ctx, &cur_base, &cur_len)) return NULL;
#ifdef MADV_WILLNEED
    (void)madvise(cur_base, cur_len, MADV_WILLNEED);
#endif
    while (cur_base != NULL && !atomic_load_explicit(&ctx->cancel, memory_order_acquire)) {
        uint8_t *nxt_base = NULL;
        size_t nxt_len = 0;
        int has_nxt = prefault_claim_next(ctx, &nxt_base, &nxt_len);
        if (has_nxt) {
            /* Pipeline MADV_WILLNEED(c+1) ahead of MADV_POPULATE_READ(c) for async NVMe/page-cache overlap. */
#ifdef MADV_WILLNEED
            (void)madvise(nxt_base, nxt_len, MADV_WILLNEED);
#endif
        }
        prefault_populate_cancellable(cur_base, cur_len, &ctx->cancel);
        cur_base = has_nxt ? nxt_base : NULL;
        cur_len = has_nxt ? nxt_len : 0;
    }
    return NULL;
}

void qw_weights_start_bg_prefault(qw_weights *w) {
    if (!w || !w->on_gpu || w->pf_ctx != NULL) return;
    if (prefault_mode_from_env() != 1) return;
    qw_prefault_ctx *ctx = (qw_prefault_ctx *)calloc(1, sizeof(*ctx));
    if (!ctx) return;
    ctx->embed_map = (uint8_t *)w->embed_map;
    ctx->embed_size = w->embed_map_size;
    ctx->ple_map = (uint8_t *)w->ple_map;
    ctx->ple_size = w->ple_map_size;
    atomic_init(&ctx->cancel, 0);
    atomic_init(&ctx->embed_cursor, 0);
    atomic_init(&ctx->ple_cursor, 0);
    int any = 0;
    for (int i = 0; i < PREFAULT_BG_THREADS; i++) {
        if (pthread_create(&ctx->th[i], NULL, prefault_async_worker, ctx) == 0) {
            ctx->started[i] = 1;
            any = 1;
        }
    }
    if (!any) {
        free(ctx);
        return;
    }
    w->pf_ctx = ctx;
}

void qw_weights_stop_bg_prefault(qw_weights *w) {
    if (!w || !w->pf_ctx) return;
    qw_prefault_ctx *ctx = w->pf_ctx;
    w->pf_ctx = NULL;
    atomic_store_explicit(&ctx->cancel, 1, memory_order_release);
    for (int i = 0; i < PREFAULT_BG_THREADS; i++) {
        if (ctx->started[i]) {
            pthread_join(ctx->th[i], NULL);
            ctx->started[i] = 0;
        }
    }
    free(ctx);
}

QW_WINT_HIDDEN int qw_wint_req_i64(const qw_json *obj, const char *key, int *out) {
    int64_t v = 0;
    if (qw_json_as_i64(qw_json_get(obj, key), &v) != 0) return -1;
    *out = (int)v;
    return 0;
}

static int req_f32(const qw_json *obj, const char *key, float *out) {
    double v = 0.0;
    if (qw_json_as_f64(qw_json_get(obj, key), &v) != 0) return -1;
    *out = (float)v;
    return 0;
}

static int parse_config(const qw_json *root, qw_config *c) {
    int fmt_ver = 0;
    if (qw_wint_req_i64(root, "format_version", &fmt_ver) != 0 || (fmt_ver != 1 && fmt_ver != 2)) return -1;
    const qw_json *cfg = qw_json_get(root, "config");
    if (!cfg || cfg->type != QW_JSON_OBJECT) return -1;

    if (qw_wint_req_i64(root, "nvfp4_group_size", &c->nvfp4_group_size) != 0) return -1;
    if (qw_wint_req_i64(cfg, "vocab_size", &c->vocab_size) != 0) return -1;
    if (qw_wint_req_i64(cfg, "hidden_size", &c->hidden_size) != 0) return -1;
    if (qw_wint_req_i64(cfg, "num_hidden_layers", &c->num_hidden_layers) != 0) return -1;
    if (qw_wint_req_i64(cfg, "hc_count", &c->hc_count) != 0) return -1;
    if (qw_wint_req_i64(cfg, "hc_lowrank", &c->hc_lowrank) != 0) return -1;
    if (qw_wint_req_i64(cfg, "num_attention_heads", &c->num_attention_heads) != 0) return -1;
    if (qw_wint_req_i64(cfg, "num_key_value_heads", &c->num_key_value_heads) != 0) return -1;
    if (qw_wint_req_i64(cfg, "head_dim", &c->head_dim) != 0) return -1;
    if (qw_wint_req_i64(cfg, "indexer_n_heads", &c->indexer_n_heads) != 0) return -1;
    if (qw_wint_req_i64(cfg, "indexer_kv_heads", &c->indexer_kv_heads) != 0) return -1;
    if (qw_wint_req_i64(cfg, "indexer_head_dim", &c->indexer_head_dim) != 0) return -1;
    if (qw_wint_req_i64(cfg, "indexer_compress_ratio", &c->indexer_compress_ratio) != 0) return -1;
    if (qw_wint_req_i64(cfg, "indexer_budget", &c->indexer_budget) != 0) return -1;
    if (qw_wint_req_i64(cfg, "linear_num_key_heads", &c->linear_num_key_heads) != 0) return -1;
    if (qw_wint_req_i64(cfg, "linear_num_value_heads", &c->linear_num_value_heads) != 0) return -1;
    if (qw_wint_req_i64(cfg, "linear_key_head_dim", &c->linear_key_head_dim) != 0) return -1;
    if (qw_wint_req_i64(cfg, "linear_value_head_dim", &c->linear_value_head_dim) != 0) return -1;
    if (qw_wint_req_i64(cfg, "linear_conv_kernel_dim", &c->linear_conv_kernel_dim) != 0) return -1;
    if (qw_wint_req_i64(cfg, "num_experts", &c->num_experts) != 0) return -1;
    if (qw_wint_req_i64(cfg, "num_experts_per_tok", &c->num_experts_per_tok) != 0) return -1;
    if (qw_wint_req_i64(cfg, "moe_intermediate_size", &c->moe_intermediate_size) != 0) return -1;
    if (qw_wint_req_i64(cfg, "shared_expert_intermediate_size", &c->shared_expert_intermediate_size) != 0) return -1;
    if (qw_wint_req_i64(cfg, "ple_embed_dim", &c->ple_embed_dim) != 0) return -1;
    if (qw_wint_req_i64(cfg, "ple_conv_kernel_size", &c->ple_conv_kernel_size) != 0) return -1;
    if (qw_wint_req_i64(cfg, "ngram_size", &c->ngram_size) != 0) return -1;
    if (qw_wint_req_i64(cfg, "heads_per_ngram", &c->heads_per_ngram) != 0) return -1;
    if (qw_wint_req_i64(cfg, "eos_token_id", &c->eos_token_id) != 0) return -1;
    if (req_f32(cfg, "rms_norm_eps", &c->rms_norm_eps) != 0) return -1;
    if (req_f32(cfg, "rope_theta", &c->rope_theta) != 0) return -1;
    if (req_f32(cfg, "partial_rotary_factor", &c->partial_rotary_factor) != 0) return -1;
    if (qw_wint_req_i64(cfg, "max_position_embeddings", &c->max_position_embeddings) != 0) return -1;

    const qw_json *ple_ids = qw_json_get(cfg, "ple_layer_ids");
    int64_t ple_1idx = 0;
    if (!ple_ids || ple_ids->type != QW_JSON_ARRAY || ple_ids->len != 1 ||
        qw_json_as_i64(qw_json_at(ple_ids, 0), &ple_1idx) != 0 || ple_1idx < 1) {
        return -1;
    }
    c->ple_layer_idx = (int)(ple_1idx - 1);

    if (c->num_hidden_layers != QW_MAX_LAYERS) return -1;
    if (c->ple_layer_idx != 1) return -1;
    if (c->nvfp4_group_size != 16) return -1;
    if (c->ngram_size != QW_PLE_NGRAM_SIZE) return -1;
    if ((c->ngram_size - 1) * c->heads_per_ngram != QW_PLE_NUM_HEADS) return -1;
    return 0;
}

QW_WINT_HIDDEN int qw_wint_parse_descs_into(const qw_json *root, qw_tensor_desc **out_descs, size_t *out_n) {
    const qw_json *arr = qw_json_get(root, "tensors");
    if (!arr || arr->type != QW_JSON_ARRAY || arr->len == 0) return -1;

    qw_tensor_desc *descs = (qw_tensor_desc *)calloc(arr->len, sizeof(qw_tensor_desc));
    if (!descs) return -1;
    *out_descs = descs;
    *out_n = arr->len;

    for (size_t i = 0; i < arr->len; i++) {
        const qw_json *obj = qw_json_at(arr, i);
        const char *name = NULL, *file = NULL, *dtype = NULL;
        int64_t offset = 0, nbytes = 0;
        const qw_json *shape = qw_json_get(obj, "shape");
        if (qw_json_as_str(qw_json_get(obj, "name"), &name) != 0 ||
            qw_json_as_str(qw_json_get(obj, "file"), &file) != 0 ||
            qw_json_as_str(qw_json_get(obj, "dtype"), &dtype) != 0 ||
            qw_json_as_i64(qw_json_get(obj, "offset"), &offset) != 0 ||
            qw_json_as_i64(qw_json_get(obj, "nbytes"), &nbytes) != 0 ||
            !shape || shape->type != QW_JSON_ARRAY || shape->len > 8 ||
            offset < 0 || nbytes < 0) {
            return -1;
        }
        qw_tensor_desc *d = &descs[i];
        d->name = strdup(name);
        d->file = strdup(file);
        if (!d->name || !d->file) return -1;
        strncpy(d->dtype, dtype, sizeof(d->dtype) - 1);
        if ((offset & 15) != 0) {
            fprintf(stderr, "qw_weights: tensor '%s' offset %lld not 16-byte aligned\n",
                    name, (long long)offset);
            return -1;
        }
        d->offset = (uint64_t)offset;
        d->nbytes = (uint64_t)nbytes;
        d->ndim = (int)shape->len;
        for (int k = 0; k < d->ndim; k++) {
            if (qw_json_as_i64(qw_json_at(shape, (size_t)k), &d->shape[k]) != 0 || d->shape[k] < 0) {
                return -1;
            }
        }
        if (i > 0 && strcmp(descs[i - 1].name, d->name) >= 0) {
            fprintf(stderr, "qw_weights: manifest tensors not strictly sorted at '%s'\n", d->name);
            return -1;
        }
    }
    return 0;
}

static int parse_descs(const qw_json *root, qw_weights *w) {
    return qw_wint_parse_descs_into(root, &w->descs, &w->n_descs);
}

QW_WINT_HIDDEN const qw_tensor_desc *qw_wint_find_desc(
    const qw_tensor_desc *descs,
    size_t n_descs,
    const char *name
) {
    if (!descs || !name) return NULL;
    size_t lo = 0;
    size_t hi = n_descs;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int cmp = strcmp(descs[mid].name, name);
        if (cmp == 0) return &descs[mid];
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return NULL;
}

const qw_tensor_desc *qw_weights_find(const qw_weights *w, const char *name) {
    if (!w || !name) return NULL;
    const qw_tensor_desc *d = qw_wint_find_desc(w->descs, w->n_descs, name);
    if (!d && w->mtp_descs) d = qw_wint_find_desc(w->mtp_descs, w->n_mtp_descs, name);
    return d;
}

const void *qw_weights_ptr(const qw_weights *w, const qw_tensor_desc *d) {
    if (!w || !d) return NULL;
    const uint8_t *base = NULL;
    size_t limit = 0;
    if (strcmp(d->file, "embed_tokens.bin") == 0) {
        base = (const uint8_t *)w->embed_map;
        limit = w->embed_map_size;
    } else if (strcmp(d->file, "ple_fp8.bin") == 0) {
        base = (const uint8_t *)w->ple_map;
        limit = w->ple_map_size;
    } else if (strcmp(d->file, w->dense_is_int8 ? "dense_int8.bin" : "dense_bf16.bin") == 0) {
        base = (const uint8_t *)(w->on_gpu ? w->dense_gpu : w->dense_map);
        limit = w->on_gpu ? w->dense_gpu_size : w->dense_map_size;
    } else if (strcmp(d->file, "experts_nvfp4.bin") == 0) {
        base = (const uint8_t *)(w->on_gpu ? w->experts_gpu : w->experts_map);
        limit = w->on_gpu ? w->experts_gpu_size : w->experts_map_size;
    } else if (strcmp(d->file, "mtp_dense_int8.bin") == 0) {
        base = (const uint8_t *)(w->on_gpu ? w->mtp_dense_gpu : w->mtp_dense_map);
        limit = w->on_gpu ? w->mtp_dense_gpu_size : w->mtp_dense_map_size;
    } else if (strcmp(d->file, "mtp_experts_nvfp4.bin") == 0) {
        base = (const uint8_t *)(w->on_gpu ? w->mtp_experts_gpu : w->mtp_experts_map);
        limit = w->on_gpu ? w->mtp_experts_gpu_size : w->mtp_experts_map_size;
    } else {
        return NULL;
    }
    if (!base || d->offset > limit || d->nbytes > limit - d->offset) return NULL;
    return base + d->offset;
}

qw_weights *qw_weights_open_dense(const char *weights_dir, int upload_to_gpu, int use_int8_dense) {
    if (!weights_dir) return NULL;

    const char *manifest_name = use_int8_dense ? "manifest_int8.json" : "manifest.json";
    const char *dense_blob_name = use_int8_dense ? "dense_int8.bin" : "dense_bf16.bin";

    char path[512];
    if (qw_wint_join_path(path, sizeof(path), weights_dir, manifest_name) != 0) return NULL;
    size_t text_len = 0;
    char *text = qw_wint_read_text_file(path, &text_len);
    if (!text) {
        fprintf(stderr, "qw_weights: failed to read %s\n", path);
        return NULL;
    }

    qw_json *root = qw_json_parse(text, text_len);
    free(text);
    if (!root || root->type != QW_JSON_OBJECT) {
        qw_json_free(root);
        return NULL;
    }

    qw_weights *w = (qw_weights *)calloc(1, sizeof(qw_weights));
    if (!w) {
        qw_json_free(root);
        return NULL;
    }
    w->on_gpu = upload_to_gpu ? 1 : 0;
    w->dense_is_int8 = use_int8_dense ? 1 : 0;

    if (parse_config(root, &w->cfg) != 0 || parse_descs(root, w) != 0) {
        qw_json_free(root);
        qw_weights_close(w);
        return NULL;
    }
    qw_json_free(root);

    if (qw_wint_join_path(path, sizeof(path), weights_dir, "embed_tokens.bin") != 0 ||
        qw_wint_mmap_readonly(path, &w->embed_map, &w->embed_map_size) != 0) {
        qw_weights_close(w);
        return NULL;
    }
    if (qw_wint_join_path(path, sizeof(path), weights_dir, "ple_fp8.bin") != 0 ||
        qw_wint_mmap_readonly(path, &w->ple_map, &w->ple_map_size) != 0) {
        qw_weights_close(w);
        return NULL;
    }
    /* Enable file-backed THP hint (zero extra RAM bloat on Linux 7.0 madvise THP, enables 2 MiB PMDs when
     * large folios are available) and mark PLE random-access so cold gathers avoid 128 KiB readahead. */
#ifdef MADV_HUGEPAGE
    (void)madvise(w->embed_map, w->embed_map_size, MADV_HUGEPAGE);
    (void)madvise(w->ple_map, w->ple_map_size, MADV_HUGEPAGE);
#endif
    (void)posix_madvise(w->ple_map, w->ple_map_size, POSIX_MADV_RANDOM);

    if (w->on_gpu) {
        int pf_mode = prefault_mode_from_env();
        prefault_bg_job pf_job = {w->embed_map, w->embed_map_size, w->ple_map, w->ple_map_size};
        pthread_t pf_th;
        int pf_started = 0;
        if (pf_mode == 2) {
            /* Legacy synchronous prefault (only when explicitly requested via QWEN_PREFAULT_MODE=2). */
            pf_started = (pthread_create(&pf_th, NULL, prefault_bg_worker, &pf_job) == 0);
            if (!pf_started) {
                prefault_bg_worker(&pf_job);
            }
        }

        /* Pipeline dense + experts GPU uploads over the shared 4-slot ring with ONE final sync. */
        int up_ok = 1;
        if (qw_wint_join_path(path, sizeof(path), weights_dir, dense_blob_name) != 0 ||
            qw_wint_upload_file_to_gpu_ex(path, &w->dense_gpu, &w->dense_gpu_size, 0) != 0) {
            up_ok = 0;
        }
        if (up_ok) {
            /* CUDA primary context is guaranteed live now; let any prefetched vision THP blob
             * complete cudaHostRegister in parallel with the 17 GiB experts_nvfp4.bin upload! */
            qw_wint_vis_prefetch_notify_cuda_ready();
        }
        if (up_ok &&
            (qw_wint_join_path(path, sizeof(path), weights_dir, "experts_nvfp4.bin") != 0 ||
             qw_wint_upload_file_to_gpu_ex(path, &w->experts_gpu, &w->experts_gpu_size, 1) != 0)) {
            up_ok = 0;
        }

        if (pf_started) {
            pthread_join(pf_th, NULL);
        }
        /* Keep g_ring alive for immediate qw_weights_load_mtp if !up_ok is false; caller may also
         * call qw_weights_release_upload_ring() or qw_weights_close() to release it right after load. */
        if (!up_ok) {
            qw_weights_release_upload_ring();
            qw_weights_close(w);
            return NULL;
        }
    } else {
        if (qw_wint_join_path(path, sizeof(path), weights_dir, dense_blob_name) != 0 ||
            qw_wint_mmap_readonly(path, &w->dense_map, &w->dense_map_size) != 0) {
            qw_weights_close(w);
            return NULL;
        }
        if (qw_wint_join_path(path, sizeof(path), weights_dir, "experts_nvfp4.bin") != 0 ||
            qw_wint_mmap_readonly(path, &w->experts_map, &w->experts_map_size) != 0) {
            qw_weights_close(w);
            return NULL;
        }
    }

    if (qw_wint_bind_all(w) != 0) {
        qw_weights_close(w);
        return NULL;
    }
    return w;
}

qw_weights *qw_weights_open(const char *weights_dir, int upload_to_gpu) {
    return qw_weights_open_dense(weights_dir, upload_to_gpu, 0);
}

void qw_weights_close(qw_weights *w) {
    if (!w) return;
    /* Stop and join any async prefault workers strictly before unmapping embed_map / ple_map! */
    qw_weights_stop_bg_prefault(w);
    qw_weights_release_upload_ring();
    qw_weights_free_vision(w);
    qw_wint_free_mtp_storage(w);
    if (w->descs) {
        for (size_t i = 0; i < w->n_descs; i++) {
            free(w->descs[i].name);
            free(w->descs[i].file);
        }
        free(w->descs);
    }
    if (w->embed_map && w->embed_map != MAP_FAILED) munmap(w->embed_map, w->embed_map_size);
    if (w->ple_map && w->ple_map != MAP_FAILED) munmap(w->ple_map, w->ple_map_size);
    if (w->dense_map && w->dense_map != MAP_FAILED) munmap(w->dense_map, w->dense_map_size);
    if (w->experts_map && w->experts_map != MAP_FAILED) munmap(w->experts_map, w->experts_map_size);
    if (w->dense_gpu) cudaFree(w->dense_gpu);
    if (w->experts_gpu) cudaFree(w->experts_gpu);
    free(w);
}
