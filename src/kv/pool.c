#define _DEFAULT_SOURCE
#include "kv_internal.h"

#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define QW_VRAM_CAP_DEFAULT ((size_t)(23.50 * 1024.0 * 1024.0 * 1024.0))
#define QW_VRAM_SAFETY_MARGIN ((size_t)(384u * 1024u * 1024u))
#define QW_IDX_EQ_CAP 65536
#define QW_HOST_PAGE_ALIGN ((size_t)4096u)

#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

typedef struct {
    uint8_t *base;
    size_t bytes;
} touch_pages_ctx;

static void touch_pages_worker(int tid, int n_threads, void *arg) {
    const touch_pages_ctx *c = (const touch_pages_ctx *)arg;
    size_t part = (c->bytes + (size_t)n_threads - 1u) / (size_t)n_threads;
    part = (part + 4095u) & ~(size_t)4095u;
    size_t start = (size_t)tid * part;
    if (start >= c->bytes) return;
    size_t len = c->bytes - start;
    if (len > part) len = part;
    uint8_t *p = c->base + start;
    if (madvise(p, len, MADV_POPULATE_WRITE) == 0) return;
    volatile uint8_t *vp = p;
    for (size_t off = 0; off < len; off += 4096u) vp[off] = 0;
}

static void populate_pages_mt(uint8_t *base, size_t total) {
    if (!base || total == 0) return;
    touch_pages_ctx ctx = {base, total};
    qw_host_par_run(touch_pages_worker, &ctx);
}

/* Mode 0 (default): one contiguous cudaHostAllocMapped across all layers (1 driver ioctl). */
static int alloc_host_tier_single(qw_kv_tiered *kv, size_t layer_bytes, int num_layers) {
    size_t stride = (layer_bytes + QW_HOST_PAGE_ALIGN - 1u) & ~(QW_HOST_PAGE_ALIGN - 1u);
    size_t total = stride * (size_t)num_layers;
    void *host_base = NULL;
    void *dev_base = NULL;
    cudaError_t err = cudaHostAlloc(&host_base, total, cudaHostAllocMapped);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (cudaHostGetDevicePointer(&dev_base, host_base, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaFreeHost(host_base);
        return -1;
    }
    kv->host_single_alloc = host_base;
    for (int i = 0; i < num_layers; i++) {
        kv->host_kv_host[i] = (qw_kv_block_i8 *)((uint8_t *)host_base + (size_t)i * stride);
        kv->host_kv_dev[i] = (qw_kv_block_i8 *)((uint8_t *)dev_base + (size_t)i * stride);
        kv->host_pinned_bytes += layer_bytes;
    }
    return 0;
}

struct qw_kv_host_prep {
    pthread_t th;
    int started;
    int mode;
    int cuda_dev;
    int max_context;
    int num_layers;
    size_t layer_bytes;
    size_t stride;
    size_t total_bytes;
    void *raw;
    void *dev_base;
    int registered;
    int ok;
};

static int kv_alloc_mode_from_env(void) {
    const char *mode_env = getenv("QWEN_KV_ALLOC_MODE");
    return (mode_env != NULL) ? atoi(mode_env) : 2;
}

static void *kv_host_prep_worker(void *arg) {
    qw_kv_host_prep *p = (qw_kv_host_prep *)arg;
    void *raw = mmap(NULL, p->total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        p->raw = NULL;
        p->ok = 0;
        return NULL;
    }
    if (p->mode == 2) {
        /* Mode 2 (default): THP anonymous mmap + single-pass cudaHostRegister(Mapped) (~0.92 s, overlapped). */
#ifdef MADV_HUGEPAGE
        (void)madvise(raw, p->total_bytes, MADV_HUGEPAGE);
#endif
        if (cudaSetDevice(p->cuda_dev) == cudaSuccess &&
            cudaHostRegister(raw, p->total_bytes, cudaHostRegisterMapped) == cudaSuccess) {
            void *dev_base = NULL;
            if (cudaHostGetDevicePointer(&dev_base, raw, 0) == cudaSuccess) {
                p->dev_base = dev_base;
                p->registered = 1;
            } else {
                (void)cudaGetLastError();
                cudaHostUnregister(raw);
            }
        } else {
            (void)cudaGetLastError();
        }
    } else {
        /* Mode 4: 4 KiB anonymous mmap (MADV_NOHUGEPAGE) + 4-thread MADV_POPULATE_WRITE. */
#ifdef MADV_NOHUGEPAGE
        (void)madvise(raw, p->total_bytes, MADV_NOHUGEPAGE);
#endif
        populate_pages_mt((uint8_t *)raw, p->total_bytes);
    }
    p->raw = raw;
    p->ok = 1;
    return NULL;
}

qw_kv_host_prep *qw_kv_host_prep_start(int max_context, int num_layers) {
    if (max_context <= 0 || max_context > INT_MAX - (QW_KV_BLOCK_TOKENS - 1)) return NULL;
    if (num_layers <= 0 || num_layers > QW_KV_MAX_QSA_LAYERS) return NULL;
    int mode = kv_alloc_mode_from_env();
    if (mode != 2 && mode != 4) return NULL;
    int max_blocks = (max_context + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
    if (max_blocks < 1) max_blocks = 1;
    size_t layer_bytes = (size_t)max_blocks * sizeof(qw_kv_block_i8);
    size_t stride = (layer_bytes + QW_HOST_PAGE_ALIGN - 1u) & ~(QW_HOST_PAGE_ALIGN - 1u);
    size_t total = stride * (size_t)num_layers;
    int cuda_dev = 0;
    if (mode == 2) {
        total = (total + QW_KV_HOST_HUGE_ALIGN - 1u) & ~(QW_KV_HOST_HUGE_ALIGN - 1u);
        /* Capture caller's active device and ensure CUDA primary context exists before bg cudaHostRegister. */
        if (cudaGetDevice(&cuda_dev) != cudaSuccess || cudaFree(0) != cudaSuccess) {
            (void)cudaGetLastError();
            return NULL;
        }
    }

    qw_kv_host_prep *p = (qw_kv_host_prep *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->mode = mode;
    p->cuda_dev = cuda_dev;
    p->max_context = max_context;
    p->num_layers = num_layers;
    p->layer_bytes = layer_bytes;
    p->stride = stride;
    p->total_bytes = total;
    if (pthread_create(&p->th, NULL, kv_host_prep_worker, p) != 0) {
        free(p);
        return NULL;
    }
    p->started = 1;
    return p;
}

void qw_kv_host_prep_discard(qw_kv_host_prep *prep) {
    if (!prep) return;
    if (prep->started) {
        pthread_join(prep->th, NULL);
    }
    if (prep->registered && prep->raw) {
        cudaHostUnregister(prep->raw);
    }
    if (prep->raw) {
        munmap(prep->raw, prep->total_bytes);
    }
    free(prep);
}

/* Install an already-registered anonymous mapping into qw_kv_tiered (0 ms fast path). */
static void install_host_tier_registered(
    qw_kv_tiered *kv,
    void *raw,
    void *dev_base,
    size_t total,
    size_t stride,
    size_t layer_bytes,
    int num_layers
) {
    kv->host_map_raw = raw;
    kv->host_map_raw_bytes = total;
    for (int i = 0; i < num_layers; i++) {
        kv->host_kv_host[i] = (qw_kv_block_i8 *)((uint8_t *)raw + (size_t)i * stride);
        kv->host_kv_dev[i] = (qw_kv_block_i8 *)((uint8_t *)dev_base + (size_t)i * stride);
        kv->host_pinned_bytes += layer_bytes;
    }
}

/* Register an already-allocated (and optionally pre-populated) anonymous mapping as mapped pinned host KV. */
static int register_host_tier_mmap(
    qw_kv_tiered *kv,
    void *raw,
    size_t total,
    size_t stride,
    size_t layer_bytes,
    int num_layers
) {
    if (!raw) return -1;
    if (cudaHostRegister(raw, total, cudaHostRegisterMapped) != cudaSuccess) {
        (void)cudaGetLastError();
        munmap(raw, total);
        return -1;
    }
    void *dev_base = NULL;
    if (cudaHostGetDevicePointer(&dev_base, raw, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaHostUnregister(raw);
        munmap(raw, total);
        return -1;
    }
    install_host_tier_registered(kv, raw, dev_base, total, stride, layer_bytes, num_layers);
    return 0;
}

/* Mode 1/2/4: single anonymous mmap (optional THP / pre-touch) + single cudaHostRegister(Mapped). */
static int alloc_host_tier_mmap_reg(
    qw_kv_tiered *kv,
    size_t layer_bytes,
    int num_layers,
    int use_thp,
    int pre_touch
) {
    size_t stride = (layer_bytes + QW_HOST_PAGE_ALIGN - 1u) & ~(QW_HOST_PAGE_ALIGN - 1u);
    size_t total = stride * (size_t)num_layers;
    if (use_thp) {
        total = (total + QW_KV_HOST_HUGE_ALIGN - 1u) & ~(QW_KV_HOST_HUGE_ALIGN - 1u);
    }
    void *raw = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return -1;
    if (use_thp) {
#ifdef MADV_HUGEPAGE
        (void)madvise(raw, total, MADV_HUGEPAGE);
#endif
    } else {
#ifdef MADV_NOHUGEPAGE
        (void)madvise(raw, total, MADV_NOHUGEPAGE);
#endif
    }
    if (pre_touch) {
        populate_pages_mt((uint8_t *)raw, total);
    }
    return register_host_tier_mmap(kv, raw, total, stride, layer_bytes, num_layers);
}

/* Mode 2 (legacy): 11 separate per-layer cudaHostAllocMapped calls. */
static int alloc_host_tier_per_layer(qw_kv_tiered *kv, size_t layer_bytes, int num_layers) {
    for (int i = 0; i < num_layers; i++) {
        cudaError_t err = cudaHostAlloc(
            (void **)&kv->host_kv_host[i], layer_bytes, cudaHostAllocMapped);
        if (err != cudaSuccess) {
            fprintf(stderr, "qw_kv_tiered: cudaHostAlloc(%.2f GiB) failed at layer %d: %s\n",
                    (double)layer_bytes / (1024.0 * 1024.0 * 1024.0),
                    i, cudaGetErrorString(err));
            return -1;
        }
        if (cudaHostGetDevicePointer((void **)&kv->host_kv_dev[i], kv->host_kv_host[i], 0) != cudaSuccess) {
            return -1;
        }
        kv->host_pinned_bytes += layer_bytes;
    }
    return 0;
}

int qw_kv_tiered_alloc_with_prep(
    qw_kv_tiered *kv,
    int max_context,
    int num_layers,
    size_t vram_reserve_bytes,
    qw_kv_host_prep *prep
) {
    if (!kv || max_context <= 0 || max_context > INT_MAX - (QW_KV_BLOCK_TOKENS - 1) ||
        num_layers <= 0 || num_layers > QW_KV_MAX_QSA_LAYERS) {
        qw_kv_host_prep_discard(prep);
        return -1;
    }
    memset(kv, 0, sizeof(*kv));

    int max_blocks = (max_context + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
    if (max_blocks < 1) max_blocks = 1;
    kv->max_context = max_context;
    kv->max_blocks = max_blocks;
    kv->num_layers = num_layers;

    /* 1. Allocate 1M VRAM INT8 pooled indexer + device page tables + multi-block radix scratch. */
    size_t idx_q_bytes = (size_t)max_blocks * 128u;
    size_t idx_s_bytes = (size_t)max_blocks * sizeof(float);
    size_t tail_bytes = 4u * 128u * sizeof(uint16_t);
    size_t slot_bytes = (size_t)max_blocks * sizeof(int32_t);

    if (cudaMalloc((void **)&kv->idx_hist11, 2048u * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc((void **)&kv->idx_meta, 16u * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc((void **)&kv->idx_strict_blk, 512u * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void **)&kv->idx_eq_blk, (size_t)QW_IDX_EQ_CAP * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void **)&kv->idx_eq_key, (size_t)QW_IDX_EQ_CAP * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc((void **)&kv->idx_hist_batch, (size_t)QW_KV_IDX_BATCH_MAX * 2048u * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc((void **)&kv->d_vram_slot_ptrs, (size_t)QW_KV_MAX_QSA_LAYERS * sizeof(int32_t *)) != cudaSuccess ||
        cudaMalloc((void **)&kv->d_slot_ops_pb, (size_t)QW_KV_SLOT_OP_MAX * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void **)&kv->d_slot_ops_slot, (size_t)QW_KV_SLOT_OP_MAX * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void **)&kv->d_slot_ops_evict, (size_t)QW_KV_SLOT_OP_MAX * sizeof(int32_t)) != cudaSuccess) {
        goto fail;
    }
    kv->vram_bytes += (2048u + 16u + 512u + 2u * QW_IDX_EQ_CAP + (size_t)QW_KV_IDX_BATCH_MAX * 2048u
                       + 3u * (size_t)QW_KV_SLOT_OP_MAX) * sizeof(uint32_t)
                    + (size_t)QW_KV_MAX_QSA_LAYERS * sizeof(int32_t *);

    for (int s = 0; s < QW_KV_MAX_BATCH; s++) {
        if (cudaMalloc((void **)&kv->blk_tables_dev[s], slot_bytes) != cudaSuccess) {
            goto fail;
        }
        kv->vram_bytes += slot_bytes;
    }

    if (cudaMemset(kv->idx_hist11, 0, 2048u * sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(kv->idx_hist_batch, 0, (size_t)QW_KV_IDX_BATCH_MAX * 2048u * sizeof(uint32_t)) != cudaSuccess) {
        goto fail;
    }

    for (int i = 0; i < num_layers; i++) {
        if (cudaMalloc((void **)&kv->pooled_k_q[i], idx_q_bytes) != cudaSuccess ||
            cudaMalloc((void **)&kv->pooled_k_s[i], idx_s_bytes) != cudaSuccess ||
            cudaMalloc((void **)&kv->tail_buf[i], tail_bytes) != cudaSuccess ||
            cudaMalloc((void **)&kv->vram_slot[i], slot_bytes) != cudaSuccess) {
            goto fail;
        }
        kv->vram_bytes += idx_q_bytes + idx_s_bytes + tail_bytes + slot_bytes;
    }
    if (cudaMemcpy(kv->d_vram_slot_ptrs, kv->vram_slot,
                   (size_t)num_layers * sizeof(int32_t *), cudaMemcpyHostToDevice) != cudaSuccess) {
        goto fail;
    }

    /* 2. Query current free VRAM and size the hot VRAM KV tier cleanly inside the 23.50 GiB cap. */
    size_t vram_free = 0, vram_total = 0;
    if (cudaMemGetInfo(&vram_free, &vram_total) != cudaSuccess) {
        goto fail;
    }
    size_t vram_used = vram_total - vram_free;
    size_t cap = QW_VRAM_CAP_DEFAULT;
    if (vram_total < cap) cap = vram_total;
    size_t budget = 0;
    if (vram_reserve_bytes <= cap &&
        QW_VRAM_SAFETY_MARGIN <= cap - vram_reserve_bytes) {
        size_t margin = QW_VRAM_SAFETY_MARGIN + vram_reserve_bytes;
        if (vram_used < cap && margin < cap - vram_used) {
            budget = cap - vram_used - margin;
        }
    }

    size_t per_block_all_layers = (size_t)num_layers * sizeof(qw_kv_block_i8);
    int avail_hot = (int)(budget / per_block_all_layers);
    if (avail_hot < 1) {
        fprintf(stderr, "qw_kv_tiered: insufficient VRAM budget (%.2f GiB used, cap %.2f GiB)\n",
                (double)vram_used / (1024.0 * 1024.0 * 1024.0),
                (double)cap / (1024.0 * 1024.0 * 1024.0));
        goto fail;
    }

    int hot_blocks = (max_blocks <= avail_hot) ? max_blocks : avail_hot;
    kv->has_host_tier = (max_blocks > hot_blocks) ? 1 : 0;

    if (kv->has_host_tier) {
        size_t seen_words = ((size_t)max_blocks + 31u) / 32u;
        size_t cold_vram = seen_words * sizeof(uint32_t)
                         + (size_t)max_blocks * sizeof(int32_t)
                         + (size_t)QW_KV_COLD_STAGE_CAP * sizeof(int32_t)
                         + sizeof(uint32_t)
                         + (size_t)QW_KV_COLD_STAGE_CAP * sizeof(qw_kv_block_i8);
        if (cold_vram >= budget || (budget - cold_vram) < per_block_all_layers) {
            fprintf(stderr, "qw_kv_tiered: insufficient VRAM budget for cold staging + hot tier "
                            "(budget %.2f MiB, cold_stage %.2f MiB)\n",
                    (double)budget / (1024.0 * 1024.0),
                    (double)cold_vram / (1024.0 * 1024.0));
            goto fail;
        }
        size_t adj_budget = budget - cold_vram;
        int adj_hot = (int)(adj_budget / per_block_all_layers);
        hot_blocks = (max_blocks <= adj_hot) ? max_blocks : adj_hot;
        if (cudaMalloc((void **)&kv->cold_seen, seen_words * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc((void **)&kv->cold_map, (size_t)max_blocks * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void **)&kv->cold_list, (size_t)QW_KV_COLD_STAGE_CAP * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void **)&kv->cold_cnt, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc((void **)&kv->cold_stage, (size_t)QW_KV_COLD_STAGE_CAP * sizeof(qw_kv_block_i8)) != cudaSuccess ||
            cudaMemset(kv->cold_seen, 0, seen_words * sizeof(uint32_t)) != cudaSuccess ||
            cudaMemset(kv->cold_map, 0xFF, (size_t)max_blocks * sizeof(int32_t)) != cudaSuccess ||
            cudaMemset(kv->cold_cnt, 0, sizeof(uint32_t)) != cudaSuccess) {
            goto fail;
        }
        kv->vram_bytes += cold_vram;
    }
    kv->hot_blocks = hot_blocks;

    /* 3. Allocate hot VRAM KV blocks + host paged block pool metadata. */
    size_t hot_layer_bytes = (size_t)hot_blocks * sizeof(qw_kv_block_i8);
    for (int i = 0; i < num_layers; i++) {
        if (cudaMalloc((void **)&kv->vram_kv[i], hot_layer_bytes) != cudaSuccess) {
            goto fail;
        }
        kv->vram_bytes += hot_layer_bytes;
    }

    kv->phys_refcnt = (uint16_t *)calloc((size_t)max_blocks, sizeof(uint16_t));
    kv->phys_active_refcnt = (uint16_t *)calloc((size_t)max_blocks, sizeof(uint16_t));
    kv->hot_owner = (int32_t *)malloc((size_t)hot_blocks * sizeof(int32_t));
    kv->phys_to_hot = (int32_t *)malloc((size_t)max_blocks * sizeof(int32_t));
    if (!kv->phys_refcnt || !kv->phys_active_refcnt || !kv->hot_owner || !kv->phys_to_hot ||
        cudaHostAlloc((void **)&kv->h_slot_ops_pb, (size_t)QW_KV_SLOT_OP_MAX * sizeof(int32_t),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void **)&kv->h_slot_ops_slot, (size_t)QW_KV_SLOT_OP_MAX * sizeof(int32_t),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void **)&kv->h_slot_ops_evict, (size_t)QW_KV_SLOT_OP_MAX * sizeof(int32_t),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaEventCreateWithFlags(&kv->slot_ops_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&kv->stage_ev[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&kv->stage_ev[1], cudaEventDisableTiming) != cudaSuccess) {
        goto fail;
    }
    for (int s = 0; s < QW_KV_MAX_BATCH; s++) {
        kv->blk_tables_host[s] = (int32_t *)malloc(slot_bytes);
        if (!kv->blk_tables_host[s]) goto fail;
    }

    /* 4. Allocate mapped pinned host-RAM cold tier only when max_blocks > hot_blocks. */
    if (kv->has_host_tier) {
        size_t cold_layer_bytes = (size_t)max_blocks * sizeof(qw_kv_block_i8);
        int mode = kv_alloc_mode_from_env();
        int rc = -1;
        if (prep != NULL) {
            if (prep->started) pthread_join(prep->th, NULL);
            if (prep->ok && prep->raw != NULL &&
                prep->max_context == max_context && prep->num_layers == num_layers &&
                prep->layer_bytes == cold_layer_bytes &&
                (mode == 2 || mode == 4)) {
                void *raw = prep->raw;
                void *dev_base = prep->dev_base;
                int reg = prep->registered;
                size_t total = prep->total_bytes;
                size_t stride = prep->stride;
                prep->raw = NULL;
                prep->dev_base = NULL;
                prep->registered = 0;
                free(prep);
                prep = NULL;
                if (reg && dev_base != NULL) {
                    install_host_tier_registered(kv, raw, dev_base, total, stride, cold_layer_bytes, num_layers);
                    rc = 0;
                } else {
                    if (reg) cudaHostUnregister(raw);
                    rc = register_host_tier_mmap(kv, raw, total, stride, cold_layer_bytes, num_layers);
                }
            } else {
                if (prep->registered && prep->raw) cudaHostUnregister(prep->raw);
                if (prep->raw) munmap(prep->raw, prep->total_bytes);
                free(prep);
                prep = NULL;
            }
        }
        if (rc != 0) {
            if (mode == 0) {
                rc = alloc_host_tier_single(kv, cold_layer_bytes, num_layers);
            } else if (mode == 1) {
                rc = alloc_host_tier_mmap_reg(kv, cold_layer_bytes, num_layers, 0, 0);
            } else if (mode == 3) {
                rc = alloc_host_tier_per_layer(kv, cold_layer_bytes, num_layers);
            } else if (mode == 4) {
                rc = alloc_host_tier_mmap_reg(kv, cold_layer_bytes, num_layers, 0, 1);
            } else {
                rc = alloc_host_tier_mmap_reg(kv, cold_layer_bytes, num_layers, 1, 0);
            }
        }
        if (rc != 0 && mode != 0 && mode != 3) {
            rc = alloc_host_tier_single(kv, cold_layer_bytes, num_layers);
        }
        if (rc != 0 && mode != 3) {
            rc = alloc_host_tier_per_layer(kv, cold_layer_bytes, num_layers);
        }
        if (rc != 0) {
            goto fail;
        }
    } else if (prep != NULL) {
        qw_kv_host_prep_discard(prep);
        prep = NULL;
    }

    if (qw_kv_tiered_reset(kv, 0) != 0 || cudaDeviceSynchronize() != cudaSuccess) {
        goto fail;
    }
    return 0;

fail:
    qw_kv_host_prep_discard(prep);
    qw_kv_tiered_free(kv);
    return -1;
}

int qw_kv_tiered_alloc_ex(qw_kv_tiered *kv, int max_context, int num_layers, size_t vram_reserve_bytes) {
    return qw_kv_tiered_alloc_with_prep(kv, max_context, num_layers, vram_reserve_bytes, NULL);
}

int qw_kv_tiered_alloc(qw_kv_tiered *kv, int max_context, size_t vram_reserve_bytes) {
    return qw_kv_tiered_alloc_ex(kv, max_context, QW_KV_NUM_QSA_LAYERS, vram_reserve_bytes);
}

void qw_kv_tiered_free(qw_kv_tiered *kv) {
    if (!kv) return;
    cudaFree(kv->idx_hist11);
    cudaFree(kv->idx_meta);
    cudaFree(kv->idx_strict_blk);
    cudaFree(kv->idx_eq_blk);
    cudaFree(kv->idx_eq_key);
    cudaFree(kv->idx_hist_batch);
    cudaFree(kv->cold_seen);
    cudaFree(kv->cold_map);
    cudaFree(kv->cold_list);
    cudaFree(kv->cold_cnt);
    cudaFree(kv->cold_stage);
    cudaFree(kv->d_vram_slot_ptrs);
    cudaFree(kv->d_slot_ops_pb);
    cudaFree(kv->d_slot_ops_slot);
    cudaFree(kv->d_slot_ops_evict);
    if (kv->h_slot_ops_pb) cudaFreeHost(kv->h_slot_ops_pb);
    if (kv->h_slot_ops_slot) cudaFreeHost(kv->h_slot_ops_slot);
    if (kv->h_slot_ops_evict) cudaFreeHost(kv->h_slot_ops_evict);
    if (kv->slot_ops_done) cudaEventDestroy(kv->slot_ops_done);
    if (kv->stage_ev[0]) cudaEventDestroy(kv->stage_ev[0]);
    if (kv->stage_ev[1]) cudaEventDestroy(kv->stage_ev[1]);
    for (int s = 0; s < QW_KV_MAX_BATCH; s++) {
        cudaFree(kv->blk_tables_dev[s]);
        free(kv->blk_tables_host[s]);
    }
    free(kv->phys_refcnt);
    free(kv->phys_active_refcnt);
    free(kv->hot_owner);
    free(kv->phys_to_hot);
    for (int i = 0; i < QW_KV_MAX_QSA_LAYERS; i++) {
        cudaFree(kv->pooled_k_q[i]);
        cudaFree(kv->pooled_k_s[i]);
        cudaFree(kv->tail_buf[i]);
        cudaFree(kv->vram_slot[i]);
        cudaFree(kv->vram_kv[i]);
        if (!kv->host_map_raw && !kv->host_single_alloc && kv->host_kv_host[i]) {
            cudaFreeHost(kv->host_kv_host[i]);
        }
    }
    if (kv->host_single_alloc) {
        cudaFreeHost(kv->host_single_alloc);
    }
    if (kv->host_map_raw) {
        cudaHostUnregister(kv->host_map_raw);
        munmap(kv->host_map_raw, kv->host_map_raw_bytes);
    }
    memset(kv, 0, sizeof(*kv));
}

int qw_kv_tiered_reset_scratch(qw_kv_tiered *kv, cudaStream_t stream) {
    if (!kv) return -1;
    int nl = (kv->num_layers > 0 && kv->num_layers <= QW_KV_MAX_QSA_LAYERS)
                 ? kv->num_layers : QW_KV_NUM_QSA_LAYERS;
    if (cudaMemsetAsync(kv->idx_hist11, 0, 2048u * sizeof(uint32_t), stream) != cudaSuccess ||
        cudaMemsetAsync(kv->idx_hist_batch, 0, (size_t)QW_KV_IDX_BATCH_MAX * 2048u * sizeof(uint32_t), stream) != cudaSuccess) {
        return -1;
    }
    if (kv->has_host_tier) {
        size_t seen_words = ((size_t)kv->max_blocks + 31u) / 32u;
        if (cudaMemsetAsync(kv->cold_seen, 0, seen_words * sizeof(uint32_t), stream) != cudaSuccess ||
            cudaMemsetAsync(kv->cold_map, 0xFF, (size_t)kv->max_blocks * sizeof(int32_t), stream) != cudaSuccess ||
            cudaMemsetAsync(kv->cold_cnt, 0, sizeof(uint32_t), stream) != cudaSuccess) {
            return -1;
        }
    }
    size_t tail_bytes = 4u * 128u * sizeof(uint16_t);
    for (int i = 0; i < nl; i++) {
        if (cudaMemsetAsync(kv->tail_buf[i], 0, tail_bytes, stream) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

int qw_kv_tiered_reset(qw_kv_tiered *kv, cudaStream_t stream) {
    if (!kv) return -1;
    int nl = (kv->num_layers > 0 && kv->num_layers <= QW_KV_MAX_QSA_LAYERS)
                 ? kv->num_layers : QW_KV_NUM_QSA_LAYERS;
    if (qw_kv_tiered_reset_scratch(kv, stream) != 0) return -1;
    size_t slot_bytes = (size_t)kv->max_blocks * sizeof(int32_t);
    for (int i = 0; i < nl; i++) {
        /* 0xFF per byte == -1 in two's complement int32_t! */
        if (cudaMemsetAsync(kv->vram_slot[i], 0xFF, slot_bytes, stream) != cudaSuccess) {
            return -1;
        }
    }
    if (kv->phys_refcnt) memset(kv->phys_refcnt, 0, (size_t)kv->max_blocks * sizeof(uint16_t));
    if (kv->phys_active_refcnt) memset(kv->phys_active_refcnt, 0, (size_t)kv->max_blocks * sizeof(uint16_t));
    if (kv->hot_owner && kv->hot_blocks > 0) memset(kv->hot_owner, 0xFF, (size_t)kv->hot_blocks * sizeof(int32_t));
    if (kv->phys_to_hot) memset(kv->phys_to_hot, 0xFF, slot_bytes);
    for (int s = 0; s < QW_KV_MAX_BATCH; s++) {
        if (kv->blk_tables_host[s]) memset(kv->blk_tables_host[s], 0xFF, slot_bytes);
    }
    kv->next_evict_slot = 0;
    kv->n_phys_used = 0;
    kv->n_phys_shared = 0;
    kv->n_hot_used = 0;
    return 0;
}

int qw_kv_tiered_truncate_layer(qw_kv_tiered *kv, int layer_idx, int old_pos, int new_pos, cudaStream_t stream) {
    if (!kv || new_pos < 0 || new_pos > old_pos) return -1;
    int nl = (kv->num_layers > 0 && kv->num_layers <= QW_KV_MAX_QSA_LAYERS)
                 ? kv->num_layers : QW_KV_NUM_QSA_LAYERS;
    if (layer_idx < 0 || layer_idx >= nl) return -1;
    if (new_pos == 0) {
        size_t slot_bytes = (size_t)kv->max_blocks * sizeof(int32_t);
        size_t tail_bytes = 4u * 128u * sizeof(uint16_t);
        if (cudaMemsetAsync(kv->vram_slot[layer_idx], 0xFF, slot_bytes, stream) != cudaSuccess ||
            cudaMemsetAsync(kv->tail_buf[layer_idx], 0, tail_bytes, stream) != cudaSuccess) {
            return -1;
        }
        return 0;
    }
    int first_clear = (new_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
    int old_blocks = (old_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
    if (old_blocks > kv->max_blocks) old_blocks = kv->max_blocks;
    if (first_clear >= old_blocks) return 0;
    size_t clear_bytes = (size_t)(old_blocks - first_clear) * sizeof(int32_t);
    return (cudaMemsetAsync(kv->vram_slot[layer_idx] + first_clear, 0xFF, clear_bytes, stream) == cudaSuccess) ? 0 : -1;
}

int qw_kv_tiered_truncate(qw_kv_tiered *kv, int old_pos, int new_pos, cudaStream_t stream) {
    if (!kv || new_pos < 0 || new_pos > old_pos) return -1;
    if (new_pos == 0) return qw_kv_tiered_reset(kv, stream);

    /*
     * Keep block (new_pos >> 2) intact if new_pos is mid-block (new_pos & 3 != 0) because tokens
     * [0 .. (new_pos & 3) - 1] remain valid in that block. Clear all blocks strictly after it
     * up through the highest previously written block.
     */
    int first_clear = (new_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
    int old_blocks = (old_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
    if (old_blocks > kv->max_blocks) old_blocks = kv->max_blocks;
    if (first_clear >= old_blocks) return 0;

    int nl = (kv->num_layers > 0 && kv->num_layers < QW_KV_NUM_QSA_LAYERS)
                 ? kv->num_layers : QW_KV_NUM_QSA_LAYERS;
    size_t clear_bytes = (size_t)(old_blocks - first_clear) * sizeof(int32_t);
    for (int i = 0; i < nl; i++) {
        if (cudaMemsetAsync(kv->vram_slot[i] + first_clear, 0xFF, clear_bytes, stream) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}
