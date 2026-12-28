#define _DEFAULT_SOURCE
#include "kv_tiered.h"
#include "gdn_state.h"
#include "kernels/batch_decode.h"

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
#define QW_HOST_HUGE_ALIGN ((size_t)2u << 20)
#define QW_HOST_TOUCH_THREADS 4
#define QW_KV_COPY_THREADS 4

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
        total = (total + QW_HOST_HUGE_ALIGN - 1u) & ~(QW_HOST_HUGE_ALIGN - 1u);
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
        total = (total + QW_HOST_HUGE_ALIGN - 1u) & ~(QW_HOST_HUGE_ALIGN - 1u);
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

/* ======================= 2-SLOT WARM PREFIX CACHE KV SNAPSHOTS ======================= */

static void kv_par_memcpy(uint8_t *dst, const uint8_t *src, size_t n) {
    qw_host_par_memcpy(dst, src, n);
}

typedef struct {
    uint8_t *snap_buf;
    qw_kv_block_i8 *const *host_kv_host;
    const int32_t *blk_table_host; /* NULL for contiguous [0..kv_b[l]-1] */
    const int *kv_b;
    const size_t *kvo;
    int nl;
    int total_blocks;
} kv_save_all_layers_ctx;

static void kv_save_all_layers_worker(int tid, int n_threads, void *arg) {
    const kv_save_all_layers_ctx *c = (const kv_save_all_layers_ctx *)arg;
    int part = (c->total_blocks + n_threads - 1) / n_threads;
    int g_start = tid * part;
    if (g_start >= c->total_blocks) return;
    int g_end = g_start + part;
    if (g_end > c->total_blocks) g_end = c->total_blocks;
    const size_t bs = sizeof(qw_kv_block_i8);
    int base = 0;
    for (int l = 0; l < c->nl; l++) {
        int nb = c->kv_b[l];
        int l_end = base + nb;
        if (nb > 0 && l_end > g_start && base < g_end) {
            int lb0 = (g_start > base) ? (g_start - base) : 0;
            int lb1 = (g_end < l_end) ? (g_end - base) : nb;
            uint8_t *dst_l = c->snap_buf + c->kvo[l];
            const qw_kv_block_i8 *src_l = c->host_kv_host[l];
            if (c->blk_table_host == NULL) {
                memcpy(dst_l + (size_t)lb0 * bs, src_l + lb0, (size_t)(lb1 - lb0) * bs);
            } else {
                for (int lb = lb0; lb < lb1; lb++) {
                    int32_t pb = c->blk_table_host[lb];
                    memcpy(dst_l + (size_t)lb * bs, src_l + pb, bs);
                }
            }
        }
        base = l_end;
    }
}

/* Save all nl layers' host_kv blocks into snap->buf in ONE persistent 4-thread pool dispatch (1 barrier vs 11!). */
static int kv_save_host_layers_mt(
    uint8_t *snap_buf,
    qw_kv_block_i8 *const *host_kv_host,
    const int32_t *blk_table_host,
    const int *kv_b,
    const size_t *kvo,
    int nl
) {
    int total_blocks = 0;
    for (int l = 0; l < nl; l++) {
        if (kv_b[l] > 0) {
            if (!host_kv_host[l]) return -1;
            total_blocks += kv_b[l];
        }
    }
    if (total_blocks <= 0) return 0;
    kv_save_all_layers_ctx ctx = {
        snap_buf, host_kv_host, blk_table_host, kv_b, kvo, nl, total_blocks
    };
    if (total_blocks < 64) {
        kv_save_all_layers_worker(0, 1, &ctx);
        return 0;
    }
    qw_host_par_run(kv_save_all_layers_worker, &ctx);
    return 0;
}

static size_t align16_sz(size_t n) {
    return (n + 15u) & ~(size_t)15u;
}

static size_t align256_kv(size_t n) {
    return (n + 255u) & ~(size_t)255u;
}

static size_t align_down256_kv(size_t n) {
    return n & ~(size_t)255u;
}

static size_t kv_snapshot_layout(
    int pos,
    int mtp_pos,
    int nl,
    int kv_blocks[QW_KV_MAX_QSA_LAYERS],
    int pool_blocks[QW_KV_MAX_QSA_LAYERS],
    size_t kv_off[QW_KV_MAX_QSA_LAYERS],
    size_t pkq_off[QW_KV_MAX_QSA_LAYERS],
    size_t pks_off[QW_KV_MAX_QSA_LAYERS],
    size_t *out_pk_total
) {
    size_t off = 0;
    size_t pk_total = 0;
    for (int l = 0; l < QW_KV_MAX_QSA_LAYERS; l++) {
        if (l >= nl) {
            kv_blocks[l] = 0;
            pool_blocks[l] = 0;
            kv_off[l] = 0;
            pkq_off[l] = 0;
            pks_off[l] = 0;
            continue;
        }
        int l_pos = (l < QW_KV_NUM_QSA_LAYERS) ? pos : mtp_pos;
        int n_kv = (l_pos > 0) ? ((l_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
        int n_pk = (l_pos > 0) ? (l_pos / QW_KV_BLOCK_TOKENS) : 0;
        kv_blocks[l] = n_kv;
        pool_blocks[l] = n_pk;

        size_t kv_bytes = (size_t)n_kv * sizeof(qw_kv_block_i8);
        size_t pkq_bytes = (size_t)n_pk * 128u;
        size_t pks_bytes = align16_sz((size_t)n_pk * sizeof(float));

        kv_off[l] = off;
        off += kv_bytes;
        pkq_off[l] = off;
        off += pkq_bytes;
        pks_off[l] = off;
        off += pks_bytes;
        pk_total += pkq_bytes + pks_bytes;
    }
    if (out_pk_total) *out_pk_total = pk_total;
    return off;
}

void qw_kv_snapshot_init(qw_kv_snapshot *snap) {
    if (!snap) return;
    memset(snap, 0, sizeof(*snap));
}

void qw_kv_snapshot_clear(qw_kv_snapshot *snap, int release_mem) {
    if (!snap) return;
    uint8_t *buf = snap->buf;
    size_t cap = snap->buf_cap;
    memset(snap, 0, sizeof(*snap));
    if (release_mem) {
        if (buf) munmap(buf, cap);
    } else {
        snap->buf = buf;
        snap->buf_cap = cap;
    }
}

void qw_kv_snapshot_free(qw_kv_snapshot *snap) {
    qw_kv_snapshot_clear(snap, 1);
}

size_t qw_kv_snapshot_bytes_needed(int pos, int mtp_pos, int num_layers) {
    if (pos < 0 || mtp_pos < 0 || num_layers <= 0 || num_layers > QW_KV_MAX_QSA_LAYERS) return 0;
    int kv_b[QW_KV_MAX_QSA_LAYERS], pk_b[QW_KV_MAX_QSA_LAYERS];
    size_t kvo[QW_KV_MAX_QSA_LAYERS], pqo[QW_KV_MAX_QSA_LAYERS], pso[QW_KV_MAX_QSA_LAYERS];
    return kv_snapshot_layout(pos, mtp_pos, num_layers, kv_b, pk_b, kvo, pqo, pso, NULL);
}

static int kv_snapshot_ensure_cap(qw_kv_snapshot *snap, size_t need) {
    if (need <= snap->buf_cap) return 0;
    size_t new_cap = (need + QW_HOST_HUGE_ALIGN - 1u) & ~(QW_HOST_HUGE_ALIGN - 1u);
    if (new_cap < need) return -1;
    void *m = mmap(NULL, new_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return -1;
#ifdef MADV_HUGEPAGE
    (void)madvise(m, new_cap, MADV_HUGEPAGE);
#endif
    if (snap->buf) munmap(snap->buf, snap->buf_cap);
    snap->buf = (uint8_t *)m;
    snap->buf_cap = new_cap;
    return 0;
}

int qw_kv_snapshot_save(
    const qw_kv_tiered *kv,
    int pos,
    int mtp_pos,
    qw_kv_snapshot *snap,
    uint8_t *pinned_stage,
    size_t stage_bytes,
    cudaStream_t stream
) {
    if (!kv || !snap || pos < 0 || pos > kv->max_context || mtp_pos < 0 || mtp_pos > kv->max_context) {
        return -1;
    }
    int nl = kv->num_layers;
    if (nl <= 0 || nl > QW_KV_MAX_QSA_LAYERS) return -1;
    if (nl <= QW_KV_NUM_QSA_LAYERS) mtp_pos = 0;

    /* Drain stream first so all GPU writes to mapped host_kv_dev / vram_kv / pooled_k are coherent. */
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        snap->valid = 0;
        return -1;
    }

    int kv_b[QW_KV_MAX_QSA_LAYERS];
    int pk_b[QW_KV_MAX_QSA_LAYERS];
    size_t kvo[QW_KV_MAX_QSA_LAYERS];
    size_t pqo[QW_KV_MAX_QSA_LAYERS];
    size_t pso[QW_KV_MAX_QSA_LAYERS];
    size_t pk_total = 0;
    size_t need = kv_snapshot_layout(pos, mtp_pos, nl, kv_b, pk_b, kvo, pqo, pso, &pk_total);

    if (need == 0) {
        snap->pos = 0;
        snap->mtp_pos = 0;
        snap->num_layers = nl;
        snap->buf_used = 0;
        memset(snap->kv_blocks, 0, sizeof(snap->kv_blocks));
        memset(snap->pool_blocks, 0, sizeof(snap->pool_blocks));
        memset(snap->tail_buf, 0, sizeof(snap->tail_buf));
        memset(snap->kv_off, 0, sizeof(snap->kv_off));
        memset(snap->pkq_off, 0, sizeof(snap->pkq_off));
        memset(snap->pks_off, 0, sizeof(snap->pks_off));
        snap->valid = 1;
        return 0;
    }

    if (kv_snapshot_ensure_cap(snap, need) != 0) {
        snap->valid = 0;
        return -1;
    }

    int failed = 0;
    /* Save per-layer QSA/MTP tail_buf so qw_kv_snapshot is 100% self-contained and call-order-independent. */
    memset(snap->tail_buf, 0, sizeof(snap->tail_buf));
    for (int l = 0; !failed && l < nl; l++) {
        if (kv->tail_buf[l] &&
            cudaMemcpyAsync(snap->tail_buf[l], kv->tail_buf[l], 4u * 128u * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            failed = 1;
        }
    }
    if (kv->has_host_tier) {
        int stage_pk = (pk_total > 0 && pinned_stage != NULL && pk_total <= stage_bytes);
        size_t st_pq_off[QW_KV_MAX_QSA_LAYERS] = {0};
        size_t st_ps_off[QW_KV_MAX_QSA_LAYERS] = {0};
        if (stage_pk) {
            size_t so = 0;
            for (int l = 0; !failed && l < nl; l++) {
                if (pk_b[l] <= 0) continue;
                size_t qb = (size_t)pk_b[l] * 128u;
                size_t sb = (size_t)pk_b[l] * sizeof(float);
                st_pq_off[l] = so;
                so += qb;
                st_ps_off[l] = so;
                so += align16_sz(sb);
                if (cudaMemcpyAsync(pinned_stage + st_pq_off[l], kv->pooled_k_q[l], qb,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaMemcpyAsync(pinned_stage + st_ps_off[l], kv->pooled_k_s[l], sb,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    failed = 1;
                }
            }
        } else {
            for (int l = 0; !failed && l < nl; l++) {
                if (pk_b[l] <= 0) continue;
                size_t qb = (size_t)pk_b[l] * 128u;
                size_t sb = (size_t)pk_b[l] * sizeof(float);
                if (cudaMemcpyAsync(snap->buf + pqo[l], kv->pooled_k_q[l], qb,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaMemcpyAsync(snap->buf + pso[l], kv->pooled_k_s[l], sb,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    failed = 1;
                }
            }
        }

        /* Overlap single-barrier 4-thread CPU copy of all nl host_kv_host layers behind async pooled_k D2H DMA! */
        if (!failed && kv_save_host_layers_mt(snap->buf, kv->host_kv_host, NULL, kv_b, kvo, nl) != 0) {
            failed = 1;
        }

        if (cudaStreamSynchronize(stream) != cudaSuccess) failed = 1;
        if (!failed && stage_pk) {
            for (int l = 0; l < nl; l++) {
                if (pk_b[l] <= 0) continue;
                memcpy(snap->buf + pqo[l], pinned_stage + st_pq_off[l], (size_t)pk_b[l] * 128u);
                memcpy(snap->buf + pso[l], pinned_stage + st_ps_off[l], (size_t)pk_b[l] * sizeof(float));
            }
        }
    } else {
        /* 100% VRAM-resident KV (has_host_tier == 0): double-buffer pinned_stage with stage_ev[2]
         * to overlap 4-thread CPU kv_par_memcpy behind PCIe D2H DMA (eliminates 11+ stream sync stalls!). */
        size_t half_bytes = pinned_stage ? align_down256_kv(stage_bytes / 2u) : 0u;
        int use_dbuf = (kv->stage_ev[0] != NULL && kv->stage_ev[1] != NULL &&
                        half_bytes >= sizeof(qw_kv_block_i8));
        size_t slot_bytes = use_dbuf ? half_bytes : (pinned_stage ? stage_bytes : 0u);
        size_t chunk_blocks = (slot_bytes >= sizeof(qw_kv_block_i8))
            ? (slot_bytes / sizeof(qw_kv_block_i8)) : 0u;

        if (chunk_blocks > 0) {
            uint8_t *st_buf[2] = { pinned_stage, use_dbuf ? (pinned_stage + slot_bytes) : pinned_stage };
            int cur = 0;
            int pend_valid = 0;
            int pend_slot = 0;
            uint8_t *pend_dst = NULL;
            size_t pend_bytes = 0;

            for (int l = 0; !failed && l < nl; l++) {
                int done = 0;
                while (done < kv_b[l] && !failed) {
                    int n = kv_b[l] - done;
                    if ((size_t)n > chunk_blocks) n = (int)chunk_blocks;
                    size_t nbytes = (size_t)n * sizeof(qw_kv_block_i8);
                    uint8_t *dst_ptr = snap->buf + kvo[l] + (size_t)done * sizeof(qw_kv_block_i8);
                    if (use_dbuf) {
                        if (cudaMemcpyAsync(st_buf[cur], kv->vram_kv[l] + done, nbytes,
                                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaEventRecord(kv->stage_ev[cur], stream) != cudaSuccess) {
                            failed = 1;
                            break;
                        }
                        if (pend_valid) {
                            if (cudaEventSynchronize(kv->stage_ev[pend_slot]) != cudaSuccess) {
                                failed = 1;
                                break;
                            }
                            kv_par_memcpy(pend_dst, st_buf[pend_slot], pend_bytes);
                        }
                        pend_valid = 1;
                        pend_slot = cur;
                        pend_dst = dst_ptr;
                        pend_bytes = nbytes;
                        cur ^= 1;
                    } else {
                        if (cudaMemcpyAsync(st_buf[0], kv->vram_kv[l] + done, nbytes,
                                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaStreamSynchronize(stream) != cudaSuccess) {
                            failed = 1;
                            break;
                        }
                        kv_par_memcpy(dst_ptr, st_buf[0], nbytes);
                    }
                    done += n;
                }
            }
            for (int l = 0; !failed && l < nl; l++) {
                if (pk_b[l] <= 0) continue;
                size_t qb = (size_t)pk_b[l] * 128u;
                size_t sb = (size_t)pk_b[l] * sizeof(float);
                if (cudaMemcpyAsync(snap->buf + pqo[l], kv->pooled_k_q[l], qb,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaMemcpyAsync(snap->buf + pso[l], kv->pooled_k_s[l], sb,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    failed = 1;
                }
            }
            if (!failed && pend_valid) {
                if (cudaEventSynchronize(kv->stage_ev[pend_slot]) != cudaSuccess) {
                    failed = 1;
                } else {
                    kv_par_memcpy(pend_dst, st_buf[pend_slot], pend_bytes);
                }
            }
        } else {
            for (int l = 0; !failed && l < nl; l++) {
                if (kv_b[l] > 0 &&
                    cudaMemcpyAsync(snap->buf + kvo[l], kv->vram_kv[l],
                                    (size_t)kv_b[l] * sizeof(qw_kv_block_i8),
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    failed = 1;
                }
                if (!failed && pk_b[l] > 0) {
                    size_t qb = (size_t)pk_b[l] * 128u;
                    size_t sb = (size_t)pk_b[l] * sizeof(float);
                    if (cudaMemcpyAsync(snap->buf + pqo[l], kv->pooled_k_q[l], qb,
                                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                        cudaMemcpyAsync(snap->buf + pso[l], kv->pooled_k_s[l], sb,
                                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                        failed = 1;
                    }
                }
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) failed = 1;
    }

    if (failed) {
        snap->valid = 0;
        return -1;
    }

    snap->pos = pos;
    snap->mtp_pos = mtp_pos;
    snap->num_layers = nl;
    snap->buf_used = need;
    memcpy(snap->kv_blocks, kv_b, sizeof(kv_b));
    memcpy(snap->pool_blocks, pk_b, sizeof(pk_b));
    memcpy(snap->kv_off, kvo, sizeof(kvo));
    memcpy(snap->pkq_off, pqo, sizeof(pqo));
    memcpy(snap->pks_off, pso, sizeof(pso));
    snap->valid = 1;
    return 0;
}

int qw_kv_snapshot_restore(
    qw_kv_tiered *kv,
    const qw_kv_snapshot *snap,
    uint8_t *pinned_stage,
    size_t stage_bytes,
    cudaStream_t stream
) {
    if (!kv || !snap || !snap->valid) return -1;
    int nl = kv->num_layers;
    if (nl <= 0 || nl > QW_KV_MAX_QSA_LAYERS || snap->num_layers != nl) return -1;
    if (snap->pos < 0 || snap->pos > kv->max_context || snap->mtp_pos < 0 || snap->mtp_pos > kv->max_context) {
        return -1;
    }

    if (qw_kv_tiered_reset(kv, stream) != 0) {
        (void)cudaStreamSynchronize(stream);
        return -1;
    }
    if (snap->pos == 0 && snap->mtp_pos == 0) {
        return (cudaStreamSynchronize(stream) == cudaSuccess) ? 0 : -1;
    }
    if (!snap->buf) return -1;

    int hot = kv->hot_blocks;
    if (hot <= 0) return -1;

    /* Pre-build canonical circular vram_slot tables for trunk (0..9) and optional MTP (10). */
    int n_kv_trunk = snap->kv_blocks[0];
    int n_kv_mtp = (nl > QW_KV_NUM_QSA_LAYERS) ? snap->kv_blocks[QW_KV_NUM_QSA_LAYERS] : 0;
    if (n_kv_trunk > kv->max_blocks || n_kv_mtp > kv->max_blocks) return -1;

    int first_hot_t = (n_kv_trunk > hot) ? (n_kv_trunk - hot) : 0;
    int hot_cnt_t = n_kv_trunk - first_hot_t;
    int first_hot_m = (n_kv_mtp > hot) ? (n_kv_mtp - hot) : 0;
    int hot_cnt_m = n_kv_mtp - first_hot_m;

    int32_t *h_slots_t = NULL;
    int32_t *h_slots_m = NULL;
    if (hot_cnt_t > 0) {
        h_slots_t = (int32_t *)malloc((size_t)hot_cnt_t * sizeof(int32_t));
        if (!h_slots_t) return -1;
        for (int k = 0; k < hot_cnt_t; k++) h_slots_t[k] = (first_hot_t + k) % hot;
    }
    if (hot_cnt_m > 0 && n_kv_mtp != n_kv_trunk) {
        h_slots_m = (int32_t *)malloc((size_t)hot_cnt_m * sizeof(int32_t));
        if (!h_slots_m) {
            free(h_slots_t);
            return -1;
        }
        for (int k = 0; k < hot_cnt_m; k++) h_slots_m[k] = (first_hot_m + k) % hot;
    }

    int failed = 0;
    /* Restore per-layer QSA/MTP tail_buf after qw_kv_tiered_reset so restore is call-order-independent. */
    for (int l = 0; !failed && l < nl; l++) {
        if (kv->tail_buf[l] &&
            cudaMemcpyAsync(kv->tail_buf[l], snap->tail_buf[l], 4u * 128u * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            failed = 1;
        }
    }
    size_t pk_total = 0;
    for (int l = 0; l < nl; l++) {
        if (snap->pool_blocks[l] > 0) {
            pk_total += (size_t)snap->pool_blocks[l] * 128u
                      + align16_sz((size_t)snap->pool_blocks[l] * sizeof(float));
        }
    }

    /* 1. Restore pooled indexer keys (pooled_k_q + pooled_k_s) across all layers. */
    int stage_pk = (pk_total > 0 && pinned_stage != NULL && pk_total <= stage_bytes);
    if (stage_pk) {
        size_t so = 0;
        for (int l = 0; !failed && l < nl; l++) {
            int npk = snap->pool_blocks[l];
            if (npk <= 0) continue;
            size_t qb = (size_t)npk * 128u;
            size_t sb = (size_t)npk * sizeof(float);
            uint8_t *st_q = pinned_stage + so;
            so += qb;
            uint8_t *st_s = pinned_stage + so;
            so += align16_sz(sb);
            memcpy(st_q, snap->buf + snap->pkq_off[l], qb);
            memcpy(st_s, snap->buf + snap->pks_off[l], sb);
            if (cudaMemcpyAsync(kv->pooled_k_q[l], st_q, qb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(kv->pooled_k_s[l], st_s, sb, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                failed = 1;
            }
        }
        /* If !has_host_tier will reuse pinned_stage for vram_kv below, drain pooled_k H2D first. */
        if (!failed && !kv->has_host_tier && cudaStreamSynchronize(stream) != cudaSuccess) {
            failed = 1;
        }
    } else {
        for (int l = 0; !failed && l < nl; l++) {
            int npk = snap->pool_blocks[l];
            if (npk <= 0) continue;
            size_t qb = (size_t)npk * 128u;
            size_t sb = (size_t)npk * sizeof(float);
            if (cudaMemcpyAsync(kv->pooled_k_q[l], snap->buf + snap->pkq_off[l], qb,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(kv->pooled_k_s[l], snap->buf + snap->pks_off[l], sb,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                failed = 1;
            }
        }
    }

    /* 2. Restore KV blocks (pipelining per-layer host_kv copy + hot VRAM H2D DMA, or double-buffered
     *    pinned staging when !has_host_tier -> 1 final sync!) and vram_slot[l]. */
    size_t half_bytes = (!kv->has_host_tier && pinned_stage) ? align_down256_kv(stage_bytes / 2u) : 0u;
    int use_dbuf = (!kv->has_host_tier && kv->stage_ev[0] != NULL && kv->stage_ev[1] != NULL &&
                    half_bytes >= sizeof(qw_kv_block_i8));
    size_t slot_bytes = use_dbuf ? half_bytes
        : ((!kv->has_host_tier && pinned_stage) ? stage_bytes : 0u);
    size_t chunk_blocks = (slot_bytes >= sizeof(qw_kv_block_i8))
        ? (slot_bytes / sizeof(qw_kv_block_i8)) : 0u;
    uint8_t *st_buf[2] = { pinned_stage, use_dbuf ? (pinned_stage + slot_bytes) : pinned_stage };
    int in_flight[2] = {0, 0};
    int cur = 0;

    for (int l = 0; !failed && l < nl; l++) {
        int n_kv = snap->kv_blocks[l];
        if (n_kv <= 0) continue;
        if (n_kv > kv->max_blocks ||
            (l < QW_KV_NUM_QSA_LAYERS && n_kv != n_kv_trunk) ||
            (l >= QW_KV_NUM_QSA_LAYERS && n_kv != n_kv_mtp)) {
            failed = 1;
            break;
        }
        int first_hot = (n_kv > hot) ? (n_kv - hot) : 0;
        int hot_cnt = n_kv - first_hot;
        int start_slot = first_hot % hot;
        int first_chunk = hot - start_slot;

        if (kv->has_host_tier) {
            if (!kv->host_kv_host[l]) {
                failed = 1;
                break;
            }
            kv_par_memcpy((uint8_t *)kv->host_kv_host[l], snap->buf + snap->kv_off[l],
                          (size_t)n_kv * sizeof(qw_kv_block_i8));
            if (hot_cnt <= first_chunk) {
                if (cudaMemcpyAsync(kv->vram_kv[l] + start_slot, kv->host_kv_host[l] + first_hot,
                                    (size_t)hot_cnt * sizeof(qw_kv_block_i8),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    failed = 1;
                    break;
                }
            } else {
                int rem_chunk = hot_cnt - first_chunk;
                if (cudaMemcpyAsync(kv->vram_kv[l] + start_slot, kv->host_kv_host[l] + first_hot,
                                    (size_t)first_chunk * sizeof(qw_kv_block_i8),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    cudaMemcpyAsync(kv->vram_kv[l], kv->host_kv_host[l] + first_hot + first_chunk,
                                    (size_t)rem_chunk * sizeof(qw_kv_block_i8),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    failed = 1;
                    break;
                }
            }
        } else {
            /* 100% VRAM-resident: hot == max_blocks >= n_kv, so first_hot == 0 and start_slot == 0. */
            if (chunk_blocks > 0) {
                int done = 0;
                while (done < n_kv && !failed) {
                    int n = n_kv - done;
                    if ((size_t)n > chunk_blocks) n = (int)chunk_blocks;
                    size_t nbytes = (size_t)n * sizeof(qw_kv_block_i8);
                    if (in_flight[cur]) {
                        cudaError_t werr = use_dbuf
                            ? cudaEventSynchronize(kv->stage_ev[cur])
                            : cudaStreamSynchronize(stream);
                        if (werr != cudaSuccess) { failed = 1; break; }
                        in_flight[cur] = 0;
                    }
                    kv_par_memcpy(st_buf[cur],
                                  snap->buf + snap->kv_off[l] + (size_t)done * sizeof(qw_kv_block_i8),
                                  nbytes);
                    if (cudaMemcpyAsync(kv->vram_kv[l] + done, st_buf[cur], nbytes,
                                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        failed = 1;
                        break;
                    }
                    if (use_dbuf && cudaEventRecord(kv->stage_ev[cur], stream) != cudaSuccess) {
                        failed = 1;
                        break;
                    }
                    in_flight[cur] = 1;
                    if (use_dbuf) cur ^= 1;
                    done += n;
                }
            } else {
                if (cudaMemcpyAsync(kv->vram_kv[l], snap->buf + snap->kv_off[l],
                                    (size_t)n_kv * sizeof(qw_kv_block_i8),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    failed = 1;
                    break;
                }
            }
        }

        const int32_t *slots_src = (l < QW_KV_NUM_QSA_LAYERS || n_kv_mtp == n_kv_trunk)
            ? h_slots_t : h_slots_m;
        if (!failed && hot_cnt > 0) {
            if (!slots_src ||
                cudaMemcpyAsync(kv->vram_slot[l] + first_hot, slots_src,
                                (size_t)hot_cnt * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                failed = 1;
                break;
            }
        }
    }

    /* Always drain stream before freeing host slot tables so no async H2D reads freed memory. */
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    free(h_slots_t);
    free(h_slots_m);
    if (!failed && sync_err == cudaSuccess) {
        qw_kv_paged_sync_identity_seq0(kv, 0, snap->pos);
        return 0;
    }
    return -1;
}

size_t qw_kv_snapshot_ram_bytes(const qw_kv_snapshot *snap) {
    if (!snap || !snap->buf) return 0;
    return snap->buf_cap;
}

/* ======================= PAGED BLOCK POOL & PAGED SNAPSHOTS (B=1..4) ======================= */

static int kv_is_pinned_blk(int32_t pb, const int32_t *pinned_blks, int n_pinned) {
    for (int i = 0; i < n_pinned; i++) {
        if (pinned_blks[i] == pb) return 1;
    }
    return 0;
}

static inline void kv_phys_inc_ref(qw_kv_tiered *kv, int32_t pb, int is_active) {
    uint16_t prev = kv->phys_refcnt[pb];
    if (prev == 0u) kv->n_phys_used++;
    else if (prev == 1u) kv->n_phys_shared++;
    kv->phys_refcnt[pb] = (uint16_t)(prev + 1u);
    if (is_active) kv->phys_active_refcnt[pb]++;
}

static inline void kv_phys_dec_ref(qw_kv_tiered *kv, int32_t pb, int is_active) {
    if (is_active && kv->phys_active_refcnt[pb] > 0u) {
        kv->phys_active_refcnt[pb]--;
    }
    uint16_t prev = kv->phys_refcnt[pb];
    if (prev == 0u) return;
    uint16_t next = (uint16_t)(prev - 1u);
    kv->phys_refcnt[pb] = next;
    if (prev == 2u) {
        if (kv->n_phys_shared > 0) kv->n_phys_shared--;
    }
    if (next == 0u) {
        int32_t sl = kv->phys_to_hot[pb];
        if (sl >= 0 && sl < kv->hot_blocks && kv->hot_owner[sl] == pb) {
            kv->hot_owner[sl] = -1;
            if (kv->n_hot_used > 0) kv->n_hot_used--;
        }
        kv->phys_to_hot[pb] = -1;
        if (kv->n_phys_used > 0) kv->n_phys_used--;
    }
}

int qw_kv_paged_retain_radix(qw_kv_tiered *kv, int32_t pb) {
    if (!kv || !kv->phys_refcnt || pb < 0 || pb >= kv->max_blocks) return -1;
    if (kv->phys_refcnt[pb] == 0u || kv->phys_refcnt[pb] == UINT16_MAX) return -1;
    kv_phys_inc_ref(kv, pb, 0);
    return 0;
}

void qw_kv_paged_release_radix(qw_kv_tiered *kv, int32_t pb) {
    if (!kv || !kv->phys_refcnt || !kv->hot_owner || !kv->phys_to_hot) return;
    if (pb < 0 || pb >= kv->max_blocks) return;
    kv_phys_dec_ref(kv, pb, 0);
}

void qw_kv_paged_rollback_one(
    qw_kv_tiered *kv,
    int seq_id,
    int lb,
    int32_t pb,
    int32_t slot,
    int32_t evict_pb
) {
    if (!kv || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH || lb < 0 || lb >= kv->max_blocks) return;
    if (!kv->phys_refcnt || !kv->phys_active_refcnt || !kv->hot_owner || !kv->phys_to_hot || !kv->blk_tables_host[seq_id]) {
        return;
    }
    kv->blk_tables_host[seq_id][lb] = -1;
    if (pb < 0 || pb >= kv->max_blocks) return;
    kv->phys_to_hot[pb] = -1;
    if (slot >= 0 && slot < kv->hot_blocks) {
        kv->hot_owner[slot] = evict_pb;
        if (evict_pb >= 0 && evict_pb < kv->max_blocks) {
            kv->phys_to_hot[evict_pb] = slot;
        } else if (kv->n_hot_used > 0) {
            kv->n_hot_used--;
        }
    }
    if (kv->phys_active_refcnt[pb] > 0u) kv->phys_active_refcnt[pb]--;
    uint16_t prev = kv->phys_refcnt[pb];
    if (prev > 0u) {
        if (prev == 2u && kv->n_phys_shared > 0) kv->n_phys_shared--;
        kv->phys_refcnt[pb] = (uint16_t)(prev - 1u);
        if (prev == 1u && kv->n_phys_used > 0) kv->n_phys_used--;
    }
}

void qw_kv_paged_sync_identity_seq0(qw_kv_tiered *kv, int old_pos, int new_pos) {
    if (!kv || !kv->phys_refcnt || !kv->phys_active_refcnt || !kv->hot_owner ||
        !kv->phys_to_hot || !kv->blk_tables_host[0]) {
        return;
    }
    int old_blks = (old_pos > 0) ? ((old_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
    int new_blks = (new_pos > 0) ? ((new_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
    if (old_blks > kv->max_blocks) old_blks = kv->max_blocks;
    if (new_blks > kv->max_blocks) new_blks = kv->max_blocks;
    int hot = kv->hot_blocks;
    if (hot <= 0) return;

    if (new_blks > old_blks) {
        for (int lb = old_blks; lb < new_blks; lb++) {
            int32_t cur_pb = kv->blk_tables_host[0][lb];
            if (cur_pb != lb) {
                if (cur_pb >= 0 && cur_pb < kv->max_blocks) {
                    kv_phys_dec_ref(kv, cur_pb, 1);
                }
                kv->blk_tables_host[0][lb] = lb;
                kv_phys_inc_ref(kv, lb, 1);
            }
            int slot = lb % hot;
            int32_t old_owner = kv->hot_owner[slot];
            if (old_owner >= 0 && old_owner != lb) {
                kv->phys_to_hot[old_owner] = -1;
            } else if (old_owner < 0) {
                kv->n_hot_used++;
            }
            kv->hot_owner[slot] = lb;
            kv->phys_to_hot[lb] = slot;
        }
    } else if (new_blks < old_blks) {
        for (int lb = new_blks; lb < old_blks; lb++) {
            int32_t pb = kv->blk_tables_host[0][lb];
            kv->blk_tables_host[0][lb] = -1;
            if (pb >= 0 && pb < kv->max_blocks) {
                kv_phys_dec_ref(kv, pb, 1);
            }
        }
    }
}

/* Allocate one free physical block + hot slot (triggering evict_cb on OOM), without touching blk_table. */
static int kv_paged_alloc_phys(
    qw_kv_tiered *kv,
    int seq_id,
    int prefer_pb,
    const int32_t *pinned_blks,
    int n_pinned,
    int32_t *out_pb,
    int32_t *out_slot,
    int32_t *out_evict_pb
) {
    int max_b = kv->max_blocks;
    int hot = kv->hot_blocks;
    int32_t pb = -1;

    for (;;) {
        if (prefer_pb >= 0 && prefer_pb < max_b && kv->phys_refcnt[prefer_pb] == 0u) {
            pb = prefer_pb;
        } else if (seq_id == 0) {
            for (int p = 0; p < max_b; p++) {
                if (kv->phys_refcnt[p] == 0u) {
                    pb = p;
                    break;
                }
            }
        } else {
            /* Allocate seq 1..3 downward from hot_blocks-1 so seq 0 grows identity-mapped upward from 0! */
            int top_hot = (hot < max_b) ? hot : max_b;
            for (int p = top_hot - 1; p >= 0; p--) {
                if (kv->phys_refcnt[p] == 0u) {
                    pb = p;
                    break;
                }
            }
            if (pb < 0) {
                for (int p = top_hot; p < max_b; p++) {
                    if (kv->phys_refcnt[p] == 0u) {
                        pb = p;
                        break;
                    }
                }
            }
        }
        if (pb >= 0) break;
        if (!kv->evict_cb || kv->evict_cb(kv->evict_ctx) <= 0) return -1;
    }

    kv_phys_inc_ref(kv, pb, 1);

    int32_t slot = -1;
    int32_t evict_pb = -1;

    if (pb < hot && kv->hot_owner[pb] < 0) {
        slot = pb;
        kv->hot_owner[slot] = pb;
        kv->phys_to_hot[pb] = slot;
        kv->n_hot_used++;
    } else if (kv->n_hot_used < hot) {
        for (int i = 0; i < hot; i++) {
            int cand = (kv->next_evict_slot + i) % hot;
            if (kv->hot_owner[cand] < 0) {
                slot = cand;
                kv->next_evict_slot = (cand + 1) % hot;
                kv->hot_owner[slot] = pb;
                kv->phys_to_hot[pb] = slot;
                kv->n_hot_used++;
                break;
            }
        }
    } else if (kv->has_host_tier) {
        /* Pass 1: prefer evicting an unpinned idle radix-only block (phys_active_refcnt == 0) to cold host tier! */
        for (int pass = 0; pass < 2 && slot < 0; pass++) {
            for (int i = 0; i < hot; i++) {
                int cand = (kv->next_evict_slot + i) % hot;
                int32_t owner = kv->hot_owner[cand];
                if (owner < 0) {
                    slot = cand;
                    kv->next_evict_slot = (cand + 1) % hot;
                    evict_pb = -1;
                    kv->n_hot_used++;
                    kv->hot_owner[slot] = pb;
                    kv->phys_to_hot[pb] = slot;
                    break;
                }
                if (kv_is_pinned_blk(owner, pinned_blks, n_pinned)) continue;
                if (pass == 0 && owner < max_b && kv->phys_active_refcnt[owner] > 0u) continue;
                slot = cand;
                kv->next_evict_slot = (cand + 1) % hot;
                evict_pb = owner;
                if (owner < max_b) {
                    kv->phys_to_hot[owner] = -1;
                }
                kv->hot_owner[slot] = pb;
                kv->phys_to_hot[pb] = slot;
                break;
            }
        }
    } else {
        /* !has_host_tier guarantees hot == max_blocks so a free slot must exist; fail safely if violated. */
        kv_phys_dec_ref(kv, pb, 1);
        return -1;
    }

    *out_pb = pb;
    *out_slot = slot;
    *out_evict_pb = evict_pb;
    return 0;
}

int qw_kv_paged_alloc_one(
    qw_kv_tiered *kv,
    int seq_id,
    int lb,
    int prefer_identity,
    const int32_t *pinned_blks,
    int n_pinned,
    int32_t *out_pb,
    int32_t *out_slot,
    int32_t *out_evict_pb,
    int *out_was_new
) {
    if (!kv || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH || lb < 0 || lb >= kv->max_blocks) {
        return -1;
    }
    if (!kv->phys_refcnt || !kv->phys_active_refcnt || !kv->hot_owner ||
        !kv->phys_to_hot || !kv->blk_tables_host[seq_id]) {
        return -1;
    }

    int32_t existing = kv->blk_tables_host[seq_id][lb];
    if (existing >= 0) {
        if (out_pb) *out_pb = existing;
        if (out_slot) *out_slot = kv->phys_to_hot[existing];
        if (out_evict_pb) *out_evict_pb = -1;
        if (out_was_new) *out_was_new = 0;
        return 0;
    }

    int32_t pb = -1, slot = -1, evict_pb = -1;
    if (kv_paged_alloc_phys(kv, seq_id, prefer_identity ? lb : -1,
                            pinned_blks, n_pinned, &pb, &slot, &evict_pb) != 0) {
        return -1;
    }
    kv->blk_tables_host[seq_id][lb] = pb;

    if (out_pb) *out_pb = pb;
    if (out_slot) *out_slot = slot;
    if (out_evict_pb) *out_evict_pb = evict_pb;
    if (out_was_new) *out_was_new = 1;
    return 0;
}

static int kv_paged_wait_slot_ops_host(qw_kv_tiered *kv) {
    if (kv->slot_ops_pending) {
        if (cudaEventSynchronize(kv->slot_ops_done) != cudaSuccess) return -1;
        kv->slot_ops_pending = 0;
    }
    return 0;
}

static int kv_paged_flush_slot_ops(qw_kv_tiered *kv, int n_ops, cudaStream_t stream) {
    if (n_ops <= 0) return 0;
    size_t nb = (size_t)n_ops * sizeof(int32_t);
    if (cudaMemcpyAsync(kv->d_slot_ops_pb, kv->h_slot_ops_pb, nb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(kv->d_slot_ops_slot, kv->h_slot_ops_slot, nb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(kv->d_slot_ops_evict, kv->h_slot_ops_evict, nb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaEventRecord(kv->slot_ops_done, stream) != cudaSuccess) {
        return -1;
    }
    kv->slot_ops_pending = 1;
    if (qw_kv_paged_set_vram_slots(
            kv->d_vram_slot_ptrs,
            kv->d_slot_ops_pb, kv->d_slot_ops_slot, kv->d_slot_ops_evict,
            n_ops, kv->num_layers, stream) != cudaSuccess) {
        return -1;
    }
    return 0;
}

int qw_kv_paged_apply_slot_ops(
    qw_kv_tiered *kv,
    const int32_t *phys_blks,
    const int32_t *new_slots,
    const int32_t *evict_blks,
    int n_ops,
    cudaStream_t stream
) {
    if (!kv || n_ops < 0) return -1;
    if (n_ops == 0) return 0;
    if (!phys_blks || !new_slots || !evict_blks) return -1;
    int off = 0;
    while (off < n_ops) {
        int n = n_ops - off;
        if (n > QW_KV_SLOT_OP_MAX) n = QW_KV_SLOT_OP_MAX;
        if (kv_paged_wait_slot_ops_host(kv) != 0) return -1;
        memcpy(kv->h_slot_ops_pb, phys_blks + off, (size_t)n * sizeof(int32_t));
        memcpy(kv->h_slot_ops_slot, new_slots + off, (size_t)n * sizeof(int32_t));
        memcpy(kv->h_slot_ops_evict, evict_blks + off, (size_t)n * sizeof(int32_t));
        if (kv_paged_flush_slot_ops(kv, n, stream) != 0) return -1;
        off += n;
    }
    return 0;
}

int qw_kv_paged_upload_table(
    qw_kv_tiered *kv,
    int seq_id,
    int from_lb,
    int to_lb,
    cudaStream_t stream
) {
    if (!kv || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH || from_lb < 0 || to_lb < from_lb || to_lb > kv->max_blocks) {
        return -1;
    }
    if (to_lb == from_lb) return 0;
    return (cudaMemcpyAsync(
                kv->blk_tables_dev[seq_id] + from_lb,
                kv->blk_tables_host[seq_id] + from_lb,
                (size_t)(to_lb - from_lb) * sizeof(int32_t),
                cudaMemcpyHostToDevice, stream) == cudaSuccess) ? 0 : -1;
}

int qw_kv_paged_ensure_range(
    qw_kv_tiered *kv,
    int seq_id,
    int from_lb,
    int to_lb,
    int prefer_identity,
    const int32_t *pinned_blks,
    int n_pinned,
    cudaStream_t stream
) {
    if (!kv || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH || from_lb < 0 || to_lb < from_lb || to_lb > kv->max_blocks) {
        return -1;
    }
    if (to_lb == from_lb) return 0;

    int first_new_lb = -1;
    int last_new_lb = -1;
    int n_ops = 0;

    if (kv_paged_wait_slot_ops_host(kv) != 0) return -1;

    /* Protect newly allocated blocks in this range too by pinning up to 2 most recent. */
    int32_t local_pin[QW_KV_MAX_BATCH * 4 + 4];
    int np = (n_pinned < QW_KV_MAX_BATCH * 4) ? n_pinned : (QW_KV_MAX_BATCH * 4);
    for (int i = 0; i < np; i++) local_pin[i] = pinned_blks[i];

    for (int lb = from_lb; lb < to_lb; lb++) {
        int32_t pb = -1, sl = -1, ev = -1;
        int was_new = 0;
        if (qw_kv_paged_alloc_one(kv, seq_id, lb, prefer_identity, local_pin, np,
                                  &pb, &sl, &ev, &was_new) != 0) {
            /* Roll back any blocks newly allocated in this call. */
            if (first_new_lb >= 0) {
                for (int r = first_new_lb; r < lb; r++) {
                    int32_t rpb = kv->blk_tables_host[seq_id][r];
                    kv->blk_tables_host[seq_id][r] = -1;
                    if (rpb >= 0 && rpb < kv->max_blocks) {
                        kv_phys_dec_ref(kv, rpb, 1);
                    }
                }
            }
            return -1;
        }
        if (was_new) {
            if (first_new_lb < 0) first_new_lb = lb;
            last_new_lb = lb;
            kv->h_slot_ops_pb[n_ops] = pb;
            kv->h_slot_ops_slot[n_ops] = sl;
            kv->h_slot_ops_evict[n_ops] = ev;
            n_ops++;
            if (n_ops == QW_KV_SLOT_OP_MAX) {
                if (kv_paged_flush_slot_ops(kv, n_ops, stream) != 0 ||
                    kv_paged_wait_slot_ops_host(kv) != 0) {
                    return -1;
                }
                n_ops = 0;
            }
        }
    }

    if (n_ops > 0) {
        if (kv_paged_flush_slot_ops(kv, n_ops, stream) != 0) {
            return -1;
        }
    }
    if (first_new_lb >= 0) {
        if (qw_kv_paged_upload_table(kv, seq_id, first_new_lb, last_new_lb + 1, stream) != 0) {
            return -1;
        }
    }
    return 0;
}

void qw_kv_paged_free_seq_blocks(qw_kv_tiered *kv, int seq_id, int n_blocks) {
    if (!kv || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH || !kv->blk_tables_host[seq_id] ||
        !kv->phys_refcnt || !kv->phys_active_refcnt) {
        return;
    }
    if (n_blocks < 0) return;
    if (n_blocks > kv->max_blocks) n_blocks = kv->max_blocks;
    for (int lb = 0; lb < n_blocks; lb++) {
        int32_t pb = kv->blk_tables_host[seq_id][lb];
        kv->blk_tables_host[seq_id][lb] = -1;
        if (pb >= 0 && pb < kv->max_blocks) {
            kv_phys_dec_ref(kv, pb, 1);
        }
    }
}

int qw_kv_paged_cow_block(
    qw_kv_tiered *kv,
    int seq_id,
    int lb,
    const int32_t *pinned_blks,
    int n_pinned,
    cudaStream_t stream
) {
    if (!kv || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH || lb < 0 || lb >= kv->max_blocks) {
        return -1;
    }
    if (!kv->phys_refcnt || !kv->phys_active_refcnt || !kv->hot_owner ||
        !kv->phys_to_hot || !kv->blk_tables_host[seq_id]) {
        return -1;
    }

    int32_t old_pb = kv->blk_tables_host[seq_id][lb];
    if (old_pb < 0 || old_pb >= kv->max_blocks) return 0;
    if (kv->phys_refcnt[old_pb] <= 1u) return 0;

    int32_t local_pin[QW_KV_MAX_BATCH * 4 + 4];
    int np = 0;
    if (pinned_blks && n_pinned > 0) {
        int lim = (n_pinned < QW_KV_MAX_BATCH * 4 + 2) ? n_pinned : (QW_KV_MAX_BATCH * 4 + 2);
        for (int i = 0; i < lim; i++) local_pin[np++] = pinned_blks[i];
    }
    local_pin[np++] = old_pb;

    int32_t new_pb = -1, new_slot = -1, evict_pb = -1;
    if (kv_paged_alloc_phys(kv, seq_id, -1, local_pin, np, &new_pb, &new_slot, &evict_pb) != 0) {
        return -1;
    }

    int nl = (kv->num_layers > 0 && kv->num_layers <= QW_KV_MAX_QSA_LAYERS)
                 ? kv->num_layers : QW_KV_NUM_QSA_LAYERS;
    int32_t old_slot = kv->phys_to_hot[old_pb];
    const size_t bs = sizeof(qw_kv_block_i8);

    if (qw_kv_paged_apply_slot_ops(kv, &new_pb, &new_slot, &evict_pb, 1, stream) != 0) {
        kv_phys_dec_ref(kv, new_pb, 1);
        return -1;
    }

    if (old_slot < 0) {
        /* Cold source block: drain stream so pinned host_kv_host[l][old_pb] is coherent before CPU copy. */
        if (!kv->has_host_tier || cudaStreamSynchronize(stream) != cudaSuccess) {
            kv_phys_dec_ref(kv, new_pb, 1);
            return -1;
        }
        for (int l = 0; l < nl; l++) {
            if (!kv->host_kv_host[l]) {
                kv_phys_dec_ref(kv, new_pb, 1);
                return -1;
            }
            memcpy(kv->host_kv_host[l] + new_pb, kv->host_kv_host[l] + old_pb, bs);
            if (new_slot >= 0) {
                if (cudaMemcpyAsync(kv->vram_kv[l] + new_slot, kv->host_kv_host[l] + new_pb, bs,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    kv_phys_dec_ref(kv, new_pb, 1);
                    return -1;
                }
            }
        }
    } else {
        for (int l = 0; l < nl; l++) {
            if (new_slot >= 0) {
                if (cudaMemcpyAsync(kv->vram_kv[l] + new_slot, kv->vram_kv[l] + old_slot, bs,
                                    cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    kv_phys_dec_ref(kv, new_pb, 1);
                    return -1;
                }
            }
            if (kv->has_host_tier && kv->host_kv_host[l]) {
                if (cudaMemcpyAsync(kv->host_kv_host[l] + new_pb, kv->vram_kv[l] + old_slot, bs,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    kv_phys_dec_ref(kv, new_pb, 1);
                    return -1;
                }
            }
        }
    }

    for (int l = 0; l < nl; l++) {
        if (cudaMemcpyAsync(kv->pooled_k_q[l] + (size_t)new_pb * 128u,
                            kv->pooled_k_q[l] + (size_t)old_pb * 128u,
                            128u, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(kv->pooled_k_s[l] + new_pb,
                            kv->pooled_k_s[l] + old_pb,
                            sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            kv_phys_dec_ref(kv, new_pb, 1);
            return -1;
        }
    }

    kv->blk_tables_host[seq_id][lb] = new_pb;
    if (qw_kv_paged_upload_table(kv, seq_id, lb, lb + 1, stream) != 0) {
        kv->blk_tables_host[seq_id][lb] = old_pb;
        kv_phys_dec_ref(kv, new_pb, 1);
        return -1;
    }

    kv_phys_dec_ref(kv, old_pb, 1);
    return 0;
}

int qw_kv_paged_clone_radix_block(
    qw_kv_tiered *kv,
    int32_t old_pb,
    int32_t *out_new_pb,
    cudaStream_t stream
) {
    if (!kv || !out_new_pb || old_pb < 0 || old_pb >= kv->max_blocks) {
        return -1;
    }
    if (!kv->phys_refcnt || !kv->phys_active_refcnt || !kv->hot_owner || !kv->phys_to_hot) {
        return -1;
    }
    if (kv->phys_refcnt[old_pb] == 0u) {
        return -1;
    }

    int32_t new_pb = -1, new_slot = -1, evict_pb = -1;
    /* Allocate top-down (seq_id=1 direction) from hot_blocks-1 so clones avoid B=1 identity blocks [0..pos/4]. */
    if (kv_paged_alloc_phys(kv, 1, -1, &old_pb, 1, &new_pb, &new_slot, &evict_pb) != 0) {
        return -1;
    }

    int nl = (kv->num_layers > 0 && kv->num_layers <= QW_KV_MAX_QSA_LAYERS)
                 ? kv->num_layers : QW_KV_NUM_QSA_LAYERS;
    int32_t old_slot = kv->phys_to_hot[old_pb];
    const size_t bs = sizeof(qw_kv_block_i8);

    if (qw_kv_paged_apply_slot_ops(kv, &new_pb, &new_slot, &evict_pb, 1, stream) != 0) {
        kv_phys_dec_ref(kv, new_pb, 1);
        return -1;
    }

    if (old_slot < 0) {
        if (!kv->has_host_tier || cudaStreamSynchronize(stream) != cudaSuccess) {
            kv_phys_dec_ref(kv, new_pb, 1);
            return -1;
        }
        for (int l = 0; l < nl; l++) {
            if (!kv->host_kv_host[l]) {
                kv_phys_dec_ref(kv, new_pb, 1);
                return -1;
            }
            memcpy(kv->host_kv_host[l] + new_pb, kv->host_kv_host[l] + old_pb, bs);
            if (new_slot >= 0) {
                if (cudaMemcpyAsync(kv->vram_kv[l] + new_slot, kv->host_kv_host[l] + new_pb, bs,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    kv_phys_dec_ref(kv, new_pb, 1);
                    return -1;
                }
            }
        }
    } else {
        for (int l = 0; l < nl; l++) {
            if (new_slot >= 0) {
                if (cudaMemcpyAsync(kv->vram_kv[l] + new_slot, kv->vram_kv[l] + old_slot, bs,
                                    cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    kv_phys_dec_ref(kv, new_pb, 1);
                    return -1;
                }
            }
            if (kv->has_host_tier && kv->host_kv_host[l]) {
                if (cudaMemcpyAsync(kv->host_kv_host[l] + new_pb, kv->vram_kv[l] + old_slot, bs,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    kv_phys_dec_ref(kv, new_pb, 1);
                    return -1;
                }
            }
        }
    }

    for (int l = 0; l < nl; l++) {
        if (cudaMemcpyAsync(kv->pooled_k_q[l] + (size_t)new_pb * 128u,
                            kv->pooled_k_q[l] + (size_t)old_pb * 128u,
                            128u, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(kv->pooled_k_s[l] + new_pb,
                            kv->pooled_k_s[l] + old_pb,
                            sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            kv_phys_dec_ref(kv, new_pb, 1);
            return -1;
        }
    }

    /* Convert new_pb's refcount from active seq ref to idle radix-only ref (phys_refcnt=1, phys_active_refcnt=0). */
    if (kv->phys_active_refcnt[new_pb] > 0u) {
        kv->phys_active_refcnt[new_pb]--;
    }
    *out_new_pb = new_pb;
    return 0;
}

int qw_kv_paged_share_blocks(
    qw_kv_tiered *kv,
    int dst_seq_id,
    const int32_t *src_phys_blks,
    int n_blks,
    cudaStream_t stream
) {
    if (!kv || dst_seq_id < 0 || dst_seq_id >= QW_KV_MAX_BATCH || n_blks < 0 || n_blks > kv->max_blocks) {
        return -1;
    }
    if (n_blks == 0) return 0;
    if (!src_phys_blks || !kv->blk_tables_host[dst_seq_id] || !kv->phys_refcnt || !kv->phys_active_refcnt) {
        return -1;
    }

    for (int lb = 0; lb < n_blks; lb++) {
        int32_t pb = src_phys_blks[lb];
        if (pb < 0 || pb >= kv->max_blocks ||
            kv->phys_refcnt[pb] == 0u || kv->phys_refcnt[pb] == UINT16_MAX ||
            kv->phys_active_refcnt[pb] == UINT16_MAX ||
            kv->blk_tables_host[dst_seq_id][lb] >= 0) {
            return -1;
        }
    }

    for (int lb = 0; lb < n_blks; lb++) {
        int32_t pb = src_phys_blks[lb];
        kv->blk_tables_host[dst_seq_id][lb] = pb;
        kv_phys_inc_ref(kv, pb, 1);
    }

    if (qw_kv_paged_upload_table(kv, dst_seq_id, 0, n_blks, stream) != 0) {
        for (int lb = 0; lb < n_blks; lb++) {
            int32_t pb = kv->blk_tables_host[dst_seq_id][lb];
            kv->blk_tables_host[dst_seq_id][lb] = -1;
            if (pb >= 0 && pb < kv->max_blocks) {
                kv_phys_dec_ref(kv, pb, 1);
            }
        }
        return -1;
    }
    return 0;
}

int qw_kv_paged_seq_has_cold(const qw_kv_tiered *kv, int seq_id, int n_blocks) {
    if (!kv || !kv->has_host_tier || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH ||
        !kv->blk_tables_host[seq_id] || !kv->phys_to_hot) {
        return 0;
    }
    if (n_blocks > kv->max_blocks) n_blocks = kv->max_blocks;
    for (int lb = 0; lb < n_blocks; lb++) {
        int32_t pb = kv->blk_tables_host[seq_id][lb];
        if (pb >= 0 && pb < kv->max_blocks && kv->phys_to_hot[pb] < 0) {
            return 1;
        }
    }
    return 0;
}

typedef struct {
    uint8_t *snap_kv_base;
    qw_kv_block_i8 *host_kv_layer;
    const int32_t *blk_table_host;
    int n_blocks;
    int is_save; /* 1 = host_kv -> snap, 0 = snap -> host_kv */
} kv_paged_host_copy_ctx;

static void kv_paged_host_copy_worker(int tid, int n_threads, void *arg) {
    const kv_paged_host_copy_ctx *c = (const kv_paged_host_copy_ctx *)arg;
    int part = (c->n_blocks + n_threads - 1) / n_threads;
    int start_lb = tid * part;
    if (start_lb >= c->n_blocks) return;
    int end_lb = start_lb + part;
    if (end_lb > c->n_blocks) end_lb = c->n_blocks;
    const size_t bs = sizeof(qw_kv_block_i8);
    if (c->is_save) {
        for (int lb = start_lb; lb < end_lb; lb++) {
            int32_t pb = c->blk_table_host[lb];
            memcpy(c->snap_kv_base + (size_t)lb * bs, c->host_kv_layer + pb, bs);
        }
    } else {
        for (int lb = start_lb; lb < end_lb; lb++) {
            int32_t pb = c->blk_table_host[lb];
            memcpy(c->host_kv_layer + pb, c->snap_kv_base + (size_t)lb * bs, bs);
        }
    }
}

static void kv_paged_host_copy_mt(
    uint8_t *snap_kv_base,
    qw_kv_block_i8 *host_kv_layer,
    const int32_t *blk_table_host,
    int n_blocks,
    int is_save
) {
    if (n_blocks <= 0) return;
    kv_paged_host_copy_ctx ctx = { snap_kv_base, host_kv_layer, blk_table_host, n_blocks, is_save };
    if (n_blocks < 64) {
        kv_paged_host_copy_worker(0, 1, &ctx);
        return;
    }
    qw_host_par_run(kv_paged_host_copy_worker, &ctx);
}

#define KV_MAX_DIRECT_RUNS 64

typedef struct {
    int32_t pb_start;
    int32_t slot_start;
    int len;
} kv_hot_run;

/*
 * Detect maximal contiguous (pb, slot) hot runs across logical blocks [0..n_kv-1].
 * Covers both ascending identity (seq 0) and descending (seq 1..3) allocations in 1-2 DMA ops,
 * eliminating the second CPU copy + scratch_dev bounce + scatter_vram kernel!
 * Returns run count in [0..KV_MAX_DIRECT_RUNS], or -1 if fragmented beyond KV_MAX_DIRECT_RUNS.
 */
static int kv_build_hot_runs(
    const qw_kv_tiered *kv,
    const int32_t *bt_host,
    int n_kv,
    kv_hot_run runs[KV_MAX_DIRECT_RUNS]
) {
    int n_runs = 0;
    int has_cur = 0;
    kv_hot_run cur = {0, 0, 0};
    for (int lb = 0; lb < n_kv; lb++) {
        int32_t pb = bt_host[lb];
        if (pb < 0 || pb >= kv->max_blocks) continue;
        int32_t sl = kv->phys_to_hot[pb];
        if (sl < 0) {
            if (has_cur) {
                if (n_runs >= KV_MAX_DIRECT_RUNS) return -1;
                runs[n_runs++] = cur;
                has_cur = 0;
            }
            continue;
        }
        if (!has_cur) {
            cur.pb_start = pb;
            cur.slot_start = sl;
            cur.len = 1;
            has_cur = 1;
        } else if (pb == cur.pb_start + cur.len && sl == cur.slot_start + cur.len) {
            cur.len++;
        } else if (pb == cur.pb_start - 1 && sl == cur.slot_start - 1) {
            cur.pb_start = pb;
            cur.slot_start = sl;
            cur.len++;
        } else {
            if (n_runs >= KV_MAX_DIRECT_RUNS) return -1;
            runs[n_runs++] = cur;
            cur.pb_start = pb;
            cur.slot_start = sl;
            cur.len = 1;
        }
    }
    if (has_cur) {
        if (n_runs >= KV_MAX_DIRECT_RUNS) return -1;
        runs[n_runs++] = cur;
    }
    return n_runs;
}

int qw_kv_snapshot_save_paged(
    const qw_kv_tiered *kv,
    int pos,
    int mtp_pos,
    const int32_t *blk_table_host,
    const int32_t *blk_table_dev,
    uint16_t *const tail_bufs[QW_KV_MAX_QSA_LAYERS],
    qw_kv_snapshot *snap,
    uint8_t *pinned_stage,
    size_t stage_bytes,
    void *scratch_dev,
    size_t scratch_bytes,
    cudaStream_t stream
) {
    if (!kv || !snap || !blk_table_host || !blk_table_dev || !tail_bufs ||
        !pinned_stage || stage_bytes < sizeof(qw_kv_block_i8) ||
        !scratch_dev || scratch_bytes < sizeof(qw_kv_block_i8)) {
        return -1;
    }
    if (pos < 0 || pos > kv->max_context || mtp_pos < 0 || mtp_pos > kv->max_context) return -1;
    int nl = kv->num_layers;
    if (nl <= 0 || nl > QW_KV_MAX_QSA_LAYERS) return -1;
    if (nl <= QW_KV_NUM_QSA_LAYERS) mtp_pos = 0;

    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        snap->valid = 0;
        return -1;
    }

    int kv_b[QW_KV_MAX_QSA_LAYERS];
    int pk_b[QW_KV_MAX_QSA_LAYERS];
    size_t kvo[QW_KV_MAX_QSA_LAYERS];
    size_t pqo[QW_KV_MAX_QSA_LAYERS];
    size_t pso[QW_KV_MAX_QSA_LAYERS];
    size_t need = kv_snapshot_layout(pos, mtp_pos, nl, kv_b, pk_b, kvo, pqo, pso, NULL);

    if (need == 0) {
        snap->pos = 0;
        snap->mtp_pos = 0;
        snap->num_layers = nl;
        snap->buf_used = 0;
        memset(snap->kv_blocks, 0, sizeof(snap->kv_blocks));
        memset(snap->pool_blocks, 0, sizeof(snap->pool_blocks));
        memset(snap->tail_buf, 0, sizeof(snap->tail_buf));
        memset(snap->kv_off, 0, sizeof(snap->kv_off));
        memset(snap->pkq_off, 0, sizeof(snap->pkq_off));
        memset(snap->pks_off, 0, sizeof(snap->pks_off));
        snap->valid = 1;
        return 0;
    }

    if (kv_snapshot_ensure_cap(snap, need) != 0) {
        snap->valid = 0;
        return -1;
    }

    memset(snap->tail_buf, 0, sizeof(snap->tail_buf));
    for (int l = 0; l < nl; l++) {
        if (tail_bufs[l] &&
            cudaMemcpyAsync(snap->tail_buf[l], tail_bufs[l], 4u * 128u * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            snap->valid = 0;
            return -1;
        }
    }

    size_t win_bytes = (stage_bytes < scratch_bytes) ? stage_bytes : scratch_bytes;
    size_t chunk_kv = win_bytes / sizeof(qw_kv_block_i8);
    size_t chunk_pk = (win_bytes > 512u) ? ((win_bytes - 512u) / (128u + sizeof(float))) : 0;
    if (chunk_kv < 1 || chunk_pk < 1) {
        (void)cudaStreamSynchronize(stream);
        snap->valid = 0;
        return -1;
    }

    int failed = 0;

    /* Fast overlapped path when has_host_tier == 1 and all layers' pooled_k fit in staging window:
     * queue all 11 layers' pooled_k gathers + async D2H, run 4-thread host_kv copy behind them, 1 sync! */
    size_t pk_stage_total = 0;
    size_t st_pkq_off[QW_KV_MAX_QSA_LAYERS] = {0};
    size_t st_pks_off[QW_KV_MAX_QSA_LAYERS] = {0};
    for (int l = 0; l < nl; l++) {
        if (pk_b[l] <= 0) continue;
        size_t qb = (size_t)pk_b[l] * 128u;
        size_t sb = (size_t)pk_b[l] * sizeof(float);
        st_pkq_off[l] = pk_stage_total;
        pk_stage_total += align256_kv(qb);
        st_pks_off[l] = pk_stage_total;
        pk_stage_total += align256_kv(sb);
    }
    int overlap_pk = (kv->has_host_tier && pk_stage_total > 0 && pk_stage_total <= win_bytes);

    if (overlap_pk) {
        for (int l = 0; !failed && l < nl; l++) {
            if (pk_b[l] <= 0) continue;
            size_t qb = (size_t)pk_b[l] * 128u;
            size_t sb = (size_t)pk_b[l] * sizeof(float);
            int8_t *dq = (int8_t *)((uint8_t *)scratch_dev + st_pkq_off[l]);
            float *ds = (float *)((uint8_t *)scratch_dev + st_pks_off[l]);
            if (qw_kv_paged_gather_pooled(
                    kv->pooled_k_q[l], kv->pooled_k_s[l], blk_table_dev,
                    0, pk_b[l], dq, ds, stream) != cudaSuccess ||
                cudaMemcpyAsync(pinned_stage + st_pkq_off[l], dq, qb, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaMemcpyAsync(pinned_stage + st_pks_off[l], ds, sb, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                failed = 1;
                break;
            }
        }
        /* Overlap single-barrier 4-thread CPU copy of all nl host_kv_host layers behind async GPU gather + D2H! */
        if (!failed && kv_save_host_layers_mt(snap->buf, kv->host_kv_host, blk_table_host, kv_b, kvo, nl) != 0) {
            failed = 1;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) failed = 1;
        if (!failed) {
            for (int l = 0; l < nl; l++) {
                if (pk_b[l] <= 0) continue;
                memcpy(snap->buf + pqo[l], pinned_stage + st_pkq_off[l], (size_t)pk_b[l] * 128u);
                memcpy(snap->buf + pso[l], pinned_stage + st_pks_off[l], (size_t)pk_b[l] * sizeof(float));
            }
        }
    } else {
        int use_dbuf = (kv->stage_ev[0] != NULL && kv->stage_ev[1] != NULL &&
                        align_down256_kv(win_bytes / 2u) >= sizeof(qw_kv_block_i8) &&
                        align_down256_kv(win_bytes / 2u) >= 1024u);
        size_t slot_bytes = use_dbuf ? align_down256_kv(win_bytes / 2u) : win_bytes;
        size_t db_chunk_kv = slot_bytes / sizeof(qw_kv_block_i8);
        size_t db_chunk_pk = (slot_bytes > 512u) ? ((slot_bytes - 512u) / (128u + sizeof(float))) : 0;
        uint8_t *st_buf[2] = { pinned_stage, use_dbuf ? (pinned_stage + slot_bytes) : pinned_stage };
        uint8_t *dv_buf[2] = { (uint8_t *)scratch_dev, use_dbuf ? ((uint8_t *)scratch_dev + slot_bytes) : (uint8_t *)scratch_dev };

        /* 1. Save KV blocks across all layers (1-barrier host pool or double-buffered D2H when !has_host_tier!). */
        if (kv->has_host_tier) {
            if (!failed && kv_save_host_layers_mt(snap->buf, kv->host_kv_host, blk_table_host, kv_b, kvo, nl) != 0) {
                failed = 1;
            }
        } else {
            int cur = 0;
            int pend_valid = 0;
            int pend_slot = 0;
            uint8_t *pend_dst = NULL;
            size_t pend_bytes = 0;
            for (int l = 0; !failed && l < nl; l++) {
                int done = 0;
                while (done < kv_b[l] && !failed) {
                    int n = kv_b[l] - done;
                    if ((size_t)n > db_chunk_kv) n = (int)db_chunk_kv;
                    size_t nb = (size_t)n * sizeof(qw_kv_block_i8);
                    uint8_t *dst_ptr = snap->buf + kvo[l] + (size_t)done * sizeof(qw_kv_block_i8);
                    if (use_dbuf) {
                        if (qw_kv_paged_gather_vram(
                                kv->vram_kv[l], kv->vram_slot[l], blk_table_dev,
                                done, n, (qw_kv_block_i8 *)dv_buf[cur], stream) != cudaSuccess ||
                            cudaMemcpyAsync(st_buf[cur], dv_buf[cur], nb, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaEventRecord(kv->stage_ev[cur], stream) != cudaSuccess) {
                            failed = 1;
                            break;
                        }
                        if (pend_valid) {
                            if (cudaEventSynchronize(kv->stage_ev[pend_slot]) != cudaSuccess) {
                                failed = 1;
                                break;
                            }
                            kv_par_memcpy(pend_dst, st_buf[pend_slot], pend_bytes);
                        }
                        pend_valid = 1;
                        pend_slot = cur;
                        pend_dst = dst_ptr;
                        pend_bytes = nb;
                        cur ^= 1;
                    } else {
                        if (qw_kv_paged_gather_vram(
                                kv->vram_kv[l], kv->vram_slot[l], blk_table_dev,
                                done, n, (qw_kv_block_i8 *)dv_buf[0], stream) != cudaSuccess ||
                            cudaMemcpyAsync(st_buf[0], dv_buf[0], nb, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaStreamSynchronize(stream) != cudaSuccess) {
                            failed = 1;
                            break;
                        }
                        kv_par_memcpy(dst_ptr, st_buf[0], nb);
                    }
                    done += n;
                }
            }
            if (!failed && pend_valid) {
                if (cudaEventSynchronize(kv->stage_ev[pend_slot]) != cudaSuccess) {
                    failed = 1;
                } else {
                    kv_par_memcpy(pend_dst, st_buf[pend_slot], pend_bytes);
                }
            }
        }

        /* 2. Save pooled indexer keys across all layers (double-buffered gather + D2H). */
        {
            int cur = 0;
            int pend_valid = 0;
            int pend_slot = 0;
            uint8_t *pend_q_dst = NULL;
            uint8_t *pend_s_dst = NULL;
            size_t pend_qb = 0;
            size_t pend_s_off = 0;
            size_t pend_sb = 0;
            for (int l = 0; !failed && l < nl; l++) {
                int done = 0;
                while (done < pk_b[l] && !failed) {
                    int n = pk_b[l] - done;
                    if ((size_t)n > db_chunk_pk) n = (int)db_chunk_pk;
                    size_t qb = (size_t)n * 128u;
                    size_t s_off = align256_kv(qb);
                    size_t sb = (size_t)n * sizeof(float);
                    int8_t *dq = (int8_t *)dv_buf[cur];
                    float *ds = (float *)(dv_buf[cur] + s_off);
                    uint8_t *q_dst = snap->buf + pqo[l] + (size_t)done * 128u;
                    uint8_t *s_dst = snap->buf + pso[l] + (size_t)done * sizeof(float);
                    if (use_dbuf) {
                        if (qw_kv_paged_gather_pooled(
                                kv->pooled_k_q[l], kv->pooled_k_s[l], blk_table_dev,
                                done, n, dq, ds, stream) != cudaSuccess ||
                            cudaMemcpyAsync(st_buf[cur], dq, qb, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaMemcpyAsync(st_buf[cur] + s_off, ds, sb, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaEventRecord(kv->stage_ev[cur], stream) != cudaSuccess) {
                            failed = 1;
                            break;
                        }
                        if (pend_valid) {
                            if (cudaEventSynchronize(kv->stage_ev[pend_slot]) != cudaSuccess) {
                                failed = 1;
                                break;
                            }
                            memcpy(pend_q_dst, st_buf[pend_slot], pend_qb);
                            memcpy(pend_s_dst, st_buf[pend_slot] + pend_s_off, pend_sb);
                        }
                        pend_valid = 1;
                        pend_slot = cur;
                        pend_q_dst = q_dst;
                        pend_s_dst = s_dst;
                        pend_qb = qb;
                        pend_s_off = s_off;
                        pend_sb = sb;
                        cur ^= 1;
                    } else {
                        if (qw_kv_paged_gather_pooled(
                                kv->pooled_k_q[l], kv->pooled_k_s[l], blk_table_dev,
                                done, n, dq, ds, stream) != cudaSuccess ||
                            cudaMemcpyAsync(st_buf[0], dq, qb, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaMemcpyAsync(st_buf[0] + s_off, ds, sb, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaStreamSynchronize(stream) != cudaSuccess) {
                            failed = 1;
                            break;
                        }
                        memcpy(q_dst, st_buf[0], qb);
                        memcpy(s_dst, st_buf[0] + s_off, sb);
                    }
                    done += n;
                }
            }
            if (!failed && pend_valid) {
                if (cudaEventSynchronize(kv->stage_ev[pend_slot]) != cudaSuccess) {
                    failed = 1;
                } else {
                    memcpy(pend_q_dst, st_buf[pend_slot], pend_qb);
                    memcpy(pend_s_dst, st_buf[pend_slot] + pend_s_off, pend_sb);
                }
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) failed = 1;
    }
    if (failed) {
        snap->valid = 0;
        return -1;
    }

    snap->pos = pos;
    snap->mtp_pos = mtp_pos;
    snap->num_layers = nl;
    snap->buf_used = need;
    memcpy(snap->kv_blocks, kv_b, sizeof(kv_b));
    memcpy(snap->pool_blocks, pk_b, sizeof(pk_b));
    memcpy(snap->kv_off, kvo, sizeof(kvo));
    memcpy(snap->pkq_off, pqo, sizeof(pqo));
    memcpy(snap->pks_off, pso, sizeof(pso));
    snap->valid = 1;
    return 0;
}

int qw_kv_snapshot_restore_paged(
    qw_kv_tiered *kv,
    const qw_kv_snapshot *snap,
    int max_pos,
    int max_mtp_pos,
    int seq_id,
    int prefer_identity,
    const int32_t *pinned_blks,
    int n_pinned,
    uint16_t *const tail_bufs_dst[QW_KV_MAX_QSA_LAYERS],
    uint8_t *pinned_stage,
    size_t stage_bytes,
    void *scratch_dev,
    size_t scratch_bytes,
    cudaStream_t stream
) {
    if (!kv || !snap || !snap->valid || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH ||
        !tail_bufs_dst || !pinned_stage || stage_bytes < sizeof(qw_kv_block_i8) ||
        !scratch_dev || scratch_bytes < sizeof(qw_kv_block_i8)) {
        return -1;
    }
    int nl = kv->num_layers;
    if (nl <= 0 || nl > QW_KV_MAX_QSA_LAYERS || snap->num_layers != nl) return -1;

    int eff_pos = (max_pos < snap->pos) ? max_pos : snap->pos;
    int eff_mtp = (nl > QW_KV_NUM_QSA_LAYERS)
        ? ((max_mtp_pos < snap->mtp_pos) ? max_mtp_pos : snap->mtp_pos) : 0;
    if (eff_pos < 0) eff_pos = 0;
    if (eff_mtp < 0) eff_mtp = 0;
    if (eff_pos > kv->max_context || eff_mtp > kv->max_context) return -1;

    if (eff_pos == 0 && eff_mtp == 0) {
        for (int l = 0; l < nl; l++) {
            if (tail_bufs_dst[l] &&
                cudaMemsetAsync(tail_bufs_dst[l], 0, 4u * 128u * sizeof(uint16_t), stream) != cudaSuccess) {
                return -1;
            }
        }
        return (cudaStreamSynchronize(stream) == cudaSuccess) ? 0 : -1;
    }
    if (!snap->buf) return -1;

    int n_kv_trunk = (eff_pos > 0) ? ((eff_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
    int n_kv_mtp = (nl > QW_KV_NUM_QSA_LAYERS && eff_mtp > 0)
        ? ((eff_mtp + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
    int n_kv_alloc = (n_kv_trunk > n_kv_mtp) ? n_kv_trunk : n_kv_mtp;
    if (n_kv_alloc > kv->max_blocks) return -1;

    /* Allocate fresh physical blocks & set vram_slot[0..nl-1] + upload blk_table[seq_id]. */
    if (qw_kv_paged_ensure_range(kv, seq_id, 0, n_kv_alloc, prefer_identity,
                                 pinned_blks, n_pinned, stream) != 0) {
        return -1;
    }

    size_t win_bytes = (stage_bytes < scratch_bytes) ? stage_bytes : scratch_bytes;
    int use_dbuf = (kv->stage_ev[0] != NULL && kv->stage_ev[1] != NULL &&
                    align_down256_kv(win_bytes / 2u) >= sizeof(qw_kv_block_i8) &&
                    align_down256_kv(win_bytes / 2u) >= 1024u);
    size_t slot_bytes = use_dbuf ? align_down256_kv(win_bytes / 2u) : win_bytes;
    size_t chunk_kv = slot_bytes / sizeof(qw_kv_block_i8);
    size_t chunk_pk = (slot_bytes > 512u) ? ((slot_bytes - 512u) / (128u + sizeof(float))) : 0;
    if (chunk_kv < 1 || chunk_pk < 1) {
        qw_kv_paged_free_seq_blocks(kv, seq_id, n_kv_alloc);
        return -1;
    }

    uint8_t *st_buf[2] = { pinned_stage, use_dbuf ? (pinned_stage + slot_bytes) : pinned_stage };
    uint8_t *dv_buf[2] = { (uint8_t *)scratch_dev, use_dbuf ? ((uint8_t *)scratch_dev + slot_bytes) : (uint8_t *)scratch_dev };
    int in_flight[2] = {0, 0};
    int cur = 0;

    const int32_t *bt_host = kv->blk_tables_host[seq_id];
    const int32_t *bt_dev = kv->blk_tables_dev[seq_id];
    int failed = 0;

    for (int l = 0; !failed && l < nl; l++) {
        if (tail_bufs_dst[l] &&
            cudaMemcpyAsync(tail_bufs_dst[l], snap->tail_buf[l], 4u * 128u * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            failed = 1;
            break;
        }
    }

    /* Precompute direct contiguous (pb -> hot_slot) runs when has_host_tier == 1 (eliminates 2nd CPU copy!). */
    kv_hot_run runs_trunk[KV_MAX_DIRECT_RUNS];
    kv_hot_run runs_mtp[KV_MAX_DIRECT_RUNS];
    int n_runs_trunk = -1;
    int n_runs_mtp = -1;
    int runs_trunk_nkv = 0;
    int runs_mtp_nkv = 0;
    if (kv->has_host_tier) {
        int eff_t = (n_kv_trunk <= snap->kv_blocks[0]) ? n_kv_trunk : snap->kv_blocks[0];
        if (eff_t > 0) {
            n_runs_trunk = kv_build_hot_runs(kv, bt_host, eff_t, runs_trunk);
            runs_trunk_nkv = eff_t;
        }
        if (nl > QW_KV_NUM_QSA_LAYERS) {
            int eff_m = (n_kv_mtp <= snap->kv_blocks[QW_KV_NUM_QSA_LAYERS])
                ? n_kv_mtp : snap->kv_blocks[QW_KV_NUM_QSA_LAYERS];
            if (eff_m == eff_t && n_runs_trunk >= 0) {
                memcpy(runs_mtp, runs_trunk, (size_t)n_runs_trunk * sizeof(kv_hot_run));
                n_runs_mtp = n_runs_trunk;
                runs_mtp_nkv = eff_m;
            } else if (eff_m > 0) {
                n_runs_mtp = kv_build_hot_runs(kv, bt_host, eff_m, runs_mtp);
                runs_mtp_nkv = eff_m;
            }
        }
    }

    /* 1. Pipeline pooled indexer keys across all layers using double-buffered pinned+device staging (0 stream syncs!). */
    for (int l = 0; !failed && l < nl; l++) {
        int l_pos = (l < QW_KV_NUM_QSA_LAYERS) ? eff_pos : eff_mtp;
        int n_pk = (l_pos > 0) ? (l_pos / QW_KV_BLOCK_TOKENS) : 0;
        if (n_pk > snap->pool_blocks[l]) n_pk = snap->pool_blocks[l];
        int done = 0;
        while (done < n_pk && !failed) {
            int n = n_pk - done;
            if ((size_t)n > chunk_pk) n = (int)chunk_pk;
            size_t qb = (size_t)n * 128u;
            size_t s_off = align256_kv(qb);
            size_t sb = (size_t)n * sizeof(float);
            if (in_flight[cur]) {
                cudaError_t werr = use_dbuf
                    ? cudaEventSynchronize(kv->stage_ev[cur])
                    : cudaStreamSynchronize(stream);
                if (werr != cudaSuccess) { failed = 1; break; }
                in_flight[cur] = 0;
            }
            memcpy(st_buf[cur], snap->buf + snap->pkq_off[l] + (size_t)done * 128u, qb);
            memcpy(st_buf[cur] + s_off, snap->buf + snap->pks_off[l] + (size_t)done * sizeof(float), sb);
            int8_t *dq = (int8_t *)dv_buf[cur];
            float *ds = (float *)(dv_buf[cur] + s_off);
            if (cudaMemcpyAsync(dv_buf[cur], st_buf[cur], s_off + sb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                qw_kv_paged_scatter_pooled(
                    dq, ds, bt_dev, done, n,
                    kv->pooled_k_q[l], kv->pooled_k_s[l], stream) != cudaSuccess) {
                failed = 1;
                break;
            }
            if (use_dbuf && cudaEventRecord(kv->stage_ev[cur], stream) != cudaSuccess) {
                failed = 1;
                break;
            }
            in_flight[cur] = 1;
            if (use_dbuf) cur ^= 1;
            done += n;
        }
    }

    /* 2. Restore KV blocks across all layers (direct H2D from pinned host_kv_host[l] or double-buffered scatter; 0 syncs!). */
    for (int l = 0; !failed && l < nl; l++) {
        int n_kv = (l < QW_KV_NUM_QSA_LAYERS) ? n_kv_trunk : n_kv_mtp;
        if (n_kv > snap->kv_blocks[l]) n_kv = snap->kv_blocks[l];
        if (n_kv <= 0) continue;

        if (kv->has_host_tier) {
            if (!kv->host_kv_host[l]) {
                failed = 1;
                break;
            }
            /* Populate pinned host_kv_host[l] with persistent 4-thread pool (overlaps with GPU DMA of layer l-1!). */
            kv_paged_host_copy_mt(snap->buf + snap->kv_off[l], kv->host_kv_host[l], bt_host, n_kv, 0);

            int n_runs = (l < QW_KV_NUM_QSA_LAYERS)
                ? ((n_kv == runs_trunk_nkv) ? n_runs_trunk : -1)
                : ((n_kv == runs_mtp_nkv) ? n_runs_mtp : -1);
            const kv_hot_run *runs = (l < QW_KV_NUM_QSA_LAYERS) ? runs_trunk : runs_mtp;
            if (n_runs >= 0) {
                for (int r = 0; r < n_runs; r++) {
                    if (cudaMemcpyAsync(
                            kv->vram_kv[l] + runs[r].slot_start,
                            kv->host_kv_host[l] + runs[r].pb_start,
                            (size_t)runs[r].len * sizeof(qw_kv_block_i8),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        failed = 1;
                        break;
                    }
                }
                continue;
            }
        }

        /* Fragmented hot blocks or !has_host_tier: double-buffered async H2D + scatter_vram (0 stream syncs!). */
        int done = 0;
        while (done < n_kv && !failed) {
            int n = n_kv - done;
            if ((size_t)n > chunk_kv) n = (int)chunk_kv;
            int any_hot = !kv->has_host_tier;
            if (!any_hot) {
                for (int k = 0; k < n; k++) {
                    int32_t pb = bt_host[done + k];
                    if (pb >= 0 && pb < kv->max_blocks && kv->phys_to_hot[pb] >= 0) {
                        any_hot = 1;
                        break;
                    }
                }
            }
            if (any_hot) {
                size_t nb = (size_t)n * sizeof(qw_kv_block_i8);
                if (in_flight[cur]) {
                    cudaError_t werr = use_dbuf
                        ? cudaEventSynchronize(kv->stage_ev[cur])
                        : cudaStreamSynchronize(stream);
                    if (werr != cudaSuccess) { failed = 1; break; }
                    in_flight[cur] = 0;
                }
                kv_par_memcpy(st_buf[cur],
                              snap->buf + snap->kv_off[l] + (size_t)done * sizeof(qw_kv_block_i8),
                              nb);
                if (cudaMemcpyAsync(dv_buf[cur], st_buf[cur], nb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    qw_kv_paged_scatter_vram(
                        (const qw_kv_block_i8 *)dv_buf[cur], kv->vram_slot[l], bt_dev,
                        done, n, kv->vram_kv[l], stream) != cudaSuccess) {
                    failed = 1;
                    break;
                }
                if (use_dbuf && cudaEventRecord(kv->stage_ev[cur], stream) != cudaSuccess) {
                    failed = 1;
                    break;
                }
                in_flight[cur] = 1;
                if (use_dbuf) cur ^= 1;
            }
            done += n;
        }
    }

    /* Single final stream synchronization at end of restore! */
    if (cudaStreamSynchronize(stream) != cudaSuccess) failed = 1;
    if (failed) {
        qw_kv_paged_free_seq_blocks(kv, seq_id, n_kv_alloc);
        return -1;
    }
    return 0;
}
