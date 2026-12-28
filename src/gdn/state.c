#define _DEFAULT_SOURCE
#include "gdn_internal.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define SNAP_HUGE_ALIGN ((size_t)2u << 20)
#define SNAP_COPY_THREADS 4

static const size_t PLE_CONV_BYTES = 8192u * 9u * sizeof(uint16_t);
static const size_t GDN_STATE_BYTES = 32u * 128u * 128u * sizeof(float);
static const size_t GDN_CONV_BYTES = 8192u * 3u * sizeof(uint16_t);
static const size_t QSA_TAIL_BYTES = 4u * 128u * sizeof(uint16_t);

size_t qw_snapshot_blob_bytes(void) {
    return PLE_CONV_BYTES
        + (size_t)QW_GDN_LAYERS * GDN_STATE_BYTES
        + (size_t)QW_GDN_LAYERS * GDN_CONV_BYTES
        + (size_t)QW_QSA_LAYERS * QSA_TAIL_BYTES;
}

QW_GDN_INT_HIDDEN size_t qw_gdn_int_blob_map_bytes(void) {
    size_t n = qw_snapshot_blob_bytes();
    return (n + SNAP_HUGE_ALIGN - 1u) & ~(SNAP_HUGE_ALIGN - 1u);
}

QW_GDN_INT_HIDDEN uint8_t *qw_gdn_int_blob_alloc_standalone(void) {
    size_t bytes = qw_gdn_int_blob_map_bytes();
    void *m = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return NULL;
#ifdef MADV_HUGEPAGE
    (void)madvise(m, bytes, MADV_HUGEPAGE);
#endif
    return (uint8_t *)m;
}

QW_GDN_INT_HIDDEN void qw_gdn_int_blob_unmap(uint8_t *blob) {
    if (blob) munmap(blob, qw_gdn_int_blob_map_bytes());
}

typedef struct {
    pthread_mutex_t caller_mu;
    pthread_mutex_t mu;
    pthread_cond_t cv_go;
    pthread_cond_t cv_done;
    pthread_t th[SNAP_COPY_THREADS];
    int started[SNAP_COPY_THREADS];
    int n_workers;
    int initialized;
    int stopped;
    uint64_t gen;
    int done_cnt;
    qw_host_par_fn job_fn;
    void *job_ctx;
} host_par_pool;

typedef struct {
    host_par_pool *pool;
    int tid;
} host_par_arg;

static host_par_pool g_host_pool = {
    .caller_mu = PTHREAD_MUTEX_INITIALIZER,
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_go = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
    .n_workers = 1,
    .initialized = 0,
    .stopped = 0,
    .gen = 0,
    .done_cnt = 0,
    .job_fn = NULL,
    .job_ctx = NULL,
};
static host_par_arg g_host_pool_args[SNAP_COPY_THREADS];

static void *host_pool_worker(void *arg) {
    host_par_arg *a = (host_par_arg *)arg;
    host_par_pool *p = a->pool;
    int tid = a->tid;
    uint64_t seen_gen = 0u;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stopped && p->gen == seen_gen) {
            pthread_cond_wait(&p->cv_go, &p->mu);
        }
        if (p->stopped) {
            pthread_mutex_unlock(&p->mu);
            return NULL;
        }
        seen_gen = p->gen;
        qw_host_par_fn fn = p->job_fn;
        void *ctx = p->job_ctx;
        int nw = p->n_workers;
        pthread_mutex_unlock(&p->mu);

        if (fn && tid < nw) {
            fn(tid, nw, ctx);
        }

        pthread_mutex_lock(&p->mu);
        p->done_cnt++;
        if (p->done_cnt >= nw - 1) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
}

static void host_pool_atexit(void) {
    pthread_mutex_lock(&g_host_pool.caller_mu);
    if (!g_host_pool.initialized || g_host_pool.stopped) {
        g_host_pool.stopped = 1;
        pthread_mutex_unlock(&g_host_pool.caller_mu);
        return;
    }
    pthread_mutex_lock(&g_host_pool.mu);
    g_host_pool.stopped = 1;
    pthread_cond_broadcast(&g_host_pool.cv_go);
    pthread_mutex_unlock(&g_host_pool.mu);

    for (int i = 1; i < SNAP_COPY_THREADS; i++) {
        if (g_host_pool.started[i]) {
            pthread_join(g_host_pool.th[i], NULL);
            g_host_pool.started[i] = 0;
        }
    }
    g_host_pool.n_workers = 1;
    pthread_mutex_unlock(&g_host_pool.caller_mu);
}

static void host_pool_ensure_init_locked(void) {
    if (g_host_pool.initialized || g_host_pool.stopped) return;
    g_host_pool.n_workers = 1;
    for (int i = 1; i < SNAP_COPY_THREADS; i++) {
        g_host_pool_args[i].pool = &g_host_pool;
        g_host_pool_args[i].tid = g_host_pool.n_workers;
        if (pthread_create(&g_host_pool.th[i], NULL, host_pool_worker, &g_host_pool_args[i]) == 0) {
            g_host_pool.started[i] = 1;
            g_host_pool.n_workers++;
        }
    }
    g_host_pool.initialized = 1;
    atexit(host_pool_atexit);
}

void qw_host_par_run(qw_host_par_fn fn, void *ctx) {
    if (!fn) return;
    pthread_mutex_lock(&g_host_pool.caller_mu);
    host_pool_ensure_init_locked();
    if (g_host_pool.stopped || g_host_pool.n_workers <= 1) {
        pthread_mutex_unlock(&g_host_pool.caller_mu);
        fn(0, 1, ctx);
        return;
    }
    int nw = g_host_pool.n_workers;
    pthread_mutex_lock(&g_host_pool.mu);
    g_host_pool.job_fn = fn;
    g_host_pool.job_ctx = ctx;
    g_host_pool.done_cnt = 0;
    g_host_pool.gen++;
    pthread_cond_broadcast(&g_host_pool.cv_go);
    pthread_mutex_unlock(&g_host_pool.mu);

    fn(0, nw, ctx);

    pthread_mutex_lock(&g_host_pool.mu);
    while (g_host_pool.done_cnt < nw - 1) {
        pthread_cond_wait(&g_host_pool.cv_done, &g_host_pool.mu);
    }
    pthread_mutex_unlock(&g_host_pool.mu);
    pthread_mutex_unlock(&g_host_pool.caller_mu);
}

typedef struct {
    uint8_t *dst;
    const uint8_t *src;
    size_t n;
} host_par_memcpy_ctx;

static void host_par_memcpy_worker(int tid, int n_threads, void *arg) {
    const host_par_memcpy_ctx *c = (const host_par_memcpy_ctx *)arg;
    size_t part = (c->n + (size_t)n_threads - 1u) / (size_t)n_threads;
    part = (part + 4095u) & ~(size_t)4095u;
    size_t start = (size_t)tid * part;
    if (start >= c->n) return;
    size_t len = c->n - start;
    if (len > part) len = part;
    memcpy(c->dst + start, c->src + start, len);
}

/* Multi-threaded memcpy backed by the persistent 4-thread pool (zero per-call pthread_create). */
void qw_host_par_memcpy(uint8_t *dst, const uint8_t *src, size_t n) {
    if (n == 0) return;
    if (n < (256u << 10)) {
        memcpy(dst, src, n);
        return;
    }
    host_par_memcpy_ctx ctx = {dst, src, n};
    qw_host_par_run(host_par_memcpy_worker, &ctx);
}

static void par_memcpy(uint8_t *dst, const uint8_t *src, size_t n) {
    qw_host_par_memcpy(dst, src, n);
}

QW_GDN_INT_HIDDEN int qw_gdn_int_copy_state_d2h(
    uint8_t *blob,
    uint8_t *stage,
    cudaEvent_t *ev_in,
    uint16_t *h_final_hidden,
    const uint16_t *d_final_hidden,
    uint16_t *h_mtp_last_res,
    const uint16_t *d_mtp_last_res,
    uint16_t *h_mtp_tail,
    const uint16_t *d_mtp_tail,
    int32_t *h_tail_pos3d,
    const int32_t *d_tail_pos3d,
    const uint16_t *d_ple_conv,
    float *const d_gdn_states[QW_GDN_LAYERS],
    uint16_t *const d_gdn_convs[QW_GDN_LAYERS],
    uint16_t *const d_qsa_tails[QW_QSA_LAYERS],
    cudaStream_t stream
) {
    size_t off = 0;
    int failed = 0;
    uint8_t *dst = stage ? stage : blob;

    cudaEvent_t local_ev[4] = {NULL, NULL, NULL, NULL};
    cudaEvent_t *ev = NULL;
    int created_local = 0;
    if (stage != NULL) {
        if (ev_in && ev_in[0] && ev_in[1] && ev_in[2] && ev_in[3]) {
            ev = ev_in;
        } else {
            int ev_ok = 1;
            for (int w = 0; w < 4; w++) {
                if (cudaEventCreateWithFlags(&local_ev[w], cudaEventDisableTiming) != cudaSuccess) {
                    (void)cudaGetLastError();
                    ev_ok = 0;
                    break;
                }
            }
            if (ev_ok) {
                ev = local_ev;
                created_local = 1;
            } else {
                for (int w = 0; w < 4; w++) {
                    if (local_ev[w]) { cudaEventDestroy(local_ev[w]); local_ev[w] = NULL; }
                }
            }
        }
    }

    if (d_final_hidden != NULL && h_final_hidden != NULL) {
        if (cudaMemcpyAsync(h_final_hidden, d_final_hidden, 2048u * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            failed = 1;
        }
    }
    if (!failed && d_mtp_last_res != NULL && h_mtp_last_res != NULL) {
        if (cudaMemcpyAsync(h_mtp_last_res, d_mtp_last_res, 8192u * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            failed = 1;
        }
    }
    if (!failed && d_mtp_tail != NULL && h_mtp_tail != NULL) {
        if (cudaMemcpyAsync(h_mtp_tail, d_mtp_tail, QSA_TAIL_BYTES,
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            failed = 1;
        }
    }
    if (!failed && d_tail_pos3d != NULL && h_tail_pos3d != NULL) {
        if (cudaMemcpyAsync(h_tail_pos3d, d_tail_pos3d, (size_t)(QW_QSA_LAYERS + 1) * 3u * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            failed = 1;
        }
    }

    if (stage != NULL && ev != NULL && !failed) {
        /* 4-wave pipelined D2H: enqueue ~16 MiB waves into pinned stage and overlap 4-thread CPU
         * par_memcpy(blob, stage) for wave w behind PCIe D2H DMA of waves w+1..3 (0 extra RAM!). */
        static const int wave_end[4] = {8, 16, 24, QW_GDN_LAYERS};
        size_t w_off[4] = {0, 0, 0, 0};
        size_t w_len[4] = {0, 0, 0, 0};

        int g_idx = 0;
        for (int w = 0; !failed && w < 4; w++) {
            w_off[w] = off;
            if (w == 0) {
                if (cudaMemcpyAsync(dst + off, d_ple_conv, PLE_CONV_BYTES,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    failed = 1;
                    break;
                }
                off += PLE_CONV_BYTES;
            }
            for (; !failed && g_idx < wave_end[w]; g_idx++) {
                if (cudaMemcpyAsync(dst + off, d_gdn_states[g_idx], GDN_STATE_BYTES,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    failed = 1;
                    break;
                }
                off += GDN_STATE_BYTES;
            }
            if (!failed && w == 3) {
                for (int i = 0; !failed && i < QW_GDN_LAYERS; i++) {
                    if (cudaMemcpyAsync(dst + off, d_gdn_convs[i], GDN_CONV_BYTES,
                                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                        failed = 1;
                        break;
                    }
                    off += GDN_CONV_BYTES;
                }
                for (int i = 0; !failed && i < QW_QSA_LAYERS; i++) {
                    if (cudaMemcpyAsync(dst + off, d_qsa_tails[i], QSA_TAIL_BYTES,
                                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                        failed = 1;
                        break;
                    }
                    off += QSA_TAIL_BYTES;
                }
            }
            w_len[w] = off - w_off[w];
            if (!failed && cudaEventRecord(ev[w], stream) != cudaSuccess) {
                failed = 1;
                break;
            }
        }
        for (int w = 0; !failed && w < 4; w++) {
            if (cudaEventSynchronize(ev[w]) != cudaSuccess) {
                failed = 1;
                break;
            }
            par_memcpy(blob + w_off[w], stage + w_off[w], w_len[w]);
        }
        /* Always drain stream before returning or destroying local events. */
        cudaError_t sync_err = cudaStreamSynchronize(stream);
        if (created_local) {
            for (int w = 0; w < 4; w++) cudaEventDestroy(local_ev[w]);
        }
        return (!failed && sync_err == cudaSuccess) ? 0 : -1;
    }

    if (!failed && cudaMemcpyAsync(dst + off, d_ple_conv, PLE_CONV_BYTES, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        failed = 1;
    }
    off += PLE_CONV_BYTES;
    for (int i = 0; !failed && i < QW_GDN_LAYERS; i++) {
        if (cudaMemcpyAsync(dst + off, d_gdn_states[i], GDN_STATE_BYTES, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            failed = 1;
        }
        off += GDN_STATE_BYTES;
    }
    for (int i = 0; !failed && i < QW_GDN_LAYERS; i++) {
        if (cudaMemcpyAsync(dst + off, d_gdn_convs[i], GDN_CONV_BYTES, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            failed = 1;
        }
        off += GDN_CONV_BYTES;
    }
    for (int i = 0; !failed && i < QW_QSA_LAYERS; i++) {
        if (cudaMemcpyAsync(dst + off, d_qsa_tails[i], QSA_TAIL_BYTES, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            failed = 1;
        }
        off += QSA_TAIL_BYTES;
    }
    /* Always drain stream before returning so caller may safely free/reuse host buffers on error. */
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    if (created_local) {
        for (int w = 0; w < 4; w++) cudaEventDestroy(local_ev[w]);
    }
    if (failed || sync_err != cudaSuccess) return -1;
    if (stage) par_memcpy(blob, stage, qw_snapshot_blob_bytes());
    return 0;
}

QW_GDN_INT_HIDDEN int qw_gdn_int_copy_state_h2d(
    const uint8_t *blob,
    uint8_t *stage,
    const uint16_t *h_final_hidden,
    uint16_t *d_final_hidden,
    const uint16_t *h_mtp_last_res,
    uint16_t *d_mtp_last_res,
    const uint16_t *h_mtp_tail,
    uint16_t *d_mtp_tail,
    const int32_t *h_tail_pos3d,
    int32_t *d_tail_pos3d,
    uint16_t *d_ple_conv,
    float *const d_gdn_states[QW_GDN_LAYERS],
    uint16_t *const d_gdn_convs[QW_GDN_LAYERS],
    uint16_t *const d_qsa_tails[QW_QSA_LAYERS],
    cudaStream_t stream
) {
    size_t off = 0;
    int failed = 0;

    if (d_final_hidden != NULL && h_final_hidden != NULL) {
        if (cudaMemcpyAsync(d_final_hidden, h_final_hidden, 2048u * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            failed = 1;
        }
    }
    if (!failed && d_mtp_last_res != NULL && h_mtp_last_res != NULL) {
        if (cudaMemcpyAsync(d_mtp_last_res, h_mtp_last_res, 8192u * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            failed = 1;
        }
    }
    if (!failed && d_mtp_tail != NULL && h_mtp_tail != NULL) {
        if (cudaMemcpyAsync(d_mtp_tail, h_mtp_tail, QSA_TAIL_BYTES,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            failed = 1;
        }
    }
    if (!failed && d_tail_pos3d != NULL && h_tail_pos3d != NULL) {
        if (cudaMemcpyAsync(d_tail_pos3d, h_tail_pos3d, (size_t)(QW_QSA_LAYERS + 1) * 3u * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            failed = 1;
        }
    }

    if (stage != NULL) {
        /* Pipeline disjoint waves of host blob->stage copy behind async PCIe H2D DMA (0 extra RAM, 1 final sync). */
        if (!failed) {
            memcpy(stage + off, blob + off, PLE_CONV_BYTES);
            if (cudaMemcpyAsync(d_ple_conv, stage + off, PLE_CONV_BYTES, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                failed = 1;
            }
            off += PLE_CONV_BYTES;
        }
        const int wave_layers = 8;
        for (int w = 0; !failed && w < QW_GDN_LAYERS; w += wave_layers) {
            int w_end = w + wave_layers;
            if (w_end > QW_GDN_LAYERS) w_end = QW_GDN_LAYERS;
            size_t wave_bytes = (size_t)(w_end - w) * GDN_STATE_BYTES;
            par_memcpy(stage + off, blob + off, wave_bytes);
            for (int i = w; !failed && i < w_end; i++) {
                if (cudaMemcpyAsync(d_gdn_states[i], stage + off, GDN_STATE_BYTES, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    failed = 1;
                }
                off += GDN_STATE_BYTES;
            }
        }
        if (!failed) {
            size_t tail_bytes = (size_t)QW_GDN_LAYERS * GDN_CONV_BYTES + (size_t)QW_QSA_LAYERS * QSA_TAIL_BYTES;
            par_memcpy(stage + off, blob + off, tail_bytes);
            for (int i = 0; !failed && i < QW_GDN_LAYERS; i++) {
                if (cudaMemcpyAsync(d_gdn_convs[i], stage + off, GDN_CONV_BYTES, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    failed = 1;
                }
                off += GDN_CONV_BYTES;
            }
            for (int i = 0; !failed && i < QW_QSA_LAYERS; i++) {
                if (cudaMemcpyAsync(d_qsa_tails[i], stage + off, QSA_TAIL_BYTES, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    failed = 1;
                }
                off += QSA_TAIL_BYTES;
            }
        }
    } else {
        const uint8_t *src = blob;
        if (!failed && cudaMemcpyAsync(d_ple_conv, src + off, PLE_CONV_BYTES, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            failed = 1;
        }
        off += PLE_CONV_BYTES;
        for (int i = 0; !failed && i < QW_GDN_LAYERS; i++) {
            if (cudaMemcpyAsync(d_gdn_states[i], src + off, GDN_STATE_BYTES, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                failed = 1;
            }
            off += GDN_STATE_BYTES;
        }
        for (int i = 0; !failed && i < QW_GDN_LAYERS; i++) {
            if (cudaMemcpyAsync(d_gdn_convs[i], src + off, GDN_CONV_BYTES, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                failed = 1;
            }
            off += GDN_CONV_BYTES;
        }
        for (int i = 0; !failed && i < QW_QSA_LAYERS; i++) {
            if (cudaMemcpyAsync(d_qsa_tails[i], src + off, QSA_TAIL_BYTES, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                failed = 1;
            }
            off += QSA_TAIL_BYTES;
        }
    }
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    return (!failed && sync_err == cudaSuccess) ? 0 : -1;
}

size_t qw_snapshot_item_ram_bytes(const qw_snapshot *snap) {
    if (!snap || !snap->blob) return 0;
    return qw_gdn_int_blob_map_bytes();
}

void qw_snapshot_item_clear(qw_snapshot *snap, int release_mem) {
    if (!snap) return;
    uint8_t *blob = snap->blob;
    memset(snap, 0, sizeof(*snap));
    if (release_mem) {
        qw_gdn_int_blob_unmap(blob);
    } else {
        snap->blob = blob;
    }
}

void qw_snapshot_item_free(qw_snapshot *snap) {
    qw_snapshot_item_clear(snap, 1);
}

int qw_snapshot_item_clone(qw_snapshot *dst, const qw_snapshot *src) {
    if (!dst || !src || !src->blob || src->pos <= 0) return -1;
    if (dst == src) return 0;
    uint8_t *blob = dst->blob;
    if (!blob) {
        blob = qw_gdn_int_blob_alloc_standalone();
        if (!blob) return -1;
    }
    par_memcpy(blob, src->blob, qw_snapshot_blob_bytes());
    *dst = *src;
    dst->blob = blob;
    return 0;
}

int qw_snapshot_item_save_mrope(
    qw_snapshot *dst,
    uint8_t *stage,
    int pos,
    int rope_delta,
    const int32_t *d_qsa_tail_pos3d,
    const qw_ple_state *ple_host,
    const uint16_t *d_final_hidden,
    const uint16_t *d_mtp_last_res,
    const uint16_t *d_mtp_tail,
    const uint16_t *d_ple_conv,
    float *const d_gdn_states[QW_GDN_LAYERS],
    uint16_t *const d_gdn_convs[QW_GDN_LAYERS],
    uint16_t *const d_qsa_tails[QW_QSA_LAYERS],
    cudaStream_t stream
) {
    if (!dst || !ple_host || pos <= 0) return -1;
    uint8_t *blob = dst->blob;
    if (!blob) {
        blob = qw_gdn_int_blob_alloc_standalone();
        if (!blob) {
            fprintf(stderr, "qw_snapshot_item_save: blob mmap(%zu) failed\n", qw_gdn_int_blob_map_bytes());
            return -1;
        }
        dst->blob = blob;
    }

    uint16_t tmp_fh[2048];
    uint16_t tmp_mtp_res[8192];
    uint16_t tmp_mtp_tail[4 * 128];
    int32_t tmp_tail_pos3d[QW_QSA_LAYERS + 1][3];
    int save_mtp = (d_mtp_last_res != NULL && d_mtp_tail != NULL);
    int save_tp3 = (d_qsa_tail_pos3d != NULL);

    if (qw_gdn_int_copy_state_d2h(blob, stage, NULL, tmp_fh, d_final_hidden,
                                  save_mtp ? tmp_mtp_res : NULL, save_mtp ? d_mtp_last_res : NULL,
                                  save_mtp ? tmp_mtp_tail : NULL, save_mtp ? d_mtp_tail : NULL,
                                  save_tp3 ? &tmp_tail_pos3d[0][0] : NULL, save_tp3 ? d_qsa_tail_pos3d : NULL,
                                  d_ple_conv, d_gdn_states, d_gdn_convs, d_qsa_tails, stream) != 0) {
        dst->pos = 0;
        dst->has_final_hidden = 0;
        dst->has_mtp = 0;
        dst->has_tail_pos3d = 0;
        return -1;
    }

    dst->pos = pos;
    dst->rope_delta = rope_delta;
    dst->ple_host = *ple_host;
    dst->has_final_hidden = (d_final_hidden != NULL) ? 1 : 0;
    if (d_final_hidden != NULL) memcpy(dst->final_hidden, tmp_fh, sizeof(tmp_fh));
    dst->has_mtp = save_mtp;
    if (save_mtp) {
        memcpy(dst->mtp_last_res_hc, tmp_mtp_res, sizeof(tmp_mtp_res));
        memcpy(dst->mtp_tail, tmp_mtp_tail, sizeof(tmp_mtp_tail));
    }
    dst->has_tail_pos3d = save_tp3;
    if (save_tp3) {
        memcpy(dst->qsa_tail_pos3d, tmp_tail_pos3d, sizeof(tmp_tail_pos3d));
    }
    return 0;
}

int qw_snapshot_item_restore_mrope(
    const qw_snapshot *src,
    uint8_t *stage,
    int *rope_delta_out,
    int32_t *d_qsa_tail_pos3d_out,
    qw_ple_state *ple_host_out,
    uint16_t *d_final_hidden_out,
    int *has_final_hidden_out,
    uint16_t *d_mtp_last_res_out,
    uint16_t *d_mtp_tail_out,
    int *has_mtp_out,
    uint16_t *d_ple_conv,
    float *const d_gdn_states[QW_GDN_LAYERS],
    uint16_t *const d_gdn_convs[QW_GDN_LAYERS],
    uint16_t *const d_qsa_tails[QW_QSA_LAYERS],
    cudaStream_t stream
) {
    if (!src || !src->blob || src->pos <= 0 || !ple_host_out) return -1;
    const uint16_t *h_fh = src->has_final_hidden ? src->final_hidden : NULL;
    uint16_t *d_fh = src->has_final_hidden ? d_final_hidden_out : NULL;
    const uint16_t *h_mr = src->has_mtp ? src->mtp_last_res_hc : NULL;
    uint16_t *d_mr = src->has_mtp ? d_mtp_last_res_out : NULL;
    const uint16_t *h_mt = src->has_mtp ? src->mtp_tail : NULL;
    uint16_t *d_mt = src->has_mtp ? d_mtp_tail_out : NULL;
    const int32_t *h_tp3 = src->has_tail_pos3d ? &src->qsa_tail_pos3d[0][0] : NULL;
    int32_t *d_tp3 = src->has_tail_pos3d ? d_qsa_tail_pos3d_out : NULL;
    if (!src->has_tail_pos3d && d_qsa_tail_pos3d_out != NULL) {
        if (cudaMemsetAsync(d_qsa_tail_pos3d_out, 0, (size_t)(QW_QSA_LAYERS + 1) * 3u * sizeof(int32_t),
                            stream) != cudaSuccess) {
            return -1;
        }
    }
    if (qw_gdn_int_copy_state_h2d(src->blob, stage, h_fh, d_fh, h_mr, d_mr, h_mt, d_mt, h_tp3, d_tp3, d_ple_conv,
                                  d_gdn_states, d_gdn_convs, d_qsa_tails, stream) != 0) {
        return -1;
    }
    *ple_host_out = src->ple_host;
    if (rope_delta_out) *rope_delta_out = src->rope_delta;
    if (has_final_hidden_out) *has_final_hidden_out = src->has_final_hidden;
    if (has_mtp_out) *has_mtp_out = src->has_mtp;
    return 0;
}
