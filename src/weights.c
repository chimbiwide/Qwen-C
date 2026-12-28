#define _DEFAULT_SOURCE
#include "weights.h"
#include "json.h"

#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

/* 4 x 4 MiB = 16 MiB ring stays L3-resident so PCIe Gen4 H2D reads directly from LLC (~18.4 GB/s). */
#define UPLOAD_RING_SLOTS 4
#define UPLOAD_SLOT_BYTES (4ULL * 1024u * 1024u)
#define UPLOAD_PREAD_THREADS 4
#define PREFAULT_THREADS 8
#define PREFAULT_BG_THREADS 2
#define PREFAULT_BG_CHUNK_BYTES (8ULL * 1024u * 1024u)

static char *read_text_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz < 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        free(buf);
        return NULL;
    }
    buf[sz] = '\0';
    *out_len = (size_t)sz;
    return buf;
}

static int mmap_readonly(const char *path, void **out_map, size_t *out_size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size <= 0) {
        close(fd);
        return -1;
    }
    size_t sz = (size_t)sb.st_size;
    void *m = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return -1;
    *out_map = m;
    *out_size = sz;
    return 0;
}

struct upload_ring_s;

typedef struct {
    struct upload_ring_s *ring;
    int idx;
} upload_pool_arg;

typedef struct upload_ring_s {
    void *buf[UPLOAD_RING_SLOTS];
    cudaEvent_t ev[UPLOAD_RING_SLOTS];
    int slot_in_flight[UPLOAD_RING_SLOTS];
    int slot_cursor;
    cudaStream_t stream;
    void *raw_mmap;
    size_t raw_bytes;
    int initialized;

    /* Persistent pread worker pool (avoids per-chunk pthread_create & futex jitter across 4 MiB slots). */
    pthread_mutex_t pool_mu;
    pthread_cond_t pool_go;
    pthread_cond_t pool_done;
    int pool_sync_init;
    pthread_t pool_th[UPLOAD_PREAD_THREADS];
    upload_pool_arg pool_args[UPLOAD_PREAD_THREADS];
    int pool_started[UPLOAD_PREAD_THREADS];
    int pool_n_workers;
    _Atomic int pool_stop;
    _Atomic int pool_gen;
    _Atomic int pool_done_cnt;
    _Atomic int pool_rc;
    _Atomic int pool_sleeping;
    _Atomic int pool_main_sleeping;
    int job_fd;
    uint8_t *job_dst;
    size_t job_off;
    size_t job_len;
} upload_ring;

static pthread_mutex_t g_ring_mu = PTHREAD_MUTEX_INITIALIZER;
static upload_ring g_ring;

static int pread_exact(int fd, uint8_t *dst, size_t file_off, size_t len) {
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, dst + done, len - done, (off_t)(file_off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static int upload_pool_exec_slice(const upload_ring *r, int idx) {
    int n = r->pool_n_workers;
    size_t len = r->job_len;
    size_t part = (len + (size_t)n - 1u) / (size_t)n;
    part = (part + 4095u) & ~(size_t)4095u;
    size_t start = (size_t)idx * part;
    if (start >= len) return 0;
    size_t slen = len - start;
    if (slen > part) slen = part;
    return pread_exact(r->job_fd, r->job_dst + start, r->job_off + start, slen);
}

static inline void upload_cpu_pause(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

static void *upload_pool_worker(void *arg) {
    upload_pool_arg *a = (upload_pool_arg *)arg;
    upload_ring *r = a->ring;
    int idx = a->idx;
    int my_gen = 0;
    for (;;) {
        int spin = 0;
        while (atomic_load_explicit(&r->pool_stop, memory_order_acquire) == 0 &&
               atomic_load_explicit(&r->pool_gen, memory_order_acquire) == my_gen &&
               spin < 1500) {
            upload_cpu_pause();
            spin++;
        }
        if (atomic_load_explicit(&r->pool_stop, memory_order_acquire) != 0) break;
        int cur_gen = atomic_load_explicit(&r->pool_gen, memory_order_acquire);
        if (cur_gen == my_gen) {
            pthread_mutex_lock(&r->pool_mu);
            atomic_fetch_add_explicit(&r->pool_sleeping, 1, memory_order_seq_cst);
            while (atomic_load_explicit(&r->pool_stop, memory_order_seq_cst) == 0 &&
                   atomic_load_explicit(&r->pool_gen, memory_order_seq_cst) == my_gen) {
                pthread_cond_wait(&r->pool_go, &r->pool_mu);
            }
            atomic_fetch_sub_explicit(&r->pool_sleeping, 1, memory_order_seq_cst);
            int stop_now = atomic_load_explicit(&r->pool_stop, memory_order_acquire);
            cur_gen = atomic_load_explicit(&r->pool_gen, memory_order_acquire);
            pthread_mutex_unlock(&r->pool_mu);
            if (stop_now) break;
        }
        my_gen = cur_gen;

        int rc = upload_pool_exec_slice(r, idx);
        if (rc != 0) atomic_store_explicit(&r->pool_rc, -1, memory_order_release);
        int done_now = atomic_fetch_add_explicit(&r->pool_done_cnt, 1, memory_order_seq_cst) + 1;
        if (done_now == r->pool_n_workers - 1 &&
            atomic_load_explicit(&r->pool_main_sleeping, memory_order_seq_cst) != 0) {
            pthread_mutex_lock(&r->pool_mu);
            pthread_cond_signal(&r->pool_done);
            pthread_mutex_unlock(&r->pool_mu);
        }
    }
    return NULL;
}

static void upload_pool_destroy(upload_ring *r) {
    if (!r->pool_sync_init) return;
    pthread_mutex_lock(&r->pool_mu);
    atomic_store_explicit(&r->pool_stop, 1, memory_order_seq_cst);
    pthread_cond_broadcast(&r->pool_go);
    pthread_mutex_unlock(&r->pool_mu);
    for (int i = 1; i < UPLOAD_PREAD_THREADS; i++) {
        if (r->pool_started[i]) {
            pthread_join(r->pool_th[i], NULL);
            r->pool_started[i] = 0;
        }
    }
    pthread_cond_destroy(&r->pool_done);
    pthread_cond_destroy(&r->pool_go);
    pthread_mutex_destroy(&r->pool_mu);
    r->pool_sync_init = 0;
    r->pool_n_workers = 1;
}

static int upload_ring_pread(upload_ring *r, int fd, uint8_t *dst, size_t file_off, size_t len) {
    if (r->pool_n_workers <= 1 || len < (512u << 10)) {
        return pread_exact(fd, dst, file_off, len);
    }
    r->job_fd = fd;
    r->job_dst = dst;
    r->job_off = file_off;
    r->job_len = len;
    atomic_store_explicit(&r->pool_done_cnt, 0, memory_order_relaxed);
    atomic_store_explicit(&r->pool_rc, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&r->pool_gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&r->pool_sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&r->pool_mu);
        pthread_cond_broadcast(&r->pool_go);
        pthread_mutex_unlock(&r->pool_mu);
    }

    int rc0 = upload_pool_exec_slice(r, 0);

    int spin = 0;
    while (atomic_load_explicit(&r->pool_done_cnt, memory_order_acquire) < r->pool_n_workers - 1 &&
           spin < 4000) {
        upload_cpu_pause();
        spin++;
    }
    if (atomic_load_explicit(&r->pool_done_cnt, memory_order_acquire) < r->pool_n_workers - 1) {
        pthread_mutex_lock(&r->pool_mu);
        atomic_store_explicit(&r->pool_main_sleeping, 1, memory_order_seq_cst);
        while (atomic_load_explicit(&r->pool_done_cnt, memory_order_seq_cst) < r->pool_n_workers - 1) {
            pthread_cond_wait(&r->pool_done, &r->pool_mu);
        }
        atomic_store_explicit(&r->pool_main_sleeping, 0, memory_order_release);
        pthread_mutex_unlock(&r->pool_mu);
    }
    return (rc0 != 0 || atomic_load_explicit(&r->pool_rc, memory_order_acquire) != 0) ? -1 : 0;
}

static int upload_ring_init(upload_ring *r) {
    if (r->initialized) return 0;
    memset(r, 0, sizeof(*r));
    atomic_init(&r->pool_stop, 0);
    atomic_init(&r->pool_gen, 0);
    atomic_init(&r->pool_done_cnt, 0);
    atomic_init(&r->pool_rc, 0);
    atomic_init(&r->pool_sleeping, 0);
    atomic_init(&r->pool_main_sleeping, 0);
    if (cudaStreamCreateWithFlags(&r->stream, cudaStreamNonBlocking) != cudaSuccess) {
        goto fail;
    }
    size_t total = (size_t)UPLOAD_RING_SLOTS * UPLOAD_SLOT_BYTES;
    void *raw = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
        (void)madvise(raw, total, MADV_HUGEPAGE);
#endif
#ifdef MADV_POPULATE_WRITE
        (void)madvise(raw, total, MADV_POPULATE_WRITE);
#endif
        if (cudaHostRegister(raw, total, cudaHostRegisterDefault) == cudaSuccess) {
            r->raw_mmap = raw;
            r->raw_bytes = total;
            for (int i = 0; i < UPLOAD_RING_SLOTS; i++) {
                r->buf[i] = (uint8_t *)raw + (size_t)i * UPLOAD_SLOT_BYTES;
            }
        } else {
            (void)cudaGetLastError();
            munmap(raw, total);
        }
    }
    for (int i = 0; i < UPLOAD_RING_SLOTS; i++) {
        if (!r->raw_mmap && cudaHostAlloc(&r->buf[i], UPLOAD_SLOT_BYTES, cudaHostAllocDefault) != cudaSuccess) {
            goto fail;
        }
        if (cudaEventCreateWithFlags(&r->ev[i], cudaEventDisableTiming) != cudaSuccess) {
            goto fail;
        }
    }

    r->pool_n_workers = 1;
    if (pthread_mutex_init(&r->pool_mu, NULL) == 0) {
        if (pthread_cond_init(&r->pool_go, NULL) == 0) {
            if (pthread_cond_init(&r->pool_done, NULL) == 0) {
                r->pool_sync_init = 1;
                for (int i = 1; i < UPLOAD_PREAD_THREADS; i++) {
                    r->pool_args[i].ring = r;
                    r->pool_args[i].idx = r->pool_n_workers;
                    if (pthread_create(&r->pool_th[i], NULL, upload_pool_worker, &r->pool_args[i]) == 0) {
                        r->pool_started[i] = 1;
                        r->pool_n_workers++;
                    }
                }
            } else {
                pthread_cond_destroy(&r->pool_go);
                pthread_mutex_destroy(&r->pool_mu);
            }
        } else {
            pthread_mutex_destroy(&r->pool_mu);
        }
    }

    r->initialized = 1;
    return 0;
fail:
    upload_pool_destroy(r);
    for (int i = 0; i < UPLOAD_RING_SLOTS; i++) {
        if (r->ev[i]) cudaEventDestroy(r->ev[i]);
        if (!r->raw_mmap && r->buf[i]) cudaFreeHost(r->buf[i]);
    }
    if (r->raw_mmap) {
        cudaHostUnregister(r->raw_mmap);
        munmap(r->raw_mmap, r->raw_bytes);
    }
    if (r->stream) cudaStreamDestroy(r->stream);
    memset(r, 0, sizeof(*r));
    return -1;
}

static void upload_ring_destroy(upload_ring *r) {
    if (!r->initialized) return;
    if (r->stream) {
        int any_flight = 0;
        for (int i = 0; i < UPLOAD_RING_SLOTS; i++) {
            if (r->slot_in_flight[i]) { any_flight = 1; break; }
        }
        if (any_flight) {
            (void)cudaStreamSynchronize(r->stream);
            (void)cudaGetLastError();
        }
    }
    upload_pool_destroy(r);
    for (int i = 0; i < UPLOAD_RING_SLOTS; i++) {
        if (r->ev[i]) cudaEventDestroy(r->ev[i]);
        if (!r->raw_mmap && r->buf[i]) cudaFreeHost(r->buf[i]);
    }
    if (r->raw_mmap) {
        cudaHostUnregister(r->raw_mmap);
        munmap(r->raw_mmap, r->raw_bytes);
    }
    if (r->stream) cudaStreamDestroy(r->stream);
    memset(r, 0, sizeof(*r));
}

typedef struct {
    int fd;
    uint8_t *dst;
    size_t file_off;
    size_t len;
    int rc;
} pread_slice_job;

static void *pread_slice_worker(void *arg) {
    pread_slice_job *j = (pread_slice_job *)arg;
    size_t done = 0;
    while (done < j->len) {
        ssize_t r = pread(j->fd, j->dst + done, j->len - done, (off_t)(j->file_off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            j->rc = -1;
            return NULL;
        }
        done += (size_t)r;
    }
    j->rc = 0;
    return NULL;
}

static int pread_parallel(int fd, uint8_t *dst, size_t file_off, size_t len) {
    if (len < (4u << 20)) {
        pread_slice_job job = {fd, dst, file_off, len, 0};
        pread_slice_worker(&job);
        return job.rc;
    }
    /* Empirically optimal 4 threads for THP mmap+pread on Zen 3 (avoids mmap_lock contention at 8t). */
    int n_threads = UPLOAD_PREAD_THREADS;
    pthread_t th[UPLOAD_PREAD_THREADS];
    pread_slice_job jobs[UPLOAD_PREAD_THREADS];
    int started[UPLOAD_PREAD_THREADS];
    size_t part = (len + (size_t)n_threads - 1u) / (size_t)n_threads;
    part = (part + 4095u) & ~(size_t)4095u;
    size_t off = 0;
    for (int i = 0; i < n_threads; i++) {
        size_t rem = len - off;
        size_t slen = (rem < part) ? rem : part;
        jobs[i].fd = fd;
        jobs[i].dst = dst + off;
        jobs[i].file_off = file_off + off;
        jobs[i].len = slen;
        jobs[i].rc = 0;
        off += slen;
        started[i] = 0;
        if (i > 0 && slen > 0) {
            started[i] = (pthread_create(&th[i], NULL, pread_slice_worker, &jobs[i]) == 0);
        }
    }
    if (jobs[0].len > 0) pread_slice_worker(&jobs[0]);
    int rc = jobs[0].rc;
    for (int i = 1; i < n_threads; i++) {
        if (started[i]) {
            pthread_join(th[i], NULL);
        } else if (jobs[i].len > 0) {
            pread_slice_worker(&jobs[i]);
        }
        if (jobs[i].rc != 0) rc = -1;
    }
    return rc;
}

static int upload_ring_sync(void) {
    pthread_mutex_lock(&g_ring_mu);
    int rc = 0;
    if (g_ring.initialized) {
        if (cudaStreamSynchronize(g_ring.stream) != cudaSuccess) {
            (void)cudaGetLastError();
            rc = -1;
        }
        for (int i = 0; i < UPLOAD_RING_SLOTS; i++) {
            g_ring.slot_in_flight[i] = 0;
        }
    }
    pthread_mutex_unlock(&g_ring_mu);
    return rc;
}

static int upload_file_to_gpu_ex(const char *path, void **out_gpu, size_t *out_size, int sync_stream) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size <= 0) {
        close(fd);
        return -1;
    }
    size_t sz = (size_t)sb.st_size;
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);

    void *gpu = NULL;
    cudaError_t err = cudaMalloc(&gpu, sz);
    if (err != cudaSuccess) {
        fprintf(stderr, "qw_weights: cudaMalloc(%zu) failed for %s: %s\n",
                sz, path, cudaGetErrorString(err));
        close(fd);
        return -1;
    }

    pthread_mutex_lock(&g_ring_mu);
    if (upload_ring_init(&g_ring) != 0) {
        pthread_mutex_unlock(&g_ring_mu);
        cudaFree(gpu);
        close(fd);
        return -1;
    }

    int failed = 0;
    size_t off = 0;
    int slot = g_ring.slot_cursor;

    while (off < sz) {
        size_t want = (sz - off < UPLOAD_SLOT_BYTES) ? (sz - off) : UPLOAD_SLOT_BYTES;
        if (g_ring.slot_in_flight[slot]) {
            if (cudaEventSynchronize(g_ring.ev[slot]) != cudaSuccess) {
                failed = 1;
                break;
            }
            g_ring.slot_in_flight[slot] = 0;
        }
        if (upload_ring_pread(&g_ring, fd, (uint8_t *)g_ring.buf[slot], off, want) != 0) {
            failed = 1;
            break;
        }
        if (cudaMemcpyAsync((uint8_t *)gpu + off, g_ring.buf[slot], want,
                            cudaMemcpyHostToDevice, g_ring.stream) != cudaSuccess ||
            cudaEventRecord(g_ring.ev[slot], g_ring.stream) != cudaSuccess) {
            failed = 1;
            break;
        }
        g_ring.slot_in_flight[slot] = 1;
        slot = (slot + 1) % UPLOAD_RING_SLOTS;
        off += want;
    }
    g_ring.slot_cursor = slot;

    if (sync_stream || failed) {
        if (cudaStreamSynchronize(g_ring.stream) != cudaSuccess) {
            failed = 1;
        }
        for (int i = 0; i < UPLOAD_RING_SLOTS; i++) {
            g_ring.slot_in_flight[i] = 0;
        }
    }
    if (failed) {
        (void)cudaGetLastError();
    }
    pthread_mutex_unlock(&g_ring_mu);

    const char *drop_cache = getenv("QWEN_DROP_PAGE_CACHE");
    if (drop_cache != NULL && atoi(drop_cache) != 0) {
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    close(fd);
    if (failed) {
        cudaFree(gpu);
        return -1;
    }
    *out_gpu = gpu;
    *out_size = sz;
    return 0;
}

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

static int req_i64(const qw_json *obj, const char *key, int *out) {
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
    if (req_i64(root, "format_version", &fmt_ver) != 0 || (fmt_ver != 1 && fmt_ver != 2)) return -1;
    const qw_json *cfg = qw_json_get(root, "config");
    if (!cfg || cfg->type != QW_JSON_OBJECT) return -1;

    if (req_i64(root, "nvfp4_group_size", &c->nvfp4_group_size) != 0) return -1;
    if (req_i64(cfg, "vocab_size", &c->vocab_size) != 0) return -1;
    if (req_i64(cfg, "hidden_size", &c->hidden_size) != 0) return -1;
    if (req_i64(cfg, "num_hidden_layers", &c->num_hidden_layers) != 0) return -1;
    if (req_i64(cfg, "hc_count", &c->hc_count) != 0) return -1;
    if (req_i64(cfg, "hc_lowrank", &c->hc_lowrank) != 0) return -1;
    if (req_i64(cfg, "num_attention_heads", &c->num_attention_heads) != 0) return -1;
    if (req_i64(cfg, "num_key_value_heads", &c->num_key_value_heads) != 0) return -1;
    if (req_i64(cfg, "head_dim", &c->head_dim) != 0) return -1;
    if (req_i64(cfg, "indexer_n_heads", &c->indexer_n_heads) != 0) return -1;
    if (req_i64(cfg, "indexer_kv_heads", &c->indexer_kv_heads) != 0) return -1;
    if (req_i64(cfg, "indexer_head_dim", &c->indexer_head_dim) != 0) return -1;
    if (req_i64(cfg, "indexer_compress_ratio", &c->indexer_compress_ratio) != 0) return -1;
    if (req_i64(cfg, "indexer_budget", &c->indexer_budget) != 0) return -1;
    if (req_i64(cfg, "linear_num_key_heads", &c->linear_num_key_heads) != 0) return -1;
    if (req_i64(cfg, "linear_num_value_heads", &c->linear_num_value_heads) != 0) return -1;
    if (req_i64(cfg, "linear_key_head_dim", &c->linear_key_head_dim) != 0) return -1;
    if (req_i64(cfg, "linear_value_head_dim", &c->linear_value_head_dim) != 0) return -1;
    if (req_i64(cfg, "linear_conv_kernel_dim", &c->linear_conv_kernel_dim) != 0) return -1;
    if (req_i64(cfg, "num_experts", &c->num_experts) != 0) return -1;
    if (req_i64(cfg, "num_experts_per_tok", &c->num_experts_per_tok) != 0) return -1;
    if (req_i64(cfg, "moe_intermediate_size", &c->moe_intermediate_size) != 0) return -1;
    if (req_i64(cfg, "shared_expert_intermediate_size", &c->shared_expert_intermediate_size) != 0) return -1;
    if (req_i64(cfg, "ple_embed_dim", &c->ple_embed_dim) != 0) return -1;
    if (req_i64(cfg, "ple_conv_kernel_size", &c->ple_conv_kernel_size) != 0) return -1;
    if (req_i64(cfg, "ngram_size", &c->ngram_size) != 0) return -1;
    if (req_i64(cfg, "heads_per_ngram", &c->heads_per_ngram) != 0) return -1;
    if (req_i64(cfg, "eos_token_id", &c->eos_token_id) != 0) return -1;
    if (req_f32(cfg, "rms_norm_eps", &c->rms_norm_eps) != 0) return -1;
    if (req_f32(cfg, "rope_theta", &c->rope_theta) != 0) return -1;
    if (req_f32(cfg, "partial_rotary_factor", &c->partial_rotary_factor) != 0) return -1;
    if (req_i64(cfg, "max_position_embeddings", &c->max_position_embeddings) != 0) return -1;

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

static int parse_descs_into(const qw_json *root, qw_tensor_desc **out_descs, size_t *out_n) {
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
    return parse_descs_into(root, &w->descs, &w->n_descs);
}

static const qw_tensor_desc *find_desc(const qw_tensor_desc *descs, size_t n_descs, const char *name) {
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
    const qw_tensor_desc *d = find_desc(w->descs, w->n_descs, name);
    if (!d && w->mtp_descs) d = find_desc(w->mtp_descs, w->n_mtp_descs, name);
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

static int bind_all(qw_weights *w) {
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

static int join_path(char *dst, size_t dst_sz, const char *dir, const char *name) {
    int n = snprintf(dst, dst_sz, "%s/%s", dir, name);
    return (n > 0 && (size_t)n < dst_sz) ? 0 : -1;
}

static void vis_prefetch_notify_cuda_ready(void);

qw_weights *qw_weights_open_dense(const char *weights_dir, int upload_to_gpu, int use_int8_dense) {
    if (!weights_dir) return NULL;

    const char *manifest_name = use_int8_dense ? "manifest_int8.json" : "manifest.json";
    const char *dense_blob_name = use_int8_dense ? "dense_int8.bin" : "dense_bf16.bin";

    char path[512];
    if (join_path(path, sizeof(path), weights_dir, manifest_name) != 0) return NULL;
    size_t text_len = 0;
    char *text = read_text_file(path, &text_len);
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

    if (join_path(path, sizeof(path), weights_dir, "embed_tokens.bin") != 0 ||
        mmap_readonly(path, &w->embed_map, &w->embed_map_size) != 0) {
        qw_weights_close(w);
        return NULL;
    }
    if (join_path(path, sizeof(path), weights_dir, "ple_fp8.bin") != 0 ||
        mmap_readonly(path, &w->ple_map, &w->ple_map_size) != 0) {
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
        if (join_path(path, sizeof(path), weights_dir, dense_blob_name) != 0 ||
            upload_file_to_gpu_ex(path, &w->dense_gpu, &w->dense_gpu_size, 0) != 0) {
            up_ok = 0;
        }
        if (up_ok) {
            /* CUDA primary context is guaranteed live now; let any prefetched vision THP blob
             * complete cudaHostRegister in parallel with the 17 GiB experts_nvfp4.bin upload! */
            vis_prefetch_notify_cuda_ready();
        }
        if (up_ok &&
            (join_path(path, sizeof(path), weights_dir, "experts_nvfp4.bin") != 0 ||
             upload_file_to_gpu_ex(path, &w->experts_gpu, &w->experts_gpu_size, 1) != 0)) {
            up_ok = 0;
        }

        if (pf_started) {
            pthread_join(pf_th, NULL);
        }
        /* Keep g_ring alive for immediate qw_weights_load_mtp if !up_ok is false; caller may also
         * call qw_weights_release_upload_ring() or qw_weights_close() to release it right after load. */
        if (!up_ok) {
            pthread_mutex_lock(&g_ring_mu);
            upload_ring_destroy(&g_ring);
            pthread_mutex_unlock(&g_ring_mu);
            qw_weights_close(w);
            return NULL;
        }
    } else {
        if (join_path(path, sizeof(path), weights_dir, dense_blob_name) != 0 ||
            mmap_readonly(path, &w->dense_map, &w->dense_map_size) != 0) {
            qw_weights_close(w);
            return NULL;
        }
        if (join_path(path, sizeof(path), weights_dir, "experts_nvfp4.bin") != 0 ||
            mmap_readonly(path, &w->experts_map, &w->experts_map_size) != 0) {
            qw_weights_close(w);
            return NULL;
        }
    }

    if (bind_all(w) != 0) {
        qw_weights_close(w);
        return NULL;
    }
    return w;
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

static void free_mtp_storage(qw_weights *w) {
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
    if (join_path(path, sizeof(path), weights_dir, "manifest_draft_lmhead.json") != 0) return;
    if (access(path, R_OK) != 0) return;

    size_t text_len = 0;
    char *text = read_text_file(path, &text_len);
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
    int ok = (req_i64(root, "format_version", &fmt_ver) == 0 && fmt_ver == 1 &&
              req_i64(root, "nvfp4_group_size", &grp) == 0 && grp == 16 &&
              parse_descs_into(root, &descs, &n_descs) == 0);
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
        if (join_path(bin_path, sizeof(bin_path), weights_dir, "lm_head_draft_nvfp4.bin") != 0) {
            ok = 0;
        } else if (w->on_gpu) {
            if (upload_file_to_gpu_ex(bin_path, &w->draft_lmhead_gpu, &w->draft_lmhead_gpu_size, 0) != 0) ok = 0;
        } else {
            if (mmap_readonly(bin_path, &w->draft_lmhead_map, &w->draft_lmhead_map_size) != 0) ok = 0;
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
            (void)upload_ring_sync();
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
    if (join_path(path, sizeof(path), weights_dir, "manifest_mtp.json") != 0) return -1;
    size_t text_len = 0;
    char *text = read_text_file(path, &text_len);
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
    if (req_i64(root, "format_version", &fmt_ver) != 0 || fmt_ver != 1 ||
        parse_descs_into(root, &w->mtp_descs, &w->n_mtp_descs) != 0) {
        qw_json_free(root);
        free_mtp_storage(w);
        return -1;
    }
    (void)qw_json_as_f64(qw_json_get(root, "mtp_rope_theta"), &mtp_theta);
    qw_json_free(root);

    if (w->on_gpu) {
        if (join_path(path, sizeof(path), weights_dir, "mtp_dense_int8.bin") != 0 ||
            upload_file_to_gpu_ex(path, &w->mtp_dense_gpu, &w->mtp_dense_gpu_size, 0) != 0 ||
            join_path(path, sizeof(path), weights_dir, "mtp_experts_nvfp4.bin") != 0 ||
            upload_file_to_gpu_ex(path, &w->mtp_experts_gpu, &w->mtp_experts_gpu_size, 0) != 0) {
            pthread_mutex_lock(&g_ring_mu);
            upload_ring_destroy(&g_ring);
            pthread_mutex_unlock(&g_ring_mu);
            free_mtp_storage(w);
            return -1;
        }
    } else {
        if (join_path(path, sizeof(path), weights_dir, "mtp_dense_int8.bin") != 0 ||
            mmap_readonly(path, &w->mtp_dense_map, &w->mtp_dense_map_size) != 0 ||
            join_path(path, sizeof(path), weights_dir, "mtp_experts_nvfp4.bin") != 0 ||
            mmap_readonly(path, &w->mtp_experts_map, &w->mtp_experts_map_size) != 0) {
            free_mtp_storage(w);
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
        if (upload_ring_sync() != 0) {
            goto fail_mtp;
        }
        pthread_mutex_lock(&g_ring_mu);
        upload_ring_destroy(&g_ring);
        pthread_mutex_unlock(&g_ring_mu);
    }
    m->loaded = 1;
    return 0;

fail_mtp:
    if (w->on_gpu) {
        pthread_mutex_lock(&g_ring_mu);
        upload_ring_destroy(&g_ring);
        pthread_mutex_unlock(&g_ring_mu);
    }
    free_mtp_storage(w);
    return -1;
}

static void free_vision_storage(qw_weights *w) {
    if (w->vision.host_blob) {
        if (w->vision.host_blob_mmap) {
            cudaHostUnregister(w->vision.host_blob);
            munmap(w->vision.host_blob, w->vision.host_blob_mmap_size);
        } else {
            cudaFreeHost(w->vision.host_blob);
        }
    }
    memset(&w->vision, 0, sizeof(w->vision));
}

void qw_weights_free_vision(qw_weights *w) {
    if (!w) return;
    free_vision_storage(w);
}

static int find_desc_off(
    const qw_tensor_desc *descs,
    size_t n_descs,
    const char *name,
    uint64_t expected_bytes,
    size_t *out_off
) {
    const qw_tensor_desc *d = find_desc(descs, n_descs, name);
    if (!d) {
        fprintf(stderr, "qw_weights: missing vision tensor %s\n", name);
        return -1;
    }
    if (strcmp(d->dtype, "bf16") != 0 || d->nbytes != expected_bytes) {
        fprintf(stderr, "qw_weights: vision tensor %s mismatch (dtype=%s nbytes=%llu expected=%llu)\n",
                name, d->dtype, (unsigned long long)d->nbytes,
                (unsigned long long)expected_bytes);
        return -1;
    }
    *out_off = (size_t)d->offset;
    return 0;
}

/*
 * Pure CPU/OS vision manifest validation + THP anonymous mmap + 4-thread pread (ZERO CUDA calls).
 * Runs overlapped with CUDA driver init (~200 ms cudaFree(0)) when started via qw_weights_prefetch_vision_start!
 */
static int vision_parse_and_read_host(
    const char *weights_dir,
    qw_vision_weights *vw,
    void **out_vm,
    size_t *out_map_sz
) {
    *out_vm = NULL;
    *out_map_sz = 0;
    memset(vw, 0, sizeof(*vw));

    char path[512];
    if (join_path(path, sizeof(path), weights_dir, "manifest_vision.json") != 0) return -1;
    size_t text_len = 0;
    char *text = read_text_file(path, &text_len);
    if (!text) return -1;

    qw_json *root = qw_json_parse(text, text_len);
    free(text);
    if (!root || root->type != QW_JSON_OBJECT) {
        qw_json_free(root);
        return -1;
    }

    int fmt_ver = 0;
    int64_t b_base = 0, b_stride = 0, m_base = 0, m_bytes = 0;
    qw_tensor_desc *vdescs = NULL;
    size_t n_vdescs = 0;
    const qw_json *vcfg_j = qw_json_get(root, "vision_config");
    qw_vision_config vc;
    memset(&vc, 0, sizeof(vc));
    double vtheta = 10000.0;

    int ok = (vcfg_j && vcfg_j->type == QW_JSON_OBJECT &&
              req_i64(root, "format_version", &fmt_ver) == 0 && fmt_ver == 1 &&
              qw_json_as_i64(qw_json_get(root, "blocks_base_offset"), &b_base) == 0 &&
              qw_json_as_i64(qw_json_get(root, "block_stride"), &b_stride) == 0 &&
              qw_json_as_i64(qw_json_get(root, "merger_base_offset"), &m_base) == 0 &&
              qw_json_as_i64(qw_json_get(root, "merger_bytes"), &m_bytes) == 0 &&
              req_i64(vcfg_j, "depth", &vc.depth) == 0 &&
              req_i64(vcfg_j, "hidden_size", &vc.hidden_size) == 0 &&
              req_i64(vcfg_j, "intermediate_size", &vc.intermediate_size) == 0 &&
              req_i64(vcfg_j, "num_heads", &vc.num_heads) == 0 &&
              req_i64(vcfg_j, "out_hidden_size", &vc.out_hidden_size) == 0 &&
              req_i64(vcfg_j, "patch_size", &vc.patch_size) == 0 &&
              req_i64(vcfg_j, "temporal_patch_size", &vc.temporal_patch_size) == 0 &&
              req_i64(vcfg_j, "spatial_merge_size", &vc.spatial_merge_size) == 0 &&
              req_i64(vcfg_j, "num_position_embeddings", &vc.num_position_embeddings) == 0 &&
              req_i64(vcfg_j, "image_token_id", &vc.image_token_id) == 0 &&
              req_i64(vcfg_j, "vision_start_token_id", &vc.vision_start_token_id) == 0 &&
              req_i64(vcfg_j, "vision_end_token_id", &vc.vision_end_token_id) == 0 &&
              parse_descs_into(root, &vdescs, &n_vdescs) == 0);
    if (ok) (void)qw_json_as_f64(qw_json_get(vcfg_j, "rope_theta"), &vtheta);
    vc.rope_theta = (float)vtheta;
    qw_json_free(root);

    if (!ok || vc.depth != 27 || vc.hidden_size != 1152 || vc.intermediate_size != 4304 ||
        vc.num_heads != 16 || vc.out_hidden_size != 2048 || vc.patch_size != 16 ||
        vc.temporal_patch_size != 2 || vc.spatial_merge_size != 2 || vc.num_position_embeddings != 2304 ||
        b_base <= 0 || b_stride <= 0 || m_base <= 0 || m_bytes <= 0 ||
        (b_base & 15) != 0 || (b_stride & 15) != 0 || (m_base & 15) != 0 ||
        b_base > b_stride || (uint64_t)b_stride > (UINT64_MAX / 2u / (uint64_t)vc.depth)) {
        fprintf(stderr, "qw_weights: unsupported or invalid manifest_vision.json\n");
        if (vdescs) {
            for (size_t i = 0; i < n_vdescs; i++) { free(vdescs[i].name); free(vdescs[i].file); }
            free(vdescs);
        }
        return -1;
    }

    vw->cfg = vc;
    vw->pre_bytes = (size_t)b_base;
    vw->blocks_base_offset = (size_t)b_base;
    vw->block_stride = (size_t)b_stride;
    vw->merger_base_offset = (size_t)m_base;
    vw->merger_bytes = (size_t)m_bytes;

    static const char *const blk_suffix[12] = {
        "norm1.weight", "norm1.bias", "attn.qkv.weight", "attn.qkv.bias",
        "attn.proj.weight", "attn.proj.bias", "norm2.weight", "norm2.bias",
        "mlp.linear_fc1.weight", "mlp.linear_fc1.bias", "mlp.linear_fc2.weight", "mlp.linear_fc2.bias"
    };
    static const size_t blk_sz[12] = {
        1152u * 2u, 1152u * 2u, 3456u * 1152u * 2u, 3456u * 2u,
        1152u * 1152u * 2u, 1152u * 2u, 1152u * 2u, 1152u * 2u,
        4304u * 1152u * 2u, 4304u * 2u, 1152u * 4304u * 2u, 1152u * 2u
    };
    static const char *const mg_names[6] = {
        "model.visual.merger.norm.weight", "model.visual.merger.norm.bias",
        "model.visual.merger.linear_fc1.weight", "model.visual.merger.linear_fc1.bias",
        "model.visual.merger.linear_fc2.weight", "model.visual.merger.linear_fc2.bias"
    };
    static const size_t mg_sz[6] = {
        1152u * 2u, 1152u * 2u, 4608u * 4608u * 2u, 4608u * 2u, 2048u * 4608u * 2u, 2048u * 2u
    };

    size_t b0_off[12];
    size_t mg_off[6];
    int bind_ok =
        find_desc_off(vdescs, n_vdescs, "model.visual.patch_embed.proj.weight", 1152u * 1536u * 2u, &vw->patch_embed_w_off) == 0 &&
        find_desc_off(vdescs, n_vdescs, "model.visual.patch_embed.proj.bias", 1152u * 2u, &vw->patch_embed_b_off) == 0 &&
        find_desc_off(vdescs, n_vdescs, "model.visual.pos_embed.weight", 2304u * 1152u * 2u, &vw->pos_embed_off) == 0 &&
        (vw->patch_embed_w_off & 15u) == 0u && vw->patch_embed_w_off <= vw->pre_bytes &&
        1152u * 1536u * 2u <= vw->pre_bytes - vw->patch_embed_w_off &&
        vw->patch_embed_b_off <= vw->pre_bytes && 1152u * 2u <= vw->pre_bytes - vw->patch_embed_b_off &&
        vw->pos_embed_off <= vw->pre_bytes && 2304u * 1152u * 2u <= vw->pre_bytes - vw->pos_embed_off;

    for (int j = 0; bind_ok && j < 12; j++) {
        char tname[96];
        snprintf(tname, sizeof(tname), "model.visual.blocks.0.%s", blk_suffix[j]);
        if (find_desc_off(vdescs, n_vdescs, tname, blk_sz[j], &b0_off[j]) != 0 ||
            b0_off[j] < vw->blocks_base_offset ||
            b0_off[j] - vw->blocks_base_offset > vw->block_stride ||
            blk_sz[j] > vw->block_stride - (b0_off[j] - vw->blocks_base_offset) ||
            ((b0_off[j] - vw->blocks_base_offset) & 15u) != 0u) {
            bind_ok = 0;
        }
    }
    /* Validate uniform block stride across blocks 1..depth-1 so double-buffered DMA never reads OOB. */
    for (int l = 1; bind_ok && l < vc.depth; l++) {
        size_t l_base = vw->blocks_base_offset + (size_t)l * vw->block_stride;
        for (int j = 0; bind_ok && j < 12; j++) {
            char tname[96];
            size_t loff = 0;
            snprintf(tname, sizeof(tname), "model.visual.blocks.%d.%s", l, blk_suffix[j]);
            if (find_desc_off(vdescs, n_vdescs, tname, blk_sz[j], &loff) != 0 ||
                loff != l_base + (b0_off[j] - vw->blocks_base_offset)) {
                bind_ok = 0;
            }
        }
    }
    for (int j = 0; bind_ok && j < 6; j++) {
        if (find_desc_off(vdescs, n_vdescs, mg_names[j], mg_sz[j], &mg_off[j]) != 0 ||
            mg_off[j] < vw->merger_base_offset ||
            mg_off[j] - vw->merger_base_offset > vw->merger_bytes ||
            mg_sz[j] > vw->merger_bytes - (mg_off[j] - vw->merger_base_offset) ||
            ((mg_off[j] - vw->merger_base_offset) & 15u) != 0u) {
            bind_ok = 0;
        }
    }

    for (size_t i = 0; i < n_vdescs; i++) { free(vdescs[i].name); free(vdescs[i].file); }
    free(vdescs);
    if (!bind_ok) {
        fprintf(stderr, "qw_weights: manifest_vision.json offset/alignment validation failed\n");
        memset(vw, 0, sizeof(*vw));
        return -1;
    }

    vw->blk_off.norm1_w = b0_off[0] - vw->blocks_base_offset;
    vw->blk_off.norm1_b = b0_off[1] - vw->blocks_base_offset;
    vw->blk_off.qkv_w   = b0_off[2] - vw->blocks_base_offset;
    vw->blk_off.qkv_b   = b0_off[3] - vw->blocks_base_offset;
    vw->blk_off.proj_w  = b0_off[4] - vw->blocks_base_offset;
    vw->blk_off.proj_b  = b0_off[5] - vw->blocks_base_offset;
    vw->blk_off.norm2_w = b0_off[6] - vw->blocks_base_offset;
    vw->blk_off.norm2_b = b0_off[7] - vw->blocks_base_offset;
    vw->blk_off.fc1_w   = b0_off[8] - vw->blocks_base_offset;
    vw->blk_off.fc1_b   = b0_off[9] - vw->blocks_base_offset;
    vw->blk_off.fc2_w   = b0_off[10] - vw->blocks_base_offset;
    vw->blk_off.fc2_b   = b0_off[11] - vw->blocks_base_offset;

    vw->merger_norm_w_rel = mg_off[0] - vw->merger_base_offset;
    vw->merger_norm_b_rel = mg_off[1] - vw->merger_base_offset;
    vw->merger_fc1_w_rel  = mg_off[2] - vw->merger_base_offset;
    vw->merger_fc1_b_rel  = mg_off[3] - vw->merger_base_offset;
    vw->merger_fc2_w_rel  = mg_off[4] - vw->merger_base_offset;
    vw->merger_fc2_b_rel  = mg_off[5] - vw->merger_base_offset;

    if (join_path(path, sizeof(path), weights_dir, "vision_bf16.bin") != 0) {
        memset(vw, 0, sizeof(*vw));
        return -1;
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "qw_weights: failed to open %s\n", path);
        memset(vw, 0, sizeof(*vw));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        memset(vw, 0, sizeof(*vw));
        return -1;
    }
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    size_t fsz = (size_t)st.st_size;
    size_t blocks_total = (size_t)vc.depth * vw->block_stride;
    if (vw->merger_base_offset > fsz || vw->merger_bytes > fsz - vw->merger_base_offset ||
        vw->blocks_base_offset > fsz || blocks_total > fsz - vw->blocks_base_offset) {
        close(fd);
        memset(vw, 0, sizeof(*vw));
        return -1;
    }
    size_t map_sz = (fsz + 4095u) & ~(size_t)4095u;
    void *vm = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (vm == MAP_FAILED) {
        close(fd);
        memset(vw, 0, sizeof(*vw));
        return -1;
    }
#ifdef MADV_HUGEPAGE
    (void)madvise(vm, map_sz, MADV_HUGEPAGE);
#endif
    if (pread_parallel(fd, (uint8_t *)vm, 0, fsz) != 0) {
        munmap(vm, map_sz);
        close(fd);
        memset(vw, 0, sizeof(*vw));
        return -1;
    }
    close(fd);
    vw->host_blob_size = fsz;
    *out_vm = vm;
    *out_map_sz = map_sz;
    return 0;
}

typedef struct {
    pthread_t th;
    int started;
    char weights_dir[512];
    int cuda_ready;
    int cuda_dev;
    int cancel;
    int ok;
    int registered;
    void *vm;
    size_t map_sz;
    qw_vision_weights vw;
} vis_prefetch_state;

static pthread_mutex_t g_vis_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_vis_cv = PTHREAD_COND_INITIALIZER;
static vis_prefetch_state g_vis_prep;

static void *vis_prefetch_worker(void *arg) {
    vis_prefetch_state *s = (vis_prefetch_state *)arg;
    char dir_copy[512];
    pthread_mutex_lock(&g_vis_mu);
    memcpy(dir_copy, s->weights_dir, sizeof(dir_copy));
    pthread_mutex_unlock(&g_vis_mu);

    qw_vision_weights vw_local;
    void *vm = NULL;
    size_t map_sz = 0;
    if (vision_parse_and_read_host(dir_copy, &vw_local, &vm, &map_sz) != 0) {
        pthread_mutex_lock(&g_vis_mu);
        s->ok = 0;
        pthread_mutex_unlock(&g_vis_mu);
        return NULL;
    }

    pthread_mutex_lock(&g_vis_mu);
    s->vw = vw_local;
    s->vm = vm;
    s->map_sz = map_sz;
    s->ok = 1;
    while (!s->cancel && !s->cuda_ready) {
        pthread_cond_wait(&g_vis_cv, &g_vis_mu);
    }
    int do_reg = (!s->cancel && s->cuda_ready);
    int dev = s->cuda_dev;
    pthread_mutex_unlock(&g_vis_mu);

    if (do_reg) {
        if (cudaSetDevice(dev) == cudaSuccess &&
            cudaHostRegister(vm, map_sz, cudaHostRegisterDefault) == cudaSuccess) {
            pthread_mutex_lock(&g_vis_mu);
            s->registered = 1;
            s->vw.host_blob = (uint8_t *)vm;
            s->vw.host_blob_mmap = 1;
            s->vw.host_blob_mmap_size = map_sz;
            s->vw.loaded = 1;
            pthread_mutex_unlock(&g_vis_mu);
        } else {
            (void)cudaGetLastError();
        }
    }
    return NULL;
}

static void vis_prefetch_notify_cuda_ready(void) {
    pthread_mutex_lock(&g_vis_mu);
    if (g_vis_prep.started && !g_vis_prep.cuda_ready && !g_vis_prep.cancel) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            g_vis_prep.cuda_dev = dev;
            g_vis_prep.cuda_ready = 1;
            pthread_cond_broadcast(&g_vis_cv);
        } else {
            (void)cudaGetLastError();
        }
    }
    pthread_mutex_unlock(&g_vis_mu);
}

void qw_weights_prefetch_vision_discard(void) {
    pthread_mutex_lock(&g_vis_mu);
    if (!g_vis_prep.started) {
        pthread_mutex_unlock(&g_vis_mu);
        return;
    }
    g_vis_prep.started = 0;
    g_vis_prep.cancel = 1;
    pthread_cond_broadcast(&g_vis_cv);
    pthread_t th = g_vis_prep.th;
    pthread_mutex_unlock(&g_vis_mu);

    pthread_join(th, NULL);

    pthread_mutex_lock(&g_vis_mu);
    if (g_vis_prep.registered && g_vis_prep.vm) {
        cudaHostUnregister(g_vis_prep.vm);
    }
    if (g_vis_prep.vm) {
        munmap(g_vis_prep.vm, g_vis_prep.map_sz);
    }
    memset(&g_vis_prep, 0, sizeof(g_vis_prep));
    pthread_mutex_unlock(&g_vis_mu);
}

void qw_weights_prefetch_vision_start(const char *weights_dir) {
    if (!weights_dir || strlen(weights_dir) >= sizeof(g_vis_prep.weights_dir)) return;
    qw_weights_prefetch_vision_discard();
    pthread_mutex_lock(&g_vis_mu);
    memset(&g_vis_prep, 0, sizeof(g_vis_prep));
    strncpy(g_vis_prep.weights_dir, weights_dir, sizeof(g_vis_prep.weights_dir) - 1);
    if (pthread_create(&g_vis_prep.th, NULL, vis_prefetch_worker, &g_vis_prep) == 0) {
        g_vis_prep.started = 1;
    } else {
        memset(&g_vis_prep, 0, sizeof(g_vis_prep));
    }
    pthread_mutex_unlock(&g_vis_mu);
}

int qw_weights_load_vision(qw_weights *w, const char *weights_dir) {
    if (!w || !weights_dir) return -1;
    if (w->vision.loaded) return 0;

    /* Fast path: adopt overlapped background-prefetched & pinned vision_bf16.bin (< 0.1 ms!). */
    int matched = 0;
    pthread_t th;
    pthread_mutex_lock(&g_vis_mu);
    if (g_vis_prep.started && strcmp(g_vis_prep.weights_dir, weights_dir) == 0) {
        g_vis_prep.started = 0;
        if (!g_vis_prep.cuda_ready && !g_vis_prep.cancel) {
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess) {
                g_vis_prep.cuda_dev = dev;
                g_vis_prep.cuda_ready = 1;
            } else {
                (void)cudaGetLastError();
                g_vis_prep.cancel = 1;
            }
            pthread_cond_broadcast(&g_vis_cv);
        }
        th = g_vis_prep.th;
        matched = 1;
    }
    pthread_mutex_unlock(&g_vis_mu);

    if (matched) {
        pthread_join(th, NULL);
        pthread_mutex_lock(&g_vis_mu);
        vis_prefetch_state taken = g_vis_prep;
        memset(&g_vis_prep, 0, sizeof(g_vis_prep));
        pthread_mutex_unlock(&g_vis_mu);

        if (taken.ok && taken.registered && taken.vw.loaded) {
            w->vision = taken.vw;
            return 0;
        }
        if (taken.ok && taken.vm) {
            /* Graceful fallback if cudaHostRegister failed on bg thread: copy into cudaHostAlloc. */
            if (cudaHostRegister(taken.vm, taken.map_sz, cudaHostRegisterDefault) == cudaSuccess) {
                taken.vw.host_blob = (uint8_t *)taken.vm;
                taken.vw.host_blob_mmap = 1;
                taken.vw.host_blob_mmap_size = taken.map_sz;
                taken.vw.loaded = 1;
                w->vision = taken.vw;
                return 0;
            }
            (void)cudaGetLastError();
            uint8_t *pinned = NULL;
            if (cudaHostAlloc((void **)&pinned, taken.vw.host_blob_size, cudaHostAllocDefault) == cudaSuccess) {
                memcpy(pinned, taken.vm, taken.vw.host_blob_size);
                munmap(taken.vm, taken.map_sz);
                taken.vw.host_blob = pinned;
                taken.vw.host_blob_mmap = 0;
                taken.vw.host_blob_mmap_size = 0;
                taken.vw.loaded = 1;
                w->vision = taken.vw;
                return 0;
            }
            munmap(taken.vm, taken.map_sz);
            return -1;
        }
        if (taken.vm) munmap(taken.vm, taken.map_sz);
        return -1;
    }

    /* Direct synchronous path (e.g. unit tests calling qw_weights_load_vision without prefetch). */
    qw_vision_weights vw_local;
    void *vm = NULL;
    size_t map_sz = 0;
    if (vision_parse_and_read_host(weights_dir, &vw_local, &vm, &map_sz) != 0) {
        return -1;
    }
    if (cudaHostRegister(vm, map_sz, cudaHostRegisterDefault) == cudaSuccess) {
        vw_local.host_blob = (uint8_t *)vm;
        vw_local.host_blob_mmap = 1;
        vw_local.host_blob_mmap_size = map_sz;
        vw_local.loaded = 1;
        w->vision = vw_local;
        return 0;
    }
    (void)cudaGetLastError();
    uint8_t *pinned = NULL;
    if (cudaHostAlloc((void **)&pinned, vw_local.host_blob_size, cudaHostAllocDefault) != cudaSuccess) {
        fprintf(stderr, "qw_weights: cudaHostAlloc(%zu) for vision_bf16.bin failed\n", vw_local.host_blob_size);
        munmap(vm, map_sz);
        return -1;
    }
    memcpy(pinned, vm, vw_local.host_blob_size);
    munmap(vm, map_sz);
    vw_local.host_blob = pinned;
    vw_local.host_blob_mmap = 0;
    vw_local.host_blob_mmap_size = 0;
    vw_local.loaded = 1;
    w->vision = vw_local;
    return 0;
}

qw_weights *qw_weights_open(const char *weights_dir, int upload_to_gpu) {
    return qw_weights_open_dense(weights_dir, upload_to_gpu, 0);
}

void qw_weights_release_upload_ring(void) {
    pthread_mutex_lock(&g_ring_mu);
    upload_ring_destroy(&g_ring);
    pthread_mutex_unlock(&g_ring_mu);
}

void qw_weights_close(qw_weights *w) {
    if (!w) return;
    /* Stop and join any async prefault workers strictly before unmapping embed_map / ple_map! */
    qw_weights_stop_bg_prefault(w);
    qw_weights_release_upload_ring();
    free_vision_storage(w);
    free_mtp_storage(w);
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
