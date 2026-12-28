#define _DEFAULT_SOURCE
#include "weights_internal.h"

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

/* 4 x 4 MiB = 16 MiB ring stays L3-resident so PCIe Gen4 H2D reads directly from LLC (~18.4 GB/s). */
#define UPLOAD_RING_SLOTS 4
#define UPLOAD_SLOT_BYTES (4ULL * 1024u * 1024u)
#define UPLOAD_PREAD_THREADS 4

QW_WINT_HIDDEN int qw_wint_join_path(char *dst, size_t dst_sz, const char *dir, const char *name) {
    int n = snprintf(dst, dst_sz, "%s/%s", dir, name);
    return (n > 0 && (size_t)n < dst_sz) ? 0 : -1;
}

QW_WINT_HIDDEN char *qw_wint_read_text_file(const char *path, size_t *out_len) {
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

QW_WINT_HIDDEN int qw_wint_mmap_readonly(const char *path, void **out_map, size_t *out_size) {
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

QW_WINT_HIDDEN int qw_wint_pread_parallel(int fd, uint8_t *dst, size_t file_off, size_t len) {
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

QW_WINT_HIDDEN int qw_wint_upload_ring_sync(void) {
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

QW_WINT_HIDDEN int qw_wint_upload_file_to_gpu_ex(
    const char *path,
    void **out_gpu,
    size_t *out_size,
    int sync_stream
) {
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

void qw_weights_release_upload_ring(void) {
    pthread_mutex_lock(&g_ring_mu);
    upload_ring_destroy(&g_ring);
    pthread_mutex_unlock(&g_ring_mu);
}
