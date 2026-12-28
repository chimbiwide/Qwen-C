#define _DEFAULT_SOURCE
#include "weights_internal.h"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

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
    const qw_tensor_desc *d = qw_wint_find_desc(descs, n_descs, name);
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
    if (qw_wint_join_path(path, sizeof(path), weights_dir, "manifest_vision.json") != 0) return -1;
    size_t text_len = 0;
    char *text = qw_wint_read_text_file(path, &text_len);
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
              qw_wint_req_i64(root, "format_version", &fmt_ver) == 0 && fmt_ver == 1 &&
              qw_json_as_i64(qw_json_get(root, "blocks_base_offset"), &b_base) == 0 &&
              qw_json_as_i64(qw_json_get(root, "block_stride"), &b_stride) == 0 &&
              qw_json_as_i64(qw_json_get(root, "merger_base_offset"), &m_base) == 0 &&
              qw_json_as_i64(qw_json_get(root, "merger_bytes"), &m_bytes) == 0 &&
              qw_wint_req_i64(vcfg_j, "depth", &vc.depth) == 0 &&
              qw_wint_req_i64(vcfg_j, "hidden_size", &vc.hidden_size) == 0 &&
              qw_wint_req_i64(vcfg_j, "intermediate_size", &vc.intermediate_size) == 0 &&
              qw_wint_req_i64(vcfg_j, "num_heads", &vc.num_heads) == 0 &&
              qw_wint_req_i64(vcfg_j, "out_hidden_size", &vc.out_hidden_size) == 0 &&
              qw_wint_req_i64(vcfg_j, "patch_size", &vc.patch_size) == 0 &&
              qw_wint_req_i64(vcfg_j, "temporal_patch_size", &vc.temporal_patch_size) == 0 &&
              qw_wint_req_i64(vcfg_j, "spatial_merge_size", &vc.spatial_merge_size) == 0 &&
              qw_wint_req_i64(vcfg_j, "num_position_embeddings", &vc.num_position_embeddings) == 0 &&
              qw_wint_req_i64(vcfg_j, "image_token_id", &vc.image_token_id) == 0 &&
              qw_wint_req_i64(vcfg_j, "vision_start_token_id", &vc.vision_start_token_id) == 0 &&
              qw_wint_req_i64(vcfg_j, "vision_end_token_id", &vc.vision_end_token_id) == 0 &&
              qw_wint_parse_descs_into(root, &vdescs, &n_vdescs) == 0);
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

    if (qw_wint_join_path(path, sizeof(path), weights_dir, "vision_bf16.bin") != 0) {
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
    if (qw_wint_pread_parallel(fd, (uint8_t *)vm, 0, fsz) != 0) {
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

QW_WINT_HIDDEN void qw_wint_vis_prefetch_notify_cuda_ready(void) {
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
