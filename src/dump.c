#define _POSIX_C_SOURCE 200809L
#include "dump.h"
#include "fp_formats.h"

#include <cuda_runtime.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int mkdir_p(const char *path) {
    char tmp[512];
    size_t len = strlen(path);
    if (len == 0 || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

qw_dumper *qw_dumper_open(const char *dir) {
    if (!dir || strlen(dir) >= 440) return NULL;
    if (mkdir_p(dir) != 0) return NULL;
    char mpath[576];
    snprintf(mpath, sizeof(mpath), "%s/manifest.json", dir);
    (void)remove(mpath);
    qw_dumper *d = (qw_dumper *)calloc(1, sizeof(qw_dumper));
    if (!d) return NULL;
    strncpy(d->dir, dir, sizeof(d->dir) - 1);
    return d;
}

void qw_dumper_close(qw_dumper *d) {
    if (!d) return;
    for (int i = 0; i < d->n_entries; i++) {
        if (d->entries[i].fp) fclose(d->entries[i].fp);
    }
    free(d->f32_tmp);
    free(d->bf16_tmp);
    free(d->i32_tmp);
    free(d);
}

static qw_dump_entry *get_entry(
    qw_dumper *d,
    const char *name,
    const char *kind,
    const char *dtype,
    int layer,
    int width,
    int pos
) {
    for (int i = 0; i < d->n_entries; i++) {
        if (strcmp(d->entries[i].name, name) == 0) {
            qw_dump_entry *e = &d->entries[i];
            if (e->pos_end != pos || e->width != width) {
                fprintf(stderr, "qw_dumper: non-contiguous pos on %s (end=%d got=%d)\n",
                        name, e->pos_end, pos);
                return NULL;
            }
            return e;
        }
    }
    if (d->n_entries >= QW_DUMP_MAX_TENSORS) return NULL;
    qw_dump_entry *e = &d->entries[d->n_entries++];
    memset(e, 0, sizeof(*e));
    strncpy(e->name, name, sizeof(e->name) - 1);
    strncpy(e->kind, kind, sizeof(e->kind) - 1);
    strncpy(e->dtype, dtype, sizeof(e->dtype) - 1);
    e->layer = layer;
    e->width = width;
    e->pos_start = pos;
    e->pos_end = pos;

    char path[576];
    snprintf(path, sizeof(path), "%s/%s.bin", d->dir, name);
    e->fp = fopen(path, "wb");
    if (!e->fp) {
        fprintf(stderr, "qw_dumper: failed to create %s\n", path);
        d->n_entries--;
        return NULL;
    }
    return e;
}

int qw_dumper_append_bf16_gpu(
    qw_dumper *d,
    const char *name,
    const char *kind,
    int layer,
    const uint16_t *d_ptr,
    int width,
    int pos
) {
    if (!d || !name || !kind || !d_ptr || width <= 0) return -1;
    if (width > d->bf16_tmp_cap) {
        uint16_t *nb = (uint16_t *)realloc(d->bf16_tmp, (size_t)width * sizeof(uint16_t));
        if (!nb) return -1;
        d->bf16_tmp = nb;
        d->bf16_tmp_cap = width;
    }
    if (width > d->f32_tmp_cap) {
        float *nf = (float *)realloc(d->f32_tmp, (size_t)width * sizeof(float));
        if (!nf) return -1;
        d->f32_tmp = nf;
        d->f32_tmp_cap = width;
    }
    if (cudaMemcpy(d->bf16_tmp, d_ptr, (size_t)width * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -1;
    }
    for (int i = 0; i < width; i++) {
        d->f32_tmp[i] = qw_bf16_to_f32(d->bf16_tmp[i]);
    }
    qw_dump_entry *e = get_entry(d, name, kind, "float32", layer, width, pos);
    if (!e) return -1;
    if (fwrite(d->f32_tmp, sizeof(float), (size_t)width, e->fp) != (size_t)width) return -1;
    e->pos_end++;
    return 0;
}

int qw_dumper_append_f32_gpu(
    qw_dumper *d,
    const char *name,
    const char *kind,
    int layer,
    const float *d_ptr,
    int width,
    int pos
) {
    if (!d || !name || !kind || !d_ptr || width <= 0) return -1;
    if (width > d->f32_tmp_cap) {
        float *nf = (float *)realloc(d->f32_tmp, (size_t)width * sizeof(float));
        if (!nf) return -1;
        d->f32_tmp = nf;
        d->f32_tmp_cap = width;
    }
    if (cudaMemcpy(d->f32_tmp, d_ptr, (size_t)width * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -1;
    }
    qw_dump_entry *e = get_entry(d, name, kind, "float32", layer, width, pos);
    if (!e) return -1;
    if (fwrite(d->f32_tmp, sizeof(float), (size_t)width, e->fp) != (size_t)width) return -1;
    e->pos_end++;
    return 0;
}

int qw_dumper_append_i32_gpu(
    qw_dumper *d,
    const char *name,
    const char *kind,
    int layer,
    const int32_t *d_ptr,
    int width,
    int pos
) {
    if (!d || !name || !kind || !d_ptr || width <= 0) return -1;
    if (width > d->i32_tmp_cap) {
        int32_t *ni = (int32_t *)realloc(d->i32_tmp, (size_t)width * sizeof(int32_t));
        if (!ni) return -1;
        d->i32_tmp = ni;
        d->i32_tmp_cap = width;
    }
    if (cudaMemcpy(d->i32_tmp, d_ptr, (size_t)width * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -1;
    }
    qw_dump_entry *e = get_entry(d, name, kind, "int32", layer, width, pos);
    if (!e) return -1;
    if (fwrite(d->i32_tmp, sizeof(int32_t), (size_t)width, e->fp) != (size_t)width) return -1;
    e->pos_end++;
    return 0;
}

static int kind_rank(const char *kind) {
    if (strcmp(kind, "in") == 0) return 0;
    if (strcmp(kind, "ple") == 0) return 1;
    if (strcmp(kind, "qsa_idx") == 0) return 2;
    if (strcmp(kind, "attn") == 0) return 3;
    if (strcmp(kind, "router") == 0) return 4;
    if (strcmp(kind, "mlp") == 0) return 5;
    if (strcmp(kind, "out") == 0) return 6;
    if (strcmp(kind, "final_hidden") == 0) return 7;
    if (strcmp(kind, "logits") == 0) return 8;
    return 99;
}

static int cmp_entry(const void *a, const void *b) {
    const qw_dump_entry *ea = *(const qw_dump_entry *const *)a;
    const qw_dump_entry *eb = *(const qw_dump_entry *const *)b;
    if (ea->layer != eb->layer) return (ea->layer > eb->layer) - (ea->layer < eb->layer);
    int ra = kind_rank(ea->kind);
    int rb = kind_rank(eb->kind);
    if (ra != rb) return (ra > rb) - (ra < rb);
    return strcmp(ea->name, eb->name);
}

int qw_dumper_write_manifest(
    qw_dumper *d,
    const char *prompt_id,
    const char *kind,
    const int32_t *tokens,
    int n_tokens,
    int prompt_len,
    const int32_t *generated,
    int n_generated
) {
    if (!d || !prompt_id || !kind || (n_tokens > 0 && !tokens)) return -1;
    for (int i = 0; i < d->n_entries; i++) {
        if (d->entries[i].fp) fflush(d->entries[i].fp);
    }

    const qw_dump_entry *sorted[QW_DUMP_MAX_TENSORS];
    for (int i = 0; i < d->n_entries; i++) sorted[i] = &d->entries[i];
    qsort(sorted, (size_t)d->n_entries, sizeof(sorted[0]), cmp_entry);

    char path[576];
    snprintf(path, sizeof(path), "%s/manifest.json", d->dir);
    FILE *f = fopen(path, "w");
    if (!f) return -1;

    fprintf(f, "{\n");
    fprintf(f, " \"prompt_id\": \"%s\",\n", prompt_id);
    fprintf(f, " \"kind\": \"%s\",\n", kind);
    if (prompt_len >= 0) {
        fprintf(f, " \"prompt_len\": %d,\n", prompt_len);
    }
    fprintf(f, " \"tokens\": [");
    for (int i = 0; i < n_tokens; i++) {
        fprintf(f, "%s%d", (i == 0) ? "" : ", ", tokens[i]);
    }
    fprintf(f, "],\n");
    if (generated && n_generated > 0) {
        fprintf(f, " \"generated\": [");
        for (int i = 0; i < n_generated; i++) {
            fprintf(f, "%s%d", (i == 0) ? "" : ", ", generated[i]);
        }
        fprintf(f, "],\n");
    }
    fprintf(f, " \"tensors\": [\n");
    for (int i = 0; i < d->n_entries; i++) {
        const qw_dump_entry *e = sorted[i];
        int rows = e->pos_end - e->pos_start;
        fprintf(f,
                "  {\"name\": \"%s\", \"file\": \"%s.bin\", \"dtype\": \"%s\", "
                "\"shape\": [%d, %d], \"positions\": [%d, %d], \"kind\": \"%s\", \"layer\": %d}%s\n",
                e->name, e->name, e->dtype, rows, e->width, e->pos_start, e->pos_end,
                e->kind, e->layer, (i + 1 < d->n_entries) ? "," : "");
    }
    fprintf(f, " ]\n}\n");
    fclose(f);
    return 0;
}
