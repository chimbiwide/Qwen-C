#ifndef QWEN_DUMP_H
#define QWEN_DUMP_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define QW_DUMP_MAX_TENSORS 256

typedef struct {
    char name[48];
    char kind[24];
    char dtype[16]; /* "float32" or "int32" */
    int layer;
    int width;
    int pos_start;
    int pos_end;
    FILE *fp;
} qw_dump_entry;

typedef struct {
    char dir[512];
    int n_entries;
    qw_dump_entry entries[QW_DUMP_MAX_TENSORS];
    float *f32_tmp;
    int f32_tmp_cap;
    uint16_t *bf16_tmp;
    int bf16_tmp_cap;
    int32_t *i32_tmp;
    int i32_tmp_cap;
} qw_dumper;

qw_dumper *qw_dumper_open(const char *dir);
void qw_dumper_close(qw_dumper *d);

int qw_dumper_append_bf16_gpu(
    qw_dumper *d,
    const char *name,
    const char *kind,
    int layer,
    const uint16_t *d_ptr,
    int width,
    int pos
);

int qw_dumper_append_f32_gpu(
    qw_dumper *d,
    const char *name,
    const char *kind,
    int layer,
    const float *d_ptr,
    int width,
    int pos
);

int qw_dumper_append_i32_gpu(
    qw_dumper *d,
    const char *name,
    const char *kind,
    int layer,
    const int32_t *d_ptr,
    int width,
    int pos
);

int qw_dumper_write_manifest(
    qw_dumper *d,
    const char *prompt_id,
    const char *kind,
    const int32_t *tokens,
    int n_tokens,
    int prompt_len,
    const int32_t *generated,
    int n_generated
);

#endif
