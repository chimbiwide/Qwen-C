#ifndef QWEN_WEIGHTS_INTERNAL_H
#define QWEN_WEIGHTS_INTERNAL_H

#include "json.h"
#include "weights.h"

#include <stddef.h>
#include <stdint.h>

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

#define QW_WINT_HIDDEN __attribute__((visibility("hidden")))

/* Host/GPU I/O and upload ring helpers (upload.c). */
QW_WINT_HIDDEN int qw_wint_join_path(char *dst, size_t dst_sz, const char *dir, const char *name);
QW_WINT_HIDDEN char *qw_wint_read_text_file(const char *path, size_t *out_len);
QW_WINT_HIDDEN int qw_wint_mmap_readonly(const char *path, void **out_map, size_t *out_size);
QW_WINT_HIDDEN int qw_wint_pread_parallel(int fd, uint8_t *dst, size_t file_off, size_t len);
QW_WINT_HIDDEN int qw_wint_upload_ring_sync(void);
QW_WINT_HIDDEN int qw_wint_upload_file_to_gpu_ex(
    const char *path,
    void **out_gpu,
    size_t *out_size,
    int sync_stream
);

/* Manifest parsing and descriptor lookup helpers (loader.c). */
QW_WINT_HIDDEN int qw_wint_req_i64(const qw_json *obj, const char *key, int *out);
QW_WINT_HIDDEN int qw_wint_parse_descs_into(
    const qw_json *root,
    qw_tensor_desc **out_descs,
    size_t *out_n
);
QW_WINT_HIDDEN const qw_tensor_desc *qw_wint_find_desc(
    const qw_tensor_desc *descs,
    size_t n_descs,
    const char *name
);

/* Packed dense/expert/PLE/MTP binding and cleanup helpers (packed.c). */
QW_WINT_HIDDEN int qw_wint_bind_all(qw_weights *w);
QW_WINT_HIDDEN void qw_wint_free_mtp_storage(qw_weights *w);

/* Vision prefetch synchronization helper (vision_weights.c). */
QW_WINT_HIDDEN void qw_wint_vis_prefetch_notify_cuda_ready(void);

#endif
