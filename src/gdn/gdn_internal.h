#ifndef QWEN_GDN_INTERNAL_H
#define QWEN_GDN_INTERNAL_H

#include "gdn_state.h"

#define QW_GDN_INT_HIDDEN __attribute__((visibility("hidden")))

QW_GDN_INT_HIDDEN size_t qw_gdn_int_blob_map_bytes(void);
QW_GDN_INT_HIDDEN uint8_t *qw_gdn_int_blob_alloc_standalone(void);
QW_GDN_INT_HIDDEN void qw_gdn_int_blob_unmap(uint8_t *blob);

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
);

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
);

#endif
