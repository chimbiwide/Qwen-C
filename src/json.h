#ifndef QWEN_JSON_H
#define QWEN_JSON_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    QW_JSON_NULL = 0,
    QW_JSON_BOOL,
    QW_JSON_NUM,
    QW_JSON_STR,
    QW_JSON_ARRAY,
    QW_JSON_OBJECT,
} qw_json_type;

typedef struct qw_json qw_json;

struct qw_json {
    qw_json_type type;
    int bool_val;
    int64_t int_val;
    double num_val;
    int is_int;
    char *str_val;
    size_t len;
    qw_json *items;
    char **keys;
};

qw_json *qw_json_parse(const char *text, size_t len);
void qw_json_free(qw_json *v);

const qw_json *qw_json_get(const qw_json *obj, const char *key);
const qw_json *qw_json_at(const qw_json *arr, size_t idx);
int qw_json_as_str(const qw_json *v, const char **out);
int qw_json_as_i64(const qw_json *v, int64_t *out);
int qw_json_as_f64(const qw_json *v, double *out);

#endif
