#include "json.h"

#include <ctype.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *s;
    size_t len;
    size_t pos;
    int depth;
} parser;

static const int MAX_DEPTH = 64;

static void skip_ws(parser *p) {
    while (p->pos < p->len) {
        unsigned char c = (unsigned char)p->s[p->pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            p->pos++;
        } else {
            break;
        }
    }
}

static int parse_value(parser *p, qw_json *out);

static void free_value_contents(qw_json *v) {
    if (!v) return;
    if (v->type == QW_JSON_STR) {
        free(v->str_val);
    } else if (v->type == QW_JSON_ARRAY) {
        for (size_t i = 0; i < v->len; i++) {
            free_value_contents(&v->items[i]);
        }
        free(v->items);
    } else if (v->type == QW_JSON_OBJECT) {
        for (size_t i = 0; i < v->len; i++) {
            free(v->keys[i]);
            free_value_contents(&v->items[i]);
        }
        free(v->keys);
        free(v->items);
    }
    memset(v, 0, sizeof(*v));
}

void qw_json_free(qw_json *v) {
    if (!v) return;
    free_value_contents(v);
    free(v);
}

static int parse_hex4(parser *p, uint32_t *out) {
    if (p->pos + 4 > p->len) return -1;
    uint32_t val = 0;
    for (int i = 0; i < 4; i++) {
        char c = p->s[p->pos++];
        val <<= 4;
        if (c >= '0' && c <= '9') val |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') val |= (uint32_t)(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') val |= (uint32_t)(10 + c - 'A');
        else return -1;
    }
    *out = val;
    return 0;
}

static int append_byte(char **buf, size_t *len, size_t *cap, char ch) {
    if (*len + 2 > *cap) {
        if (*cap > SIZE_MAX / 2) return -1;
        size_t ncap = (*cap == 0) ? 32 : (*cap * 2);
        char *nbuf = (char *)realloc(*buf, ncap);
        if (!nbuf) return -1;
        *buf = nbuf;
        *cap = ncap;
    }
    (*buf)[(*len)++] = ch;
    return 0;
}

static int append_utf8(char **buf, size_t *len, size_t *cap, uint32_t cp) {
    if (cp < 0x80u) {
        return append_byte(buf, len, cap, (char)cp);
    }
    if (cp < 0x800u) {
        if (append_byte(buf, len, cap, (char)(0xC0u | (cp >> 6))) != 0) return -1;
        return append_byte(buf, len, cap, (char)(0x80u | (cp & 0x3Fu)));
    }
    if (cp < 0x10000u) {
        if (append_byte(buf, len, cap, (char)(0xE0u | (cp >> 12))) != 0) return -1;
        if (append_byte(buf, len, cap, (char)(0x80u | ((cp >> 6) & 0x3Fu))) != 0) return -1;
        return append_byte(buf, len, cap, (char)(0x80u | (cp & 0x3Fu)));
    }
    if (append_byte(buf, len, cap, (char)(0xF0u | (cp >> 18))) != 0) return -1;
    if (append_byte(buf, len, cap, (char)(0x80u | ((cp >> 12) & 0x3Fu))) != 0) return -1;
    if (append_byte(buf, len, cap, (char)(0x80u | ((cp >> 6) & 0x3Fu))) != 0) return -1;
    return append_byte(buf, len, cap, (char)(0x80u | (cp & 0x3Fu)));
}

static int parse_raw_string(parser *p, char **out_str, size_t *out_len) {
    if (p->pos >= p->len || p->s[p->pos] != '"') return -1;
    p->pos++;

    char *buf = NULL;
    size_t len = 0;
    size_t cap = 0;

    while (p->pos < p->len) {
        char c = p->s[p->pos++];
        if (c == '"') {
            if (append_byte(&buf, &len, &cap, '\0') != 0) {
                free(buf);
                return -1;
            }
            *out_str = buf;
            if (out_len) *out_len = len - 1;
            return 0;
        }
        if ((unsigned char)c < 0x20u) {
            free(buf);
            return -1;
        }
        if (c == '\\') {
            if (p->pos >= p->len) {
                free(buf);
                return -1;
            }
            char esc = p->s[p->pos++];
            switch (esc) {
                case '"':  c = '"';  break;
                case '\\': c = '\\'; break;
                case '/':  c = '/';  break;
                case 'b':  c = '\b'; break;
                case 'f':  c = '\f'; break;
                case 'n':  c = '\n'; break;
                case 'r':  c = '\r'; break;
                case 't':  c = '\t'; break;
                case 'u': {
                    uint32_t cp = 0;
                    if (parse_hex4(p, &cp) != 0) {
                        free(buf);
                        return -1;
                    }
                    if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        free(buf);
                        return -1;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (p->pos + 2 > p->len || p->s[p->pos] != '\\' || p->s[p->pos + 1] != 'u') {
                            free(buf);
                            return -1;
                        }
                        p->pos += 2;
                        uint32_t lo = 0;
                        if (parse_hex4(p, &lo) != 0 || lo < 0xDC00u || lo > 0xDFFFu) {
                            free(buf);
                            return -1;
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    }
                    if (append_utf8(&buf, &len, &cap, cp) != 0) {
                        free(buf);
                        return -1;
                    }
                    continue;
                }
                default:
                    free(buf);
                    return -1;
            }
        }
        if (append_byte(&buf, &len, &cap, c) != 0) {
            free(buf);
            return -1;
        }
    }
    free(buf);
    return -1;
}

static int parse_number(parser *p, qw_json *out) {
    size_t start = p->pos;
    int is_float = 0;

    if (p->pos < p->len && p->s[p->pos] == '-') p->pos++;
    if (p->pos >= p->len || !isdigit((unsigned char)p->s[p->pos])) return -1;
    if (p->s[p->pos] == '0') {
        p->pos++;
    } else {
        while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
    }
    if (p->pos < p->len && p->s[p->pos] == '.') {
        is_float = 1;
        p->pos++;
        if (p->pos >= p->len || !isdigit((unsigned char)p->s[p->pos])) return -1;
        while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
    }
    if (p->pos < p->len && (p->s[p->pos] == 'e' || p->s[p->pos] == 'E')) {
        is_float = 1;
        p->pos++;
        if (p->pos < p->len && (p->s[p->pos] == '+' || p->s[p->pos] == '-')) p->pos++;
        if (p->pos >= p->len || !isdigit((unsigned char)p->s[p->pos])) return -1;
        while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
    }

    size_t n = p->pos - start;
    char stack_buf[64];
    char *tmp = (n < sizeof(stack_buf)) ? stack_buf : (char *)malloc(n + 1);
    if (!tmp) return -1;
    memcpy(tmp, p->s + start, n);
    tmp[n] = '\0';

    out->type = QW_JSON_NUM;
    errno = 0;
    char *endptr = NULL;
    out->num_val = strtod(tmp, &endptr);
    if (errno == ERANGE || endptr != tmp + n) {
        if (tmp != stack_buf) free(tmp);
        return -1;
    }

    if (!is_float) {
        errno = 0;
        long long iv = strtoll(tmp, &endptr, 10);
        if (errno == 0 && endptr == tmp + n) {
            out->int_val = (int64_t)iv;
            out->is_int = 1;
        }
    }
    if (tmp != stack_buf) free(tmp);
    return 0;
}

static int parse_array(parser *p, qw_json *out) {
    p->pos++; /* '[' */
    skip_ws(p);

    out->type = QW_JSON_ARRAY;
    if (p->pos < p->len && p->s[p->pos] == ']') {
        p->pos++;
        return 0;
    }

    size_t cap = 0;
    while (1) {
        if (out->len == cap) {
            size_t ncap = (cap == 0) ? 8 : (cap * 2);
            qw_json *nitems = (qw_json *)realloc(out->items, ncap * sizeof(qw_json));
            if (!nitems) {
                free_value_contents(out);
                return -1;
            }
            out->items = nitems;
            cap = ncap;
        }
        memset(&out->items[out->len], 0, sizeof(qw_json));
        if (parse_value(p, &out->items[out->len]) != 0) {
            free_value_contents(out);
            return -1;
        }
        out->len++;

        skip_ws(p);
        if (p->pos >= p->len) {
            free_value_contents(out);
            return -1;
        }
        if (p->s[p->pos] == ']') {
            p->pos++;
            return 0;
        }
        if (p->s[p->pos] != ',') {
            free_value_contents(out);
            return -1;
        }
        p->pos++;
        skip_ws(p);
    }
}

static int parse_object(parser *p, qw_json *out) {
    p->pos++; /* '{' */
    skip_ws(p);

    out->type = QW_JSON_OBJECT;
    if (p->pos < p->len && p->s[p->pos] == '}') {
        p->pos++;
        return 0;
    }

    size_t cap = 0;
    while (1) {
        if (out->len == cap) {
            size_t ncap = (cap == 0) ? 8 : (cap * 2);
            char **nkeys = (char **)realloc(out->keys, ncap * sizeof(char *));
            if (!nkeys) {
                free_value_contents(out);
                return -1;
            }
            out->keys = nkeys;
            qw_json *nitems = (qw_json *)realloc(out->items, ncap * sizeof(qw_json));
            if (!nitems) {
                free_value_contents(out);
                return -1;
            }
            out->items = nitems;
            cap = ncap;
        }

        char *key = NULL;
        if (parse_raw_string(p, &key, NULL) != 0) {
            free_value_contents(out);
            return -1;
        }
        skip_ws(p);
        if (p->pos >= p->len || p->s[p->pos] != ':') {
            free(key);
            free_value_contents(out);
            return -1;
        }
        p->pos++;
        skip_ws(p);

        out->keys[out->len] = key;
        memset(&out->items[out->len], 0, sizeof(qw_json));
        if (parse_value(p, &out->items[out->len]) != 0) {
            out->len++;
            free_value_contents(out);
            return -1;
        }
        out->len++;

        skip_ws(p);
        if (p->pos >= p->len) {
            free_value_contents(out);
            return -1;
        }
        if (p->s[p->pos] == '}') {
            p->pos++;
            return 0;
        }
        if (p->s[p->pos] != ',') {
            free_value_contents(out);
            return -1;
        }
        p->pos++;
        skip_ws(p);
    }
}

static int parse_value(parser *p, qw_json *out) {
    skip_ws(p);
    if (p->pos >= p->len) return -1;
    if (p->depth >= MAX_DEPTH) return -1;

    char c = p->s[p->pos];
    if (c == '{') {
        p->depth++;
        int rc = parse_object(p, out);
        p->depth--;
        return rc;
    }
    if (c == '[') {
        p->depth++;
        int rc = parse_array(p, out);
        p->depth--;
        return rc;
    }
    if (c == '"') {
        out->type = QW_JSON_STR;
        return parse_raw_string(p, &out->str_val, &out->len);
    }
    if (c == '-' || isdigit((unsigned char)c)) {
        return parse_number(p, out);
    }
    if (p->pos + 4 <= p->len && memcmp(p->s + p->pos, "true", 4) == 0) {
        p->pos += 4;
        out->type = QW_JSON_BOOL;
        out->bool_val = 1;
        return 0;
    }
    if (p->pos + 5 <= p->len && memcmp(p->s + p->pos, "false", 5) == 0) {
        p->pos += 5;
        out->type = QW_JSON_BOOL;
        out->bool_val = 0;
        return 0;
    }
    if (p->pos + 4 <= p->len && memcmp(p->s + p->pos, "null", 4) == 0) {
        p->pos += 4;
        out->type = QW_JSON_NULL;
        return 0;
    }
    return -1;
}

qw_json *qw_json_parse(const char *text, size_t len) {
    if (!text) return NULL;
    qw_json *root = (qw_json *)calloc(1, sizeof(qw_json));
    if (!root) return NULL;

    parser p = {text, len, 0, 0};
    if (parse_value(&p, root) != 0) {
        qw_json_free(root);
        return NULL;
    }
    skip_ws(&p);
    if (p.pos != p.len) {
        qw_json_free(root);
        return NULL;
    }
    return root;
}

const qw_json *qw_json_get(const qw_json *obj, const char *key) {
    if (!obj || obj->type != QW_JSON_OBJECT || !key) return NULL;
    for (size_t i = 0; i < obj->len; i++) {
        if (strcmp(obj->keys[i], key) == 0) {
            return &obj->items[i];
        }
    }
    return NULL;
}

const qw_json *qw_json_at(const qw_json *arr, size_t idx) {
    if (!arr || arr->type != QW_JSON_ARRAY || idx >= arr->len) return NULL;
    return &arr->items[idx];
}

int qw_json_as_str(const qw_json *v, const char **out) {
    if (!v || v->type != QW_JSON_STR) return -1;
    *out = v->str_val;
    return 0;
}

int qw_json_as_i64(const qw_json *v, int64_t *out) {
    if (!v || v->type != QW_JSON_NUM || !v->is_int) return -1;
    *out = v->int_val;
    return 0;
}

int qw_json_as_f64(const qw_json *v, double *out) {
    if (!v || v->type != QW_JSON_NUM) return -1;
    *out = v->num_val;
    return 0;
}
