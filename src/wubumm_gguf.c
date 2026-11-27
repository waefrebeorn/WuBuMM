/*
 * wubumm_gguf.c — WuBuMM engine: GGUF weight loader for H3 model.
 *
 * Self-contained GGUF reader. Supports Q2_K, Q4_K, Q5_K dequantization.
 * Uses mmap for zero-copy access to the 7.6GB H3 file.
 */
#include "wubumm_gguf.h"
#include "wubumm_gguf_dequant.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

/* ---- platform mmap ---- */
static void *platform_mmap(const char *path, size_t *size, int *fd) {
#ifdef _WIN32
    HANDLE hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER sz;
    GetFileSizeEx(hFile, &sz);
    *size = (size_t)sz.QuadPart;
    HANDLE hMap = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMap) { CloseHandle(hFile); return NULL; }
    void *p = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hMap);
    *fd = (int)(uintptr_t)hFile;
    return p;
#else
    int f = open(path, O_RDONLY);
    if (f < 0) return NULL;
    struct stat st;
    fstat(f, &st);
    *size = (size_t)st.st_size;
    void *p = mmap(NULL, *size, PROT_READ, MAP_PRIVATE, f, 0);
    if (p == MAP_FAILED) { close(f); return NULL; }
    *fd = f;
    return p;
#endif
}

static void platform_munmap(void *p, size_t size, int fd) {
#ifdef _WIN32
    UnmapViewOfFile(p);
    CloseHandle((HANDLE)(uintptr_t)fd);
#else
    munmap(p, size);
    close(fd);
#endif
}

/* ---- FP16 decode ---- */
static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (h >> 15) & 1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f32;
    if (exp == 0) {
        if (mant == 0) f32 = sign << 31;
        else { exp = 1; while (!(mant & 0x400)) { mant <<= 1; exp--; }
               mant &= 0x3FF; f32 = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13); }
    } else if (exp == 31) {
        f32 = (sign << 31) | 0x7F800000 | (mant << 13);
    } else {
        f32 = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float result; memcpy(&result, &f32, 4); return result;
}

/* ---- Q2_K dequantize ---- */
static void dequantize_q2_k(const uint8_t *src, float *dst, int n) {
    int blocks = n / 256;
    for (int b = 0; b < blocks; b++) {
        const uint8_t *block = src + (size_t)b * 84;
        const uint8_t *scales = block;
        const uint8_t *qs = block + 16;
        float d = fp16_to_fp32((uint16_t)(block[80] | (block[81] << 8)));
        float dmin = fp16_to_fp32((uint16_t)(block[82] | (block[83] << 8)));
        for (int group = 0; group < 16; group++) {
            uint8_t scale_byte = scales[group];
            float dl = d * (float)(scale_byte & 0xF);
            float ml = dmin * (float)(scale_byte >> 4);
            for (int i = 0; i < 16; i++) {
                int idx = group * 16 + i;
                int byte_idx = idx / 4;
                int bit_offset = (idx % 4) * 2;
                uint8_t q = (qs[byte_idx] >> bit_offset) & 3;
                dst[b * 256 + group * 16 + i] = dl * (float)q - ml;
            }
        }
    }
}

/* ---- string helpers ---- */
static char *gguf_read_string(const uint8_t *data, uint64_t *pos, uint64_t size) {
    if (*pos + 8 > size) return NULL;
    uint64_t len = *(const uint64_t *)(data + *pos);
    *pos += 8;
    if (*pos + len > size) return NULL;
    char *s = (char *)malloc(len + 1);
    if (!s) return NULL;
    memcpy(s, data + *pos, len);
    s[len] = '\0';
    *pos += len;
    return s;
}

/* ---- open ---- */
gguf_ctx_t *gguf_open(const char *path) {
    if (!path) return NULL;
    gguf_ctx_t *ctx = (gguf_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;

    ctx->data = platform_mmap(path, &ctx->size, &ctx->fd);
    if (!ctx->data) { free(ctx); return NULL; }

    uint8_t *d = (uint8_t *)ctx->data;
    uint64_t pos = 0;

    /* magic + version */
    if (pos + 8 > ctx->size) { gguf_close(ctx); return NULL; }
    ctx->magic = *(uint32_t *)(d + pos); pos += 4;
    ctx->version = *(uint32_t *)(d + pos); pos += 4;
    if (ctx->magic != 0x46554747) {
        fprintf(stderr, "gguf: bad magic 0x%08X\n", ctx->magic);
        gguf_close(ctx); return NULL;
    }

    /* n_tensors + n_kv */
    if (pos + 16 > ctx->size) { gguf_close(ctx); return NULL; }
    ctx->n_tensors = *(uint64_t *)(d + pos); pos += 8;
    ctx->n_kv = *(uint64_t *)(d + pos); pos += 8;

    /* key-value */
    ctx->keys = (char **)calloc(ctx->n_kv, sizeof(char *));
    ctx->value_types = (uint8_t *)calloc(ctx->n_kv, 1);
    ctx->values = (void **)calloc(ctx->n_kv, sizeof(void *));
    if (!ctx->keys || !ctx->value_types || !ctx->values) { gguf_close(ctx); return NULL; }

    for (uint64_t i = 0; i < ctx->n_kv; i++) {
        ctx->keys[i] = gguf_read_string(d, &pos, ctx->size);
        if (!ctx->keys[i]) { gguf_close(ctx); return NULL; }
        /* GGUF v3: value type is uint32, not uint8 */
        if (pos + 4 > ctx->size) { gguf_close(ctx); return NULL; }
        uint32_t vt = *(uint32_t *)(d + pos); pos += 4;
        ctx->value_types[i] = (uint8_t)vt;
        switch (vt) {
            case GGUF_TYPE_UINT8:  ctx->values[i] = (void *)(uintptr_t)d[pos]; pos += 1; break;
            case GGUF_TYPE_INT8:   ctx->values[i] = (void *)(uintptr_t)(int8_t)d[pos]; pos += 1; break;
            case GGUF_TYPE_UINT16: ctx->values[i] = (void *)(uintptr_t)*(uint16_t*)(d+pos); pos += 2; break;
            case GGUF_TYPE_INT16:  ctx->values[i] = (void *)(uintptr_t)(int16_t)*(int16_t*)(d+pos); pos += 2; break;
            case GGUF_TYPE_UINT32: ctx->values[i] = (void *)(uintptr_t)*(uint32_t*)(d+pos); pos += 4; break;
            case GGUF_TYPE_INT32:  ctx->values[i] = (void *)(uintptr_t)(int32_t)*(int32_t*)(d+pos); pos += 4; break;
            case GGUF_TYPE_FLOAT32: {
                float *v = (float *)malloc(sizeof(float)); *v = *(float*)(d+pos);
                ctx->values[i] = v; pos += 4; break;
            }
            case GGUF_TYPE_BOOL:   ctx->values[i] = (void *)(uintptr_t)d[pos]; pos += 1; break;
            case GGUF_TYPE_STRING: ctx->values[i] = gguf_read_string(d, &pos, ctx->size); break;
            case GGUF_TYPE_INT64:  ctx->values[i] = (void *)(uintptr_t)(int64_t)*(int64_t*)(d+pos); pos += 8; break;
            case GGUF_TYPE_FLOAT64: {
                double *v = (double *)malloc(sizeof(double)); *v = *(double*)(d+pos);
                ctx->values[i] = v; pos += 8; break;
            }
            case GGUF_TYPE_ARRAY: {
                /* GGUF v3: array element type is uint32, not uint8 */
                if (pos + 4 > ctx->size) { gguf_close(ctx); return NULL; }
                uint32_t et = *(uint32_t*)(d+pos); pos += 4;
                uint64_t cnt = *(uint64_t*)(d+pos); pos += 8;
                switch (et) {
                    case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: pos += cnt; break;
                    case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: pos += cnt * 2; break;
                    case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: pos += cnt * 4; break;
                    case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: pos += cnt * 8; break;
                    case GGUF_TYPE_STRING:
                        for (uint64_t s = 0; s < cnt; s++) {
                            uint64_t sl = *(uint64_t*)(d+pos); pos += 8;
                            pos += sl;
                        }
                        break;
                    default:
                        fprintf(stderr, "gguf: array elem type %d unknown, skipping array\n", et);
                        pos += cnt;
                        break;
                }
                ctx->values[i] = NULL;
                break;
            }
            default:
                fprintf(stderr, "gguf: unknown kv type %d (%s), skipping 1 byte\n", vt, ctx->keys[i]);
                pos += 1;
                break;
        }
    }

    /* tensors */
    ctx->tensors = (gguf_tensor_t *)calloc(ctx->n_tensors, sizeof(gguf_tensor_t));
    if (!ctx->tensors) { gguf_close(ctx); return NULL; }

    for (uint64_t i = 0; i < ctx->n_tensors; i++) {
        ctx->tensors[i].name = gguf_read_string(d, &pos, ctx->size);
        if (pos + 8 > ctx->size) { gguf_close(ctx); return NULL; }
        ctx->tensors[i].n_dims = *(uint32_t *)(d + pos); pos += 4;
        if (ctx->tensors[i].n_dims > 4) { gguf_close(ctx); return NULL; }
        ctx->tensors[i].n_elements = 1;
        for (int j = 0; j < ctx->tensors[i].n_dims; j++) {
            ctx->tensors[i].dims[j] = *(uint64_t *)(d + pos); pos += 8;
            ctx->tensors[i].n_elements *= ctx->tensors[i].dims[j];
        }
        ctx->tensors[i].type = *(uint32_t *)(d + pos); pos += 4;
        ctx->tensors[i].offset = *(uint64_t *)(d + pos); pos += 8;
    }

    /* data offset = current pos aligned to 32 bytes */
    ctx->data_offset = (pos + 31) & ~31ULL;

    return ctx;
}

void gguf_close(gguf_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->data) platform_munmap(ctx->data, ctx->size, ctx->fd);
    if (ctx->keys) { for (uint64_t i = 0; i < ctx->n_kv; i++) free(ctx->keys[i]); free(ctx->keys); }
    if (ctx->value_types) free(ctx->value_types);
    if (ctx->values) {
        for (uint64_t i = 0; i < ctx->n_kv; i++) {
            /* Only free heap-allocated values (STRING, FLOAT32, FLOAT64). */
            /* Scalar types store (void*)(uintptr_t)value — do NOT free. */
            if (ctx->values[i] && ctx->value_types[i] != GGUF_TYPE_UINT8 &&
                ctx->value_types[i] != GGUF_TYPE_INT8 &&
                ctx->value_types[i] != GGUF_TYPE_UINT16 &&
                ctx->value_types[i] != GGUF_TYPE_INT16 &&
                ctx->value_types[i] != GGUF_TYPE_UINT32 &&
                ctx->value_types[i] != GGUF_TYPE_INT32 &&
                ctx->value_types[i] != GGUF_TYPE_BOOL &&
                ctx->value_types[i] != GGUF_TYPE_INT64)
                free(ctx->values[i]);
        }
        free(ctx->values);
    }
    if (ctx->tensors) { for (uint64_t i = 0; i < ctx->n_tensors; i++) free(ctx->tensors[i].name); free(ctx->tensors); }
    free(ctx);
}

const gguf_tensor_t *gguf_find_tensor(const gguf_ctx_t *ctx, const char *name) {
    if (!ctx || !name) return NULL;
    for (uint64_t i = 0; i < ctx->n_tensors; i++)
        if (ctx->tensors[i].name && strcmp(ctx->tensors[i].name, name) == 0)
            return &ctx->tensors[i];
    return NULL;
}

const void *gguf_tensor_data(const gguf_ctx_t *ctx, const gguf_tensor_t *t) {
    if (!ctx || !t) return NULL;
    return (const uint8_t *)ctx->data + ctx->data_offset + t->offset;
}

float *gguf_tensor_to_f32(const gguf_ctx_t *ctx, const gguf_tensor_t *t) {
    if (!ctx || !t) return NULL;
    const void *data = gguf_tensor_data(ctx, t);
    if (!data) return NULL;
    float *out = (float *)malloc(t->n_elements * sizeof(float));
    if (!out) return NULL;

    switch (t->type) {
        case GGML_TYPE_F32:
            memcpy(out, data, t->n_elements * sizeof(float));
            break;
        case GGML_TYPE_F16: {
            const uint16_t *src = (const uint16_t *)data;
            for (uint64_t i = 0; i < t->n_elements; i++)
                out[i] = fp16_to_fp32(src[i]);
            break;
        }
        case 4: {  /* GGUF_TYPE_UINT32 (norm weights) */
            const uint32_t *src = (const uint32_t *)data;
            for (uint64_t i = 0; i < t->n_elements; i++)
                out[i] = (float)src[i];
            break;
        }
        case 30: {  /* GGUF v3 extended: norm weights (FP16 packed) */
            const uint16_t *src = (const uint16_t *)data;
            for (uint64_t i = 0; i < t->n_elements; i++)
                out[i] = fp16_to_fp32(src[i]);
            break;
        }
        case GGML_TYPE_Q2_K:
            dequantize_q2_k((const uint8_t *)data, out, (int)t->n_elements);
            break;
        case GGML_TYPE_Q5_K:
            dequantize_q5_k((const uint8_t *)data, out, (int)t->n_elements);
            break;
        case GGML_TYPE_Q4_K:
            dequantize_q4_k((const uint8_t *)data, out, (int)t->n_elements);
            break;
        default:
            fprintf(stderr, "gguf: unsupported tensor type %d for %s\n", t->type, t->name);
            free(out);
            return NULL;
    }
    return out;
}

float *gguf_get_f32(const gguf_ctx_t *ctx, const char *name) {
    const gguf_tensor_t *t = gguf_find_tensor(ctx, name);
    if (!t) return NULL;
    return gguf_tensor_to_f32(ctx, t);
}

const void *gguf_get_raw(const gguf_ctx_t *ctx, const char *name) {
    const gguf_tensor_t *t = gguf_find_tensor(ctx, name);
    if (!t) return NULL;
    return gguf_tensor_data(ctx, t);
}

const gguf_tensor_t *gguf_get_tensor(const gguf_ctx_t *ctx, const char *name) {
    return gguf_find_tensor(ctx, name);
}

void gguf_list_tensors(const gguf_ctx_t *ctx) {
    if (!ctx) return;
    for (uint64_t i = 0; i < ctx->n_tensors; i++) {
        const gguf_tensor_t *t = &ctx->tensors[i];
        printf("%s: type=%d dims=[", t->name, t->type);
        for (int j = 0; j < t->n_dims; j++) {
            printf("%s%lu", j ? "," : "", (unsigned long)t->dims[j]);
        }
        printf("] n=%lu\n", (unsigned long)t->n_elements);
    }
}
