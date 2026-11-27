/*
 * wubumm_clipproj_textenc.c
 *
 * WuBuMM Text Conditioning Bridge — C11, no deps.
 * Loads Qwen3-VL-4B (safetensors) + ClipProj projection,
 * produces [L, 5120] embeddings matching Qwen3-VL-32B output.
 *
 * Pipeline:
 *   1. Tokenize prompt (byte-level fallback)
 *   2. Qwen3-VL-4B forward pass -> [L, 2560] hidden states
 *   3. ClipProj: ((h - mean_in) / std_in) @ W * std_out + mean_out -> [L, 5120]
 *   4. Save to .f32 file for WuBuMM engine
 *
 * Research basis:
 *   - ClipProj (NicoLab28): learned projection from 4B/8B -> 32B hidden space
 *   - LayerSkip (Meta): early exit / layer skipping for speedup
 *   - "Skip Middle Layers" (Bristol 2025): middle layers are redundant
 *
 * WuBuNOS way: raw C11, no Python deps, no torch, no safetensors lib.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>

/* ── Qwen3-VL-4B Architecture ── */
#define Q4B_HIDDEN      2560
#define Q4B_INTERMEDIATE 11008
#define Q4B_NUM_HEADS   16
#define Q4B_KV_HEADS    4
#define Q4B_HEAD_DIM    128
#define Q4B_NUM_LAYERS  36
#define Q4B_VOCAB_SIZE  151936
#define Q4B_MAX_SEQ     128
#define Q4B_ROPE_THETA  5000000.0f

#define PROJ_OUT        5120   /* 32B hidden size = H3 text dim */

/* ── Data types in safetensors ── */
#define DTYPE_FP16      0
#define DTYPE_BF16      1
#define DTYPE_FP32      2
#define DTYPE_FP8_E4M3  3
#define DTYPE_FP8_E5M2  4

/* ── Tensor metadata ── */
typedef struct {
    char name[256];
    int64_t shape[8];
    int ndims;
    int dtype;
    int64_t file_offset;
    int64_t size;
    void *data;
} Tensor;

/* ── Model ── */
typedef struct {
    Tensor *tensors;
    int n_tensors;
    FILE *fp;
    int64_t data_start;
    /* Workspaces */
    float *hidden;
    float *q_buf, *k_buf, *v_buf;
    float *attn_out, *gate_buf, *up_buf, *ffn_tmp;
    float *rope_cos, *rope_sin;
    float *attn_ws;
    /* ClipProj */
    float *W;           /* [4096, 5120] or [2560, 5120] */
    float *mean_in;     /* [hidden] */
    float *mean_out;    /* [5120] */
    float *std_in;      /* [hidden] */
    float *std_out;     /* [5120] */
    float *sink_out;    /* [5120] */
} Model;

/* ── Helpers ── */
/* bf16 is the TOP 16 bits of an fp32: widening is a bit move, never a numeric cast.
 * The old body (float)((uint32_t)x << 16) read the pattern as an integer and converted it,
 * so bf16 1.0 (0x3F80) became 1.065e9. Exhaustive audit vs IEEE: 1 of 65536 patterns was
 * correct. tests/test_f16_exhaustive.c reproduces it. */
static inline float bf16(uint16_t x) {
    uint32_t u = (uint32_t)x << 16;
    float f; memcpy(&f, &u, 4); return f;
}

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h & 0x7C00) >> 10;
    uint32_t mant = h & 0x03FF;
    uint32_t f32;
    if (exp == 0) {
        if (mant == 0) f32 = sign;
        else { exp = 1; while (!(mant & 0x0400)) { mant <<= 1; exp--; } mant &= 0x03FF; f32 = sign | ((exp + 127 - 15) << 23) | (mant << 13); }
    } else if (exp == 31) {
        f32 = sign | 0x7F800000 | (mant << 13);
    } else {
        f32 = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float r; memcpy(&r, &f32, 4); return r;
}

static inline float fp8_e4m3_to_fp32(uint8_t x) {
    uint32_t sign = (x & 0x80) << 24;
    uint32_t exp = (x & 0x78) >> 3;
    uint32_t mant = x & 0x07;
    uint32_t f32;
    if (exp == 0) {
        if (mant == 0) f32 = sign;
        else { uint32_t m = mant, e = 1; while (!(m & 0x08)) { m <<= 1; e--; } m &= 0x07; f32 = sign | ((127 - 7 + e - 1) << 23) | (m << 20); }
    } else if (exp == 15) {
        f32 = sign | 0x7F800000;
    } else {
        f32 = sign | ((exp + 127 - 7) << 23) | (mant << 20);
    }
    float r; memcpy(&r, &f32, 4); return r;
}

static inline float fp8_e5m2_to_fp32(uint8_t x) {
    uint32_t sign = (x & 0x80) << 24;
    uint32_t exp = (x & 0x7C) >> 2;
    uint32_t mant = x & 0x03;
    uint32_t f32;
    if (exp == 0) {
        if (mant == 0) f32 = sign;
        else { uint32_t m = mant, e = 1; while (!(m & 0x04)) { m <<= 1; e--; } m &= 0x03; f32 = sign | ((127 - 15 + e - 1) << 23) | (m << 21); }
    } else if (exp == 31) {
        f32 = sign | 0x7F800000;
    } else {
        f32 = sign | ((exp + 127 - 15) << 23) | (mant << 21);
    }
    float r; memcpy(&r, &f32, 4); return r;
}

/* ── GEMM ── */
static void gemm_f32(const float *A, const float *B, float *C,
                     int M, int N, int K) {
    /* C[M,N] = A[M,K] * B[K,N] */
    memset(C, 0, (size_t)M * N * sizeof(float));
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            float a = A[i * K + k];
            const float *bk = B + k * N;
            float *ci = C + i * N;
            for (int j = 0; j < N; j++)
                ci[j] += a * bk[j];
        }
    }
}

/* ── RMSNorm ── */
static void rmsnorm(float *x, const float *w, int n) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / sqrtf(ss / n + 1e-6f);
    for (int i = 0; i < n; i++) x[i] *= scale * w[i];
}

/* ── RoPE ── */
static void rope(float *x, int seq, int head_dim, int n_heads,
                 const float *cos_c, const float *sin_c, int offset) {
    for (int h = 0; h < n_heads; h++) {
        for (int p = 0; p < seq; p++) {
            float *ptr = x + ((int64_t)h * seq + p) * head_dim;
            const float *co = cos_c + (p + offset) * head_dim;
            const float *si = sin_c + (p + offset) * head_dim;
            for (int d = 0; d < head_dim / 2; d++) {
                float c = co[d], s = si[d];
                float x0 = ptr[d], x1 = ptr[d + head_dim / 2];
                ptr[d] = x0 * c - x1 * s;
                ptr[d + head_dim / 2] = x0 * s + x1 * c;
            }
        }
    }
}

static void rope_cache(float *cos_out, float *sin_out, int max_seq, int dim, float theta) {
    for (int p = 0; p < max_seq; p++) {
        for (int d = 0; d < dim / 2; d++) {
            float freq = 1.0f / powf(theta, (float)d / (float)(dim / 2));
            cos_out[p * dim + d] = cosf(freq * p);
            cos_out[p * dim + d + dim / 2] = cosf(freq * p);
            sin_out[p * dim + d] = sinf(freq * p);
            sin_out[p * dim + d + dim / 2] = sinf(freq * p);
        }
    }
}

/* ── Attention head ── */
static void attn_head(const float *Q, const float *K, const float *V,
                      float *O, float *ws,
                      int seq, int dim) {
    /* Q,K,V: [seq, dim], O: [seq, dim], ws: [seq*seq] */
    for (int i = 0; i < seq; i++) {
        for (int j = 0; j <= i; j++) {
            float s = 0;
            for (int d = 0; d < dim; d++)
                s += Q[i * dim + d] * K[j * dim + d];
            ws[i * seq + j] = s / sqrtf((float)dim);
        }
        for (int j = i + 1; j < seq; j++) ws[i * seq + j] = -1e9f;
        float mx = -1e9f;
        for (int j = 0; j < seq; j++) if (ws[i * seq + j] > mx) mx = ws[i * seq + j];
        float sum = 0;
        for (int j = 0; j < seq; j++) { ws[i * seq + j] = expf(ws[i * seq + j] - mx); sum += ws[i * seq + j]; }
        float inv = 1.0f / sum;
        for (int j = 0; j < seq; j++) ws[i * seq + j] *= inv;
        for (int d = 0; d < dim; d++) {
            float o = 0;
            for (int j = 0; j < seq; j++)
                o += ws[i * seq + j] * V[j * dim + d];
            O[i * dim + d] = o;
        }
    }
}

/* ── SiLU ── */
static inline float silu(float x) { return x / (1.0f + expf(-x)); }

/* ── Safetensors parsing ── */
static int parse_safetensors(Model *m, const char *path) {
    m->fp = fopen(path, "rb");
    if (!m->fp) { perror("fopen"); return -1; }

    uint64_t header_size;
    if (fread(&header_size, 8, 1, m->fp) != 1) return -1;
    m->data_start = 8 + (int64_t)header_size;

    char *hdr = (char*)calloc(1, (size_t)header_size + 1);
    fread(hdr, 1, (size_t)header_size, m->fp);

    /* Count tensors (each JSON key is a tensor) */
    int count = 0;
    for (char *p = hdr; *p; p++) if (*p == '"') {
        /* crude: count quoted keys before '__metadata__' */
        char *q = strchr(p + 1, '"');
        if (q && q - p < 250) count++;
        p = q ? q : p;
    }
    /* subtract 1 for __metadata__ key */
    count--;
    m->n_tensors = count;
    m->tensors = (Tensor*)calloc((size_t)count, sizeof(Tensor));

    /* Parse JSON keys + shapes + dtype + offsets */
    /* Simple parser: find "name":{...} blocks */
    int ti = 0;
    char *p = hdr;
    while (*p && ti < count) {
        /* Find next key */
        char *key_start = strchr(p, '"');
        if (!key_start) break;
        key_start++;
        char *key_end = strchr(key_start, '"');
        if (!key_end) break;
        *key_end = '\0';
        if (strcmp(key_start, "__metadata__") == 0) { p = key_end + 1; continue; }

        Tensor *t = &m->tensors[ti];
        strncpy(t->name, key_start, 255);
        t->data = NULL;

        /* Find shape array */
        char *shape = strstr(key_end + 1, "\"shape\":");
        if (!shape) { p = key_end + 1; continue; }
        shape += 8;
        while (*shape == ' ' || *shape == '[') shape++;
        t->ndims = 0;
        while (*shape != ']' && t->ndims < 8) {
            t->shape[t->ndims] = (int64_t)atol(shape);
            t->ndims++;
            while (*shape >= '0' && *shape <= '9') shape++;
            while (*shape == ',' || *shape == ' ') shape++;
        }

        /* Find dtype */
        char *dt = strstr(shape, "\"dtype\":");
        if (!dt) { p = key_end + 1; continue; }
        dt += 8;
        while (*dt == ' ') dt++;
        if (strncmp(dt, "\"F32\"", 5) == 0) t->dtype = DTYPE_FP32;
        else if (strncmp(dt, "\"F16\"", 5) == 0) t->dtype = DTYPE_FP16;
        else if (strncmp(dt, "\"BF16\"", 6) == 0) t->dtype = DTYPE_BF16;
        else if (strncmp(dt, "\"F8_E4M3\"", 9) == 0) t->dtype = DTYPE_FP8_E4M3;
        else if (strncmp(dt, "\"F8_E5M2\"", 9) == 0) t->dtype = DTYPE_FP8_E5M2;
        else t->dtype = DTYPE_FP32;

        /* Find data_offsets */
        char *off = strstr(dt, "\"data_offsets\":");
        if (!off) { p = key_end + 1; continue; }
        off += 15;
        while (*off == ' ' || *off == '[') off++;
        int64_t start = (int64_t)atol(off);
        while (*off >= '0' && *off <= '9') off++;
        while (*off == ',' || *off == ' ') off++;
        int64_t end = (int64_t)atol(off);
        t->file_offset = start;
        t->size = end - start;

        ti++;
        p = off;
    }
    m->n_tensors = ti;
    free(hdr);
    printf("[Qwen3-VL-4B] %d tensors parsed\n", ti);
    return 0;
}

/* ── Tensor lookup ── */
static Tensor* find_tensor(Model *m, const char *name) {
    for (int i = 0; i < m->n_tensors; i++)
        if (strcmp(m->tensors[i].name, name) == 0) return &m->tensors[i];
    return NULL;
}

/* ── Load tensor, auto-convert to FP32 ── */
static int load_tensor(Model *m, Tensor *t) {
    if (t->data) return 0;
    int64_t nelems = 1;
    for (int i = 0; i < t->ndims; i++) nelems *= t->shape[i];

    void *raw = malloc((size_t)t->size);
    if (!raw) { fprintf(stderr, "OOM raw %s\n", t->name); return -1; }

    _fseeki64(m->fp, m->data_start + t->file_offset, SEEK_SET);
    size_t rd = fread(raw, 1, (size_t)t->size, m->fp);
    if (rd != (size_t)t->size) { fprintf(stderr, "Short read %s\n", t->name); free(raw); return -1; }

    /* Convert to FP32 */
    t->data = malloc((size_t)nelems * sizeof(float));
    if (!t->data) { fprintf(stderr, "OOM f32 %s\n", t->name); free(raw); return -1; }

    switch (t->dtype) {
        case DTYPE_FP32:
            memcpy(t->data, raw, (size_t)nelems * sizeof(float));
            break;
        case DTYPE_BF16:
            for (int64_t i = 0; i < nelems; i++)
                ((float*)t->data)[i] = bf16(((uint16_t*)raw)[i]);
            break;
        case DTYPE_FP16:
            for (int64_t i = 0; i < nelems; i++)
                ((float*)t->data)[i] = fp16_to_fp32(((uint16_t*)raw)[i]);
            break;
        case DTYPE_FP8_E4M3:
            for (int64_t i = 0; i < nelems; i++)
                ((float*)t->data)[i] = fp8_e4m3_to_fp32(((uint8_t*)raw)[i]);
            break;
        case DTYPE_FP8_E5M2:
            for (int64_t i = 0; i < nelems; i++)
                ((float*)t->data)[i] = fp8_e5m2_to_fp32(((uint8_t*)raw)[i]);
            break;
        default:
            fprintf(stderr, "Unknown dtype %d for %s\n", t->dtype, t->name);
            free(t->data); t->data = NULL;
            free(raw);
            return -1;
    }
    free(raw);
    return 0;
}

static void free_tensor(Tensor *t) { if (t->data) { free(t->data); t->data = NULL; } }

/* ── Transformer layer ── */
static void transformer_layer(Model *m, int idx, float *hidden, int seq,
                              const float *cos_c, const float *sin_c) {
    char buf[512];
    int qd = Q4B_NUM_HEADS * Q4B_HEAD_DIM;
    int kvd = Q4B_KV_HEADS * Q4B_HEAD_DIM;

    /* Pre-norm */
    snprintf(buf, sizeof(buf), "language_model.model.layers.%d.input_layernorm.weight", idx);
    Tensor *nw = find_tensor(m, buf); load_tensor(nw, m);
    for (int i = 0; i < seq; i++) rmsnorm(hidden + i * Q4B_HIDDEN, (float*)nw->data, Q4B_HIDDEN);
    free_tensor(nw);

    /* QKV projections */
    snprintf(buf, sizeof(buf), "language_model.model.layers.%d.self_attn.q_proj.weight", idx);
    Tensor *qw = find_tensor(m, buf); load_tensor(qw, m);
    snprintf(buf, sizeof(buf), "language_model.model.layers.%d.self_attn.k_proj.weight", idx);
    Tensor *kw = find_tensor(m, buf); load_tensor(kw, m);
    snprintf(buf, sizeof(buf), "language_model.model.layers.%d.self_attn.v_proj.weight", idx);
    Tensor *vw = find_tensor(m, buf); load_tensor(vw, m);

    gemm_f32(hidden, (float*)qw->data, m->q_buf, seq, qd, Q4B_HIDDEN);
    gemm_f32(hidden, (float*)kw->data, m->k_buf, seq, kvd, Q4B_HIDDEN);
    gemm_f32(hidden, (float*)vw->data, m->v_buf, seq, kvd, Q4B_HIDDEN);
    free_tensor(qw); free_tensor(kw); free_tensor(vw);

    /* QK norm */
    snprintf(buf, sizeof(buf), "language_model.model.layers.%d.self_attn.q_norm.weight", idx);
    Tensor *qn = find_tensor(m, buf); load_tensor(qn, m);
    snprintf(buf, sizeof(buf), "language_model.model.layers.%d.self_attn.k_norm.weight", idx);
    Tensor *kn = find_tensor(m, buf); load_tensor(kn, m);
    for (int i = 0; i < seq; i++) {
        for (int h = 0; h < Q4B_NUM_HEADS; h++)
            rmsnorm(m->q_buf + i * qd + h * Q4B_HEAD_DIM, (float*)qn->data, Q4B_HEAD_DIM);
        for (int h = 0; h < Q4B_KV_HEADS; h++)
            rmsnorm(m->k_buf + i * kvd + h * Q4B_HEAD_DIM, (float*)kn->data, Q4B_HEAD_DIM);
    }
    free_tensor(qn); free_tensor(kn);

    /* Reshape to [heads, seq, dim] */
    float *qr = (float*)malloc((size_t)Q4B_NUM_HEADS * seq * Q4B_HEAD_DIM * sizeof(float));
    float *kr = (float*)malloc((size_t)Q4B_KV_HEADS * seq * Q4B_HEAD_DIM * sizeof(float));
    float *vr = (float*)malloc((size_t)Q4B_KV_HEADS * seq * Q4B_HEAD_DIM * sizeof(float));
    for (int i = 0; i < seq; i++) {
        for (int h = 0; h < Q4B_NUM_HEADS; h++)
            memcpy(qr + ((int64_t)h * seq + i) * Q4B_HEAD_DIM,
                   m->q_buf + i * qd + h * Q4B_HEAD_DIM, Q4B_HEAD_DIM * sizeof(float));
        for (int h = 0; h < Q4B_KV_HEADS; h++) {
            memcpy(kr + ((int64_t)h * seq + i) * Q4B_HEAD_DIM,
                   m->k_buf + i * kvd + h * Q4B_HEAD_DIM, Q4B_HEAD_DIM * sizeof(float));
            memcpy(vr + ((int64_t)h * seq + i) * Q4B_HEAD_DIM,
                   m->v_buf + i * kvd + h * Q4B_HEAD_DIM, Q4B_HEAD_DIM * sizeof(float));
        }
    }

    /* RoPE */
    rope(qr, seq, Q4B_HEAD_DIM, Q4B_NUM_HEADS, cos_c, sin_c, 0);
    rope(kr, seq, Q4B_HEAD_DIM, Q4B_KV_HEADS, cos_c, sin_c, 0);

    /* Expand K,V for GQA */
    float *kr_f = (float*)malloc((size_t)Q4B_NUM_HEADS * seq * Q4B_HEAD_DIM * sizeof(float));
    float *vr_f = (float*)malloc((size_t)Q4B_NUM_HEADS * seq * Q4B_HEAD_DIM * sizeof(float));
    int qpkv = Q4B_NUM_HEADS / Q4B_KV_HEADS;
    for (int g = 0; g < Q4B_KV_HEADS; g++)
        for (int j = 0; j < qpkv; j++) {
            memcpy(kr_f + ((g * qpkv + j) * seq) * Q4B_HEAD_DIM,
                   kr + (g * seq) * Q4B_HEAD_DIM, (size_t)seq * Q4B_HEAD_DIM * sizeof(float));
            memcpy(vr_f + ((g * qpkv + j) * seq) * Q4B_HEAD_DIM,
                   vr + (g * seq) * Q4B_HEAD_DIM, (size_t)seq * Q4B_HEAD_DIM * sizeof(float));
        }
    free(kr); free(vr);

    /* Attention */
    float *ao = (float*)calloc((size_t)Q4B_NUM_HEADS * seq * Q4B_HEAD_DIM, sizeof(float));
    for (int h = 0; h < Q4B_NUM_HEADS; h++)
        attn_head(qr + (int64_t)h * seq * Q4B_HEAD_DIM,
                  kr_f + (int64_t)h * seq * Q4B_HEAD_DIM,
                  vr_f + (int64_t)h * seq * Q4B_HEAD_DIM,
                  ao + (int64_t)h * seq * Q4B_HEAD_DIM,
                  m->attn_ws + (int64_t)h * Q4B_MAX_SEQ * Q4B_MAX_SEQ,
                  seq, Q4B_HEAD_DIM);
    free(qr); free(kr_f); free(vr_f);

    /* Output proj */
    snprintf(buf, sizeof(buf), "language_model.model.layers.%d.self_attn.o_proj.weight", idx);
    Tensor *ow = find_tensor(m, buf); load_tensor(ow, m);
    for (int i = 0; i < seq; i++)
        for (int h = 0; h < Q4B_NUM_HEADS; h++)
            memcpy(m->q_buf + i * qd + h * Q4B_HEAD_DIM,
                   ao + ((int64_t)h * seq + i) * Q4B_HEAD_DIM, Q4B_HEAD_DIM * sizeof(float));
    gemm_f32(m->q_buf, (float*)ow->data, m->attn_out, seq, Q4B_HIDDEN, qd);
    free_tensor(ow); free(ao);
    for (int i = 0; i < seq * Q4B_HIDDEN; i++) hidden[i] += m->attn_out[i];

    /* Post-norm */
    snprintf(buf, sizeof(buf), "language_model.model.layers.%d.post_attention_layernorm.weight", idx);
    nw = find_tensor(m, buf); load_tensor(nw, m);
    for (int i = 0; i < seq; i++) rmsnorm(hidden + i * Q4B_HIDDEN, (float*)nw->data, Q4B_HIDDEN);
    free_tensor(nw);

    /* FFN */
    snprintf(buf, sizeof(buf), "language_model.model.layers.%d.mlp.gate_proj.weight", idx);
    Tensor *gw = find_tensor(m, buf); load_tensor(gw, m);
    snprintf(buf, sizeof(buf), "language_model.model.layers.%d.mlp.up_proj.weight", idx);
    Tensor *uw = find_tensor(m, buf); load_tensor(uw, m);
    snprintf(buf, sizeof(buf), "language_model.model.layers.%d.mlp.down_proj.weight", idx);
    Tensor *dw = find_tensor(m, buf); load_tensor(dw, m);

    gemm_f32(hidden, (float*)gw->data, m->gate_buf, seq, Q4B_INTERMEDIATE, Q4B_HIDDEN);
    gemm_f32(hidden, (float*)uw->data, m->up_buf, seq, Q4B_INTERMEDIATE, Q4B_HIDDEN);
    for (int i = 0; i < seq * Q4B_INTERMEDIATE; i++) m->gate_buf[i] = silu(m->gate_buf[i]) * m->up_buf[i];
    gemm_f32(m->gate_buf, (float*)dw->data, m->ffn_tmp, seq, Q4B_HIDDEN, Q4B_INTERMEDIATE);
    free_tensor(gw); free_tensor(uw); free_tensor(dw);
    for (int i = 0; i < seq * Q4B_HIDDEN; i++) hidden[i] += m->ffn_tmp[i];
}

/* ── ClipProj projection ── */
static void apply_clipproj(Model *m, float *hidden, int seq) {
    /* cond = ((h - mean_in) / std_in) @ W * std_out + mean_out + sink_out */
    float *tmp = (float*)malloc((size_t)seq * PROJ_OUT * sizeof(float));
    int in_dim = Q4B_HIDDEN; /* 2560 for 4B */

    for (int i = 0; i < seq; i++) {
        for (int j = 0; j < in_dim; j++) {
            hidden[i * in_dim + j] = (hidden[i * in_dim + j] - m->mean_in[j]) / m->std_in[j];
        }
    }

    gemm_f32(hidden, m->W, tmp, seq, PROJ_OUT, in_dim);

    for (int i = 0; i < seq; i++)
        for (int j = 0; j < PROJ_OUT; j++)
            tmp[i * PROJ_OUT + j] = tmp[i * PROJ_OUT + j] * m->std_out[j] + m->mean_out[j] + m->sink_out[j];

    free(tmp);
}

/* ── Load ClipProj matrices ── */
static int load_clipproj(Model *m, const char *dir) {
    char path[1024];
    FILE *f;
    int in_dim = Q4B_HIDDEN; /* 2560 for 4B */

    snprintf(path, sizeof(path), "%s/W.f32", dir);
    f = fopen(path, "rb"); if (!f) { perror("W.f32"); return -1; }
    m->W = (float*)malloc((size_t)in_dim * PROJ_OUT * sizeof(float));
    fread(m->W, sizeof(float), (size_t)in_dim * PROJ_OUT, f);
    fclose(f);

    snprintf(path, sizeof(path), "%s/mean_in.f32", dir);
    f = fopen(path, "rb"); if (!f) { perror("mean_in"); return -1; }
    m->mean_in = (float*)malloc((size_t)in_dim * sizeof(float));
    fread(m->mean_in, sizeof(float), in_dim, f);
    fclose(f);

    snprintf(path, sizeof(path), "%s/mean_out.f32", dir);
    f = fopen(path, "rb"); if (!f) { perror("mean_out"); return -1; }
    m->mean_out = (float*)malloc(PROJ_OUT * sizeof(float));
    fread(m->mean_out, sizeof(float), PROJ_OUT, f);
    fclose(f);

    snprintf(path, sizeof(path), "%s/std_in.f32", dir);
    f = fopen(path, "rb"); if (!f) { perror("std_in"); return -1; }
    m->std_in = (float*)malloc((size_t)in_dim * sizeof(float));
    fread(m->std_in, sizeof(float), in_dim, f);
    fclose(f);

    snprintf(path, sizeof(path), "%s/std_out.f32", dir);
    f = fopen(path, "rb"); if (!f) { perror("std_out"); return -1; }
    m->std_out = (float*)malloc(PROJ_OUT * sizeof(float));
    fread(m->std_out, sizeof(float), PROJ_OUT, f);
    fclose(f);

    snprintf(path, sizeof(path), "%s/sink_out.f32", dir);
    f = fopen(path, "rb"); if (!f) { perror("sink_out"); return -1; }
    m->sink_out = (float*)malloc(PROJ_OUT * sizeof(float));
    fread(m->sink_out, sizeof(float), PROJ_OUT, f);
    fclose(f);

    printf("[ClipProj] Loaded projection: %d -> %d\n", in_dim, PROJ_OUT);
    return 0;
}

/* ── Main ── */
int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <safetensors> <clipproj_dir> <prompt>\n", argv[0]);
        return 1;
    }
    printf("[WuBuMM Text Bridge] Qwen3-VL-4B + ClipProj -> [L, 5120]\n");
    printf("  Prompt: \"%s\"\n", argv[3]);

    Model m;
    memset(&m, 0, sizeof(m));

    /* Parse safetensors */
    if (parse_safetensors(&m, argv[1]) != 0) return 1;

    /* Load ClipProj */
    if (load_clipproj(&m, argv[2]) != 0) return 1;

    /* Allocate workspaces */
    printf("[Allocating workspaces]...\n");
    m.hidden = (float*)calloc(Q4B_MAX_SEQ * Q4B_HIDDEN, sizeof(float));
    m.q_buf = (float*)calloc(Q4B_MAX_SEQ * Q4B_NUM_HEADS * Q4B_HEAD_DIM, sizeof(float));
    m.k_buf = (float*)calloc(Q4B_MAX_SEQ * Q4B_KV_HEADS * Q4B_HEAD_DIM, sizeof(float));
    m.v_buf = (float*)calloc(Q4B_MAX_SEQ * Q4B_KV_HEADS * Q4B_HEAD_DIM, sizeof(float));
    m.attn_out = (float*)calloc(Q4B_MAX_SEQ * Q4B_HIDDEN, sizeof(float));
    m.gate_buf = (float*)calloc(Q4B_MAX_SEQ * Q4B_INTERMEDIATE, sizeof(float));
    m.up_buf = (float*)calloc(Q4B_MAX_SEQ * Q4B_INTERMEDIATE, sizeof(float));
    m.ffn_tmp = (float*)calloc(Q4B_MAX_SEQ * Q4B_HIDDEN, sizeof(float));
    m.rope_cos = (float*)calloc(Q4B_MAX_SEQ * Q4B_HEAD_DIM, sizeof(float));
    m.rope_sin = (float*)calloc(Q4B_MAX_SEQ * Q4B_HEAD_DIM, sizeof(float));
    m.attn_ws = (float*)calloc(Q4B_NUM_HEADS * Q4B_MAX_SEQ * Q4B_MAX_SEQ, sizeof(float));
    printf("  Workspaces allocated\n");

    /* RoPE cache */
    rope_cache(m.rope_cos, m.rope_sin, Q4B_MAX_SEQ, Q4B_HEAD_DIM, Q4B_ROPE_THETA);

    /* Tokenize (byte-level fallback) */
    int seq = 0;
    const unsigned char *p = (const unsigned char*)argv[3];
    int tok[Q4B_MAX_SEQ];
    while (*p && seq < Q4B_MAX_SEQ) tok[seq++] = (int)(*p++);
    printf("  Tokens: %d\n", seq);

    /* Load embedding */
    Tensor *emb = find_tensor(&m, "language_model.model.embed_tokens.weight");
    if (!emb) { fprintf(stderr, "No embedding tensor\n"); return 1; }
    load_tensor(&m, emb);
    for (int i = 0; i < seq; i++) {
        int t = tok[i] % Q4B_VOCAB_SIZE;
        memcpy(m.hidden + (int64_t)i * Q4B_HIDDEN,
               (float*)emb->data + (int64_t)t * Q4B_HIDDEN,
               Q4B_HIDDEN * sizeof(float));
    }
    free_tensor(emb);

    /* Run transformer layers */
    printf("  Running %d layers...\n", Q4B_NUM_LAYERS);
    for (int l = 0; l < Q4B_NUM_LAYERS; l++) {
        transformer_layer(&m, l, m.hidden, seq, m.rope_cos, m.rope_sin);
        if (l % 10 == 0) printf("    Layer %d/%d done\n", l, Q4B_NUM_LAYERS);
    }
    printf("    Layer %d/%d done\n", Q4B_NUM_LAYERS, Q4B_NUM_LAYERS);

    /* Final norm */
    Tensor *fn = find_tensor(&m, "language_model.model.norm.weight");
    if (fn) {
        load_tensor(&m, fn);
        for (int i = 0; i < seq; i++) rmsnorm(m.hidden + i * Q4B_HIDDEN, (float*)fn->data, Q4B_HIDDEN);
        free_tensor(fn);
    }

    /* Apply ClipProj: [L, 2560] -> [L, 5120] */
    printf("  Applying ClipProj projection...\n");
    apply_clipproj(&m, m.hidden, seq);

    /* Save [L, 5120] embeddings */
    FILE *f = fopen("build/text_embeddings.f32", "wb");
    if (f) {
        int hdr[2] = {seq, PROJ_OUT};
        fwrite(hdr, sizeof(int), 2, f);
        fwrite(m.hidden, sizeof(float), (size_t)seq * PROJ_OUT, f);
        fclose(f);
        printf("  Saved build/text_embeddings.f32 (%d x %d)\n", seq, PROJ_OUT);
    }

    printf("[Done]\n");
    return 0;
}
