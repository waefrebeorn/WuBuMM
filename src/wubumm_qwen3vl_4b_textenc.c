/*
 * wubumm_qwen3vl_4b_textenc.c  —  Qwen3-VL-4B FP8 Text Encoder for WuBuMM
 * C11, no deps. Loads FP8 safetensors via raw file I/O.
 * Produces [L, 2560] text embeddings for ClipProj → H3 conditioning.
 *
 * 4B model: hidden=2560, layers=36, heads=32, kv_heads=8, intermediate=9728
 * FP8 format: weight (F8_E4M3, 1 byte) + weight_scale_inv (F32, block [128,128])
 * Prefix: model.language_model
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <windows.h>
#include <BaseTsd.h>

#define Q4B_HIDDEN       2560
#define Q4B_NUM_LAYERS   36
#define Q4B_NUM_HEADS    32
#define Q4B_KV_HEADS     8
#define Q4B_HEAD_DIM     128
#define Q4B_INTERMEDIATE 9728
#define Q4B_VOCAB_SIZE   151936
#define Q4B_ROPE_THETA   5000000.0f
#define MAX_SEQ_LEN      128
#define MAX_TENSORS      2000

typedef struct {
    char    name[256];
    int8_t  ndims;
    int8_t  dtype;  /* 0=BF16, 1=F8_E4M3, 2=F32 */
    int     shape[4];
    int64_t file_offset;
    int64_t size;
    void   *data;
} Tensor;

typedef struct {
    FILE   *fp;
    int64_t data_start;
    Tensor  tensors[MAX_TENSORS];
    int     n_tensors;
    float  *hidden;
    float  *q_buf;
    float  *k_buf;
    float  *v_buf;
    float  *attn_out;
    float  *gate_buf;
    float  *up_buf;
    float  *ffn_tmp;
    float  *rope_cos;
    float  *rope_sin;
    float  *attn_ws;
} Q4BModel;

static inline float bf16(uint16_t h) {
    uint32_t v = (uint32_t)h << 16; float f; memcpy(&f, &v, 4); return f;
}

/* FP8 E4M3 decode (kept for LUT init only; hot path uses lut[]) */
static float fp8_e4m3_to_fp32(uint8_t b) {
    uint8_t sign = (b >> 7) & 1;
    uint8_t exp = (b >> 3) & 0xF;
    uint8_t mant = b & 0x7;
    if (exp == 0) {
        if (mant == 0) return sign ? -0.0f : 0.0f;
        float f = (float)mant / 8.0f * (1.0f / 16.0f);
        return sign ? -f : f;
    }
    if (exp == 15 && mant == 7) return sign ? -448.0f : 448.0f;
    float f = (1.0f + (float)mant / 8.0f) * powf(2.0f, (float)(exp - 7));
    return sign ? -f : f;
}

static float fp8_lut[256];
static int fp8_lut_init = 0;

static void init_fp8_lut(void) {
    if (fp8_lut_init) return;
    for (int i = 0; i < 256; i++) fp8_lut[i] = fp8_e4m3_to_fp32((uint8_t)i);
    fp8_lut_init = 1;
}

/* Dequantize FP8 weight to FP32 using per-block scale */
static void fp8_dequant(const uint8_t *fp8, const float *scale_inv,
                        float *out, int rows, int cols) {
    int block_rows = rows / 128;
    int block_cols = cols / 128;
    for (int br = 0; br < block_rows; br++) {
        for (int bc = 0; bc < block_cols; bc++) {
            float s = scale_inv[br * block_cols + bc];
            for (int r = 0; r < 128; r++) {
                for (int c = 0; c < 128; c++) {
                    int row = br * 128 + r;
                    int col = bc * 128 + c;
                    out[row * cols + col] = fp8_lut[fp8[row * cols + col]] * s;
                }
            }
        }
    }
}

/* Fused FP8 dequant GEMM: out[m,n] = sum_k(inp[m,k] * fp8_dequant(w[n,k], scale[n])) */
static void gemm_fp8(const float *inp, const uint8_t *w, const float *scale_inv,
                     int M, int N, int K, float *out) {
    memset(out, 0, (size_t)M * N * sizeof(float));
    int block_cols = K / 128;
    for (int m = 0; m < M; m++) {
        const float *ir = inp + (int64_t)m * K;
        for (int n = 0; n < N; n++) {
            const uint8_t *wr = w + (int64_t)n * K;
            float sum = 0;
            /* Process in 128-col blocks for scale */
            for (int bc = 0; bc < block_cols; bc++) {
                float s = scale_inv[(n / 128) * block_cols + bc];
                int base = bc * 128;
                for (int k = 0; k < 128; k++) {
                    sum += ir[base + k] * fp8_lut[wr[base + k]] * s;
                }
            }
            out[(int64_t)m * N + n] = sum;
        }
    }
}

static void rmsnorm(float *x, const float *w, int n) {
    float ss = 0; for (int i = 0; i < n; i++) ss += x[i]*x[i];
    float r = 1.0f / sqrtf(ss / (float)n + 1e-6f);
    for (int i = 0; i < n; i++) x[i] *= r * w[i];
}

static void rope_cache(float *co, float *si, int seq, int dim, float theta) {
    for (int p = 0; p < seq; p++)
        for (int d = 0; d < dim/2; d++) {
            float freq = 1.0f / powf(theta, (float)(2*d)/(float)dim);
            float ang = (float)p * freq;
            co[p*dim+d] = cosf(ang); co[p*dim+d+dim/2] = cosf(ang);
            si[p*dim+d] = sinf(ang); si[p*dim+d+dim/2] = sinf(ang);
        }
}

static void attn_head(const float *q, const float *k, const float *v,
                      float *o, float *ws, int seq, int dim) {
    float sc = 1.0f / sqrtf((float)dim);
    for (int i = 0; i < seq; i++) {
        for (int j = 0; j <= i; j++) {
            float dot = 0;
            for (int d = 0; d < dim; d++) dot += q[i*dim+d] * k[j*dim+d];
            ws[i*seq+j] = dot * sc;
        }
        for (int j = i+1; j < seq; j++) ws[i*seq+j] = -1e9f;
        float mx = ws[i*seq];
        for (int j = 1; j <= i; j++) if (ws[i*seq+j] > mx) mx = ws[i*seq+j];
        float sum = 0;
        for (int j = 0; j <= i; j++) { ws[i*seq+j] = expf(ws[i*seq+j]-mx); sum += ws[i*seq+j]; }
        float inv = 1.0f / sum;
        for (int j = 0; j <= i; j++) ws[i*seq+j] *= inv;
        for (int j = i+1; j < seq; j++) ws[i*seq+j] = 0;
        memset(o+i*dim, 0, dim*sizeof(float));
        for (int j = 0; j <= i; j++) {
            float w = ws[i*seq+j];
            for (int d = 0; d < dim; d++) o[i*dim+d] += w * v[j*dim+d];
        }
    }
}

static inline float silu(float x) { return x / (1.0f + expf(-x)); }

static int parse_manifest(Q4BModel *m, const char *mp, const char *sp) {
    printf("[4B Encoder] Opening: %s\n", sp); fflush(stdout);
    m->fp = fopen(sp, "rb");
    if (!m->fp) { perror("fopen"); return -1; }
    printf("[4B] File opened OK\n"); fflush(stdout);
    uint64_t hs;
    if (fread(&hs, 8, 1, m->fp) != 1) return -1;
    m->data_start = 8 + (int64_t)hs;
    printf("[4B] header=%llu data_start=%lld\n", (unsigned long long)hs, (long long)m->data_start); fflush(stdout);
    FILE *f = fopen(mp, "r");
    if (!f) { perror("manifest fopen"); return -1; }
    printf("[4B] Manifest opened OK\n"); fflush(stdout);
    char line[4096]; Tensor *cur = NULL; m->n_tensors = 0;
    while (fgets(line, sizeof(line), f)) {
        char *p;
        if ((p = strstr(line, "\"name\""))) {
            /* The array is bounded by MAX_TENSORS, so the count MUST be checked: this indexed past the end of the
             * struct on any manifest larger than the cap. Refuse loudly rather than corrupt memory. */
            if (m->n_tensors >= MAX_TENSORS) {
                fprintf(stderr, "[4B] manifest exceeds %d tensors; refusing rather than overflowing\n", MAX_TENSORS);
                fclose(f);
                return -1;
            }
            cur = &m->tensors[m->n_tensors++];
            memset(cur, 0, sizeof(Tensor));
            p = strchr(strchr(p, ':'), '"') + 1;
            char *e = strchr(p, '"');
            if (e) {
                int len = (int)(e - p);
                /* Validate, never truncate: a shortened name resolves to a DIFFERENT tensor, silently. */
                if (len >= (int)sizeof cur->name) {
                    fprintf(stderr, "[4B] tensor name is %d chars, field holds %zu\n", len, sizeof cur->name);
                    fclose(f);
                    return -1;
                }
                memcpy(cur->name, p, len); cur->name[len] = 0;
            }
        }
        if (cur && (p = strstr(line, "\"dtype\""))) {
            p = strchr(p, ':') + 1;
            while (*p == ' ') p++;
            if (*p == '"') {
                /* String dtype */
                p++;
                if (strncmp(p, "F8_E4M3", 6) == 0) cur->dtype = 1;
                else if (strncmp(p, "F32", 3) == 0) cur->dtype = 2;
                else cur->dtype = 0;
            } else {
                /* Numeric dtype: 0=BF16, 1=F8, 2=F32 */
                cur->dtype = (int8_t)atoi(p);
            }
        }
        if (cur && (p = strstr(line, "\"shape\""))) {
            p = strchr(p, '[') + 1; int n = 0;
            while (n < 4) {
                while (*p == ' ' || *p == ',') p++;
                if (*p == ']') break;
                cur->shape[n++] = atoi(p);
                while (*p >= '0' && *p <= '9') p++;
            }
            cur->ndims = (int8_t)n;
        }
        if (cur && (p = strstr(line, "\"data_offsets\""))) {
            p = strchr(p, '[') + 1;
            int64_t start = atoll(p);
            p = strchr(p, ',') + 1;
            int64_t end = atoll(p);
            cur->file_offset = start;
            cur->size = end - start;
        }
    }
    fclose(f);
    printf("[4B] %d tensors in manifest\n", m->n_tensors); fflush(stdout);
    return 0;
}

static Tensor* find_tensor(Q4BModel *m, const char *name) {
    for (int i = 0; i < m->n_tensors; i++)
        if (strcmp(m->tensors[i].name, name) == 0) return &m->tensors[i];
    return NULL;
}

static int load_tensor(Tensor *t, Q4BModel *m) {
    if (t->data) return 0;
    t->data = malloc((size_t)t->size);
    if (!t->data) { fprintf(stderr, "OOM: %s\n", t->name); return -1; }
    int64_t pos = m->data_start + t->file_offset;
    if (_fseeki64(m->fp, pos, SEEK_SET) != 0) return -1;
    size_t remaining = (size_t)t->size;
    size_t chunk = 64*1024*1024;
    size_t offset = 0;
    char *raw = (char*)t->data;
    while (remaining > 0) {
        size_t to_read = (remaining < chunk) ? remaining : chunk;
        size_t n = fread(raw + offset, 1, to_read, m->fp);
        if (n != to_read) return -1;
        offset += to_read;
        remaining -= to_read;
    }
    /* If BF16, convert to float32 */
    if (t->dtype == 0) {
        int64_t nelems = 1;
        for (int i = 0; i < t->ndims; i++) nelems *= t->shape[i];
        float *f32 = (float*)malloc(nelems * sizeof(float));
        uint16_t *raw16 = (uint16_t*)raw;
        for (int64_t i = 0; i < nelems; i++) f32[i] = bf16(raw16[i]);
        free(raw);
        t->data = f32;
        t->dtype = 2;
    }
    return 0;
}

static void free_tensor(Tensor *t) { if (t->data) { free(t->data); t->data = NULL; } }

static void transformer_layer_4b(Q4BModel *m, int idx, float *hidden, int seq,
                                  const float *cos_c, const float *sin_c) {
    char buf[512];
    int qd = Q4B_NUM_HEADS * Q4B_HEAD_DIM;
    int kvd = Q4B_KV_HEADS * Q4B_HEAD_DIM;

    /* Pre-norm */
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.input_layernorm.weight", idx);
    Tensor *nw = find_tensor(m, buf); load_tensor(nw, m);
    for (int i = 0; i < seq; i++) rmsnorm(hidden+i*Q4B_HIDDEN, (float*)nw->data, Q4B_HIDDEN);
    free_tensor(nw);

    /* QKV projections */
    printf("    [L%d] Loading Q weights...\n", idx); fflush(stdout);
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.self_attn.q_proj.weight", idx);
    Tensor *qw = find_tensor(m, buf); load_tensor(qw, m);
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.self_attn.q_proj.weight_scale_inv", idx);
    Tensor *qs = find_tensor(m, buf); load_tensor(qs, m);
    printf("    [L%d] Q loaded: w=%p s=%p\n", idx, qw->data, qs->data); fflush(stdout);
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.self_attn.k_proj.weight", idx);
    Tensor *kw = find_tensor(m, buf); load_tensor(kw, m);
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.self_attn.k_proj.weight_scale_inv", idx);
    Tensor *ks = find_tensor(m, buf); load_tensor(ks, m);
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.self_attn.v_proj.weight", idx);
    Tensor *vw = find_tensor(m, buf); load_tensor(vw, m);
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.self_attn.v_proj.weight_scale_inv", idx);
    Tensor *vs = find_tensor(m, buf); load_tensor(vs, m);

    gemm_fp8(hidden, (uint8_t*)qw->data, (float*)qs->data, seq, qd, Q4B_HIDDEN, m->q_buf);
    gemm_fp8(hidden, (uint8_t*)kw->data, (float*)ks->data, seq, kvd, Q4B_HIDDEN, m->k_buf);
    gemm_fp8(hidden, (uint8_t*)vw->data, (float*)vs->data, seq, kvd, Q4B_HIDDEN, m->v_buf);
    free_tensor(qw); free_tensor(qs); free_tensor(kw); free_tensor(ks); free_tensor(vw); free_tensor(vs);

    /* QK norm */
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.self_attn.q_norm.weight", idx);
    Tensor *qn = find_tensor(m, buf); load_tensor(qn, m);
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.self_attn.k_norm.weight", idx);
    Tensor *kn = find_tensor(m, buf); load_tensor(kn, m);
    for (int i = 0; i < seq; i++) {
        for (int h = 0; h < Q4B_NUM_HEADS; h++)
            rmsnorm(m->q_buf+i*qd+h*Q4B_HEAD_DIM, (float*)qn->data, Q4B_HEAD_DIM);
        for (int h = 0; h < Q4B_KV_HEADS; h++)
            rmsnorm(m->k_buf+i*kvd+h*Q4B_HEAD_DIM, (float*)kn->data, Q4B_HEAD_DIM);
    }
    free_tensor(qn); free_tensor(kn);

    /* Reshape to [heads, seq, dim] */
    float *qr = (float*)malloc((size_t)Q4B_NUM_HEADS*seq*Q4B_HEAD_DIM*sizeof(float));
    float *kr = (float*)malloc((size_t)Q4B_KV_HEADS*seq*Q4B_HEAD_DIM*sizeof(float));
    float *vr = (float*)malloc((size_t)Q4B_KV_HEADS*seq*Q4B_HEAD_DIM*sizeof(float));
    for (int i = 0; i < seq; i++) {
        for (int h = 0; h < Q4B_NUM_HEADS; h++)
            memcpy(qr+((int64_t)h*seq+i)*Q4B_HEAD_DIM, m->q_buf+i*qd+h*Q4B_HEAD_DIM, Q4B_HEAD_DIM*sizeof(float));
        for (int h = 0; h < Q4B_KV_HEADS; h++) {
            memcpy(kr+((int64_t)h*seq+i)*Q4B_HEAD_DIM, m->k_buf+i*kvd+h*Q4B_HEAD_DIM, Q4B_HEAD_DIM*sizeof(float));
            memcpy(vr+((int64_t)h*seq+i)*Q4B_HEAD_DIM, m->v_buf+i*kvd+h*Q4B_HEAD_DIM, Q4B_HEAD_DIM*sizeof(float));
        }
    }

    /* RoPE */
    for (int h = 0; h < Q4B_NUM_HEADS; h++)
        for (int p = 0; p < seq; p++) {
            float *qr_ptr = qr+((int64_t)h*seq+p)*Q4B_HEAD_DIM;
            const float *co = cos_c+p*Q4B_HEAD_DIM, *si = sin_c+p*Q4B_HEAD_DIM;
            for (int d = 0; d < Q4B_HEAD_DIM/2; d++) {
                float c=co[d], s=si[d];
                float q0=qr_ptr[d], q1=qr_ptr[d+Q4B_HEAD_DIM/2];
                qr_ptr[d] = q0*c-q1*s; qr_ptr[d+Q4B_HEAD_DIM/2] = q0*s+q1*c;
            }
        }
    for (int h = 0; h < Q4B_KV_HEADS; h++)
        for (int p = 0; p < seq; p++) {
            float *kr_ptr = kr+((int64_t)h*seq+p)*Q4B_HEAD_DIM;
            const float *co = cos_c+p*Q4B_HEAD_DIM, *si = sin_c+p*Q4B_HEAD_DIM;
            for (int d = 0; d < Q4B_HEAD_DIM/2; d++) {
                float c=co[d], s=si[d];
                float k0=kr_ptr[d], k1=kr_ptr[d+Q4B_HEAD_DIM/2];
                kr_ptr[d] = k0*c-k1*s; kr_ptr[d+Q4B_HEAD_DIM/2] = k0*s+k1*c;
            }
        }

    /* Expand K,V for GQA */
    float *kr_f = (float*)malloc((size_t)Q4B_NUM_HEADS*seq*Q4B_HEAD_DIM*sizeof(float));
    float *vr_f = (float*)malloc((size_t)Q4B_NUM_HEADS*seq*Q4B_HEAD_DIM*sizeof(float));
    int qpkv = Q4B_NUM_HEADS / Q4B_KV_HEADS;
    for (int g = 0; g < Q4B_KV_HEADS; g++)
        for (int j = 0; j < qpkv; j++) {
            memcpy(kr_f+((g*qpkv+j)*seq)*Q4B_HEAD_DIM, kr+(g*seq)*Q4B_HEAD_DIM, (size_t)seq*Q4B_HEAD_DIM*sizeof(float));
            memcpy(vr_f+((g*qpkv+j)*seq)*Q4B_HEAD_DIM, vr+(g*seq)*Q4B_HEAD_DIM, (size_t)seq*Q4B_HEAD_DIM*sizeof(float));
        }
    free(kr); free(vr);

    /* Attention */
    float *ao = (float*)calloc((size_t)Q4B_NUM_HEADS*seq*Q4B_HEAD_DIM, sizeof(float));
    for (int h = 0; h < Q4B_NUM_HEADS; h++)
        attn_head(qr+(int64_t)h*seq*Q4B_HEAD_DIM, kr_f+(int64_t)h*seq*Q4B_HEAD_DIM,
                  vr_f+(int64_t)h*seq*Q4B_HEAD_DIM, ao+(int64_t)h*seq*Q4B_HEAD_DIM,
                  m->attn_ws+(int64_t)h*MAX_SEQ_LEN*MAX_SEQ_LEN, seq, Q4B_HEAD_DIM);
    free(qr); free(kr_f); free(vr_f);

    /* Output proj */
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.self_attn.o_proj.weight", idx);
    Tensor *ow = find_tensor(m, buf); load_tensor(ow, m);
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.self_attn.o_proj.weight_scale_inv", idx);
    Tensor *os2 = find_tensor(m, buf); load_tensor(os2, m);
    for (int i = 0; i < seq; i++)
        for (int h = 0; h < Q4B_NUM_HEADS; h++)
            memcpy(m->q_buf+i*qd+h*Q4B_HEAD_DIM, ao+((int64_t)h*seq+i)*Q4B_HEAD_DIM, Q4B_HEAD_DIM*sizeof(float));
    gemm_fp8(m->q_buf, (uint8_t*)ow->data, (float*)os2->data, seq, Q4B_HIDDEN, qd, m->attn_out);
    free_tensor(ow); free_tensor(os2); free(ao);
    for (int i = 0; i < seq*Q4B_HIDDEN; i++) hidden[i] += m->attn_out[i];

    /* Post-norm */
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.post_attention_layernorm.weight", idx);
    nw = find_tensor(m, buf); load_tensor(nw, m);
    for (int i = 0; i < seq; i++) rmsnorm(hidden+i*Q4B_HIDDEN, (float*)nw->data, Q4B_HIDDEN);
    free_tensor(nw);

    /* FFN: gate_proj + up_proj + down_proj */
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.mlp.gate_proj.weight", idx);
    Tensor *gw = find_tensor(m, buf); load_tensor(gw, m);
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.mlp.gate_proj.weight_scale_inv", idx);
    Tensor *gs = find_tensor(m, buf); load_tensor(gs, m);
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.mlp.up_proj.weight", idx);
    Tensor *uw = find_tensor(m, buf); load_tensor(uw, m);
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.mlp.up_proj.weight_scale_inv", idx);
    Tensor *us2 = find_tensor(m, buf); load_tensor(us2, m);
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.mlp.down_proj.weight", idx);
    Tensor *dw = find_tensor(m, buf); load_tensor(dw, m);
    snprintf(buf, sizeof(buf), "model.language_model.layers.%d.mlp.down_proj.weight_scale_inv", idx);
    Tensor *ds = find_tensor(m, buf); load_tensor(ds, m);

    gemm_fp8(hidden, (uint8_t*)gw->data, (float*)gs->data, seq, Q4B_INTERMEDIATE, Q4B_HIDDEN, m->gate_buf);
    gemm_fp8(hidden, (uint8_t*)uw->data, (float*)us2->data, seq, Q4B_INTERMEDIATE, Q4B_HIDDEN, m->up_buf);
    for (int i = 0; i < seq*Q4B_INTERMEDIATE; i++) m->gate_buf[i] = silu(m->gate_buf[i]) * m->up_buf[i];
    gemm_fp8(m->gate_buf, (uint8_t*)dw->data, (float*)ds->data, seq, Q4B_HIDDEN, Q4B_INTERMEDIATE, m->ffn_tmp);
    free_tensor(gw); free_tensor(gs); free_tensor(uw); free_tensor(us2); free_tensor(dw); free_tensor(ds);
    for (int i = 0; i < seq*Q4B_HIDDEN; i++) hidden[i] += m->ffn_tmp[i];
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "Usage: %s <manifest.json> <safetensors> <prompt>\n", argv[0]); return 1; }
    printf("[4B Text Encoder] WuBuMM C11\n");
    printf("  Prompt: \"%s\"\n", argv[3]);

    init_fp8_lut();

    Q4BModel m; memset(&m, 0, sizeof(m));
    if (parse_manifest(&m, argv[1], argv[2]) != 0) return 1;

    /* Allocate workspaces */
    m.hidden   = (float*)calloc(MAX_SEQ_LEN * Q4B_HIDDEN, sizeof(float));
    m.q_buf    = (float*)calloc(MAX_SEQ_LEN * Q4B_NUM_HEADS * Q4B_HEAD_DIM, sizeof(float));
    m.k_buf    = (float*)calloc(MAX_SEQ_LEN * Q4B_KV_HEADS * Q4B_HEAD_DIM, sizeof(float));
    m.v_buf    = (float*)calloc(MAX_SEQ_LEN * Q4B_KV_HEADS * Q4B_HEAD_DIM, sizeof(float));
    m.attn_out = (float*)calloc(MAX_SEQ_LEN * Q4B_HIDDEN, sizeof(float));
    m.gate_buf = (float*)calloc(MAX_SEQ_LEN * Q4B_INTERMEDIATE, sizeof(float));
    m.up_buf   = (float*)calloc(MAX_SEQ_LEN * Q4B_INTERMEDIATE, sizeof(float));
    m.ffn_tmp  = (float*)calloc(MAX_SEQ_LEN * Q4B_HIDDEN, sizeof(float));
    m.rope_cos = (float*)calloc(MAX_SEQ_LEN * Q4B_HEAD_DIM, sizeof(float));
    m.rope_sin = (float*)calloc(MAX_SEQ_LEN * Q4B_HEAD_DIM, sizeof(float));
    m.attn_ws  = (float*)calloc(Q4B_NUM_HEADS * MAX_SEQ_LEN * MAX_SEQ_LEN, sizeof(float));

    /* Tokenize (byte-level fallback) */
    int tok[MAX_SEQ_LEN], seq = 0;
    const unsigned char *p = (const unsigned char*)argv[3];
    while (*p && seq < MAX_SEQ_LEN) tok[seq++] = (int)(*p++);
    printf("[4B] Tokens: %d\n", seq); fflush(stdout);

    /* Embedding */
    printf("[4B] Finding embedding tensor...\n"); fflush(stdout);
    Tensor *emb = find_tensor(&m, "model.language_model.embed_tokens.weight");
    printf("[4B] Embedding found: %p\n", (void*)emb); fflush(stdout);
    if (!emb) { fprintf(stderr, "ERROR: embedding not found\n"); return 1; }
    printf("[4B] Loading embedding (size=%lld)...\n", (long long)emb->size); fflush(stdout);
    load_tensor(emb, &m);
    printf("[4B] Embedding loaded\n"); fflush(stdout);

    /* Check embedding values */
    float *emb_f = (float*)emb->data;
    printf("[4B] Embed[0..3] = %.4f %.4f %.4f %.4f\n", emb_f[0], emb_f[1], emb_f[2], emb_f[3]);

    /* Copy embedding to hidden */
    for (int i = 0; i < seq; i++) {
        int t = tok[i] % Q4B_VOCAB_SIZE;
        const float *row = emb_f + (int64_t)t * Q4B_HIDDEN;
        memcpy(m.hidden + (int64_t)i * Q4B_HIDDEN, row, Q4B_HIDDEN * sizeof(float));
    }
    free_tensor(emb);

    /* RoPE */
    rope_cache(m.rope_cos, m.rope_sin, seq, Q4B_HEAD_DIM, Q4B_ROPE_THETA);

    /* Forward pass */
    printf("[4B] Running %d layers...\n", Q4B_NUM_LAYERS); fflush(stdout);
    for (int l = 0; l < Q4B_NUM_LAYERS; l++) {
        printf("[4B] Layer %d start...\n", l); fflush(stdout);
        transformer_layer_4b(&m, l, m.hidden, seq, m.rope_cos, m.rope_sin);
        printf("  Layer %d/%d done\n", l+1, Q4B_NUM_LAYERS); fflush(stdout);
    }

    /* Final norm */
    Tensor *fn = find_tensor(&m, "model.language_model.norm.weight");
    if (fn) { load_tensor(fn, &m);
        for (int i = 0; i < seq; i++) rmsnorm(m.hidden+i*Q4B_HIDDEN, (float*)fn->data, Q4B_HIDDEN);
        free_tensor(fn);
    }

    /* Save [L, 2560] embeddings */
    FILE *f = fopen("build/qwen3vl_4b_embeds.f32", "wb");
    if (f) {
        int hdr[2] = {seq, Q4B_HIDDEN};
        fwrite(hdr, sizeof(int), 2, f);
        fwrite(m.hidden, sizeof(float), seq*Q4B_HIDDEN, f);
        fclose(f);
        printf("[4B] Saved build/qwen3vl_4b_embeds.f32 (%d x %d)\n", seq, Q4B_HIDDEN);
    }

    free(m.hidden); free(m.q_buf); free(m.k_buf); free(m.v_buf);
    free(m.attn_out); free(m.gate_buf); free(m.up_buf);
    free(m.ffn_tmp); free(m.rope_cos); free(m.rope_sin); free(m.attn_ws);
    if (m.fp) fclose(m.fp);
    printf("[4B] Done.\n");
    return 0;
}
