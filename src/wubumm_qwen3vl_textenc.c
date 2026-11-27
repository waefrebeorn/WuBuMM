/*
 * wubumm_qwen3vl_textenc.c  —  Qwen3-VL Text Encoder for WuBuMM
 * C11, no deps. Loads Quanto I8+BF16 safetensors via raw file I/O.
 * Produces [L, 5120] text embeddings for H3 transformer conditioning.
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

#define QWEN_HIDDEN       5120
#define QWEN_NUM_LAYERS   50
#define QWEN_NUM_HEADS    64
#define QWEN_KV_HEADS     8
#define QWEN_HEAD_DIM     128
#define QWEN_INTERMEDIATE 25600
#define QWEN_VOCAB_SIZE   151936
#define QWEN_ROPE_THETA   5000000.0f
#define MAX_SEQ_LEN       128
#define MAX_TENSORS       2000

typedef struct {
    char    name[256];
    int8_t  ndims;
    int8_t  dtype;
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
} QwenModel;

static inline float bf16(uint16_t h) {
    uint32_t v = (uint32_t)h << 16; float f; memcpy(&f, &v, 4); return f;
}

static int parse_manifest(QwenModel *m, const char *mp, const char *sp) {
    printf("[DEBUG] Opening safetensors: %s\n", sp); fflush(stdout);
    m->fp = fopen(sp, "rb");
    if (!m->fp) { perror("fopen"); return -1; }
    printf("[DEBUG] File opened OK\n"); fflush(stdout);
    uint64_t hs;
    if (fread(&hs, 8, 1, m->fp) != 1) return -1;
    m->data_start = 8 + (int64_t)hs;
    printf("[Qwen3-VL] header=%llu data_start=%lld\n", (unsigned long long)hs, (long long)m->data_start); fflush(stdout);

    FILE *f = fopen(mp, "r");
    if (!f) return -1;
    char line[4096]; Tensor *cur = NULL; m->n_tensors = 0;
    int line_num = 0;
    while (fgets(line, sizeof(line), f)) {
        line_num++;
        // Compact JSON: one tensor per line
        char *p;
        if ((p = strstr(line, "\"name\""))) {
            cur = &m->tensors[m->n_tensors++];
            memset(cur, 0, sizeof(Tensor));
            p = strchr(strchr(p, ':'), '"') + 1;
            char *e = strchr(p, '"');
            if (e) { int len = (int)(e - p); if (len > 255) len = 255; memcpy(cur->name, p, len); cur->name[len] = 0; }
            if (m->n_tensors <= 3) fprintf(stderr, "LINE %d name=%s\n", line_num, cur->name);
            if (m->n_tensors == 1) {
                fprintf(stderr, "  has_dtype=%d has_shape=%d has_offset=%d has_size=%d\n",
                    strstr(line, "\"dtype\"") ? 1 : 0,
                    strstr(line, "\"shape\"") ? 1 : 0,
                    strstr(line, "\"offset\"") ? 1 : 0,
                    strstr(line, "\"size\"") ? 1 : 0);
            }
        }
        if (!cur) continue;
        if ((p = strstr(line, "\"dtype\""))) {
            p = strchr(strchr(p, ':'), '"') + 1;
            cur->dtype = (strncmp(p, "I8", 2) == 0) ? 1 : 0;
        }
        if ((p = strstr(line, "\"shape\""))) {
            p = strchr(p, '[') + 1; int n = 0;
            while (n < 4) {
                while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' || *p == '\t') p++;
                if (*p == ']' || !*p) break;
                cur->shape[n++] = atoi(p);
                while (*p >= '0' && *p <= '9') p++;
            }
            cur->ndims = (int8_t)n;
        }
        if ((p = strstr(line, "\"offset\""))) {
            cur->file_offset = atoll(strchr(p, ':') + 1);
        }
        if ((p = strstr(line, "\"size\""))) {
            cur->size = atoll(strchr(p, ':') + 1);
        }
    }
    fclose(f);
    fprintf(stderr, "[Qwen3-VL] %d tensors in manifest\n", m->n_tensors);
    for (int i = 0; i < 3 && i < m->n_tensors; i++) {
        fprintf(stderr, "  tensor[%d]: name=%s dtype=%d shape=[%d,%d] offset=%lld size=%lld\n",
            i, m->tensors[i].name, m->tensors[i].dtype,
            m->tensors[i].shape[0], m->tensors[i].shape[1],
            (long long)m->tensors[i].file_offset, (long long)m->tensors[i].size);
    }
    return 0;
}

static Tensor* find_tensor(QwenModel *m, const char *name) {
    for (int i = 0; i < m->n_tensors; i++)
        if (strcmp(m->tensors[i].name, name) == 0) return &m->tensors[i];
    return NULL;
}

static int load_tensor(Tensor *t, QwenModel *m) {
    if (t->data) return 0;
    fprintf(stderr, "  [load_tensor] %s: allocating %lld bytes\n", t->name, (long long)t->size);
    fflush(stderr);
    t->data = malloc((size_t)t->size);
    if (!t->data) { fprintf(stderr, "OOM: %s (%lld bytes)\n", t->name, (long long)t->size); return -1; }
    int64_t pos = m->data_start + t->file_offset;
    fprintf(stderr, "  [load_tensor] %s: seeking to %lld\n", t->name, (long long)pos);
    fflush(stderr);
    if (_fseeki64(m->fp, pos, SEEK_SET) != 0) {
        fprintf(stderr, "FSEEK FAIL: %s to %lld\n", t->name, (long long)pos);
        return -1;
    }
    size_t remaining = (size_t)t->size;
    size_t chunk = 64*1024*1024;
    size_t offset = 0;
    char *raw = (char*)t->data;
    while (remaining > 0) {
        size_t to_read = (remaining < chunk) ? remaining : chunk;
        size_t n = fread(raw + offset, 1, to_read, m->fp);
        if (n != to_read) { fprintf(stderr, "Short read %s: expected %zu, got %zu\n", t->name, to_read, n); return -1; }
        offset += to_read;
        remaining -= to_read;
    }
    fprintf(stderr, "  [load_tensor] %s: read %lld bytes OK\n", t->name, (long long)t->size);
    fflush(stderr);
    /* If BF16, convert to float32 */
    if (t->dtype == 0) {
        int64_t nelems = 1;
        for (int i = 0; i < t->ndims; i++) nelems *= t->shape[i];
        fprintf(stderr, "  [load_tensor] %s: converting %lld BF16→F32\n", t->name, (long long)nelems);
        fflush(stderr);
        float *f32 = (float*)malloc(nelems * sizeof(float));
        if (!f32) { fprintf(stderr, "OOM F32: %s\n", t->name); return -1; }
        uint16_t *raw16 = (uint16_t*)raw;
        for (int64_t i = 0; i < nelems; i++) f32[i] = bf16(raw16[i]);
        free(raw);
        t->data = f32;
        t->dtype = 2; /* now F32 */
    }
    fprintf(stderr, "  [load_tensor] %s: done\n", t->name);
    fflush(stderr);
    return 0;
}

static void free_tensor(Tensor *t) { if (t->data) { free(t->data); t->data = NULL; } }

/* Load BF16 tensor and convert to FP32. Returns float* that caller must free. */
static float* load_bf16_as_f32(Tensor *t, QwenModel *m) {
    load_tensor(t, m); /* loads raw BF16 into t->data */
    int64_t nelems = 1;
    for (int i = 0; i < t->ndims; i++) nelems *= t->shape[i];
    float *out = (float*)malloc(nelems * sizeof(float));
    uint16_t *src = (uint16_t*)t->data;
    for (int64_t i = 0; i < nelems; i++) out[i] = bf16(src[i]);
    return out;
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

static void gemm_i8(const float *inp, const int8_t *w, const float *sc,
                    int M, int N, int K, float *out) {
    /* I8 dequant GEMM: out[m,n] = sum_k(inp[m,k] * w[n,k] * sc[n]) */
    memset(out, 0, (size_t)M * N * sizeof(float));
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float s = sc[n];
            const int8_t *wr = w + (int64_t)n * K;
            const float *ir = inp + (int64_t)m * K;
            float sum = 0;
            for (int k = 0; k < K; k++) sum += ir[k] * (float)wr[k] * s;
            out[(int64_t)m * N + n] = sum;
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

static void transformer_layer(QwenModel *m, int idx, float *hidden, int seq,
                              const float *cos_c, const float *sin_c) {
    char buf[512];
    printf("  [L%d] start\n", idx); fflush(stdout);
    
    /* Pre-norm */
    snprintf(buf, sizeof(buf), "language_model.layers.%d.input_layernorm.weight", idx);
    Tensor *nw = find_tensor(m, buf);
    if (!nw) { fprintf(stderr, "  [L%d] NORM NOT FOUND: %s\n", idx, buf); fflush(stderr); return; }
    printf("  [L%d] loading norm...\n", idx); fflush(stdout);
    load_tensor(nw, m);
    printf("  [L%d] norm loaded (%p)\n", idx, nw->data); fflush(stdout);
    for (int i = 0; i < seq; i++) rmsnorm(hidden+i*QWEN_HIDDEN, (float*)nw->data, QWEN_HIDDEN);
    free_tensor(nw);

    int qd = QWEN_NUM_HEADS * QWEN_HEAD_DIM;
    int kvd = QWEN_KV_HEADS * QWEN_HEAD_DIM;
    printf("  [L%d] QKV projections (qd=%d, kvd=%d)...\n", idx, qd, kvd); fflush(stdout);

    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.q_proj.weight._data", idx);
    Tensor *qw = find_tensor(m, buf); load_tensor(qw, m);
    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.q_proj.weight._scale", idx);
    Tensor *qs = find_tensor(m, buf); load_tensor(qs, m);
    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.k_proj.weight._data", idx);
    Tensor *kw = find_tensor(m, buf); load_tensor(kw, m);
    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.k_proj.weight._scale", idx);
    Tensor *ks = find_tensor(m, buf); load_tensor(ks, m);
    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.v_proj.weight._data", idx);
    Tensor *vw = find_tensor(m, buf); load_tensor(vw, m);
    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.v_proj.weight._scale", idx);
    Tensor *vs = find_tensor(m, buf); load_tensor(vs, m);

    printf("    gemm_i8 q: M=%d N=%d K=%d\n", seq, qd, QWEN_HIDDEN); fflush(stdout);
    gemm_i8(hidden, (int8_t*)qw->data, (float*)qs->data, seq, qd, QWEN_HIDDEN, m->q_buf);
    printf("    gemm_i8 k: M=%d N=%d K=%d\n", seq, kvd, QWEN_HIDDEN); fflush(stdout);
    gemm_i8(hidden, (int8_t*)kw->data, (float*)ks->data, seq, kvd, QWEN_HIDDEN, m->k_buf);
    printf("    gemm_i8 v: M=%d N=%d K=%d\n", seq, kvd, QWEN_HIDDEN); fflush(stdout);
    gemm_i8(hidden, (int8_t*)vw->data, (float*)vs->data, seq, kvd, QWEN_HIDDEN, m->v_buf);
    free_tensor(qw); free_tensor(qs); free_tensor(kw); free_tensor(ks); free_tensor(vw); free_tensor(vs);

    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.q_norm.weight", idx);
    Tensor *qn = find_tensor(m, buf); load_tensor(qn, m);
    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.k_norm.weight", idx);
    Tensor *kn = find_tensor(m, buf); load_tensor(kn, m);
    for (int i = 0; i < seq; i++) {
        for (int h = 0; h < QWEN_NUM_HEADS; h++)
            rmsnorm(m->q_buf+i*qd+h*QWEN_HEAD_DIM, (float*)qn->data, QWEN_HEAD_DIM);
        for (int h = 0; h < QWEN_KV_HEADS; h++)
            rmsnorm(m->k_buf+i*kvd+h*QWEN_HEAD_DIM, (float*)kn->data, QWEN_HEAD_DIM);
    }
    free_tensor(qn); free_tensor(kn);

    /* Reshape to [heads, seq, dim] */
    float *qr = (float*)malloc((size_t)QWEN_NUM_HEADS*seq*QWEN_HEAD_DIM*sizeof(float));
    float *kr = (float*)malloc((size_t)QWEN_KV_HEADS*seq*QWEN_HEAD_DIM*sizeof(float));
    float *vr = (float*)malloc((size_t)QWEN_KV_HEADS*seq*QWEN_HEAD_DIM*sizeof(float));
    for (int i = 0; i < seq; i++) {
        for (int h = 0; h < QWEN_NUM_HEADS; h++)
            memcpy(qr+((int64_t)h*seq+i)*QWEN_HEAD_DIM, m->q_buf+i*qd+h*QWEN_HEAD_DIM, QWEN_HEAD_DIM*sizeof(float));
        for (int h = 0; h < QWEN_KV_HEADS; h++) {
            memcpy(kr+((int64_t)h*seq+i)*QWEN_HEAD_DIM, m->k_buf+i*kvd+h*QWEN_HEAD_DIM, QWEN_HEAD_DIM*sizeof(float));
            memcpy(vr+((int64_t)h*seq+i)*QWEN_HEAD_DIM, m->v_buf+i*kvd+h*QWEN_HEAD_DIM, QWEN_HEAD_DIM*sizeof(float));
        }
    }

    /* RoPE on Q,K */
    for (int h = 0; h < QWEN_NUM_HEADS; h++)
        for (int p = 0; p < seq; p++) {
            float *qr_ptr = qr+((int64_t)h*seq+p)*QWEN_HEAD_DIM;
            const float *co = cos_c+p*QWEN_HEAD_DIM, *si = sin_c+p*QWEN_HEAD_DIM;
            for (int d = 0; d < QWEN_HEAD_DIM/2; d++) {
                float c=co[d], s=si[d];
                float q0=qr_ptr[d], q1=qr_ptr[d+QWEN_HEAD_DIM/2];
                qr_ptr[d] = q0*c-q1*s; qr_ptr[d+QWEN_HEAD_DIM/2] = q0*s+q1*c;
            }
        }
    for (int h = 0; h < QWEN_KV_HEADS; h++)
        for (int p = 0; p < seq; p++) {
            float *kr_ptr = kr+((int64_t)h*seq+p)*QWEN_HEAD_DIM;
            const float *co = cos_c+p*QWEN_HEAD_DIM, *si = sin_c+p*QWEN_HEAD_DIM;
            for (int d = 0; d < QWEN_HEAD_DIM/2; d++) {
                float c=co[d], s=si[d];
                float k0=kr_ptr[d], k1=kr_ptr[d+QWEN_HEAD_DIM/2];
                kr_ptr[d] = k0*c-k1*s; kr_ptr[d+QWEN_HEAD_DIM/2] = k0*s+k1*c;
            }
        }

    /* Expand K,V for GQA */
    float *kr_f = (float*)malloc((size_t)QWEN_NUM_HEADS*seq*QWEN_HEAD_DIM*sizeof(float));
    float *vr_f = (float*)malloc((size_t)QWEN_NUM_HEADS*seq*QWEN_HEAD_DIM*sizeof(float));
    int qpkv = QWEN_NUM_HEADS / QWEN_KV_HEADS;
    for (int g = 0; g < QWEN_KV_HEADS; g++)
        for (int j = 0; j < qpkv; j++) {
            memcpy(kr_f+((g*qpkv+j)*seq)*QWEN_HEAD_DIM, kr+(g*seq)*QWEN_HEAD_DIM, (size_t)seq*QWEN_HEAD_DIM*sizeof(float));
            memcpy(vr_f+((g*qpkv+j)*seq)*QWEN_HEAD_DIM, vr+(g*seq)*QWEN_HEAD_DIM, (size_t)seq*QWEN_HEAD_DIM*sizeof(float));
        }
    free(kr); free(vr);

    /* Attention */
    float *ao = (float*)calloc((size_t)QWEN_NUM_HEADS*seq*QWEN_HEAD_DIM, sizeof(float));
    for (int h = 0; h < QWEN_NUM_HEADS; h++)
        attn_head(qr+(int64_t)h*seq*QWEN_HEAD_DIM, kr_f+(int64_t)h*seq*QWEN_HEAD_DIM,
                  vr_f+(int64_t)h*seq*QWEN_HEAD_DIM, ao+(int64_t)h*seq*QWEN_HEAD_DIM,
                  m->attn_ws+(int64_t)h*MAX_SEQ_LEN*MAX_SEQ_LEN, seq, QWEN_HEAD_DIM);
    free(qr); free(kr_f); free(vr_f);

    /* Output proj */
    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.o_proj.weight._data", idx);
    Tensor *ow = find_tensor(m, buf); load_tensor(ow, m);
    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.o_proj.weight._scale", idx);
    Tensor *os2 = find_tensor(m, buf); load_tensor(os2, m);
    for (int i = 0; i < seq; i++)
        for (int h = 0; h < QWEN_NUM_HEADS; h++)
            memcpy(m->q_buf+i*qd+h*QWEN_HEAD_DIM, ao+((int64_t)h*seq+i)*QWEN_HEAD_DIM, QWEN_HEAD_DIM*sizeof(float));
    gemm_i8(m->q_buf, (int8_t*)ow->data, (float*)os2->data, seq, QWEN_HIDDEN, qd, m->attn_out);
    free_tensor(ow); free_tensor(os2); free(ao);
    for (int i = 0; i < seq*QWEN_HIDDEN; i++) hidden[i] += m->attn_out[i];

    /* Post-norm */
    snprintf(buf, sizeof(buf), "language_model.layers.%d.post_attention_layernorm.weight", idx);
    nw = find_tensor(m, buf); load_tensor(nw, m);
    for (int i = 0; i < seq; i++) rmsnorm(hidden+i*QWEN_HIDDEN, (float*)nw->data, QWEN_HIDDEN);
    free_tensor(nw);

    /* FFN */
    snprintf(buf, sizeof(buf), "language_model.layers.%d.mlp.gate_proj.weight._data", idx);
    Tensor *gw = find_tensor(m, buf); load_tensor(gw, m);
    snprintf(buf, sizeof(buf), "language_model.layers.%d.mlp.gate_proj.weight._scale", idx);
    Tensor *gs = find_tensor(m, buf); load_tensor(gs, m);
    snprintf(buf, sizeof(buf), "language_model.layers.%d.mlp.up_proj.weight._data", idx);
    Tensor *uw = find_tensor(m, buf); load_tensor(uw, m);
    snprintf(buf, sizeof(buf), "language_model.layers.%d.mlp.up_proj.weight._scale", idx);
    Tensor *us2 = find_tensor(m, buf); load_tensor(us2, m);
    snprintf(buf, sizeof(buf), "language_model.layers.%d.mlp.down_proj.weight._data", idx);
    Tensor *dw = find_tensor(m, buf); load_tensor(dw, m);
    snprintf(buf, sizeof(buf), "language_model.layers.%d.mlp.down_proj.weight._scale", idx);
    Tensor *ds = find_tensor(m, buf); load_tensor(ds, m);

    gemm_i8(hidden, (int8_t*)gw->data, (float*)gs->data, seq, QWEN_INTERMEDIATE, QWEN_HIDDEN, m->gate_buf);
    gemm_i8(hidden, (int8_t*)uw->data, (float*)us2->data, seq, QWEN_INTERMEDIATE, QWEN_HIDDEN, m->up_buf);
    for (int i = 0; i < seq*QWEN_INTERMEDIATE; i++) m->gate_buf[i] = silu(m->gate_buf[i]) * m->up_buf[i];
    gemm_i8(m->gate_buf, (int8_t*)dw->data, (float*)ds->data, seq, QWEN_HIDDEN, QWEN_INTERMEDIATE, m->ffn_tmp);
    free_tensor(gw); free_tensor(gs); free_tensor(uw); free_tensor(us2); free_tensor(dw); free_tensor(ds);
    for (int i = 0; i < seq*QWEN_HIDDEN; i++) hidden[i] += m->ffn_tmp[i];
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "Usage: %s <manifest> <safetensors> <prompt>\n", argv[0]); return 1; }
    printf("[Qwen3-VL Text Encoder] WuBuMM C11\n");
    printf("  Prompt: \"%s\"\n", argv[3]);

    QwenModel m; memset(&m, 0, sizeof(m));
    if (parse_manifest(&m, argv[1], argv[2]) != 0) return 1;

    /* Allocate */
    printf("[Qwen3-VL] Allocating workspaces (51 MB)...\n"); fflush(stdout);
    printf("  hidden...\n"); fflush(stdout);
    m.hidden   = (float*)calloc(MAX_SEQ_LEN * QWEN_HIDDEN, sizeof(float));
    printf("  q_buf...\n"); fflush(stdout);
    m.q_buf    = (float*)calloc(MAX_SEQ_LEN * QWEN_NUM_HEADS * QWEN_HEAD_DIM, sizeof(float));
    printf("  k_buf...\n"); fflush(stdout);
    m.k_buf    = (float*)calloc(MAX_SEQ_LEN * QWEN_KV_HEADS * QWEN_HEAD_DIM, sizeof(float));
    printf("  v_buf...\n"); fflush(stdout);
    m.v_buf    = (float*)calloc(MAX_SEQ_LEN * QWEN_KV_HEADS * QWEN_HEAD_DIM, sizeof(float));
    printf("  attn_out...\n"); fflush(stdout);
    m.attn_out = (float*)calloc(MAX_SEQ_LEN * QWEN_HIDDEN, sizeof(float));
    printf("  gate_buf...\n"); fflush(stdout);
    m.gate_buf = (float*)calloc(MAX_SEQ_LEN * QWEN_INTERMEDIATE, sizeof(float));
    printf("  up_buf...\n"); fflush(stdout);
    m.up_buf   = (float*)calloc(MAX_SEQ_LEN * QWEN_INTERMEDIATE, sizeof(float));
    printf("  ffn_tmp...\n"); fflush(stdout);
    m.ffn_tmp  = (float*)calloc(MAX_SEQ_LEN * QWEN_HIDDEN, sizeof(float));
    printf("  rope...\n"); fflush(stdout);
    m.rope_cos = (float*)calloc(MAX_SEQ_LEN * QWEN_HEAD_DIM, sizeof(float));
    m.rope_sin = (float*)calloc(MAX_SEQ_LEN * QWEN_HEAD_DIM, sizeof(float));
    printf("  attn_ws...\n"); fflush(stdout);
    m.attn_ws  = (float*)calloc(QWEN_NUM_HEADS * MAX_SEQ_LEN * MAX_SEQ_LEN, sizeof(float));
    printf("[Qwen3-VL] Workspaces allocated OK\n"); fflush(stdout);

    /* Tokenize (byte-level fallback) */
    int tok[MAX_SEQ_LEN], seq = 0;
    const unsigned char *p = (const unsigned char*)argv[3];
    while (*p && seq < MAX_SEQ_LEN) tok[seq++] = (int)(*p++);
    printf("[Qwen3-VL] Tokens: %d\n", seq); fflush(stdout);

    /* Embedding */
    printf("[Qwen3-VL] Looking up embedding tensor...\n"); fflush(stdout);
    Tensor *emb = find_tensor(&m, "language_model.embed_tokens.weight");
    printf("  Found: %p\n", (void*)emb); fflush(stdout);
    if (!emb) { fprintf(stderr, "ERROR: embedding tensor not found!\n"); return 1; }
    printf("  Loading embedding (%lld bytes)...\n", (long long)emb->size); fflush(stdout);
    if (load_tensor(emb, &m)) return 1;
    printf("  Embedding loaded OK\n"); fflush(stdout);
    float *emb_check = (float*)emb->data;
    printf("  Embed[0..3] = %.4f %.4f %.4f %.4f\n", emb_check[0], emb_check[1], emb_check[2], emb_check[3]);
    fflush(stdout);
    for (int i = 0; i < seq; i++) {
        int t = tok[i] % QWEN_VOCAB_SIZE;
        printf("  token %d: id=%d\n", i, t); fflush(stdout);
        const float *row = (float*)emb->data + (int64_t)t * QWEN_HIDDEN;
        printf("    row=%p\n", (void*)row); fflush(stdout);
        float *dst = m.hidden + (int64_t)i * QWEN_HIDDEN;
        printf("    dst=%p (hidden=%p)\n", (void*)dst, (void*)m.hidden); fflush(stdout);
        memcpy(dst, row, QWEN_HIDDEN * sizeof(float));
        printf("    done\n"); fflush(stdout);
    }
    free_tensor(emb);
    printf("[Qwen3-VL] Embedding done, starting RoPE...\n"); fflush(stdout);

    /* RoPE */
    printf("  rope_cos=%p rope_sin=%p\n", (void*)m.rope_cos, (void*)m.rope_sin); fflush(stdout);
    rope_cache(m.rope_cos, m.rope_sin, seq, QWEN_HEAD_DIM, QWEN_ROPE_THETA);
    printf("  RoPE done\n"); fflush(stdout);

    /* Forward */
    printf("[Qwen3-VL] Running %d layers (CPU, slow)...\n", QWEN_NUM_LAYERS);
    for (int l = 0; l < QWEN_NUM_LAYERS; l++) {
        transformer_layer(&m, l, m.hidden, seq, m.rope_cos, m.rope_sin);
        if (l % 10 == 0 || l == QWEN_NUM_LAYERS-1)
            printf("  Layer %d/%d\n", l+1, QWEN_NUM_LAYERS);
    }

    /* Final norm */
    Tensor *fn = find_tensor(&m, "language_model.model.norm.weight");
    if (fn) { load_tensor(fn, &m);
        for (int i = 0; i < seq; i++) rmsnorm(m.hidden+i*QWEN_HIDDEN, (float*)fn->data, QWEN_HIDDEN);
        free_tensor(fn);
    }

    /* Save */
    FILE *f = fopen("build/qwen3vl_text_embeds.f32", "wb");
    if (f) {
        int hdr[2] = {seq, QWEN_HIDDEN};
        fwrite(hdr, sizeof(int), 2, f);
        fwrite(m.hidden, sizeof(float), seq*QWEN_HIDDEN, f);
        fclose(f);
        printf("[Qwen3-VL] Saved build/qwen3vl_text_embeds.f2 (%d x %d)\n", seq, QWEN_HIDDEN);
    }

    /* Cleanup */
    free(m.hidden); free(m.q_buf); free(m.k_buf); free(m.v_buf);
    free(m.attn_out); free(m.gate_buf); free(m.up_buf);
    free(m.ffn_tmp); free(m.rope_cos); free(m.rope_sin); free(m.attn_ws);
    if (m.fp) fclose(m.fp);
    printf("[Qwen3-VL] Done.\n");
    return 0;
}
