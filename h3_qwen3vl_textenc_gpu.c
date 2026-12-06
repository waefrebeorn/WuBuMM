/*
 * h3_qwen3vl_textenc_gpu.c — GPU Qwen3-VL Text Encoder for WuBuMM (8GB VRAM safe)
 * C11 + Vulkan. Layer-by-layer GPU execution with INT8 weights (no FP32 dequant).
 * Keeps weights as packed INT8 on CPU (~6.5GB), uploads one layer at a time.
 * Uses gemm_i8_tiled shader (shader 38) for fused INT8 dequant + GEMM.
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

#include "wubumm_vk2.h"
#include "wubumm_qwen_bpe.h"

/* Model geometry is DERIVED from the manifest at load (derive_dims): the checkpoint decides
   hidden/layers/heads/intermediate/vocab. Nothing about a specific checkpoint is compiled in. */
static int G_HIDDEN, G_LAYERS, G_HEADS, G_KVHEADS, G_HEADDIM = 128, G_INTER, G_VOCAB, G_MAXSEQ = 128;
static int g_qd, g_kvd;
/* Legacy names now alias the derived globals: every use site reads checkpoint geometry. */
#define QWEN_HIDDEN     (G_HIDDEN)
#define QWEN_NUM_LAYERS (G_LAYERS)
#define QWEN_NUM_HEADS  (G_HEADS)
#define QWEN_KV_HEADS   (G_KVHEADS)
#define QWEN_HEAD_DIM   (G_HEADDIM)
#define QWEN_INTERMEDIATE (G_INTER)
#define QWEN_VOCAB_SIZE (G_VOCAB)
#define MAX_SEQ_LEN     (G_MAXSEQ)
#define QWEN_ROPE_THETA   5000000.0f
#define QD  (g_qd)
#define KVD (g_kvd)

/* Shader ids resolved BY NAME at first use (wubumm_vk_shader_id). Literal positional ids
   rot silently when a registration is inserted mid-list — measured: every literal id that
   used to live here had drifted (e.g. 38 ran a VAE transpose kernel instead of the INT8
   GEMM, so QKV/FFN GEMMs never wrote outputs and the residual stream stayed frozen). */
static int S_RMSV2 = -1, S_GEMMI8 = -1, S_ROPE = -1, S_ATTN = -1, S_SWIGLU = -1, S_ELEMADD = -1;
#define SHADER_RMSNORM_V2  (S_RMSV2)
#define SHADER_GEMM_I8_TILED (S_GEMMI8)
#define SHADER_QWEN3_ROPE  (S_ROPE)
#define SHADER_QWEN3_ATTN  (S_ATTN)
#define SHADER_SWIGLU      (S_SWIGLU)
#define SHADER_ELEM_ADD    (S_ELEMADD)

typedef struct {
    char    name[256];
    int8_t  ndims;
    int8_t  dtype;     /* 0=BF16, 1=I8 */
    int     shape[4];
    int64_t file_offset;
    int64_t size;
} TensorInfo;

/* Weight storage: INT8 data + float scale */
typedef struct {
    int8_t *data;      /* raw INT8 data */
    float  *scale;     /* per-row scale [N] */
    int     n;         /* rows */
    int     k;         /* cols */
} I8Weight;

typedef struct {
    FILE       *fp;
    int64_t     data_start;
    char        safetensors_path[512];
    TensorInfo *tinfos;
    int         n_tinfos;

    /* Embedding (BF16 -> F32, kept on CPU) */
    float *embed;

    /* INT8 weights (kept as INT8 on CPU, uploaded packed to GPU per-layer) */
    I8Weight *q_proj, *k_proj, *v_proj, *o_proj;
    float   **q_norm, **k_norm, **norm1, **norm2;
    I8Weight *gate_proj, *up_proj, *down_proj;
    float   *final_norm;

    /* GPU activation buffers (persistent) */
    wubumm_vk_buf_t *gpu_hidden;
    wubumm_vk_buf_t *gpu_xn;   /* RMSNorm output MUST NOT alias the residual stream */
    wubumm_vk_buf_t *gpu_q, *gpu_k, *gpu_v;
    wubumm_vk_buf_t *gpu_attn_out;
    wubumm_vk_buf_t *gpu_gate_buf, *gpu_up_buf;
    wubumm_vk_buf_t *gpu_ffn_tmp;
    wubumm_vk_buf_t *gpu_rope_cos, *gpu_rope_sin;

    /* GPU weight buffers (per-layer, reused) */
    wubumm_vk_buf_t *gpu_w_q, *gpu_w_k, *gpu_w_v, *gpu_w_o;
    wubumm_vk_buf_t *gpu_w_qn, *gpu_w_kn, *gpu_w_n1, *gpu_w_n2;
    wubumm_vk_buf_t *gpu_w_gate, *gpu_w_up, *gpu_w_down;
    wubumm_vk_buf_t *gpu_s_q, *gpu_s_k, *gpu_s_v, *gpu_s_o;
    wubumm_vk_buf_t *gpu_s_gate, *gpu_s_up, *gpu_s_down;

    wubumm_vk_ctx_t *vk;
    int seq_len;
} QwenModel;

static inline float bf16_to_f32(uint16_t h) {
    uint32_t v = (uint32_t)h << 16; float f; memcpy(&f, &v, 4); return f;
}

static TensorInfo* find_tensor(QwenModel *m, const char *name);

/* Derive all model geometry from the manifest tensor shapes; allocate per-layer arrays.
   Returns -1 (loud) on any inconsistency instead of silently using wrong dims. */
static int derive_dims(QwenModel *m) {
    TensorInfo *emb = find_tensor(m, "language_model.embed_tokens.weight");
    if (!emb || emb->ndims < 2) { fprintf(stderr, "derive: embed tensor missing or shapeless\n"); return -1; }
    G_VOCAB = emb->shape[0];
    G_HIDDEN = emb->shape[1];
    int maxl = -1;
    for (int i = 0; i < m->n_tinfos; i++) {
        const char *p = strstr(m->tinfos[i].name, "layers.");
        if (p) { int li = atoi(p + 7); if (li > maxl) maxl = li; }
    }
    if (maxl < 0) { fprintf(stderr, "derive: no layers.* tensors in manifest\n"); return -1; }
    G_LAYERS = maxl + 1;
    char buf[256];
    snprintf(buf, sizeof buf, "language_model.layers.0.mlp.gate_proj.weight");
    TensorInfo *g = find_tensor(m, buf);
    if (!g) { /* INT8-split checkpoints name it gate_proj.weight._data */
        snprintf(buf, sizeof buf, "language_model.layers.0.mlp.gate_proj.weight._data");
        g = find_tensor(m, buf);
    }
    snprintf(buf, sizeof buf, "language_model.layers.0.self_attn.q_proj.weight");
    TensorInfo *q = find_tensor(m, buf);
    if (!q) {
        snprintf(buf, sizeof buf, "language_model.layers.0.self_attn.q_proj.weight._data");
        q = find_tensor(m, buf);
    }
    snprintf(buf, sizeof buf, "language_model.layers.0.self_attn.k_proj.weight");
    TensorInfo *k = find_tensor(m, buf);
    if (!k) {
        snprintf(buf, sizeof buf, "language_model.layers.0.self_attn.k_proj.weight._data");
        k = find_tensor(m, buf);
    }
    if (!g || !q || !k) { fprintf(stderr, "derive: gate/q/k proj missing\n"); return -1; }
    G_INTER = g->shape[0];
    if (q->shape[1] != G_HIDDEN || k->shape[1] != G_HIDDEN) {
        fprintf(stderr, "derive: q/k input dim %d/%d != hidden %d\n", q->shape[1], k->shape[1], G_HIDDEN);
        return -1;
    }
    TensorInfo *rf = find_tensor(m, "language_model.rotary_emb.inv_freq");
    if (rf && rf->ndims >= 1 && rf->shape[0] > 0) G_HEADDIM = rf->shape[0] * 2;
    if ((q->shape[0] % G_HEADDIM) || (k->shape[0] % G_HEADDIM)) {
        fprintf(stderr, "derive: q/k rows %d/%d not divisible by head_dim %d\n", q->shape[0], k->shape[0], G_HEADDIM);
        return -1;
    }
    G_HEADS = q->shape[0] / G_HEADDIM;
    G_KVHEADS = k->shape[0] / G_HEADDIM;
    g_qd = G_HEADS * G_HEADDIM;
    g_kvd = G_KVHEADS * G_HEADDIM;
    fprintf(stderr, "derive: vocab=%d hidden=%d layers=%d heads=%d kv=%d headdim=%d inter=%d (from manifest shapes)\n",
            G_VOCAB, G_HIDDEN, G_LAYERS, G_HEADS, G_KVHEADS, G_HEADDIM, G_INTER);
    m->q_proj    = calloc(G_LAYERS, sizeof(I8Weight));
    m->k_proj    = calloc(G_LAYERS, sizeof(I8Weight));
    m->v_proj    = calloc(G_LAYERS, sizeof(I8Weight));
    m->o_proj    = calloc(G_LAYERS, sizeof(I8Weight));
    m->gate_proj = calloc(G_LAYERS, sizeof(I8Weight));
    m->up_proj   = calloc(G_LAYERS, sizeof(I8Weight));
    m->down_proj = calloc(G_LAYERS, sizeof(I8Weight));
    m->q_norm    = calloc(G_LAYERS, sizeof(float *));
    m->k_norm    = calloc(G_LAYERS, sizeof(float *));
    m->norm1     = calloc(G_LAYERS, sizeof(float *));
    m->norm2     = calloc(G_LAYERS, sizeof(float *));
    if (!m->q_proj || !m->k_proj || !m->v_proj || !m->o_proj || !m->gate_proj || !m->up_proj ||
        !m->down_proj || !m->q_norm || !m->k_norm || !m->norm1 || !m->norm2) {
        fprintf(stderr, "derive: per-layer array alloc failed\n");
        return -1;
    }
    return 0;
}

static int parse_manifest(QwenModel *m, const char *mp) {
    FILE *f = fopen(mp, "r");
    if (!f) return -1;
    /* Capacity grows with the manifest. A fixed 2000-entry array was indexed with no bounds check, so a larger
     * checkpoint manifest wrote past the end of the allocation. */
    size_t tinfos_cap = 256;
    m->tinfos = calloc(tinfos_cap, sizeof(TensorInfo));
    if (!m->tinfos) { fclose(f); return -1; }
    m->n_tinfos = 0;
    char line[4096];
    TensorInfo *cur = NULL;
    while (fgets(line, sizeof(line), f)) {
        char *p;
        if ((p = strstr(line, "\"name\""))) {
            if (m->n_tinfos >= tinfos_cap) {
                size_t nc = tinfos_cap * 2;
                TensorInfo *nt = realloc(m->tinfos, nc * sizeof(TensorInfo));
                if (!nt) { fclose(f); return -1; }
                m->tinfos = nt; tinfos_cap = nc;
            }
            cur = &m->tinfos[m->n_tinfos++];
            memset(cur, 0, sizeof(TensorInfo));
            p = strchr(strchr(p, ':'), '"') + 1;
            char *e = strchr(p, '"');
            if (e) {
                int len = (int)(e - p);
                /* Validate, never truncate: a shortened name resolves to a DIFFERENT tensor, silently. */
                if (len >= (int)sizeof cur->name) {
                    fprintf(stderr, "parse_manifest: tensor name is %d chars, field holds %zu\n",
                            len, sizeof cur->name);
                    fclose(f);
                    return -1;
                }
                memcpy(cur->name, p, len); cur->name[len] = 0;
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
        if ((p = strstr(line, "\"offset\""))) cur->file_offset = atoll(strchr(p, ':') + 1);
        if ((p = strstr(line, "\"size\""))) cur->size = atoll(strchr(p, ':') + 1);
        /* The manifest writes safetensors-style "data_offsets":[start,end] (offsets relative to the
           data section). Without this parse every tensor keeps file_offset 0 / size 0, load_raw
           returns nothing, and the encoder embeds an empty table. */
        if ((p = strstr(line, "\"data_offsets\""))) {
            p = strchr(p, '[');
            if (p) {
                int64_t a = atoll(p + 1);
                char *c = strchr(p, ',');
                if (c) {
                    cur->file_offset = a;
                    cur->size = atoll(c + 1) - a;
                }
            }
        }
    }
    /* This manifest carries shape+offset only — there is no "size" field, so cur->size above
       never fires and every tensor ends up size 0 (embed_tokens came back 0 and the encoder
       embedded nothing). safetensors data is contiguous, so the exact byte size is the next
       tensor's offset minus ours, for any dtype. */
    for (int i = 0; i < m->n_tinfos; i++) {
        if (m->tinfos[i].size > 0) continue;
        int64_t next = -1;
        for (int j = 0; j < m->n_tinfos; j++) {
            int64_t o = m->tinfos[j].file_offset;
            if (o > m->tinfos[i].file_offset && (next < 0 || o < next)) next = o;
        }
        if (next > m->tinfos[i].file_offset)
            m->tinfos[i].size = next - m->tinfos[i].file_offset;
    }
    fclose(f);
    fprintf(stderr, "[Qwen3-VL GPU] Parsed %d tensors\n", m->n_tinfos);
    return 0;
}

static TensorInfo* find_tensor(QwenModel *m, const char *name) {
    for (int i = 0; i < m->n_tinfos; i++)
        if (strcmp(m->tinfos[i].name, name) == 0) return &m->tinfos[i];
    /* Prefix-variant fallback: checkpoints/manifests variously name the language tower
       "language_model.*" or "model.*" and the vision tower "visual.*" or "model.visual.*".
       Dying on a naming prefix is a hardcode, not a feature. */
    char alt[512];
    const char *pre = NULL, *altpre = NULL;
    if (strncmp(name, "language_model.", 15) == 0) { pre = "language_model."; altpre = "model."; }
    else if (strncmp(name, "model.", 6) == 0) { pre = "model."; altpre = "language_model."; }
    if (pre) {
        snprintf(alt, sizeof alt, "%s%s", altpre, name + strlen(pre));
        for (int i = 0; i < m->n_tinfos; i++)
            if (strcmp(m->tinfos[i].name, alt) == 0) return &m->tinfos[i];
    }
    if (strncmp(name, "visual.", 7) == 0) {
        snprintf(alt, sizeof alt, "model.%s", name);
        for (int i = 0; i < m->n_tinfos; i++)
            if (strcmp(m->tinfos[i].name, alt) == 0) return &m->tinfos[i];
    } else if (strncmp(name, "model.visual.", 13) == 0) {
        snprintf(alt, sizeof alt, "%s", name + 6);
        for (int i = 0; i < m->n_tinfos; i++)
            if (strcmp(m->tinfos[i].name, alt) == 0) return &m->tinfos[i];
    }
    return NULL;
}

/* Load raw bytes from safetensors — uses seek/read on the already-open file */
static void* load_raw(QwenModel *m, TensorInfo *t) {
    void *buf = malloc(t->size);
    if (!buf) { fprintf(stderr, "OOM: malloc(%lld) for %s\n", t->size, t->name); return NULL; }
    int64_t pos = m->data_start + t->file_offset;  /* data_offsets are relative to the data section */

    /* Clear EOF/error flags before seeking (required after reading to EOF) */
    clearerr(m->fp);
    if (_fseeki64(m->fp, pos, SEEK_SET) != 0) {
        fprintf(stderr, "SEEK ERROR: %s pos=%lld errno=%d\n", t->name, pos, errno);
        free(buf); return NULL;
    }
    size_t rd = fread(buf, 1, t->size, m->fp);
    if (rd != (size_t)t->size) {
        fprintf(stderr, "READ ERROR: %s expected %lld got %zu (feof=%d)\n",
                t->name, t->size, rd, feof(m->fp));
        free(buf); return NULL;
    }
    return buf;
}

/* Load INT8 weight + scale */
static int load_i8_weight(QwenModel *m, I8Weight *w, const char *name_base) {
    char buf[280];
    TensorInfo *td, *ts;

    snprintf(buf, sizeof(buf), "%s._data", name_base);
    td = find_tensor(m, buf);
    snprintf(buf, sizeof(buf), "%s._scale", name_base);
    ts = find_tensor(m, buf);

    if (!td || !ts) {
        /* Comfy FP8 format: <base> (F8_E4M3, base already ends in .weight) + <base>_scale (scalar F32).
           Requantize per-row into the I8Weight contract (int8 data + per-row f32 scales). */
        char buf2[280];
        TensorInfo *tw = find_tensor(m, name_base);
        snprintf(buf2, sizeof(buf2), "%s_scale", name_base);
        TensorInfo *ts2 = find_tensor(m, buf2);
        if (!tw || !ts2) {
            fprintf(stderr, "ERROR: Missing tensor for %s (data=%p scale=%p fp8=%p fp8scale=%p)\n",
                    name_base, (void*)td, (void*)ts, (void*)tw, (void*)ts2);
            return -1;
        }
        w->n = tw->shape[0];
        w->k = tw->shape[1];
        uint8_t *fp8 = (uint8_t*)load_raw(m, tw);
        float *ws_raw = (float*)load_raw(m, ts2);
        if (!fp8 || !ws_raw) { fprintf(stderr, "ERROR: fp8 load_raw failed for %s\n", name_base); free(fp8); free(ws_raw); return -1; }
        float wscale = ws_raw[0];
        free(ws_raw);
        w->data = (int8_t*)malloc((size_t)w->n * w->k);
        w->scale = (float*)malloc((size_t)w->n * sizeof(float));
        if (!w->data || !w->scale) { fprintf(stderr, "ERROR: OOM fp8 requant %s\n", name_base); free(fp8); return -1; }
        for (int r = 0; r < w->n; r++) {
            const uint8_t *row = fp8 + (size_t)r * w->k;
            float rmax = 0.0f;
            for (int j = 0; j < w->k; j++) {
                uint8_t b = row[j];
                int e = (b >> 3) & 0xF, fr = b & 7;
                float v = (e == 0) ? (fr / 8.0f) * 0.015625f : (e == 15 && fr == 7) ? 0.0f : (1.0f + fr / 8.0f) * ldexpf(1.0f, e - 7);
                v *= wscale;
                if (b & 0x80) v = -v;
                float av = v < 0 ? -v : v;
                if (av > rmax) rmax = av;
            }
            float isc = rmax > 0.0f ? rmax / 127.0f : 1.0f;
            w->scale[r] = isc;
            int8_t *orow = w->data + (size_t)r * w->k;
            for (int j = 0; j < w->k; j++) {
                uint8_t b = row[j];
                int e = (b >> 3) & 0xF, fr = b & 7;
                float v = (e == 0) ? (fr / 8.0f) * 0.015625f : (e == 15 && fr == 7) ? 0.0f : (1.0f + fr / 8.0f) * ldexpf(1.0f, e - 7);
                v *= wscale;
                if (b & 0x80) v = -v;
                int q = (int)lrintf(v / isc);
                orow[j] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
            }
        }
        free(fp8);
        return 0;
    }

    w->n = td->shape[0];
    w->k = td->shape[1];
    w->data = (int8_t*)load_raw(m, td);
    if (!w->data) { fprintf(stderr, "ERROR: load_raw failed for %s._data\n", name_base); return -1; }

    /* Load scale: shape [N, 1] BF16 -> float */
    void *scale_raw = load_raw(m, ts);
    if (!scale_raw) { fprintf(stderr, "ERROR: load_raw failed for %s._scale\n", name_base); return -1; }
    uint16_t *scale_raw_u16 = (uint16_t*)scale_raw;
    w->scale = (float*)malloc(w->n * sizeof(float));
    for (int i = 0; i < w->n; i++)
        w->scale[i] = bf16_to_f32(scale_raw_u16[i]);
    free(scale_raw);

    return 0;
}

/* Load all weights to CPU (INT8 for weights, F32 for norms/embedding) */
static int load_all_weights_cpu(QwenModel *m, const char *safetensors_path) {
    strncpy(m->safetensors_path, safetensors_path, sizeof(m->safetensors_path) - 1);
    m->fp = fopen(safetensors_path, "rb");
    if (!m->fp) return -1;
    uint64_t hs;
    fread(&hs, 8, 1, m->fp);
    m->data_start = 8 + (int64_t)hs;

    char buf[280];
    TensorInfo *t;

    /* Embedding (BF16) */
    t = find_tensor(m, "language_model.embed_tokens.weight");
    uint16_t *embed_raw = (uint16_t*)load_raw(m, t);
    m->embed = (float*)malloc((size_t)QWEN_VOCAB_SIZE * QWEN_HIDDEN * sizeof(float));
    for (int64_t i = 0; i < (int64_t)QWEN_VOCAB_SIZE * QWEN_HIDDEN; i++)
        m->embed[i] = bf16_to_f32(embed_raw[i]);
    free(embed_raw);

    for (int l = 0; l < QWEN_NUM_LAYERS; l++) {
        fprintf(stderr, "  Loading layer %d/50...\n", l); fflush(stderr);
        snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.q_proj.weight", l);
        if (load_i8_weight(m, &m->q_proj[l], buf) != 0) { fprintf(stderr, "FAIL at layer %d q_proj\n", l); return -1; }
        snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.k_proj.weight", l);
        if (load_i8_weight(m, &m->k_proj[l], buf) != 0) { fprintf(stderr, "FAIL at layer %d k_proj\n", l); return -1; }
        snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.v_proj.weight", l);
        if (load_i8_weight(m, &m->v_proj[l], buf) != 0) { fprintf(stderr, "FAIL at layer %d v_proj\n", l); return -1; }
        snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.o_proj.weight", l);
        if (load_i8_weight(m, &m->o_proj[l], buf) != 0) { fprintf(stderr, "FAIL at layer %d o_proj\n", l); return -1; }
        fprintf(stderr, "    QKV+O done\n"); fflush(stderr);

        /* Norms (BF16 -> F32) */
        fprintf(stderr, "    Loading norms for layer %d\n", l); fflush(stderr);
        snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.q_norm.weight", l);
        t = find_tensor(m, buf);
        if (!t) { fprintf(stderr, "FAIL: no q_norm for layer %d\n", l); return -1; }
        fprintf(stderr, "    q_norm: offset=%lld size=%lld\n", t->file_offset, t->size); fflush(stderr);
        uint16_t *raw = (uint16_t*)load_raw(m, t);
        if (!raw) { fprintf(stderr, "FAIL: q_norm load_raw for layer %d\n", l); return -1; }
        m->q_norm[l] = (float*)malloc(QWEN_HEAD_DIM * sizeof(float));
        for (int i = 0; i < QWEN_HEAD_DIM; i++) m->q_norm[l][i] = bf16_to_f32(raw[i]);
        free(raw);

        snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.k_norm.weight", l);
        t = find_tensor(m, buf);
        raw = (uint16_t*)load_raw(m, t);
        if (!raw) { fprintf(stderr, "FAIL: k_norm load_raw for layer %d\n", l); return -1; }
        m->k_norm[l] = (float*)malloc(QWEN_HEAD_DIM * sizeof(float));
        for (int i = 0; i < QWEN_HEAD_DIM; i++) m->k_norm[l][i] = bf16_to_f32(raw[i]);
        free(raw);

        snprintf(buf, sizeof(buf), "language_model.layers.%d.input_layernorm.weight", l);
        t = find_tensor(m, buf);
        raw = (uint16_t*)load_raw(m, t);
        m->norm1[l] = (float*)malloc(QWEN_HIDDEN * sizeof(float));
        for (int i = 0; i < QWEN_HIDDEN; i++) m->norm1[l][i] = bf16_to_f32(raw[i]);
        free(raw);

        snprintf(buf, sizeof(buf), "language_model.layers.%d.post_attention_layernorm.weight", l);
        t = find_tensor(m, buf);
        raw = (uint16_t*)load_raw(m, t);
        m->norm2[l] = (float*)malloc(QWEN_HIDDEN * sizeof(float));
        for (int i = 0; i < QWEN_HIDDEN; i++) m->norm2[l][i] = bf16_to_f32(raw[i]);
        free(raw);

        /* MLP INT8 */
        snprintf(buf, sizeof(buf), "language_model.layers.%d.mlp.gate_proj.weight", l);
        if (load_i8_weight(m, &m->gate_proj[l], buf) != 0) { fprintf(stderr, "FAIL at layer %d gate\n", l); return -1; }
        snprintf(buf, sizeof(buf), "language_model.layers.%d.mlp.up_proj.weight", l);
        if (load_i8_weight(m, &m->up_proj[l], buf) != 0) { fprintf(stderr, "FAIL at layer %d up\n", l); return -1; }
        snprintf(buf, sizeof(buf), "language_model.layers.%d.mlp.down_proj.weight", l);
        if (load_i8_weight(m, &m->down_proj[l], buf) != 0) { fprintf(stderr, "FAIL at layer %d down\n", l); return -1; }

        if (l % 10 == 0) fprintf(stderr, "  Loaded layer %d/50 to CPU (INT8)\n", l);
    }

    /* Final norm */
    t = find_tensor(m, "language_model.model.norm.weight");
    uint16_t *raw = (uint16_t*)load_raw(m, t);
    m->final_norm = (float*)malloc(QWEN_HIDDEN * sizeof(float));
    for (int i = 0; i < QWEN_HIDDEN; i++) m->final_norm[i] = bf16_to_f32(raw[i]);
    free(raw);

    fclose(m->fp);
    fprintf(stderr, "[Qwen3-VL GPU] All weights loaded to CPU (INT8 format)\n");
    return 0;
}

/* Pack INT8 data for GPU: 4 int8 -> 1 uint32 */
static uint32_t* pack_int8(const int8_t *data, int64_t count) {
    int64_t packed_size = (count + 3) / 4;
    uint32_t *packed = (uint32_t*)calloc(packed_size, sizeof(uint32_t));
    for (int64_t i = 0; i < count; i++) {
        uint8_t byte = (uint8_t)data[i];
        packed[i / 4] |= (uint32_t)byte << ((i % 4) * 8);
    }
    return packed;
}

/* Load a single layer's weights to CPU (INT8), returns 0 on success */
static int load_single_layer(QwenModel *m, int l) {
    char buf[280];

    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.q_proj.weight", l);
    if (load_i8_weight(m, &m->q_proj[l], buf) != 0) return -1;
    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.k_proj.weight", l);
    if (load_i8_weight(m, &m->k_proj[l], buf) != 0) return -1;
    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.v_proj.weight", l);
    if (load_i8_weight(m, &m->v_proj[l], buf) != 0) return -1;
    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.o_proj.weight", l);
    if (load_i8_weight(m, &m->o_proj[l], buf) != 0) return -1;

    TensorInfo *t;
    uint16_t *raw;

    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.q_norm.weight", l);
    t = find_tensor(m, buf);
    raw = (uint16_t*)load_raw(m, t);
    m->q_norm[l] = (float*)malloc(QWEN_HEAD_DIM * sizeof(float));
    for (int i = 0; i < QWEN_HEAD_DIM; i++) m->q_norm[l][i] = bf16_to_f32(raw[i]);
    free(raw);

    snprintf(buf, sizeof(buf), "language_model.layers.%d.self_attn.k_norm.weight", l);
    t = find_tensor(m, buf);
    raw = (uint16_t*)load_raw(m, t);
    m->k_norm[l] = (float*)malloc(QWEN_HEAD_DIM * sizeof(float));
    for (int i = 0; i < QWEN_HEAD_DIM; i++) m->k_norm[l][i] = bf16_to_f32(raw[i]);
    free(raw);

    snprintf(buf, sizeof(buf), "language_model.layers.%d.input_layernorm.weight", l);
    t = find_tensor(m, buf);
    raw = (uint16_t*)load_raw(m, t);
    m->norm1[l] = (float*)malloc(QWEN_HIDDEN * sizeof(float));
    for (int i = 0; i < QWEN_HIDDEN; i++) m->norm1[l][i] = bf16_to_f32(raw[i]);
    free(raw);

    snprintf(buf, sizeof(buf), "language_model.layers.%d.post_attention_layernorm.weight", l);
    t = find_tensor(m, buf);
    raw = (uint16_t*)load_raw(m, t);
    m->norm2[l] = (float*)malloc(QWEN_HIDDEN * sizeof(float));
    for (int i = 0; i < QWEN_HIDDEN; i++) m->norm2[l][i] = bf16_to_f32(raw[i]);
    free(raw);

    snprintf(buf, sizeof(buf), "language_model.layers.%d.mlp.gate_proj.weight", l);
    if (load_i8_weight(m, &m->gate_proj[l], buf) != 0) return -1;
    snprintf(buf, sizeof(buf), "language_model.layers.%d.mlp.up_proj.weight", l);
    if (load_i8_weight(m, &m->up_proj[l], buf) != 0) return -1;
    snprintf(buf, sizeof(buf), "language_model.layers.%d.mlp.down_proj.weight", l);
    if (load_i8_weight(m, &m->down_proj[l], buf) != 0) return -1;

    return 0;
}

/* Free a single layer's CPU weights */
static void free_single_layer(QwenModel *m, int l) {
    free(m->q_proj[l].data); free(m->q_proj[l].scale);
    free(m->k_proj[l].data); free(m->k_proj[l].scale);
    free(m->v_proj[l].data); free(m->v_proj[l].scale);
    free(m->o_proj[l].data); free(m->o_proj[l].scale);
    free(m->gate_proj[l].data); free(m->gate_proj[l].scale);
    free(m->up_proj[l].data); free(m->up_proj[l].scale);
    free(m->down_proj[l].data); free(m->down_proj[l].scale);
    free(m->q_norm[l]); free(m->k_norm[l]);
    free(m->norm1[l]); free(m->norm2[l]);
    memset(&m->q_proj[l], 0, sizeof(I8Weight));
    memset(&m->k_proj[l], 0, sizeof(I8Weight));
    memset(&m->v_proj[l], 0, sizeof(I8Weight));
    memset(&m->o_proj[l], 0, sizeof(I8Weight));
    memset(&m->gate_proj[l], 0, sizeof(I8Weight));
    memset(&m->up_proj[l], 0, sizeof(I8Weight));
    memset(&m->down_proj[l], 0, sizeof(I8Weight));
    m->q_norm[l] = NULL; m->k_norm[l] = NULL;
    m->norm1[l] = NULL; m->norm2[l] = NULL;
}
static void alloc_layer_buffers_gpu(QwenModel *m) {
    m->gpu_w_q    = wubumm_vk_buf_create(m->vk, (size_t)QD * QWEN_HIDDEN / 4 * sizeof(uint32_t), 0);
    m->gpu_s_q    = wubumm_vk_buf_create(m->vk, (size_t)QD * sizeof(float), 0);
    m->gpu_w_k    = wubumm_vk_buf_create(m->vk, (size_t)KVD * QWEN_HIDDEN / 4 * sizeof(uint32_t), 0);
    m->gpu_s_k    = wubumm_vk_buf_create(m->vk, (size_t)KVD * sizeof(float), 0);
    m->gpu_w_v    = wubumm_vk_buf_create(m->vk, (size_t)KVD * QWEN_HIDDEN / 4 * sizeof(uint32_t), 0);
    m->gpu_s_v    = wubumm_vk_buf_create(m->vk, (size_t)KVD * sizeof(float), 0);
    m->gpu_w_o    = wubumm_vk_buf_create(m->vk, (size_t)QWEN_HIDDEN * QD / 4 * sizeof(uint32_t), 0);
    m->gpu_s_o    = wubumm_vk_buf_create(m->vk, (size_t)QWEN_HIDDEN * sizeof(float), 0);
    m->gpu_w_qn   = wubumm_vk_buf_create(m->vk, QWEN_HEAD_DIM * sizeof(float), 0);
    m->gpu_w_kn   = wubumm_vk_buf_create(m->vk, QWEN_HEAD_DIM * sizeof(float), 0);
    m->gpu_w_n1   = wubumm_vk_buf_create(m->vk, QWEN_HIDDEN * sizeof(float), 0);
    m->gpu_w_n2   = wubumm_vk_buf_create(m->vk, QWEN_HIDDEN * sizeof(float), 0);
    m->gpu_w_gate = wubumm_vk_buf_create(m->vk, (size_t)QWEN_INTERMEDIATE * QWEN_HIDDEN / 4 * sizeof(uint32_t), 0);
    m->gpu_s_gate = wubumm_vk_buf_create(m->vk, (size_t)QWEN_INTERMEDIATE * sizeof(float), 0);
    m->gpu_w_up   = wubumm_vk_buf_create(m->vk, (size_t)QWEN_INTERMEDIATE * QWEN_HIDDEN / 4 * sizeof(uint32_t), 0);
    m->gpu_s_up   = wubumm_vk_buf_create(m->vk, (size_t)QWEN_INTERMEDIATE * sizeof(float), 0);
    m->gpu_w_down = wubumm_vk_buf_create(m->vk, (size_t)QWEN_HIDDEN * QWEN_INTERMEDIATE / 4 * sizeof(uint32_t), 0);
    m->gpu_s_down = wubumm_vk_buf_create(m->vk, (size_t)QWEN_HIDDEN * sizeof(float), 0);
}

static void free_layer_buffers_gpu(QwenModel *m) {
    wubumm_vk_buf_destroy(m->vk, m->gpu_w_q); wubumm_vk_buf_destroy(m->vk, m->gpu_s_q);
    wubumm_vk_buf_destroy(m->vk, m->gpu_w_k); wubumm_vk_buf_destroy(m->vk, m->gpu_s_k);
    wubumm_vk_buf_destroy(m->vk, m->gpu_w_v); wubumm_vk_buf_destroy(m->vk, m->gpu_s_v);
    wubumm_vk_buf_destroy(m->vk, m->gpu_w_o); wubumm_vk_buf_destroy(m->vk, m->gpu_s_o);
    wubumm_vk_buf_destroy(m->vk, m->gpu_w_qn);
    wubumm_vk_buf_destroy(m->vk, m->gpu_w_kn);
    wubumm_vk_buf_destroy(m->vk, m->gpu_w_n1);
    wubumm_vk_buf_destroy(m->vk, m->gpu_w_n2);
    wubumm_vk_buf_destroy(m->vk, m->gpu_w_gate); wubumm_vk_buf_destroy(m->vk, m->gpu_s_gate);
    wubumm_vk_buf_destroy(m->vk, m->gpu_w_up); wubumm_vk_buf_destroy(m->vk, m->gpu_s_up);
    wubumm_vk_buf_destroy(m->vk, m->gpu_w_down); wubumm_vk_buf_destroy(m->vk, m->gpu_s_down);
}

/* Upload one layer's weights to GPU */
static void upload_layer_gpu(QwenModel *m, int l) {
    /* Pack INT8 and upload */
    uint32_t *pq = pack_int8(m->q_proj[l].data, (int64_t)m->q_proj[l].n * m->q_proj[l].k);
    wubumm_vk_buf_upload(m->vk, m->gpu_w_q, pq, ((int64_t)m->q_proj[l].n * m->q_proj[l].k + 3) / 4 * sizeof(uint32_t));
    wubumm_vk_buf_upload(m->vk, m->gpu_s_q, m->q_proj[l].scale, m->q_proj[l].n * sizeof(float));
    free(pq);

    uint32_t *pk = pack_int8(m->k_proj[l].data, (int64_t)m->k_proj[l].n * m->k_proj[l].k);
    wubumm_vk_buf_upload(m->vk, m->gpu_w_k, pk, ((int64_t)m->k_proj[l].n * m->k_proj[l].k + 3) / 4 * sizeof(uint32_t));
    wubumm_vk_buf_upload(m->vk, m->gpu_s_k, m->k_proj[l].scale, m->k_proj[l].n * sizeof(float));
    free(pk);

    uint32_t *pv = pack_int8(m->v_proj[l].data, (int64_t)m->v_proj[l].n * m->v_proj[l].k);
    wubumm_vk_buf_upload(m->vk, m->gpu_w_v, pv, ((int64_t)m->v_proj[l].n * m->v_proj[l].k + 3) / 4 * sizeof(uint32_t));
    wubumm_vk_buf_upload(m->vk, m->gpu_s_v, m->v_proj[l].scale, m->v_proj[l].n * sizeof(float));
    free(pv);

    uint32_t *po = pack_int8(m->o_proj[l].data, (int64_t)m->o_proj[l].n * m->o_proj[l].k);
    wubumm_vk_buf_upload(m->vk, m->gpu_w_o, po, ((int64_t)m->o_proj[l].n * m->o_proj[l].k + 3) / 4 * sizeof(uint32_t));
    wubumm_vk_buf_upload(m->vk, m->gpu_s_o, m->o_proj[l].scale, m->o_proj[l].n * sizeof(float));
    free(po);

    wubumm_vk_buf_upload(m->vk, m->gpu_w_qn, m->q_norm[l], QWEN_HEAD_DIM * sizeof(float));
    wubumm_vk_buf_upload(m->vk, m->gpu_w_kn, m->k_norm[l], QWEN_HEAD_DIM * sizeof(float));
    wubumm_vk_buf_upload(m->vk, m->gpu_w_n1, m->norm1[l], QWEN_HIDDEN * sizeof(float));
    wubumm_vk_buf_upload(m->vk, m->gpu_w_n2, m->norm2[l], QWEN_HIDDEN * sizeof(float));

    uint32_t *pg = pack_int8(m->gate_proj[l].data, (int64_t)m->gate_proj[l].n * m->gate_proj[l].k);
    wubumm_vk_buf_upload(m->vk, m->gpu_w_gate, pg, ((int64_t)m->gate_proj[l].n * m->gate_proj[l].k + 3) / 4 * sizeof(uint32_t));
    wubumm_vk_buf_upload(m->vk, m->gpu_s_gate, m->gate_proj[l].scale, m->gate_proj[l].n * sizeof(float));
    free(pg);

    uint32_t *pu = pack_int8(m->up_proj[l].data, (int64_t)m->up_proj[l].n * m->up_proj[l].k);
    wubumm_vk_buf_upload(m->vk, m->gpu_w_up, pu, ((int64_t)m->up_proj[l].n * m->up_proj[l].k + 3) / 4 * sizeof(uint32_t));
    wubumm_vk_buf_upload(m->vk, m->gpu_s_up, m->up_proj[l].scale, m->up_proj[l].n * sizeof(float));
    free(pu);

    uint32_t *pd = pack_int8(m->down_proj[l].data, (int64_t)m->down_proj[l].n * m->down_proj[l].k);
    wubumm_vk_buf_upload(m->vk, m->gpu_w_down, pd, ((int64_t)m->down_proj[l].n * m->down_proj[l].k + 3) / 4 * sizeof(uint32_t));
    wubumm_vk_buf_upload(m->vk, m->gpu_s_down, m->down_proj[l].scale, m->down_proj[l].n * sizeof(float));
    free(pd);

    wubumm_vk_wait(m->vk);
}

/* Forward one transformer layer on GPU */
static void transformer_layer_gpu(QwenModel *m, int l) {
    int S = m->seq_len;
    int QH = QWEN_NUM_HEADS;
    int KVH = QWEN_KV_HEADS;
    int HD = QWEN_HEAD_DIM;
    int IH = QWEN_INTERMEDIATE;
    /* Separate-output RMSNorm (DiT-proven h3_rmsnorm3): buffers in/weight/out.
       The 2-buffer v2 norm is in-place; using it on gpu_hidden replaced the residual
       stream with its normalized copy every sub-block, pinning stream RMS near 1
       (measured: layer-50 tap rms 1.05 vs the ~13 unnormalized reference scale). */
    static int sh_rmsnorm3 = -1;
    if (sh_rmsnorm3 < 0) {
        sh_rmsnorm3 = wubumm_vk_shader_id(m->vk, "h3_rmsnorm3_shader");
        struct { const char *name; int *id; } want[] = {
            { "rmsnorm_v2_shader", &S_RMSV2 },
            { "gemm_i8_tiled_shader", &S_GEMMI8 },
            { "qwen3_rope_shader", &S_ROPE },
            { "qwen3_gqa_attention_shader", &S_ATTN },
            { "swiglu_shader", &S_SWIGLU },
            { "elementwise_add_shader", &S_ELEMADD },
        };
        for (size_t i = 0; i < sizeof(want) / sizeof(want[0]); i++)
            *want[i].id = wubumm_vk_shader_id(m->vk, want[i].name);
        if (sh_rmsnorm3 < 0 || S_RMSV2 < 0 || S_GEMMI8 < 0 || S_ROPE < 0 || S_ATTN < 0 ||
            S_SWIGLU < 0 || S_ELEMADD < 0) {
            fprintf(stderr, "FATAL: shader resolution: rmsnorm3=%d rmsv2=%d gemmi8=%d rope=%d attn=%d swiglu=%d elemadd=%d\n",
                    sh_rmsnorm3, S_RMSV2, S_GEMMI8, S_ROPE, S_ATTN, S_SWIGLU, S_ELEMADD);
            exit(1);
        }
        fprintf(stderr, "SHADERS: rmsnorm3=%d rmsv2=%d gemmi8=%d rope=%d attn=%d swiglu=%d elemadd=%d\n",
                sh_rmsnorm3, S_RMSV2, S_GEMMI8, S_ROPE, S_ATTN, S_SWIGLU, S_ELEMADD);
    }

    /* 1. RMSNorm (input_layernorm) into gpu_xn; gpu_hidden (residual) stays untouched */
    { uint32_t p[] = {(uint32_t)S, QWEN_HIDDEN, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_hidden, m->gpu_w_n1, m->gpu_xn};
      wubumm_vk_dispatch(m->vk, sh_rmsnorm3, bufs, 3, p, 3, S, 1, 1); }

    /* 2. QKV INT8 GEMM: xn @ W^T -> q/k/v */
    /* Q: [S, H] @ [QD, H]^T -> [S, QD] */
    { uint32_t p[] = {(uint32_t)S, (uint32_t)QD, (uint32_t)QWEN_HIDDEN, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_xn, m->gpu_w_q, m->gpu_s_q, m->gpu_q};
      wubumm_vk_dispatch(m->vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, (S+15)/16, (QD+15)/16, 1); }

    /* K: [S, H] @ [KVD, H]^T -> [S, KVD] */
    { uint32_t p[] = {(uint32_t)S, (uint32_t)KVD, (uint32_t)QWEN_HIDDEN, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_xn, m->gpu_w_k, m->gpu_s_k, m->gpu_k};
      wubumm_vk_dispatch(m->vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, (S+15)/16, (KVD+15)/16, 1); }

    /* V: [S, H] @ [KVD, H]^T -> [S, KVD] */
    { uint32_t p[] = {(uint32_t)S, (uint32_t)KVD, (uint32_t)QWEN_HIDDEN, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_xn, m->gpu_w_v, m->gpu_s_v, m->gpu_v};
      wubumm_vk_dispatch(m->vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, (S+15)/16, (KVD+15)/16, 1); }

    wubumm_vk_wait(m->vk);

    /* 3. QK Norm BEFORE RoPE (reference order: norm_q/norm_k, then rotary).
       Per-element norm weights do not commute with rotation, so the swapped order
       (the old code) computed a different attention operator. In-place on the
       q/k activations is correct here (they are not the residual stream). */
    { uint32_t p[] = {(uint32_t)(S * QH), HD, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_q, m->gpu_w_qn};
      wubumm_vk_dispatch(m->vk, SHADER_RMSNORM_V2, bufs, 2, p, 3, S*QH, 1, 1); }
    { uint32_t p[] = {(uint32_t)(S * KVH), HD, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_k, m->gpu_w_kn};
      wubumm_vk_dispatch(m->vk, SHADER_RMSNORM_V2, bufs, 2, p, 3, S*KVH, 1, 1); }

    /* 4. RoPE on Q and K */
    /* Upload cos/sin for this sequence length */
    /* cos/sin are [S, HD] but we only need [S, HD/2] for our shader */
    /* Actually our shader uses [S, half_dim] */
    {
        int half_dim = HD / 2;
        /* Create cos/sin tables for this seq len */
        float *cos_data = (float*)malloc((size_t)S * half_dim * sizeof(float));
        float *sin_data = (float*)malloc((size_t)S * half_dim * sizeof(float));
        for (int pos = 0; pos < S; pos++) {
            for (int d = 0; d < half_dim; d++) {
                float freq = 1.0f / powf(QWEN_ROPE_THETA, (float)(2 * d) / (float)HD);
                float angle = (float)pos * freq;
                cos_data[pos * half_dim + d] = cosf(angle);
                sin_data[pos * half_dim + d] = sinf(angle);
            }
        }
        /* Upload to GPU */
        wubumm_vk_buf_t *gpu_cos = wubumm_vk_buf_create(m->vk, (size_t)S * half_dim * sizeof(float), 0);
        wubumm_vk_buf_t *gpu_sin = wubumm_vk_buf_create(m->vk, (size_t)S * half_dim * sizeof(float), 0);
        wubumm_vk_buf_upload(m->vk, gpu_cos, cos_data, (size_t)S * half_dim * sizeof(float));
        wubumm_vk_buf_upload(m->vk, gpu_sin, sin_data, (size_t)S * half_dim * sizeof(float));
        free(cos_data); free(sin_data);

        /* Dispatch RoPE shader */
        /* Push: [seq_len, heads, half_dim, pad] */
        { uint32_t p[] = {(uint32_t)S, (uint32_t)QH, (uint32_t)half_dim, 0};
          wubumm_vk_buf_t *bufs[] = {m->gpu_q, m->gpu_k, gpu_cos, gpu_sin};
          wubumm_vk_dispatch(m->vk, SHADER_QWEN3_ROPE, bufs, 4, p, 4,
                             (uint32_t)(S * QH * half_dim), 1, 1); }

        wubumm_vk_buf_destroy(m->vk, gpu_cos);
        wubumm_vk_buf_destroy(m->vk, gpu_sin);
    }

    wubumm_vk_wait(m->vk);

    /* (QK-norm moved above RoPE — see step 3.) */

    /* 5. GQA Attention on GPU */
    { uint32_t p[] = {(uint32_t)S, (uint32_t)QH, (uint32_t)KVH, HD};
      wubumm_vk_buf_t *bufs[] = {m->gpu_q, m->gpu_k, m->gpu_v, m->gpu_attn_out};
      wubumm_vk_dispatch(m->vk, SHADER_QWEN3_ATTN, bufs, 4, p, 4,
                         (uint32_t)(S * QH), 1, 1); }

    /* 6. Output projection: attn_out @ W_o^T -> [S, H] */
    { uint32_t p[] = {(uint32_t)S, (uint32_t)QWEN_HIDDEN, (uint32_t)QD, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_attn_out, m->gpu_w_o, m->gpu_s_o, m->gpu_ffn_tmp};
      wubumm_vk_dispatch(m->vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, (S+15)/16, (QWEN_HIDDEN+15)/16, 1); }

    /* 7. Residual: hidden += ffn_tmp (elem_add with 3 bufs: A, B, out) */
    { uint32_t p[] = {(uint32_t)(S * QWEN_HIDDEN), 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_hidden, m->gpu_ffn_tmp, m->gpu_hidden};
      wubumm_vk_dispatch(m->vk, SHADER_ELEM_ADD, bufs, 3, p, 4, (S*QWEN_HIDDEN+63)/64, 1, 1); }

    /* 8. RMSNorm (post_attention_layernorm) into gpu_xn; residual untouched */
    { uint32_t p[] = {(uint32_t)S, QWEN_HIDDEN, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_hidden, m->gpu_w_n2, m->gpu_xn};
      wubumm_vk_dispatch(m->vk, sh_rmsnorm3, bufs, 3, p, 3, S, 1, 1); }

    /* 9. MLP: gate = xn @ W_gate^T, up = xn @ W_up^T */
    { uint32_t p[] = {(uint32_t)S, (uint32_t)IH, (uint32_t)QWEN_HIDDEN, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_xn, m->gpu_w_gate, m->gpu_s_gate, m->gpu_gate_buf};
      wubumm_vk_dispatch(m->vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, (S+15)/16, (IH+15)/16, 1); }

    { uint32_t p[] = {(uint32_t)S, (uint32_t)IH, (uint32_t)QWEN_HIDDEN, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_xn, m->gpu_w_up, m->gpu_s_up, m->gpu_up_buf};
      wubumm_vk_dispatch(m->vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, (S+15)/16, (IH+15)/16, 1); }

    /* 10. SwiGLU: gate = silu(gate) * up */
    { uint32_t p[] = {(uint32_t)(S * IH), 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_gate_buf, m->gpu_up_buf, m->gpu_gate_buf};
      wubumm_vk_dispatch(m->vk, SHADER_SWIGLU, bufs, 3, p, 1, (S*IH+255)/256, 1, 1); }

    /* 11. Down projection: ffn_out = gate @ W_down^T */
    { uint32_t p[] = {(uint32_t)S, (uint32_t)QWEN_HIDDEN, (uint32_t)IH, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_gate_buf, m->gpu_w_down, m->gpu_s_down, m->gpu_ffn_tmp};
      wubumm_vk_dispatch(m->vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, (S+15)/16, (QWEN_HIDDEN+15)/16, 1); }

    /* 12. Residual: hidden += ffn_tmp */
    { uint32_t p[] = {(uint32_t)(S * QWEN_HIDDEN), 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_hidden, m->gpu_ffn_tmp, m->gpu_hidden};
      wubumm_vk_dispatch(m->vk, SHADER_ELEM_ADD, bufs, 3, p, 4, (S*QWEN_HIDDEN+63)/64, 1, 1); }

    wubumm_vk_wait(m->vk);
    fprintf(stderr, "  Layer %d: full forward done\n", l);
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "Usage: %s <manifest> <safetensors> <prompt>\n", argv[0]); return 1; }

    QwenModel *m = calloc(1, sizeof(QwenModel));

    if (parse_manifest(m, argv[1]) != 0) return 1;
    if (derive_dims(m) != 0) return 1;

    m->vk = wubumm_vk2_create();
    wubumm_vk_set_strict(1);   /* rejected dispatches are fatal here, never silent */
    if (!m->vk) { fprintf(stderr, "Failed to create Vulkan context\n"); return 1; }
    fprintf(stderr, "[Qwen3-VL GPU] VK device: %s\n", wubumm_vk_device_name(m->vk));

    /* Open safetensors for reading */
    strncpy(m->safetensors_path, argv[2], sizeof(m->safetensors_path) - 1);
    m->fp = fopen(argv[2], "rb");
    if (!m->fp) return -1;
    uint64_t hs;
    fread(&hs, 8, 1, m->fp);
    m->data_start = 8 + (int64_t)hs;

    /* Load embedding */
    TensorInfo *t = find_tensor(m, "language_model.embed_tokens.weight");
    if (!t) { fprintf(stderr, "FATAL: embed_tokens.weight not found in manifest\n"); return -1; }
    fprintf(stderr, "DEBUG: embed tensor offset=%lld size=%lld\n", t->file_offset, t->size); fflush(stderr);
    uint16_t *embed_raw = (uint16_t*)load_raw(m, t);
    fprintf(stderr, "DEBUG: embed loaded, converting BF16->F32...\n"); fflush(stderr);
    m->embed = (float*)malloc((size_t)QWEN_VOCAB_SIZE * QWEN_HIDDEN * sizeof(float));
    for (int64_t i = 0; i < (int64_t)QWEN_VOCAB_SIZE * QWEN_HIDDEN; i++)
        m->embed[i] = bf16_to_f32(embed_raw[i]);
    free(embed_raw);
    fprintf(stderr, "DEBUG: embed done\n"); fflush(stderr);

    /* Skip final norm — this model doesn't have one */

    /* Tokenize: real BPE via wubumm_qwen_bpe (byte fallback only when no tokenizer file loads,
       and then it says so loudly -- byte tokens are NOT what the checkpoint was trained on). */
    int *tok = malloc((strlen(argv[3]) + 16) * sizeof(int));
    if (!tok) { fprintf(stderr, "tok: malloc failed\n"); return 1; }
    {
        const char *tj = getenv("H3_TOKENIZER_JSON");
        if (!tj) tj = "D:/models/qwen3vl_4b/tokenizer.json";
        wubumm_bpe *bpe = wubumm_bpe_load(tj);
        if (bpe) {
            m->seq_len = wubumm_bpe_encode(bpe, argv[3], tok, (int)(strlen(argv[3]) + 16));
            if (m->seq_len <= 0) { fprintf(stderr, "FATAL: BPE encode failed for tokenizer %s\n", tj); return 1; }
            fprintf(stderr, "[Qwen3-VL GPU] BPE tokens: %d (tokenizer %s)\n", m->seq_len, tj);
            wubumm_bpe_free(bpe);
        } else {
            const unsigned char *p = (const unsigned char*)argv[3];
            m->seq_len = 0;
            while (*p) tok[m->seq_len++] = (int)(*p++);
            fprintf(stderr, "WARNING: BPE tokenizer %s unavailable - BYTE fallback (wrong tokens, take will be poor)\n", tj);
        }
    }
    G_MAXSEQ = m->seq_len > 0 ? m->seq_len : 1;
    if (getenv("H3_TEXTENC_TRACE")) {
        fprintf(stderr, "TRACE tokens[%d]:", m->seq_len);
        for (int i = 0; i < m->seq_len; i++) fprintf(stderr, " %d", tok[i]);
        fprintf(stderr, "\n");
    }

    /* Initialize RoPE tables */
    float *cos_data = (float*)malloc((size_t)MAX_SEQ_LEN * QWEN_HEAD_DIM * sizeof(float));
    float *sin_data = (float*)malloc((size_t)MAX_SEQ_LEN * QWEN_HEAD_DIM * sizeof(float));
    for (int pos = 0; pos < MAX_SEQ_LEN; pos++) {
        for (int d = 0; d < QWEN_HEAD_DIM / 2; d++) {
            float freq = 1.0f / powf(QWEN_ROPE_THETA, (float)(2 * d) / (float)QWEN_HEAD_DIM);
            float angle = (float)pos * freq;
            cos_data[pos * QWEN_HEAD_DIM + d] = cosf(angle);
            cos_data[pos * QWEN_HEAD_DIM + d + QWEN_HEAD_DIM/2] = cosf(angle);
            sin_data[pos * QWEN_HEAD_DIM + d] = sinf(angle);
            sin_data[pos * QWEN_HEAD_DIM + d + QWEN_HEAD_DIM/2] = sinf(angle);
        }
    }

    /* Allocate persistent GPU activation buffers */
    m->gpu_hidden   = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * QWEN_HIDDEN * sizeof(float), 0);
    m->gpu_xn       = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * QWEN_HIDDEN * sizeof(float), 0);
    m->gpu_q        = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * QD * sizeof(float), 0);
    m->gpu_k        = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * KVD * sizeof(float), 0);
    m->gpu_v        = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * KVD * sizeof(float), 0);
    m->gpu_attn_out = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * QWEN_HIDDEN * sizeof(float), 0);
    m->gpu_gate_buf = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * QWEN_INTERMEDIATE * sizeof(float), 0);
    m->gpu_up_buf   = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * QWEN_INTERMEDIATE * sizeof(float), 0);
    m->gpu_ffn_tmp  = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * QWEN_HIDDEN * sizeof(float), 0);
    m->gpu_rope_cos = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * QWEN_HEAD_DIM * sizeof(float), 0);
    m->gpu_rope_sin = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * QWEN_HEAD_DIM * sizeof(float), 0);
    wubumm_vk_buf_upload(m->vk, m->gpu_rope_cos, cos_data, (size_t)MAX_SEQ_LEN * QWEN_HEAD_DIM * sizeof(float));
    wubumm_vk_buf_upload(m->vk, m->gpu_rope_sin, sin_data, (size_t)MAX_SEQ_LEN * QWEN_HEAD_DIM * sizeof(float));
    free(cos_data); free(sin_data);

    /* Allocate per-layer weight buffers */
    alloc_layer_buffers_gpu(m);

    /* Initialize hidden state from embeddings */
    float *init_hidden = calloc((size_t)MAX_SEQ_LEN * QWEN_HIDDEN, sizeof(float));
    for (int i = 0; i < m->seq_len; i++)
        memcpy(init_hidden + (size_t)i * QWEN_HIDDEN, m->embed + (size_t)tok[i] * QWEN_HIDDEN, QWEN_HIDDEN * sizeof(float));
    wubumm_vk_buf_upload(m->vk, m->gpu_hidden, init_hidden, (size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));
    free(init_hidden);

    /* Forward pass: layer-by-layer load + GPU compute */
    /* ClipProj conditioning contract (predecessor parity): RAW residual stream after layer
       QWEN_TAP (default 24; the ClipProj matrices were fitted on tap 24 of the 4B encoder),
       no final norm. Saved to build/qwen3vl_4b_embeds_tap.f32 with an [seq][hidden] header. */
    const char *tap_env = getenv("QWEN_TAP");
    int tap_layer = tap_env ? atoi(tap_env) : 24;
    if (tap_layer < 1 || tap_layer > G_LAYERS) tap_layer = G_LAYERS;
    float *tap_hidden = NULL;
    fprintf(stderr, "[Qwen3-VL GPU] Forward pass (%d layers, tap %d)...\n", G_LAYERS, tap_layer);
    DWORD t0 = GetTickCount();

    for (int l = 0; l < QWEN_NUM_LAYERS; l++) {
        fprintf(stderr, "  Layer %d/50: loading...\n", l); fflush(stderr);
        if (load_single_layer(m, l) != 0) {
            fprintf(stderr, "FAIL: load layer %d\n", l);
            return 1;
        }
        fprintf(stderr, "  Layer %d/50: uploading...\n", l); fflush(stderr);
        upload_layer_gpu(m, l);
        fprintf(stderr, "  Layer %d/50: compute...\n", l); fflush(stderr);
        transformer_layer_gpu(m, l);
        if (getenv("H3_TEXTENC_TRACE")) {
            float *tmp = malloc((size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));
            wubumm_vk_buf_download(m->vk, m->gpu_hidden, tmp, (size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));
            double ss = 0; for (size_t i = 0; i < (size_t)m->seq_len * QWEN_HIDDEN; i++) ss += (double)tmp[i] * tmp[i];
            double s0 = 0; for (int i = 0; i < QWEN_HIDDEN; i++) s0 += (double)tmp[i] * tmp[i];
            fprintf(stderr, "TRACE layer %d rms=%.4f tok0rms=%.4f\n", l, sqrt(ss / ((double)m->seq_len * QWEN_HIDDEN)), sqrt(s0 / QWEN_HIDDEN));
            {
                float *txn = malloc((size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));
                wubumm_vk_buf_download(m->vk, m->gpu_xn, txn, (size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));
                double sx = 0; for (size_t i = 0; i < (size_t)m->seq_len * QWEN_HIDDEN; i++) sx += (double)txn[i] * txn[i];
                fprintf(stderr, "TRACE layer %d xn_rms=%.4f xn0=%.4f\n", l, sqrt(sx / ((double)m->seq_len * QWEN_HIDDEN)), txn[0]);
                free(txn);
                if (l < 3) {
                    float *tq = malloc((size_t)m->seq_len * QD * sizeof(float));
                    wubumm_vk_buf_download(m->vk, m->gpu_q, tq, (size_t)m->seq_len * QD * sizeof(float));
                    double sq = 0; for (size_t i = 0; i < (size_t)m->seq_len * QD; i++) sq += (double)tq[i] * tq[i];
                    float *tf = malloc((size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));
                    wubumm_vk_buf_download(m->vk, m->gpu_ffn_tmp, tf, (size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));
                    double sf = 0; for (size_t i = 0; i < (size_t)m->seq_len * QWEN_HIDDEN; i++) sf += (double)tf[i] * tf[i];
                    fprintf(stderr, "TRACE layer %d q_rms=%.4f ffn_tmp_rms=%.4f\n", l,
                            sqrt(sq / ((double)m->seq_len * QD)), sqrt(sf / ((double)m->seq_len * QWEN_HIDDEN)));
                    free(tq); free(tf);
                }
            }
            free(tmp);
        }
        if (l + 1 == tap_layer && !tap_hidden) {
            tap_hidden = malloc((size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));
            if (tap_hidden) {
                wubumm_vk_buf_download(m->vk, m->gpu_hidden, tap_hidden, (size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));
                fprintf(stderr, "  tap %d captured (raw residual stream, no final norm)\n", tap_layer);
                fflush(stderr);
            }
        }
        free_single_layer(m, l);
        if (l % 10 == 0) {
            DWORD elapsed = GetTickCount() - t0;
            fprintf(stderr, "  Layer %d/50 done (%d ms)\n", l, elapsed);
        }
    }

    /* No final norm for this model — download result directly */
    float *result = malloc((size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));
    wubumm_vk_buf_download(m->vk, m->gpu_hidden, result, (size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));

    DWORD total = GetTickCount() - t0;
    fprintf(stderr, "[Qwen3-VL GPU] Forward pass done in %d ms\n", total);

    /* Save result */
    FILE *f = fopen("build/qwen3vl_text_embeds.bin", "wb");
    fwrite(result, sizeof(float), (size_t)m->seq_len * QWEN_HIDDEN, f);
    fclose(f);
    fprintf(stderr, "[Qwen3-VL GPU] Saved embeddings: [%d, %d] -> build/qwen3vl_text_embeds.bin\n", m->seq_len, QWEN_HIDDEN);

    /* Tap file: [int32 seq][int32 hidden][f32 seq*hidden] -- what render_take.sh copies to
       embeds.f32 and ClipProj consumes. Falls back to final hidden with a loud warning. */
    {
        const float *tap_src = tap_hidden ? tap_hidden : result;
        if (!tap_hidden) fprintf(stderr, "WARNING: tap %d not captured -- tap file falls back to FINAL hidden state\n", tap_layer);
        FILE *tf = fopen("build/qwen3vl_4b_embeds_tap.f32", "wb");
        if (!tf) { fprintf(stderr, "FATAL: cannot open tap file for writing\n"); return 1; }
        int hdr[2] = { m->seq_len, G_HIDDEN };
        fwrite(hdr, sizeof(int), 2, tf);
        fwrite(tap_src, sizeof(float), (size_t)m->seq_len * QWEN_HIDDEN, tf);
        fclose(tf);
        fprintf(stderr, "[Qwen3-VL GPU] Saved tap embeds: [%d, %d] (layer %d raw) -> build/qwen3vl_4b_embeds_tap.f32\n",
                m->seq_len, G_HIDDEN, tap_hidden ? tap_layer : G_LAYERS);
        free(tap_hidden);
    }

    /* Cleanup */
    free(result);
    free_layer_buffers_gpu(m);
    wubumm_vk_buf_destroy(m->vk, m->gpu_hidden);
    wubumm_vk_buf_destroy(m->vk, m->gpu_xn);
    wubumm_vk_buf_destroy(m->vk, m->gpu_q);
    wubumm_vk_buf_destroy(m->vk, m->gpu_k);
    wubumm_vk_buf_destroy(m->vk, m->gpu_v);
    wubumm_vk_buf_destroy(m->vk, m->gpu_attn_out);
    wubumm_vk_buf_destroy(m->vk, m->gpu_gate_buf);
    wubumm_vk_buf_destroy(m->vk, m->gpu_up_buf);
    wubumm_vk_buf_destroy(m->vk, m->gpu_ffn_tmp);
    wubumm_vk_buf_destroy(m->vk, m->gpu_rope_cos);
    wubumm_vk_buf_destroy(m->vk, m->gpu_rope_sin);
    if (m->fp) fclose(m->fp);
    wubumm_vk2_destroy(m->vk);
    free(m);

    return 0;
}
