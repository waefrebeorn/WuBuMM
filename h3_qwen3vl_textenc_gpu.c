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

static void textenc_stage_wait(QwenModel *m);

/* Upload one layer's weights to GPU.
   The int8 weights go up RAW: the GEMM kernel unpacks bytes on-GPU (uint32 view of the
   same little-endian bytes), so the old CPU pack_int8 byte loop (~13 GB of RMW ops plus a
   malloc/free per tensor per layer) was pure waste. Sizes here are multiples of 4 by
   construction (all K dims are); fall back to packing if one ever is not.
   All uploads ride ONE batch submit per layer (upload_batch2): the per-call path does a
   fence create + submit + waitForFences per tensor (350x per encode, measured 84 s); the
   batch path stages everything into the 512 MB arena and submits once (~488 MB/layer here,
   counted below -- batch2_add refuses overflow loudly, never silently). */
static void upload_i8_raw(wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *dst_w, wubumm_vk_buf_t *dst_s,
                          const I8Weight *w) {
    int64_t bytes = (int64_t)w->n * w->k;
    if ((bytes & 3) == 0) {
        wubumm_vk_upload_batch2_add(vk, dst_w, w->data, (size_t)bytes);
    } else {
        uint32_t *pq = pack_int8(w->data, bytes);
        wubumm_vk_upload_batch2_add(vk, dst_w, pq, ((bytes + 3) / 4) * sizeof(uint32_t));
        free(pq);
    }
    wubumm_vk_upload_batch2_add(vk, dst_s, w->scale, (size_t)w->n * sizeof(float));
}

static void upload_layer_gpu(QwenModel *m, int l) {
    /* Overflow guard: batch stderr-loud-refuses past 512 MB; count first, fall back loudly. */
    {
        int64_t tot = 0;
        const I8Weight *ws[7] = {&m->q_proj[l], &m->k_proj[l], &m->v_proj[l], &m->o_proj[l],
                                 &m->gate_proj[l], &m->up_proj[l], &m->down_proj[l]};
        for (int i = 0; i < 7; i++) tot += (int64_t)ws[i]->n * ws[i]->k + (int64_t)ws[i]->n * 4;
        tot += 4ll * QWEN_HEAD_DIM * 4 + 2ll * QWEN_HIDDEN * 4;
        if (tot > 500ll * 1024 * 1024) {
            fprintf(stderr, "FATAL: layer %d batch bytes %lld > 500MB staging -- refusing (would silently stale weights)\n",
                    l, (long long)tot);
            exit(1);
        }
    }
    wubumm_vk_upload_batch2_begin(m->vk);
    upload_i8_raw(m->vk, m->gpu_w_q, m->gpu_s_q, &m->q_proj[l]);
    upload_i8_raw(m->vk, m->gpu_w_k, m->gpu_s_k, &m->k_proj[l]);
    upload_i8_raw(m->vk, m->gpu_w_v, m->gpu_s_v, &m->v_proj[l]);
    upload_i8_raw(m->vk, m->gpu_w_o, m->gpu_s_o, &m->o_proj[l]);

    wubumm_vk_upload_batch2_add(m->vk, m->gpu_w_qn, m->q_norm[l], QWEN_HEAD_DIM * sizeof(float));
    wubumm_vk_upload_batch2_add(m->vk, m->gpu_w_kn, m->k_norm[l], QWEN_HEAD_DIM * sizeof(float));
    wubumm_vk_upload_batch2_add(m->vk, m->gpu_w_n1, m->norm1[l], QWEN_HIDDEN * sizeof(float));
    wubumm_vk_upload_batch2_add(m->vk, m->gpu_w_n2, m->norm2[l], QWEN_HIDDEN * sizeof(float));

    upload_i8_raw(m->vk, m->gpu_w_gate, m->gpu_s_gate, &m->gate_proj[l]);
    upload_i8_raw(m->vk, m->gpu_w_up, m->gpu_s_up, &m->up_proj[l]);
    upload_i8_raw(m->vk, m->gpu_w_down, m->gpu_s_down, &m->down_proj[l]);

    wubumm_vk_upload_batch2_flush(m->vk);
    textenc_stage_wait(m);
}

/* Stage-boundary wait. The wait-per-stage serialization was added when the encoder was
   nondeterministic -- but the measured root causes were since fixed (uninitialized s_sum
   in the attention shader; name-resolved shader ids; persistent rope tables). H3_TEXTENC_NOWAIT=1
   skips them: single-queue submission order may make them unnecessary, and they cost most of
   the per-prompt encode time when resident (84 s). Gated on 3x-identical tap md5. */
static void textenc_stage_wait(QwenModel *m) {
    static int nowait = -1;
    if (nowait < 0) nowait = getenv("H3_TEXTENC_NOWAIT") ? 1 : 0;
    if (!nowait) wubumm_vk_wait(m->vk);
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

    /* 1. RMSNorm (input_layernorm) into gpu_xn; gpu_hidden (residual) stays untouched.
       A wait follows every stage below: batched recording without flushes between
       dependent dispatches races (measured: identical encode twice -> different taps). */
    { uint32_t p[] = {(uint32_t)S, QWEN_HIDDEN, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_hidden, m->gpu_w_n1, m->gpu_xn};
      wubumm_vk_dispatch(m->vk, sh_rmsnorm3, bufs, 3, p, 3, S, 1, 1); }
    textenc_stage_wait(m);
    if (getenv("H3_DUMP_LAYERS") && l == 0) {
        float *_x1 = malloc((size_t)S * QWEN_HIDDEN * sizeof(float));
        wubumm_vk_buf_download(m->vk, m->gpu_xn, _x1, (size_t)S * QWEN_HIDDEN * sizeof(float));
        FILE *_f1 = fopen("build/enc_xn1_l0.bin", "wb");
        if (_f1) { fwrite(_x1, sizeof(float), (size_t)S * QWEN_HIDDEN, _f1); fclose(_f1); }
        free(_x1);
    }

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

    textenc_stage_wait(m);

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
    textenc_stage_wait(m);

    /* 4. RoPE on Q and K (persistent tables, uploaded once — no per-layer
       create/destroy to race recorded dispatches) */
    {
        int half_dim = HD / 2;
        { uint32_t p[] = {(uint32_t)S, (uint32_t)QH, (uint32_t)half_dim, 0};
          wubumm_vk_buf_t *bufs[] = {m->gpu_q, m->gpu_k, m->gpu_rope_cos, m->gpu_rope_sin};
          wubumm_vk_dispatch(m->vk, SHADER_QWEN3_ROPE, bufs, 4, p, 4,
                             (uint32_t)(S * QH * half_dim), 1, 1); }
    }

    textenc_stage_wait(m);

    /* (QK-norm moved above RoPE — see step 3.) */

    /* 5. GQA Attention on GPU */
    { uint32_t p[] = {(uint32_t)S, (uint32_t)QH, (uint32_t)KVH, HD};
      wubumm_vk_buf_t *bufs[] = {m->gpu_q, m->gpu_k, m->gpu_v, m->gpu_attn_out};
      wubumm_vk_dispatch(m->vk, SHADER_QWEN3_ATTN, bufs, 4, p, 4,
                         (uint32_t)(S * QH), 1, 1); }
    textenc_stage_wait(m);

    /* 6. Output projection: attn_out @ W_o^T -> [S, H] */
    { uint32_t p[] = {(uint32_t)S, (uint32_t)QWEN_HIDDEN, (uint32_t)QD, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_attn_out, m->gpu_w_o, m->gpu_s_o, m->gpu_ffn_tmp};
      wubumm_vk_dispatch(m->vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, (S+15)/16, (QWEN_HIDDEN+15)/16, 1); }
    textenc_stage_wait(m);

    /* 7. Residual: hidden += ffn_tmp (elem_add with 3 bufs: A, B, out) */
    { uint32_t p[] = {(uint32_t)(S * QWEN_HIDDEN), 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_hidden, m->gpu_ffn_tmp, m->gpu_hidden};
      wubumm_vk_dispatch(m->vk, SHADER_ELEM_ADD, bufs, 3, p, 4, (S*QWEN_HIDDEN+63)/64, 1, 1); }
    textenc_stage_wait(m);

    /* 8. RMSNorm (post_attention_layernorm) into gpu_xn; residual untouched */
    { uint32_t p[] = {(uint32_t)S, QWEN_HIDDEN, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_hidden, m->gpu_w_n2, m->gpu_xn};
      wubumm_vk_dispatch(m->vk, sh_rmsnorm3, bufs, 3, p, 3, S, 1, 1); }
    textenc_stage_wait(m);

    /* 9. MLP: gate = xn @ W_gate^T, up = xn @ W_up^T */
    { uint32_t p[] = {(uint32_t)S, (uint32_t)IH, (uint32_t)QWEN_HIDDEN, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_xn, m->gpu_w_gate, m->gpu_s_gate, m->gpu_gate_buf};
      wubumm_vk_dispatch(m->vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, (S+15)/16, (IH+15)/16, 1); }

    { uint32_t p[] = {(uint32_t)S, (uint32_t)IH, (uint32_t)QWEN_HIDDEN, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_xn, m->gpu_w_up, m->gpu_s_up, m->gpu_up_buf};
      wubumm_vk_dispatch(m->vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, (S+15)/16, (IH+15)/16, 1); }
    textenc_stage_wait(m);

    /* 10. SwiGLU: gate = silu(gate) * up */
    { uint32_t p[] = {(uint32_t)(S * IH), 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_gate_buf, m->gpu_up_buf, m->gpu_gate_buf};
      wubumm_vk_dispatch(m->vk, SHADER_SWIGLU, bufs, 3, p, 1, (S*IH+255)/256, 1, 1); }
    textenc_stage_wait(m);

    /* 11. Down projection: ffn_out = gate @ W_down^T */
    { uint32_t p[] = {(uint32_t)S, (uint32_t)QWEN_HIDDEN, (uint32_t)IH, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_gate_buf, m->gpu_w_down, m->gpu_s_down, m->gpu_ffn_tmp};
      wubumm_vk_dispatch(m->vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, (S+15)/16, (QWEN_HIDDEN+15)/16, 1); }
    textenc_stage_wait(m);

    /* 12. Residual: hidden += ffn_tmp */
    { uint32_t p[] = {(uint32_t)(S * QWEN_HIDDEN), 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {m->gpu_hidden, m->gpu_ffn_tmp, m->gpu_hidden};
      wubumm_vk_dispatch(m->vk, SHADER_ELEM_ADD, bufs, 3, p, 4, (S*QWEN_HIDDEN+63)/64, 1, 1); }

    textenc_stage_wait(m);
    fprintf(stderr, "  Layer %d: full forward done\n", l);
}

int main(int argc, char **argv) {
    /* Serve mode reads prompts from stdin: prompt argv not required there. */
    if (argc < 3 || (argc < 4 && !getenv("H3_TEXTENC_SERVE"))) { fprintf(stderr, "Usage: %s <manifest> <safetensors> <prompt>\n", argv[0]); return 1; }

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

    /* Serve mode (H3_TEXTENC_SERVE=1): preload every layer's host weights ONCE (13 GB int8
       in RAM -- the 64 GB rig holds it easily), then encode prompts from stdin lines
       "<out_tap_path>\t<prompt>" forever, answering "OK <seq>" per line. One-shot path is
       byte-identical (same code, loop runs once). The per-encode 26 GB disk stream was the
       encode cost (282 s on a sick disk vs seconds of RAM->PCIe uploads when resident). */
    const int serve_res = getenv("H3_TEXTENC_SERVE") != NULL;
    if (serve_res) {
        DWORD t_pre = GetTickCount();
        for (int l = 0; l < QWEN_NUM_LAYERS; l++)
            if (load_single_layer(m, l) != 0) { fprintf(stderr, "FAIL preload layer %d\n", l); return 1; }
        /* Pin the resident set (pattern from wubuwizard wubu_pinned_pool.c): raise the
           working-set floor and VirtualLock every tensor buffer so the balance-set manager
           cannot trim 13 GB back to disk between prompts (the trim-thrash measured on the
           DiT's 40 GB mapping). Best-effort: unpinned pages still work, just slower. */
        {
            size_t total = 0;
            for (int l = 0; l < QWEN_NUM_LAYERS; l++) {
                I8Weight *ws[7] = {&m->q_proj[l], &m->k_proj[l], &m->v_proj[l], &m->o_proj[l],
                                   &m->gate_proj[l], &m->up_proj[l], &m->down_proj[l]};
                for (int w = 0; w < 7; w++) total += (size_t)ws[w]->n * ws[w]->k + (size_t)ws[w]->n * sizeof(float);
            }
            SIZE_T lo = 0, hi = 0;
            if (GetProcessWorkingSetSize(GetCurrentProcess(), &lo, &hi))
                SetProcessWorkingSetSize(GetCurrentProcess(), lo + total, hi + total);
            int pinned = 0, tried = 0;
            for (int l = 0; l < QWEN_NUM_LAYERS; l++) {
                I8Weight *ws[7] = {&m->q_proj[l], &m->k_proj[l], &m->v_proj[l], &m->o_proj[l],
                                   &m->gate_proj[l], &m->up_proj[l], &m->down_proj[l]};
                for (int w = 0; w < 7; w++) {
                    size_t nb = (size_t)ws[w]->n * ws[w]->k, ns = (size_t)ws[w]->n * sizeof(float);
                    tried += 2;
                    if (VirtualLock(ws[w]->data, nb)) pinned++;
                    if (VirtualLock(ws[w]->scale, ns)) pinned++;
                }
            }
            fprintf(stderr, "[serve] resident %.2f GB, VirtualLock %d/%d buffers, WS floor raised\n",
                    total / 1073741824.0, pinned, tried);
        }
        fprintf(stderr, "[serve] %d layers resident in RAM (%d ms); reading prompts on stdin\n", QWEN_NUM_LAYERS, (int)(GetTickCount() - t_pre));
        fflush(stderr);
    }
    /* Prompt source: stdin (real pipes OK) or a prompt FILE polled for appended lines
     * (H3_TEXTENC_PROMPT_FILE) -- MSYS FIFOs are not readable by this native exe (EOF),
     * so the take script appends "tap_path\tprompt" lines to a regular file instead. */
    FILE *pin = NULL;
    if (serve_res && getenv("H3_TEXTENC_PROMPT_FILE")) {
        pin = fopen(getenv("H3_TEXTENC_PROMPT_FILE"), "r");
        if (!pin) { fprintf(stderr, "[serve] cannot open prompt file %s\n", getenv("H3_TEXTENC_PROMPT_FILE")); return 1; }
    }
    int _iter = 0;
    for (;;) {
        char _serve_line[8192]; const char *prompt; const char *tap_path = "build/qwen3vl_4b_embeds_tap.f32";
        if (serve_res) {
            FILE *_src = pin ? pin : stdin;
            if (!fgets(_serve_line, sizeof _serve_line, _src)) {
                if (pin) { clearerr(_src); Sleep(100); continue; }
                break;
            }
            char *_tab = strchr(_serve_line, '\t');
            if (!_tab) { printf("ERR bad-line\n"); fflush(stdout); continue; }
            *_tab = 0; tap_path = _serve_line; prompt = _tab + 1;
            { char *_pp = (char*)prompt; size_t _pl = strlen(_pp); while (_pl && (_pp[_pl-1]=='\n' || _pp[_pl-1]=='\r')) _pp[--_pl] = 0; }
        } else prompt = argv[3];

    /* Tokenize FIRST (needs only the tokenizer file): embedding rows are then loaded
       only for the tokens this prompt actually uses. */
    int *tok = malloc((strlen(prompt) + 16) * sizeof(int));
    if (!tok) { fprintf(stderr, "tok: malloc failed\n"); return 1; }
    {
        const char *tj = getenv("H3_TOKENIZER_JSON");
        if (!tj) tj = "D:/models/qwen3vl_4b/tokenizer.json";
        /* Load the tokenizer ONCE (it was re-parsed per encode: ~76 s of a resident prompt's
           82 s -- measured by elimination: forward+upload+compute total 5.7 s). */
        static wubumm_bpe *g_bpe = NULL;
        static int g_bpe_tried = 0;
        if (!g_bpe_tried) { g_bpe = wubumm_bpe_load(tj); g_bpe_tried = 1; }
        wubumm_bpe *bpe = g_bpe;
        if (bpe) {
            m->seq_len = wubumm_bpe_encode(bpe, prompt, tok, (int)(strlen(prompt) + 16));
            if (m->seq_len <= 0) { fprintf(stderr, "FATAL: BPE encode failed for tokenizer %s\n", tj); return 1; }
            fprintf(stderr, "[Qwen3-VL GPU] BPE tokens: %d (tokenizer %s)\n", m->seq_len, tj);
        } else {
            const unsigned char *p = (const unsigned char*)prompt;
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

    /* Load embedding rows (BF16) for exactly the prompt's tokens, in prompt order:
       m->embed[i] is token i's row. (Full-vocab load+convert was 1.5 GB of IO and
       a 3.1 GB allocation to use 14 rows.) */
    {
        TensorInfo *t = find_tensor(m, "language_model.embed_tokens.weight");
        if (!t) { fprintf(stderr, "FATAL: embed_tokens.weight not found in manifest\n"); return -1; }
        if (tok[0] < 0 || tok[0] >= t->shape[0]) { fprintf(stderr, "FATAL: token id %d outside embed rows %d\n", tok[0], t->shape[0]); return -1; }
        m->embed = (float*)malloc((size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));
        if (!m->embed) { fprintf(stderr, "OOM embed rows\n"); return 1; }
        uint16_t *row = (uint16_t*)malloc((size_t)QWEN_HIDDEN * sizeof(uint16_t));
        if (!row) { fprintf(stderr, "OOM embed row\n"); return 1; }
        for (int i = 0; i < m->seq_len; i++) {
            if (tok[i] < 0 || tok[i] >= t->shape[0]) { fprintf(stderr, "FATAL: token id %d outside embed rows %d\n", tok[i], t->shape[0]); return -1; }
            int64_t pos = m->data_start + t->file_offset + (int64_t)tok[i] * QWEN_HIDDEN * 2;
            if (_fseeki64(m->fp, pos, SEEK_SET) != 0 || fread(row, 2, QWEN_HIDDEN, m->fp) != (size_t)QWEN_HIDDEN) {
                fprintf(stderr, "FAIL embed row read tok=%d\n", tok[i]); return -1;
            }
            for (int j = 0; j < QWEN_HIDDEN; j++)
                m->embed[(size_t)i * QWEN_HIDDEN + j] = bf16_to_f32(row[j]);
        }
        free(row);
        fprintf(stderr, "DEBUG: embed rows loaded (%d tokens)\n", m->seq_len); fflush(stderr);
    }

    /* Skip final norm — this model doesn't have one */
    /* (Tokenization + embedding rows moved above: tokenize first, load only used rows.) */

    if (_iter == 0) {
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
    m->gpu_attn_out = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * QD * sizeof(float), 0); /* QD, not HIDDEN: the 32B writes 8192/row */
    m->gpu_gate_buf = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * QWEN_INTERMEDIATE * sizeof(float), 0);
    m->gpu_up_buf   = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * QWEN_INTERMEDIATE * sizeof(float), 0);
    m->gpu_ffn_tmp  = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * QWEN_HIDDEN * sizeof(float), 0);
    m->gpu_rope_cos = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * QWEN_HEAD_DIM * sizeof(float), 0);
    m->gpu_rope_sin = wubumm_vk_buf_create(m->vk, (size_t)MAX_SEQ_LEN * QWEN_HEAD_DIM * sizeof(float), 0);
    /* Rope shader wants half-stride [S, HD/2] tables; repack from the full-HD tables once.
       (Persistent buffers: per-layer create/destroy raced recorded dispatches.) */
    {
        float *ch = (float*)malloc((size_t)MAX_SEQ_LEN * (QWEN_HEAD_DIM/2) * sizeof(float));
        float *sh = (float*)malloc((size_t)MAX_SEQ_LEN * (QWEN_HEAD_DIM/2) * sizeof(float));
        for (int p2 = 0; p2 < MAX_SEQ_LEN; p2++)
            for (int d = 0; d < QWEN_HEAD_DIM/2; d++) {
                ch[p2*(QWEN_HEAD_DIM/2)+d] = cos_data[p2*QWEN_HEAD_DIM+d];
                sh[p2*(QWEN_HEAD_DIM/2)+d] = sin_data[p2*QWEN_HEAD_DIM+d];
            }
        wubumm_vk_buf_upload(m->vk, m->gpu_rope_cos, ch, (size_t)MAX_SEQ_LEN * (QWEN_HEAD_DIM/2) * sizeof(float));
        wubumm_vk_buf_upload(m->vk, m->gpu_rope_sin, sh, (size_t)MAX_SEQ_LEN * (QWEN_HEAD_DIM/2) * sizeof(float));
        free(ch); free(sh);
    }
    free(cos_data); free(sin_data);

    /* Allocate per-layer weight buffers */
    alloc_layer_buffers_gpu(m);
    } /* first-iteration allocations (serve mode reuses them) */

    /* Initialize hidden state from embeddings */
    float *init_hidden = calloc((size_t)MAX_SEQ_LEN * QWEN_HIDDEN, sizeof(float));
    for (int i = 0; i < m->seq_len; i++)
        memcpy(init_hidden + (size_t)i * QWEN_HIDDEN, m->embed + (size_t)i * QWEN_HIDDEN, QWEN_HIDDEN * sizeof(float));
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
    static DWORD prof_upload_ms = 0, prof_compute_ms = 0; /* function-static: survives serve iterations */
    if (_iter == 0) { prof_upload_ms = 0; prof_compute_ms = 0; }

    for (int l = 0; l < QWEN_NUM_LAYERS; l++) {
        fprintf(stderr, "  Layer %d/50: loading...\n", l); fflush(stderr);
        if (!serve_res && load_single_layer(m, l) != 0) {
            fprintf(stderr, "FAIL: load layer %d\n", l);
            return 1;
        }
        fprintf(stderr, "  Layer %d/50: uploading...\n", l); fflush(stderr);
        { DWORD _pu = GetTickCount(); upload_layer_gpu(m, l); prof_upload_ms += GetTickCount() - _pu; }
        fprintf(stderr, "  Layer %d/50: compute...\n", l); fflush(stderr);
        { DWORD _pc = GetTickCount(); transformer_layer_gpu(m, l); prof_compute_ms += GetTickCount() - _pc; }
        if (getenv("H3_TEXTENC_TRACE")) {
            float *tmp = malloc((size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));
            wubumm_vk_buf_download(m->vk, m->gpu_hidden, tmp, (size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));
            double ss = 0; for (size_t i = 0; i < (size_t)m->seq_len * QWEN_HIDDEN; i++) ss += (double)tmp[i] * tmp[i];
            double s0 = 0; for (int i = 0; i < QWEN_HIDDEN; i++) s0 += (double)tmp[i] * tmp[i];
            fprintf(stderr, "TRACE layer %d rms=%.4f tok0rms=%.4f\n", l, sqrt(ss / ((double)m->seq_len * QWEN_HIDDEN)), sqrt(s0 / QWEN_HIDDEN));
            if (getenv("H3_DUMP_LAYERS")) {
                char _dp[128]; snprintf(_dp, sizeof _dp, "build/enc_layer%02d.bin", l);
                FILE *_df = fopen(_dp, "wb");
                if (_df) { fwrite(tmp, sizeof(float), (size_t)m->seq_len * QWEN_HIDDEN, _df); fclose(_df); }
            }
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
                    if (getenv("H3_DUMP_LAYERS") && l == 0) {
                        struct { wubumm_vk_buf_t *b; const char *n; size_t elems; } dumps[] = {
                            {m->gpu_q, "build/enc_q_l0.bin", (size_t)m->seq_len * QD},
                            {m->gpu_k, "build/enc_k_l0.bin", (size_t)m->seq_len * KVD},
                            {m->gpu_v, "build/enc_v_l0.bin", (size_t)m->seq_len * KVD},
                            {m->gpu_attn_out, "build/enc_attnout_l0.bin", (size_t)m->seq_len * QD},
                            {m->gpu_gate_buf, "build/enc_ff_l0.bin", (size_t)m->seq_len * 25600},
                            {m->gpu_ffn_tmp, "build/enc_downout_l0.bin", (size_t)m->seq_len * QWEN_HIDDEN},
                            {m->gpu_xn, "build/enc_xn2_l0.bin", (size_t)m->seq_len * QWEN_HIDDEN},
                        };
                        for (int di = 0; di < 7; di++) {
                            float *db = malloc(dumps[di].elems * sizeof(float));
                            wubumm_vk_buf_download(m->vk, dumps[di].b, db, dumps[di].elems * sizeof(float));
                            FILE *df = fopen(dumps[di].n, "wb");
                            if (df) { fwrite(db, sizeof(float), dumps[di].elems, df); fclose(df); }
                            free(db);
                        }
                        fprintf(stderr, "TRACE layer0 dumps written\n");
                    }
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
        if (!serve_res) free_single_layer(m, l);
        if (l % 10 == 0) {
            DWORD elapsed = GetTickCount() - t0;
            fprintf(stderr, "  Layer %d/50 done (%d ms)\n", l, elapsed);
        }
    }

    /* No final norm for this model — download result directly */
    float *result = malloc((size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));
    wubumm_vk_buf_download(m->vk, m->gpu_hidden, result, (size_t)m->seq_len * QWEN_HIDDEN * sizeof(float));

    DWORD total = GetTickCount() - t0;
    fprintf(stderr, "[Qwen3-VL GPU] Forward pass done in %d ms (upload %d ms, compute %d ms)\n", total, (int)prof_upload_ms, (int)prof_compute_ms);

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
        FILE *tf = fopen(tap_path, "wb");
        if (!tf) { fprintf(stderr, "FATAL: cannot open tap file for writing\n"); return 1; }
        int hdr[2] = { m->seq_len, G_HIDDEN };
        fwrite(hdr, sizeof(int), 2, tf);
        fwrite(tap_src, sizeof(float), (size_t)m->seq_len * QWEN_HIDDEN, tf);
        fclose(tf);
        fprintf(stderr, "[Qwen3-VL GPU] Saved tap embeds: [%d, %d] (layer %d raw) -> %s\n",
                m->seq_len, G_HIDDEN, tap_hidden ? tap_layer : G_LAYERS, tap_path);
        free(tap_hidden);
    }

    free(result);
    if (!serve_res) break;
    printf("OK %d\n", m->seq_len); fflush(stdout);
    free(m->embed); m->embed = NULL;
    free(tok);
    _iter++;
    } /* serve loop */

    /* Cleanup */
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
