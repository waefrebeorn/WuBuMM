/*
 * wubumm_st.c — WuBuMM safetensors reader (self-contained C11, Windows).
 *
 * Zero-copy mmap via MapViewOfFile; 64-bit file sizes (_ftelli64). Parses the
 * JSON header with a small hand-rolled scanner. F16/BF16 dequantized to F32
 * on read; NF4 via wubumm_nf4 with a companion scale tensor.
 */
#include "wubumm_st.h"
#include "wubumm_nf4.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

static uint64_t st_align8(uint64_t v) { return (v + 7u) & ~7ull; }

struct wst_ctx {
    HANDLE hFile;
    HANDLE hMap;
    uint8_t *base;      /* mmap base (or malloc'd fallback) */
    int mapped;         /* 1 = mmap, 0 = malloc */
    uint64_t file_sz;
    uint8_t *raw;       /* pointer to raw tensor data start */
    int64_t n_tensors;
    wst_tensor_t *tensors;
};

/* ---- tiny JSON scanner over the header (flat object of "name": {...}) ---- */

/* Parse one "dtype" string. */
static wst_dtype_t parse_dtype(const char *s, size_t len) {
    if (len==3 && !strncmp(s,"F32",3)) return WST_F32;
    if (len==3 && !strncmp(s,"F16",3)) return WST_F16;
    if (len==4 && !strncmp(s,"BF16",4)) return WST_BF16;
    if (len==2 && !strncmp(s,"F8",2)) return WST_F8;
    if (len==3 && !strncmp(s,"I8",2)) return WST_I8;
    if (len==3 && !strncmp(s,"I16",3)) return WST_I16;
    if (len==3 && !strncmp(s,"I32",3)) return WST_I32;
    if (len==3 && !strncmp(s,"I64",3)) return WST_I64;
    if (len==4 && !strncmp(s,"BOOL",4)) return WST_BOOL;
    if (len==3 && !strncmp(s,"NF4",3)) return WST_NF4;
    return WST_F32;
}

static void skip_ws(const char **p, const char *end) { while (*p<end && (**p==' '||**p=='\t'||**p=='\n'||**p=='\r')) (*p)++; }

wst_ctx_t *wst_open(const char *path)
{
    wst_ctx_t *ctx = (wst_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;

    ctx->hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (ctx->hFile == INVALID_HANDLE_VALUE) { free(ctx); return NULL; }

    LARGE_INTEGER sz;
    if (!GetFileSizeEx(ctx->hFile, &sz)) { CloseHandle(ctx->hFile); free(ctx); return NULL; }
    ctx->file_sz = (uint64_t)sz.QuadPart;   /* 64-bit — the magic 1-bit fix */

    ctx->hMap = CreateFileMappingA(ctx->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (ctx->hMap) {
        ctx->base = (uint8_t *)MapViewOfFile(ctx->hMap, FILE_MAP_READ, 0, 0, 0);
        if (ctx->base) ctx->mapped = 1;
    }
    if (!ctx->mapped) {
        /* fallback: buffered read into malloc */
        ctx->base = (uint8_t *)malloc(ctx->file_sz);
        if (!ctx->base) { CloseHandle(ctx->hFile); free(ctx); return NULL; }
        DWORD rd;
        if (!ReadFile(ctx->hFile, ctx->base, (DWORD)ctx->file_sz, &rd, NULL) || rd != ctx->file_sz) {
            free(ctx->base); CloseHandle(ctx->hFile); free(ctx); return NULL;
        }
    }

    /* header: first 8 bytes LE = JSON length */
    uint64_t header_len = 0;
    for (int i = 0; i < 8; i++) header_len |= (uint64_t)ctx->base[i] << (8*i);
    uint64_t raw_off = st_align8(8 + header_len);
    if (raw_off > ctx->file_sz) { wst_close(ctx); return NULL; }
    ctx->raw = ctx->base + raw_off;

    const char *json = (const char *)(ctx->base + 8);
    const char *end  = json + header_len;

    /* First pass: count tensors (keys not starting with "__"). */
    int64_t n = 0;
    {
        const char *p = json;
        while (p < end) {
            if (*p != '"') { p++; continue; }
            const char *ks = p+1; const char *ke = ks;
            while (ke<end && *ke!='"') ke++;
            if (ke>=end) break;
            if (!(ks[0]=='_' && ks[1]=='_')) n++;
            p = ke+1;
            while (p<end && *p!=':') p++;
            /* skip value by brace depth */
            int depth=0; int instr=0; char qc=0;
            if (p<end) p++;
            for (; p<end; p++) {
                char c=*p;
                if (instr) { if (c==qc) instr=0; continue; }
                if (c=='"'||c=='\'') { instr=1; qc=c; continue; }
                if (c=='{') depth++;
                else if (c=='}') { depth--; if (depth==0){ p++; break; } }
                else if (depth==0 && (c==',' )) { break; }
            }
        }
    }
    if (n <= 0) { wst_close(ctx); return NULL; }

    ctx->tensors = (wst_tensor_t *)calloc((size_t)n, sizeof(wst_tensor_t));
    if (!ctx->tensors) { wst_close(ctx); return NULL; }

    /* Second pass: fill in each tensor. */
    int64_t idx = 0;
    {
        const char *p = json;
        while (p < end && idx < n) {
            if (*p != '"') { p++; continue; }
            const char *ks = p+1; const char *ke = ks;
            while (ke<end && *ke!='"') ke++;
            if (ke>=end) break;
            size_t klen = (size_t)(ke-ks);
            if (!(ks[0]=='_' && ks[1]=='_')) {
                wst_tensor_t *t = &ctx->tensors[idx++];
                t->name = (char *)malloc(klen+1);
                memcpy(t->name, ks, klen); t->name[klen]=0;
                /* parse value object: {"dtype":"F32","shape":[...],"data_offsets":[...]} */
                const char *v = ke+1;
                while (v<end && *v!='{') v++;
                const char *vend = v;
                { int depth=0; for (; vend<end; vend++){ if(*vend=='{')depth++; else if(*vend=='}'){depth--; if(depth==0){vend++;break;}} } }
                /* dtype */
                const char *d = v;
                while (d<vend && strncmp(d,"dtype",5)) d++;
                if (d<vend) {
                    d += 5;            /* now at closing " of "dtype" */
                    d++;               /* past closing " -> ':' */
                    while (d<vend && *d!='"') d++;   /* to opening " of value */
                    if (d<vend) {
                        d++;           /* to first char of "BF16" */
                        const char *d2=d;
                        while (d2<vend && *d2!='"') d2++;
                        t->dtype = parse_dtype(d, (size_t)(d2-d));
                    }
                }
                /* shape */                const char *s = v;
                while (s<vend && strncmp(s,"shape",5)) s++;
                if (s<vend) { s += 5; while(s<vend && *s!='[') s++; if(s<vend){ s++; skip_ws(&s,vend); int nd=0; while(s<vend && *s!=']'){ t->shape[nd]=(uint64_t)strtoull(s,(char**)&s,10); nd++; skip_ws(&s,vend); if(s<vend && *s==','){s++;skip_ws(&s,vend);} } t->n_dims=nd; uint64_t ne=1; for(int i=0;i<nd;i++) ne*=t->shape[i]; t->n_elements=ne; } }
                /* data_offsets */
                const char *o = v;
                while (o<vend && strncmp(o,"data_offsets",12)) o++;
                if (o<vend) { o += 12; while(o<vend && *o!='[') o++; if(o<vend){ o++; skip_ws(&o,vend); t->offset = (uint64_t)strtoull(o,(char**)&o,10); } }
            }
            p = ke+1;
            while (p<end && *p!=':') p++;
            { int depth=0; int instr=0; char qc=0; if(p<end)p++;
              for (; p<end; p++){ char c=*p; if(instr){if(c==qc)instr=0;continue;} if(c=='"'||c=='\''){instr=1;qc=c;continue;} if(c=='{')depth++; else if(c=='}'){depth--; if(depth==0){p++;break;}} else if(depth==0 && c==','){break;} } }
        }
    }
    ctx->n_tensors = idx;
    return ctx;
}

int64_t wst_n_tensors(const wst_ctx_t *ctx) { return ctx ? ctx->n_tensors : 0; }
const wst_tensor_t *wst_tensor_by_index(const wst_ctx_t *ctx, int64_t i) {
    return (ctx && i>=0 && i<ctx->n_tensors) ? &ctx->tensors[i] : NULL;
}
const wst_tensor_t *wst_find_tensor(const wst_ctx_t *ctx, const char *name) {
    if (!ctx) return NULL;
    for (int64_t i=0;i<ctx->n_tensors;i++) if (!strcmp(ctx->tensors[i].name,name)) return &ctx->tensors[i];
    return NULL;
}

const void *wst_tensor_raw(const wst_ctx_t *ctx, const wst_tensor_t *t) {
    if (!ctx || !t) return NULL;
    return ctx->raw + t->offset;
}

static float bf16_to_f32(uint16_t b) {
    uint32_t v = (uint32_t)b << 16;
    float f; memcpy(&f, &v, 4); return f;
}
static float f16_to_f32(uint16_t h) {
    uint32_t sign=(h>>15)&1, exp=(h>>10)&0x1F, frac=h&0x3FF;
    uint32_t bits; float f;
    if (exp==0){ if(frac!=0){ uint32_t m=frac; int shift=-1; while(!(m&0x400)){m<<=1;shift--;} bits=(sign<<31)|(((uint32_t)(127-15+shift))<<23)|((m&0x3FF)<<13); } else { bits=sign<<31; } }
    else if (exp==31){ bits=(sign<<31)|(0xFFu<<23)|(frac<<13); }
    else { bits=(sign<<31)|(((uint32_t)((int)exp-15+127))<<23)|(frac<<13); }
    memcpy(&f, &bits, 4);
    return f;
}

int wst_read_tensor_f32(const wst_ctx_t *ctx, const wst_tensor_t *t, float *out)
{
    if (!ctx || !t || !out) return 0;
    const uint8_t *src = ctx->raw + t->offset;
    uint64_t n = t->n_elements;
    switch (t->dtype) {
        case WST_F32: memcpy(out, src, (size_t)n*4); break;
        case WST_F16: for (uint64_t i=0;i<n;i++) out[i]=f16_to_f32(((uint16_t*)src)[i]); break;
        case WST_BF16: for (uint64_t i=0;i<n;i++) out[i]=bf16_to_f32(((uint16_t*)src)[i]); break;
        case WST_I8: for (uint64_t i=0;i<n;i++) out[i]=(float)((int8_t*)src)[i]; break;
        case WST_F8: for (uint64_t i=0;i<n;i++) out[i]=(float)((int8_t*)src)[i]; break;
        case WST_I16: for (uint64_t i=0;i<n;i++) out[i]=(float)((int16_t*)src)[i]; break;
        case WST_I32: for (uint64_t i=0;i<n;i++) out[i]=(float)((int32_t*)src)[i]; break;
        default: return 0;
    }
    return 1;
}

int wst_read_tensor_nf4(const wst_ctx_t *ctx, const wst_tensor_t *t,
                        const wst_tensor_t *scale, float *out)
{
    if (!ctx || !t || !out || t->dtype != WST_NF4 || !scale) return 0;
    const uint8_t *src = ctx->raw + t->offset;
    const uint8_t *sc  = ctx->raw + scale->offset;
    float s = 1.0f;
    if (scale->dtype == WST_F32) memcpy(&s, sc, 4);
    wubumm_nf4_dequantize_row(src, out, s, (long)t->n_elements);
    return 1;
}

void wst_close(wst_ctx_t *ctx)
{
    if (!ctx) return;
    if (ctx->tensors) {
        for (int64_t i=0;i<ctx->n_tensors;i++) free(ctx->tensors[i].name);
        free(ctx->tensors);
    }
    if (ctx->mapped) {
        if (ctx->base) UnmapViewOfFile(ctx->base);
        if (ctx->hMap) CloseHandle(ctx->hMap);
    } else if (ctx->base) {
        free(ctx->base);
    }
    if (ctx->hFile && ctx->hFile != INVALID_HANDLE_VALUE) CloseHandle(ctx->hFile);
    free(ctx);
}
