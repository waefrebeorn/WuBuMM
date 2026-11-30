/* wubumm_plan.c — the agentic engine surface: `describe` and `run <plan.json>`.
 *
 * Two commands, no GUI, JSON out, exit codes as status:
 *   wubumm_plan describe                 -> JSON schema of every stage this binary can run
 *   wubumm_plan run plan.json            -> execute the stages in order, print a JSON result
 *
 * WHY THIS SHAPE: an agent needs (a) to discover what the engine can do, (b) to declare a job
 * without driving a UI, (c) to get machine-readable facts back, (d) a status it can branch on.
 * That is exactly ComfyUI's /object_info and /prompt, minus the server and the browser.
 *
 * CACHING (the CPU-precomputes, GPU-reuses contract): every stage declares which of its parameters
 * are *invariant* and which are inputs. The cache key is the stage name + the invariant parameters
 * + the content hashes of the inputs + the hash of the stage implementation version. If the key
 * matches the sidecar written next to the output, the stage is skipped and reported as "cached".
 * Keying on content, never on timestamps: a rebuild that changes nothing must not invalidate, and a
 * same-size file must not silently pass.
 *
 * Exit codes: 0 ok, 2 bad plan / unknown stage, 3 missing input, 4 integrity failure.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <sys/stat.h>

#include "wubumm_json.h"
#include "h3_geom.h"
#include "wubu_sha256.h"

#ifdef _WIN32
#include <direct.h>
#define MKDIR(p) _mkdir(p)
#else
#define MKDIR(p) mkdir(p, 0755)
#endif

static void hex32(const uint8_t d[32], char out[65]) {
    static const char *H = "0123456789abcdef";
    for (int i = 0; i < 32; i++) { out[i * 2] = H[d[i] >> 4]; out[i * 2 + 1] = H[d[i] & 15]; }
    out[64] = 0;
}

static long long file_size(const char *p) {
#if defined(_WIN32)
    /* _stat64, not stat: on Windows struct stat carries a 32-bit st_size, so _stat on a 40 GB model
     * returns an error and every "does this file exist" check reports a missing file that is right
     * there. Model files here are 21-40 GB, so this is the normal case, not an edge case. */
    struct _stat64 st;
    if (!p || _stat64(p, &st) != 0) return -1;
    return (long long)st.st_size;
#else
    struct stat st;
    if (!p || stat(p, &st) != 0) return -1;
    return (long long)st.st_size;
#endif
}

static int ensure_parent_dir(const char *path) {
    char tmp[1024];
    if (!path || strlen(path) >= sizeof(tmp)) return -1;
    strcpy(tmp, path);
    for (char *q = tmp + 1; *q; q++) {
        if (*q == '/' || *q == '\\') { char s = *q; *q = 0; MKDIR(tmp); *q = s; }
    }
    return 0;
}

static void js_escape(const char *s, char *out, size_t cap) {
    size_t o = 0;
    for (; s && *s && o + 7 < cap; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { out[o++] = '\\'; out[o++] = (char)c; }
        else if (c == '\n') { out[o++] = '\\'; out[o++] = 'n'; }
        else if (c < 0x20) { o += (size_t)snprintf(out + o, cap - o, "\\u%04x", c); }
        else out[o++] = (char)c;
    }
    out[o] = 0;
}

/* ---------------- content-hash cache ---------------- */

/* Key = stage name + stage version + every parameter + the content digest of every file parameter.
 * Files above 64 MiB are digested as size + first/last 1 MiB and labelled "sampled", because hashing
 * a 40 GB checkpoint on every plan run would cost more than the run itself; the label travels with
 * the entry so a caller can tell the two apart instead of assuming. */
#define CACHE_FILE_SUFFIX ".wubumm-cache.tsv"
#define SMALL_FILE_LIMIT (64LL * 1024 * 1024)

static void sha_hex(const void *p, size_t n, char out[65]) {
    uint8_t d[32];
    wubu_sha256_buf(p, n, d);
    hex32(d, out);
}

static int file_digest(const char *path, char out[65], const char **kind) {
    long long n = file_size(path);
    if (n < 0) return -1;
    if (n <= SMALL_FILE_LIMIT) {
        uint8_t d[32];
        if (wubu_sha256_file(path, d) != 0) return -1;
        hex32(d, out);
        *kind = "content";
        return 0;
    }
    /* sampled: size + head + tail */
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    static unsigned char buf[2u << 20];
    size_t head = fread(buf, 1, 1u << 20, f);
    fseek(f, (long)(n - (long long)(1u << 20)), SEEK_SET);
    size_t tail = fread(buf + head, 1, 1u << 20, f);
    fclose(f);
    uint8_t d[32];
    char szbuf[32];
    int szn = snprintf(szbuf, sizeof(szbuf), "%lld:", n);
    /* hash size then the two windows, in one buffer so the digest is unambiguous */
    static unsigned char joined[(2u << 20) + 64];
    memcpy(joined, szbuf, (size_t)szn);
    memcpy(joined + szn, buf, head + tail);
    wubu_sha256_buf(joined, (size_t)szn + head + tail, d);
    hex32(d, out);
    *kind = "sampled";
    return 0;
}

static const char *FILE_PARAMS[] = { "path", "from", "in", "input" };

static void build_cache_key(const char *op, const wjson_value *s, const char *version,
                            char key[65], const char **kind_out) {
    static char acc[4096];
    size_t o = 0;
    const char *kind = "content";
    o += (size_t)snprintf(acc + o, sizeof(acc) - o, "op=%s;v=%s;", op, version);
    for (size_t i = 0; i < wjson_count(s) && o < sizeof(acc) - 200; i++) {
        const char *k = s->keys[i];
        const wjson_value *v = &s->values[i];
        char tmp[512] = {0};
        if (v->type == WJSON_STRING) snprintf(tmp, sizeof(tmp), "%s", v->string ? v->string : "");
        else if (v->type == WJSON_NUMBER) snprintf(tmp, sizeof(tmp), "%.17g", v->number);
        else if (v->type == WJSON_BOOL) snprintf(tmp, sizeof(tmp), v->boolean ? "true" : "false");
        else snprintf(tmp, sizeof(tmp), "<%d>", (int)v->type);
        int is_file = 0;
        for (size_t fp = 0; fp < sizeof(FILE_PARAMS) / sizeof(FILE_PARAMS[0]); fp++)
            if (!strcmp(k, FILE_PARAMS[fp]) && v->type == WJSON_STRING) is_file = 1;
        if (is_file) {
            char dig[65]; const char *fk = "content";
            if (file_digest(tmp, dig, &fk) == 0) {
                o += (size_t)snprintf(acc + o, sizeof(acc) - o, "%s=%s:%s;", k, fk, dig);
                if (fk[0] == 's') kind = "sampled";
            } else {
                o += (size_t)snprintf(acc + o, sizeof(acc) - o, "%s=MISSING;", k);
            }
        } else {
            o += (size_t)snprintf(acc + o, sizeof(acc) - o, "%s=%s;", k, tmp);
        }
    }
    sha_hex(acc, o, key);
    if (kind_out) *kind_out = kind;
}

/* Flat TSV next to the plan: "<key>\t<cached result json>". Line-oriented on purpose: it is
 * inspectable with any tool, and a corrupt line is skipped rather than aborting a run. */
static const char *cache_lookup(const char *plan_path, const char *key, char *out, size_t cap) {
    char path[1024];
    snprintf(path, sizeof(path), "%s%s", plan_path, CACHE_FILE_SUFFIX);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char line[4096];
    const char *hit = NULL;
    while (fgets(line, sizeof(line), f)) {
        char *tab = strchr(line, '\t');
        if (!tab || (size_t)(tab - line) != 64) continue;
        if (strncmp(line, key, 64) != 0) continue;
        char *v = tab + 1;
        size_t L = strlen(v);
        while (L && (v[L - 1] == '\n' || v[L - 1] == '\r')) v[--L] = 0;
        snprintf(out, cap, "%s", v);
        hit = out;
        break;
    }
    fclose(f);
    return hit;
}

static void cache_store(const char *plan_path, const char *key, const char *result) {
    char path[1024];
    snprintf(path, sizeof(path), "%s%s", plan_path, CACHE_FILE_SUFFIX);
    /* rewrite without the old key so the file does not grow across iterations */
    char tmpp[1060];
    snprintf(tmpp, sizeof(tmpp), "%s.tmp", path);
    FILE *in = fopen(path, "rb"), *out = fopen(tmpp, "wb");
    if (!out) return;
    if (in) {
        char line[4096];
        while (fgets(line, sizeof(line), in))
            if (strncmp(line, key, 64) != 0) fputs(line, out);
        fclose(in);
    }
    fprintf(out, "%s\t%s\n", key, result);
    fclose(out);
    remove(path);
    rename(tmpp, path);
}

/* ---------------- stage registry ---------------- */

typedef struct {
    const char *name;
    const char *summary;
    const char *required[4];      /* parameter names that must be present */
    int (*run)(const wjson_value *stage, char *msg, size_t msg_cap);
} stage_t;

static int stage_hash_file(const wjson_value *s, char *msg, size_t cap) {
    const char *path = wjson_string(wjson_get(s, "path"), NULL);
    if (!path) { snprintf(msg, cap, "missing 'path'"); return 2; }
    if (file_size(path) < 0) { snprintf(msg, cap, "no such file: %s", path); return 3; }
    uint8_t d[32]; char hx[65];
    if (wubu_sha256_file(path, d) != 0) { snprintf(msg, cap, "cannot read %s", path); return 3; }
    hex32(d, hx);
    snprintf(msg, cap, "{\"sha256\":\"%s\",\"bytes\":%lld}", hx, file_size(path));
    return 0;
}

static int stage_check_model(const wjson_value *s, char *msg, size_t cap) {
    const char *path = wjson_string(wjson_get(s, "path"), NULL);
    if (!path) { snprintf(msg, cap, "missing 'path'"); return 2; }
    if (file_size(path) < 0) { snprintf(msg, cap, "no such file: %s", path); return 3; }
    wubumm_st_t *st = wubumm_st_open(path);
    if (!st) { snprintf(msg, cap, "cannot open as safetensors: %s", path); return 4; }
    int tr = h3_geom_check_size(st);
    int ge = h3_geom_verify(st, "plan");
    wubumm_st_close(st);
    if (tr > 0) { snprintf(msg, cap, "{\"ok\":false,\"reason\":\"truncated\"}"); return 4; }
    snprintf(msg, cap, "{\"ok\":true,\"geometry_matches_build\":%s}", ge == 0 ? "true" : "false");
    return 0;
}

static int stage_copy(const wjson_value *s, char *msg, size_t cap) {
    const char *from = wjson_string(wjson_get(s, "from"), NULL);
    const char *to = wjson_string(wjson_get(s, "to"), NULL);
    if (!from || !to) { snprintf(msg, cap, "missing 'from'/'to'"); return 2; }
    long long n = file_size(from);
    if (n < 0) { snprintf(msg, cap, "no such file: %s", from); return 3; }
    ensure_parent_dir(to);
    FILE *fi = fopen(from, "rb"), *fo = fopen(to, "wb");
    if (!fi || !fo) { if (fi) fclose(fi); if (fo) fclose(fo); snprintf(msg, cap, "io error"); return 4; }
    static char buf[1 << 20];
    size_t got;
    long long total = 0;
    while ((got = fread(buf, 1, sizeof(buf), fi)) > 0) { fwrite(buf, 1, got, fo); total += (long long)got; }
    fclose(fi); fclose(fo);
    if (total != n) { snprintf(msg, cap, "short copy: %lld of %lld", total, n); return 4; }
    snprintf(msg, cap, "{\"bytes\":%lld}", total);
    return 0;
}

/* Bump when a stage's semantics change: it is part of every cache key, so a behaviour change can
 * never be served from an entry produced by the old behaviour. */
#define STAGE_VERSION "1"

static const stage_t STAGES[] = {
    {"hash_file",   "stream a file through SHA-256 and report size", {"path"}, stage_hash_file},
    {"check_model", "open a safetensors, refuse truncation, verify geometry", {"path"}, stage_check_model},
    {"copy",        "byte copy with a size check", {"from", "to"}, stage_copy},
};
#define N_STAGES ((int)(sizeof(STAGES) / sizeof(STAGES[0])))

static const stage_t *find_stage(const char *name) {
    for (int i = 0; i < N_STAGES; i++) if (!strcmp(STAGES[i].name, name)) return &STAGES[i];
    return NULL;
}

/* ---------------- commands ---------------- */

static int cmd_describe(void) {
    printf("{\n  \"engine\": \"wubumm\",\n  \"plan_version\": 1,\n  \"stages\": [\n");
    for (int i = 0; i < N_STAGES; i++) {
        printf("    {\"name\":\"%s\",\"summary\":\"%s\",\"required\":[", STAGES[i].name, STAGES[i].summary);
        for (int k = 0; k < 4 && STAGES[i].required[k]; k++)
            printf("%s\"%s\"", k ? "," : "", STAGES[i].required[k]);
        printf("],\"cache\":\"content-hash of inputs + parameters + stage version\"}%s\n",
               i + 1 < N_STAGES ? "," : "");
    }
    printf("  ],\n  \"exit_codes\": {\"0\":\"ok\", \"2\":\"bad plan or unknown stage\", "
           "\"3\":\"missing input\", \"4\":\"integrity failure\"}\n}\n");
    return 0;
}

static int cmd_run(const char *plan_path, int use_cache) {
    wjson_doc doc;
    if (wjson_parse_file(&doc, plan_path) != 0) {
        fprintf(stderr, "PLAN ERROR: %s: %s\n", plan_path, doc.error);
        return 2;
    }
    const wjson_value *stages = wjson_get(doc.root, "stages");
    if (!stages || stages->type != WJSON_ARRAY || wjson_count(stages) == 0) {
        fprintf(stderr, "PLAN ERROR: 'stages' must be a non-empty array\n");
        wjson_free(&doc);
        return 2;
    }
    printf("{\n  \"plan\": \"%s\",\n  \"stage_count\": %zu,\n  \"stages\": [\n", plan_path, wjson_count(stages));
    int rc_total = 0;
    for (size_t i = 0; i < wjson_count(stages); i++) {
        const wjson_value *s = wjson_at(stages, i);
        const char *op = wjson_string(wjson_get(s, "op"), NULL);
        char msg[1024] = {0};
        char esc[1400];
        int rc;
        int from_cache = 0;
        char key[65] = {0};
        const char *key_kind = "content";
        if (op) build_cache_key(op, s, STAGE_VERSION, key, &key_kind);
        if (op && use_cache) {
            char hit[2048];
            if (cache_lookup(plan_path, key, hit, sizeof(hit))) {
                snprintf(msg, sizeof(msg), "%s", hit);
                rc = 0;
                from_cache = 1;
            } else rc = -1000;      /* sentinel: not cached, run it */
        } else rc = -1000;

        if (rc == -1000) {
            if (!op) { snprintf(msg, sizeof(msg), "stage %zu has no 'op'", i); rc = 2; }
            else {
                const stage_t *st = find_stage(op);
                if (!st) { snprintf(msg, sizeof(msg), "unknown stage '%s'", op); rc = 2; }
                else {
                    int missing = 0;
                    for (int k = 0; k < 4 && st->required[k]; k++) {
                        if (!wjson_get(s, st->required[k])) {
                            snprintf(msg, sizeof(msg), "stage '%s' missing required '%s'", op, st->required[k]);
                            missing = 1; break;
                        }
                    }
                    rc = missing ? 2 : st->run(s, msg, sizeof(msg));
                }
            }
            if (rc == 0 && use_cache && op) cache_store(plan_path, key, msg);
        }
        js_escape(msg, esc, sizeof(esc));
        printf("    {\"index\":%zu,\"op\":\"%s\",\"status\":%d,\"cached\":%s,\"key\":\"%.12s\","
               "\"key_kind\":\"%s\",\"result\":\"%s\"}%s\n",
               i, op ? op : "", rc, from_cache ? "true" : "false", key, key_kind, esc,
               i + 1 < wjson_count(stages) ? "," : "");
        if (rc) rc_total = rc;
    }
    printf("  ]\n}\n");
    wjson_free(&doc);
    return rc_total;
}

int main(int argc, char **argv) {
    if (argc >= 2 && !strcmp(argv[1], "describe")) return cmd_describe();
    if (argc >= 3 && !strcmp(argv[1], "run")) {
        int use_cache = 1;
        const char *plan = NULL;
        for (int i = 2; i < argc; i++) {
            if (!strcmp(argv[i], "--no-cache")) use_cache = 0;
            else if (!plan) plan = argv[i];
        }
        if (!plan) { fprintf(stderr, "run: missing plan path\n"); return 2; }
        return cmd_run(plan, use_cache);
    }
    fprintf(stderr,
            "usage: %s describe\n"
            "       %s run <plan.json> [--no-cache]\n", argv[0], argv[0]);
    return 2;
}
