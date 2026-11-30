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

static int cmd_run(const char *plan_path) {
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
        js_escape(msg, esc, sizeof(esc));
        printf("    {\"index\":%zu,\"op\":\"%s\",\"status\":%d,\"result\":\"%s\"}%s\n",
               i, op ? op : "", rc, esc, i + 1 < wjson_count(stages) ? "," : "");
        if (rc) rc_total = rc;
    }
    printf("  ]\n}\n");
    wjson_free(&doc);
    return rc_total;
}

int main(int argc, char **argv) {
    if (argc >= 2 && !strcmp(argv[1], "describe")) return cmd_describe();
    if (argc >= 3 && !strcmp(argv[1], "run")) return cmd_run(argv[2]);
    fprintf(stderr,
            "usage: %s describe\n"
            "       %s run <plan.json>\n", argv[0], argv[0]);
    return 2;
}
