/* wubumm_json.h — a small, strict JSON reader for plan files and capability manifests.
 *
 * WHY THIS EXISTS: the engine is moving to agentic, file-in/file-out operation (a plan JSON names
 * the stages, their parameters and their artifacts). Today every tool that needs to read JSON
 * carries its own hand-rolled scanner (wubumm_safetensors.c has a static one for headers, the
 * python tools use json, plan files have none). That is how "hardcoded" creeps back in: a scanner
 * that supports half the grammar forces the format to fit the scanner.
 *
 * Contract:
 *   - full JSON (objects, arrays, strings with escapes, numbers, true/false/null)
 *   - no globals, no threads, no allocation beyond the document arena
 *   - a parse error reports byte offset and what was expected; it never returns a half tree
 *   - accessors return NULL instead of aborting, so a missing key is a testable condition
 *
 * Not provided on purpose: writing JSON (plans are authored by agents, output is printed by the
 * caller), JSONPath, and number preservation as text. Doubles are doubles.
 */
#ifndef WUBUMM_JSON_H
#define WUBUMM_JSON_H

#include <stddef.h>

typedef enum {
    WJSON_NULL = 0,
    WJSON_BOOL,
    WJSON_NUMBER,
    WJSON_STRING,
    WJSON_ARRAY,
    WJSON_OBJECT
} wjson_type;

typedef struct wjson_value wjson_value;

struct wjson_value {
    wjson_type type;
    /* scalar payloads */
    int          boolean;
    double       number;
    char        *string;      /* WJSON_STRING, NUL-terminated, owned by the document */
    /* containers */
    size_t       count;       /* array length / object pair count */
    wjson_value *items;       /* array elements, contiguous */
    char       **keys;        /* object keys, contiguous */
    wjson_value *values;      /* object values, contiguous */
};

typedef struct {
    char        *arena;       /* all nodes and strings live here */
    size_t       arena_len;
    size_t       arena_cap;
    wjson_value *root;
    char         error[192];  /* empty when the parse succeeded */
    size_t       error_offset;
} wjson_doc;

/* Parse `text` (length `len`) into `doc`. Returns 0 on success, -1 on failure (doc->error set).
 * The document owns everything; free it with wjson_free. */
int wjson_parse(wjson_doc *doc, const char *text, size_t len);

/* Convenience: read a whole file and parse it. */
int wjson_parse_file(wjson_doc *doc, const char *path);

void wjson_free(wjson_doc *doc);

/* Accessors. All return NULL / defaults on a type mismatch, never abort. */
const wjson_value *wjson_get(const wjson_value *obj, const char *key);
const wjson_value *wjson_at(const wjson_value *arr, size_t i);
size_t wjson_count(const wjson_value *v);
const char *wjson_string(const wjson_value *v, const char *fallback);
double wjson_number(const wjson_value *v, double fallback);
int wjson_bool(const wjson_value *v, int fallback);

#endif /* WUBUMM_JSON_H */
