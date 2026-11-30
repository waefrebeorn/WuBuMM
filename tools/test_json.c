/* test_json.c — gate for src/wubumm_json.c.
 *
 * A JSON reader is only useful if it is strict where it matters and honest where it fails. This
 * test covers: a real engine plan, escapes/UTF-8, numerics, empty containers, and four failure
 * modes that a lenient/patchy scanner would silently accept (trailing garbage, unterminated string,
 * raw control char, bad escape). Exit code is the gate: 0 only if every expectation held.
 */
#include <stdio.h>
#include <string.h>

#include "wubumm_json.h"

static int failures = 0;
#define CHECK(cond, what) do { \
    if (cond) printf("  ok    %s\n", what); \
    else { printf("  FAIL  %s  (line %d)\n", what, __LINE__); failures++; } \
} while (0)

static int expect_error(const char *text, const char *needle, const char *what) {
    wjson_doc d;
    int rc = wjson_parse(&d, text, strlen(text));
    int ok = (rc != 0) && strstr(d.error, needle) != NULL;
    printf("  %s  %-46s [%s]\n", ok ? "ok   " : "FAIL ", what, d.error[0] ? d.error : "(no error)");
    if (!ok) failures++;
    wjson_free(&d);
    return ok;
}

int main(void) {
    const char *plan =
        "{\n"
        "  \"plan_version\": 1,\n"
        "  \"name\": \"h3 demo\",\n"
        "  \"stages\": [\n"
        "    {\"op\": \"text_encode\", \"model\": \"qwen3vl-32b\", \"text\": \"a man \\u00e9\\n\", \"out\": \"emb.bin\"},\n"
        "    {\"op\": \"video_denoise\", \"checkpoint\": \"h3\", \"steps\": 4,\n"
        "     \"sigmas\": [0.9965, 0.9644, 0.8993, 0.6956], \"out\": \"latent.bin\"},\n"
        "    {\"op\": \"video_decode\", \"vae\": \"h3_vae\", \"fps\": 24, \"out\": \"take.mp4\"}\n"
        "  ],\n"
        "  \"flags\": {\"audio\": true, \"cache\": null, \"empty\": []}\n"
        "}\n";

    printf("== valid plan\n");
    wjson_doc doc;
    CHECK(wjson_parse(&doc, plan, strlen(plan)) == 0, "parses a real engine plan");

    const wjson_value *root = doc.root;
    CHECK(wjson_number(wjson_get(root, "plan_version"), -1) == 1, "plan_version == 1");
    CHECK(!strcmp(wjson_string(wjson_get(root, "name"), ""), "h3 demo"), "name string");
    const wjson_value *stages = wjson_get(root, "stages");
    CHECK(wjson_count(stages) == 3, "three stages");

    const wjson_value *s0 = wjson_at(stages, 0);
    CHECK(!strcmp(wjson_string(wjson_get(s0, "op"), "?"), "text_encode"), "stage0 op");
    const char *text = wjson_string(wjson_get(s0, "text"), "");
    CHECK(!strcmp(text, "a man \xC3\xA9\n"), "\\u escape decoded to UTF-8 e-acute + newline");

    const wjson_value *s1 = wjson_at(stages, 1);
    CHECK(wjson_number(wjson_get(s1, "steps"), 0) == 4, "stage1 steps == 4");
    const wjson_value *sig = wjson_get(s1, "sigmas");
    CHECK(wjson_count(sig) == 4, "four sigmas");
    CHECK(wjson_number(wjson_at(sig, 3), 0) > 0.69 && wjson_number(wjson_at(sig, 3), 0) < 0.70,
          "sigma[3] ~= 0.6956");

    const wjson_value *flags = wjson_get(root, "flags");
    CHECK(wjson_bool(wjson_get(flags, "audio"), 0) == 1, "bool true");
    CHECK(wjson_get(flags, "cache")->type == WJSON_NULL, "null type");
    CHECK(wjson_count(wjson_get(flags, "empty")) == 0, "empty array");
    CHECK(wjson_get(root, "nope") == NULL, "missing key returns NULL, no abort");

    printf("\n== failure modes (each must be rejected)\n");
    expect_error("{\"a\":1} trailing", "trailing", "trailing garbage after the value");
    expect_error("{\"a\":\"unterminated}", "unterminated string", "unterminated string");
    expect_error("{\"a\":\"raw\ttab\"}", "control character", "raw control char in string");
    expect_error("{\"a\":\"\\q\"}", "unknown escape", "invalid escape");
    expect_error("{\"a\": [1,2,]}", "expected", "trailing comma in array");
    expect_error("", "unexpected end", "empty input");

    wjson_free(&doc);
    printf("\n%s (%d failure%s)\n", failures ? "TEST FAILED" : "TEST PASSED",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
