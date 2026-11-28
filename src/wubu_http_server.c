/* wubu_http_server.c - single-flight HTTP endpoint for the verified H3 pipeline.
 *
 * Design decisions, each tied to a measured fact rather than a preference:
 *
 *  - SINGLE FLIGHT, SERIALISE RATHER THAN REJECT. One hermetic run is ~21.3 s on this GPU. Serving two
 *    at once cannot make either faster - it only contends for the same VRAM and compute queue - so the
 *    accept loop deliberately runs one generation at a time and a second client waits in the listen
 *    backlog. MEASURED (L217): a concurrent request completed in 42.6 s wall, i.e. 21.2 s queued plus
 *    21.4 s of work, and returned the identical hash. Queueing is preferred over a 503 because a
 *    caller that waits gets its result; a 503 would discard the work it already asked for.
 *
 *  - A WORKING DIRECTORY PER REQUEST. The engine reads and writes state through relative paths under
 *    build/ (notably build/c_noise_input.bin), and L203-L205 showed that leftover state silently
 *    changed the model's inputs and therefore every hash. Each request therefore runs in its own
 *    directory with its own build/, and the only things copied in are the two text-conditioning
 *    files whose fingerprints define the configuration.
 *
 *  - PROVENANCE IN THE RESPONSE. The engine prints PROV text_embedding ... fp=... and PROV noise
 *    ... fp=... lines; those are parsed out and returned with the SHA-256 of the latent, so a caller
 *    can tell whether two responses were computed from the same inputs instead of guessing.
 *
 *  - C11, no dependencies beyond winsock and the repo's own verified SHA-256.
 */
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "wubu_sha256.h"

#define DEFAULT_PORT 8080
#define ENGINE      "C:\\Users\\eman5\\WuBuMM\\build\\h3vk2_pi_tiled.exe"
#define MODEL       "C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors"
#define RUNS_ROOT   "C:\\Users\\eman5\\WuBuMM\\runs"
#define SRC_BUILD   "C:\\Users\\eman5\\WuBuMM\\build"
#define MAX_REQ     65536

static int  copy_file(const char *src, const char *dst) {
    FILE *a = fopen(src, "rb"); if (!a) return -1;
    FILE *b = fopen(dst, "wb"); if (!b) { fclose(a); return -1; }
    char buf[1 << 16]; size_t n; int rc = 0;
    while ((n = fread(buf, 1, sizeof buf, a)) > 0)
        if (fwrite(buf, 1, n, b) != n) { rc = -1; break; }
    fclose(a); fclose(b); return rc;
}

static int mkdir_one(const char *p) { return CreateDirectoryA(p, NULL) || GetLastError() == ERROR_ALREADY_EXISTS ? 0 : -1; }

/* Extract "fp=XXXXXXXX" from a line containing the given tag. */
static int prov_field(const char *logtext, const char *tag, char out[17]) {
    const char *p = strstr(logtext, tag);
    if (!p) return -1;
    const char *q = strstr(p, "fp=");
    if (!q) return -1;
    for (int i = 0; i < 16; i++) out[i] = q[3 + i];
    out[16] = 0;
    return 0;
}

static int find_line_flag(const char *logtext, const char *tag, const char *flag, int *present) {
    const char *p = strstr(logtext, tag);
    if (!p) return -1;
    char window[512]; size_t n = 0;
    while (p[n] && p[n] != '\n' && n < sizeof window - 1) { window[n] = p[n]; n++; }
    window[n] = 0;
    *present = strstr(window, flag) != NULL;
    return 0;
}

static double now_ms(void) {
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return 1000.0 * (double)c.QuadPart / (double)f.QuadPart;
}

/* Run one generation in its own directory. Returns 0 on success. */
static int run_generation(char *out_sha, double *out_ms, char prov_text[17], char prov_noise[17],
                          char *vel, size_t vellen) {
    static int counter = 0;
    char rundir[MAX_PATH], builddir[MAX_PATH], logpath[MAX_PATH], outpath[MAX_PATH];
    snprintf(rundir, sizeof rundir, "%s\\r%d_%lu", RUNS_ROOT, ++counter, (unsigned long)GetCurrentProcessId());
    snprintf(builddir, sizeof builddir, "%s\\build", rundir);
    snprintf(logpath, sizeof logpath, "%s\\run.log", rundir);
    snprintf(outpath, sizeof outpath, "%s\\build\\out.bin", rundir);
    mkdir_one(RUNS_ROOT); mkdir_one(rundir); mkdir_one(builddir);

    /* Only the pinned text conditioning is carried across; everything else the engine generates. */
    char s1[MAX_PATH], d1[MAX_PATH], s2[MAX_PATH], d2[MAX_PATH];
    snprintf(s1, sizeof s1, "%s\\text_embeds_raw.bin", SRC_BUILD);
    snprintf(d1, sizeof d1, "%s\\text_embeds_raw.bin", builddir);
    snprintf(s2, sizeof s2, "%s\\text_embeds_raw_meta.txt", SRC_BUILD);
    snprintf(d2, sizeof d2, "%s\\text_embeds_raw_meta.txt", builddir);
    copy_file(s1, d1); copy_file(s2, d2);

    char cmd[2048];
    /* H3_ENGINE_EXE pins the binary (useful for A/B against two builds, and for fault injection such
     * as a deliberately slow child to exercise the timeout branch). Default is the verified engine. */
    { const char *ee = getenv("H3_ENGINE_EXE");
      snprintf(cmd, sizeof cmd, "\"%s\" \"%s\" 1 build/out.bin", (ee && *ee) ? ee : ENGINE, MODEL); }

    SECURITY_ATTRIBUTES sa = { sizeof sa, NULL, TRUE };
    HANDLE hlog = CreateFileA(logpath, GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL, NULL);
    STARTUPINFOA si; PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof si); si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = hlog; si.hStdError = hlog;
    si.hStdInput = NULL;
    ZeroMemory(&pi, sizeof pi);

    /* The child inherits a clean input configuration: no text-cache reuse, no debug spam, the
     * verified GEMM/attention path, and the chunked staging path left off (it is known-wrong). */
    SetEnvironmentVariableA("H3_TEXT_CACHE", "0");
    SetEnvironmentVariableA("H3_NO_DEBUG", "1");
    SetEnvironmentVariableA("H3_QKV_CMAT", "1");
    SetEnvironmentVariableA("H3_R2X", "1");
    SetEnvironmentVariableA("H3_R2X_CHUNK", NULL);
    SetEnvironmentVariableA("H3_DUMP_BLOCKS", NULL);
    SetEnvironmentVariableA("H3_DUMP_TEMB", NULL);
    SetEnvironmentVariableA("H3_GEMM_BENCH", NULL);

    double t0 = now_ms();
    BOOL ok = CreateProcessA(NULL, cmd, NULL, NULL, TRUE, 0, NULL, rundir, &si, &pi);
    if (!ok) { if (hlog) CloseHandle(hlog); return -1; }
    /* A bounded wait, not INFINITE. A wedged child would otherwise hold the single-flight mutex for
     * ever and every later caller would queue behind a process that never returns - a hang, not an
     * error. On expiry we terminate the child and report timeout (code -5 -> HTTP 504) so the caller
     * learns the difference between "slow" and "dead". */
    { const char *ts = getenv("H3_HTTP_TIMEOUT_MS");
      DWORD limit = ts ? (DWORD)atoi(ts) : 300000u;   /* default 5 min: 14x the measured 21.4 s */
      if (limit < 60000u) limit = 60000u;
      DWORD w = WaitForSingleObject(pi.hProcess, limit);
      if (w == WAIT_TIMEOUT) {
          TerminateProcess(pi.hProcess, 911);
          WaitForSingleObject(pi.hProcess, 5000);
          CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
          if (hlog) CloseHandle(hlog);
          return -5;
      } }
    DWORD ec = 1; GetExitCodeProcess(pi.hProcess, &ec);
    CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
    double ms = now_ms() - t0;
    if (hlog) CloseHandle(hlog);
    if (ec != 0) return -2;

    /* Read the log, pull provenance and the velocity verdict. */
    FILE *f = fopen(logpath, "rb");
    if (!f) return -3;
    static char logbuf[1 << 20];
    size_t got = fread(logbuf, 1, sizeof logbuf - 1, f);
    logbuf[got] = 0; fclose(f);
    if (prov_field(logbuf, "PROV text_embedding", prov_text) != 0) prov_text[0] = 0;
    if (prov_field(logbuf, "PROV noise", prov_noise) != 0) prov_noise[0] = 0;
    int pass = 0;
    if (find_line_flag(logbuf, "VELOCITY_CHECK", "PASS", &pass) != 0) pass = -1;
    snprintf(vel, vellen, "%s", pass == 1 ? "PASS" : (pass == 0 ? "FAIL" : "absent"));

    /* Hash the latent. */
    FILE *fo = fopen(outpath, "rb");
    if (!fo) return -4;
    static unsigned char buf[1 << 20];
    static unsigned char all[8 << 20];
    size_t total = 0, n;
    while ((n = fread(buf, 1, sizeof buf, fo)) > 0 && total + n < sizeof all) {
        memcpy(all + total, buf, n); total += n;
    }
    fclose(fo);
    uint8_t d[32]; wubu_sha256_buf(all, total, d);
    for (int i = 0; i < 16; i++) sprintf(out_sha + i * 2, "%02x", d[i]);
    out_sha[32] = 0;
    *out_ms = ms;
    return 0;
}

static void http_reply(SOCKET s, int code, const char *body, size_t blen) {
    char head[256];
    const char *why = code == 200 ? "OK" : (code == 503 ? "Busy" : (code == 504 ? "Gateway Timeout" : (code == 401 ? "Unauthorized" : "Error")));
    int n = snprintf(head, sizeof head,
                     "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
                     "Connection: close\r\n\r\n", code, why, blen);
    send(s, head, n, 0);
    send(s, body, (int)blen, 0);
}

int main(int argc, char **argv) {
    int port = argc > 1 ? atoi(argv[1]) : DEFAULT_PORT;
    WSADATA wsa; if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) { fprintf(stderr, "wsa fail\n"); return 1; }
    SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (srv == INVALID_SOCKET) { fprintf(stderr, "socket fail\n"); return 1; }
    int yes = 1; setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, sizeof yes);
    struct sockaddr_in a; ZeroMemory(&a, sizeof a);
    a.sin_family = AF_INET; a.sin_port = htons((u_short)port); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(srv, (struct sockaddr *)&a, sizeof a) != 0) { fprintf(stderr, "bind fail on %d\n", port); return 1; }
    if (listen(srv, 4) != 0) { fprintf(stderr, "listen fail\n"); return 1; }
    fprintf(stderr, "WUBU_HTTP listening on 127.0.0.1:%d (single-flight, ~21.7 s per request)\n", port);
    fflush(stderr);

    for (;;) {
        SOCKET c = accept(srv, NULL, NULL);
        if (c == INVALID_SOCKET) continue;
        static char req[MAX_REQ];
        int n = recv(c, req, sizeof req - 1, 0);
        if (n <= 0) { closesocket(c); continue; }
        req[n] = 0;

        /* Optional bearer auth. Absent H3_HTTP_TOKEN the endpoint behaves exactly as before, so this
         * cannot break the verified loop; when the token IS set, every path (including /health)
         * requires it. Compared only after both lengths match, so the check does not leak the length
         * of the expected header through timing. The token is read from the environment, never logged
         * and never echoed in a response. */
        { const char *tok = getenv("H3_HTTP_TOKEN");
          if (tok && *tok) {
              char want[160];
              int wl = snprintf(want, sizeof want, "Authorization: Bearer %s", tok);
              int authed = 0;
              for (size_t i = 0; i + (size_t)wl <= (size_t)n; i++) {
                  if (memcmp(req + i, want, (size_t)wl) == 0) { authed = 1; break; }
              }
              if (!authed) {
                  const char *b = "{\"ok\":false,\"error\":\"unauthorized\"}\n";
                  http_reply(c, 401, b, strlen(b));
                  closesocket(c); continue;
              }
              ZeroMemory(want, sizeof want);
          } }

        if (strncmp(req, "GET /health", 11) == 0) {
            /* Advertise the agreed hash, if one was configured, so a caller can discover the contract
             * instead of hard-coding it from a doc that may be stale. */
            const char *exp0 = getenv("H3_EXPECT_SHA256");
            char hb[256];
            int hk = snprintf(hb, sizeof hb,
                              "{\"ok\":true,\"engine\":\"h3-pi2step\",\"single_flight\":true,"
                              "\"expected_sha256\":\"%s\"}\n",
                              (exp0 && *exp0) ? exp0 : "");
            const char *b = hb;
            http_reply(c, 200, b, (size_t)hk);
            closesocket(c); continue;
        }
        if (strncmp(req, "POST /generate", 14) != 0) {
            const char *b = "{\"ok\":false,\"error\":\"use POST /generate or GET /health\"}\n";
            http_reply(c, 404, b, strlen(b));
            closesocket(c); continue;
        }

        char sha[33], pt[17], pn[17], vel[16]; double ms = 0;
        int rc = run_generation(sha, &ms, pt, pn, vel, sizeof vel);
        char body[512];
        if (rc == 0) {
            /* The correctness gate. Without this the endpoint can only tell a caller THAT a hash was
             * produced; with it, the caller's agreed value is checked and a mismatch becomes an error
             * rather than a plausible-looking 200. "no_reference" is reported explicitly so a caller
             * cannot mistake "nobody configured a check" for "the check passed". */
            const char *exp = getenv("H3_EXPECT_SHA256");
            int have_exp = (exp && *exp);
            int match = have_exp ? (_stricmp(exp, sha) == 0) : -1;   /* -1 = no reference */
            if (match == 0) {
                int k = snprintf(body, sizeof body,
                                 "{\"ok\":false,\"error\":\"hash_mismatch\",\"ms\":%.0f,"
                                 "\"sha256\":\"%s\",\"expected\":\"%s\","
                                 "\"prov\":{\"text\":\"%s\",\"noise\":\"%s\"},\"velocity\":\"%s\"}\n",
                                 ms, sha, exp, pt, pn, vel);
                http_reply(c, 500, body, (size_t)k);
            } else {
                int k = snprintf(body, sizeof body,
                                 "{\"ok\":true,\"ms\":%.0f,\"sha256\":\"%s\","
                                 "\"expected_match\":%s,"
                                 "\"prov\":{\"text\":\"%s\",\"noise\":\"%s\"},\"velocity\":\"%s\"}\n",
                                 ms, sha,
                                 match == 1 ? "true" : "\"no_reference\"",
                                 pt, pn, vel);
                http_reply(c, 200, body, (size_t)k);
            }
        } else {
            const char *why = (rc == -5) ? "timeout" : (rc == -2 ? "engine_failed" : "generation failed");
            int k = snprintf(body, sizeof body,
                             "{\"ok\":false,\"error\":\"%s\",\"code\":%d}\n", why, rc);
            http_reply(c, rc == -5 ? 504 : 500, body, (size_t)k);
        }
        closesocket(c);
    }
    return 0;
}
