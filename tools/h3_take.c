/* h3_take.c -- one command: prompt -> mp4, native C11.
 *
 * This is the C11 replacement for tools/make_h3_take.py. Same four stages, same environment knobs,
 * same refusal to guess geometry:
 *
 *   1/4  text conditioning   (local encoder; ComfyUI path kept as an explicit opt-in A/B)
 *   2/4  1-step probe        (writes c_cos_sin.bin; the rope table depends on text_len)
 *   3/4  spec rotary         (rebuilds audio-row positions; stale base = silent parity loss)
 *   4/4  N-step sample, then decode + mux
 *
 * Why C and not Python: the orchestrator itself was never the slow part, but it sits between
 * everything that is, and it is the last piece of the take path that needs an interpreter, a venv
 * and a torch import to find out what geometry it is about to ask for. Geometry is arithmetic.
 *
 * Rules baked in, learned the hard way:
 *   - H3_NO_DEBUG=1 is set here, never left to a hand-typed command: the debug path downloads every
 *     buffer and is ~80x slower.
 *   - Output streams live to stdout AND the log. Silent minutes are indistinguishable from a hang.
 *   - A stage that fails stops the take with that stage's exit code.
 *   - Latent frames must be on comfy's 5k+2 lattice; audio rows are derived, never 6*LATENT_T.
 */
#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define REPO   "C:/Users/eman5/WuBuMM"
#define ENGINE "C:/Users/eman5/WuBuMM/build/h3vk2_pi_tiled.exe"
#define CKPT   "C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors"
#define PY     "C:/AI_NVMe/pi3/venv/Scripts/python.exe"

typedef struct {
    int t, h, w;
    int steps;
    const char *out;
    const char *log;
    const char *engine;
    const char *ckpt;
    const char *anchor;
    const char *decode_device;
    int skip_te, comfy_te, keep_latent, no_tiling;
    int have_seed;
    long seed;
    /* derived */
    int frames, audio_rows, patches;
} take_opts;

/* Latent grid -> (pixel frames, audio rows, video patches). Returns 0 on success.
 * The video latent count sits on comfy's temporal lattice (video_latent_t = ((frames-5)/17)*5+2),
 * so only 5k+2 latents exist. Everything downstream is derived here rather than hardcoded. */
static int take_geometry(int t, int h, int w, take_opts *o) {
    if (t < 2 || (t - 2) % 5) {
        fprintf(stderr, "LATENT_T=%d is not on the 5k+2 lattice (2,7,12,17,22,27,32,37,...)\n", t);
        return -1;
    }
    if ((h % 2) || (w % 2)) {
        fprintf(stderr, "latent %dx%d: both sides must be even (video patches are 2x2)\n", h, w);
        return -1;
    }
    o->frames     = 17 * ((t - 2) / 5) + 5;
    /* audio rows are 2 * round(frames/24*40), NOT 6*LATENT_T. round() is +0.5 truncation here
     * because frames is positive; keep the same rounding the reference uses. */
    o->audio_rows = 2 * (int)((double)o->frames / 24.0 * 40.0 + 0.5);
    o->patches    = t * (h / 2) * (w / 2);
    return 0;
}

static const char *g_log = NULL;   /* set from opts->log before the first stage */

/* setenv() is POSIX and is not declared by MinGW's headers without _POSIX_C_SOURCE. Keep one
 * wrapper so the tool builds on both without a feature-test macro guessing game. */
static void env_set(const char *k, const char *v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

static void setenv_int(const char *k, long v) {
    char buf[64];
    snprintf(buf, sizeof buf, "%ld", v);
    env_set(k, buf);
}

/* Run one stage, streaming its output to stdout and (optionally) the log.
 * Returns the stage's exit code. */
static int take_stage(const char *label, const char *cmd) {
    char line[4096];
    FILE *p, *log = NULL;
    int rc;

    printf("\n== %s\n", label);
    fflush(stdout);

    if (g_log) {
        log = fopen(g_log, "a");
        if (log) { fprintf(log, "\n== %s\n", label); fflush(log); }
    }

    /* Run the stage from a generated .bat instead of popen(cmd) directly. Windows shell quoting is a trap
     * here: a prompt containing an apostrophe ("a man's face") made the child fail with "The system cannot
     * find the path specified" before it ever started. A .bat has no quoting layer to get wrong, and it also
     * makes the exact command re-runnable by hand after a failure. */
    {
        static int stage_seq = 0;
        char bat[512];
        /* Windows-style separators: a .bat launched through cmd.exe with a forward-slash path is parsed as a
         * command called "build" with a switch, failing with "'build' is not recognized as an internal or
         * external command" before anything runs. The stage's own arguments keep MSYS paths; only the launcher
         * path needs backslashes. */
        snprintf(bat, sizeof bat, "build\\_take_stage_%d.bat", stage_seq++);
        FILE *bf = fopen(bat, "w");
        if (bf) {
            fputs("@echo off", bf); fputc(10, bf);
            fputs(cmd, bf);          fputc(10, bf);
            fclose(bf);
        }
        char run[600];
        snprintf(run, sizeof run, "cmd /c \"%s\"", bat);
        p = popen(run, "r");
    }
    if (!p) {
        fprintf(stderr, "h3_take: cannot start stage '%s'\n", label);
        if (log) fclose(log);
        return -1;
    }
    while (fgets(line, sizeof line, p)) {
        fputs(line, stdout);
        if (log) { fputs(line, log); }
    }
    rc = pclose(p);
    fflush(stdout);
    if (log) {
        fprintf(log, "== rc=%d\n", rc);
        fclose(log);
    }
    if (rc != 0) {
        printf("   FAILED rc=%d\n", rc);
        fflush(stdout);
    }
    return rc;
}

static void usage(void) {
    fprintf(stderr,
        "usage: h3_take \"prompt\" [--steps N] [--out PATH] [--t T] [--h H] [--w W]\n"
        "               [--seed N] [--engine PATH] [--ckpt PATH] [--log PATH]\n"
        "               [--anchor FILE] [--decode-device cpu|cuda]\n"
        "               [--skip-te] [--comfy-te] [--keep-latent] [--no-tiling]\n");
}

int main(int argc, char **argv) {
    take_opts o;
    const char *prompt = NULL;
    char cmd[2048];
    int i, rc;

    memset(&o, 0, sizeof o);
    o.steps = 2;
    o.out = "build/take";
    o.engine = ENGINE;
    o.ckpt = CKPT;
    o.decode_device = "cuda";
    o.t = 7; o.h = 16; o.w = 28;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        /* every option below that takes a value requires one: a missing value used to be read as
         * the next flag and produced a take at the wrong geometry without complaining */
        #define NEEDVAL() do { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a); return 2; } } while (0)
        if      (!strcmp(a, "--steps"))   { NEEDVAL(); o.steps = atoi(argv[++i]); }
        else if (!strcmp(a, "--out"))     { NEEDVAL(); o.out = argv[++i]; }
        else if (!strcmp(a, "--t"))       { NEEDVAL(); o.t = atoi(argv[++i]); }
        else if (!strcmp(a, "--h"))       { NEEDVAL(); o.h = atoi(argv[++i]); }
        else if (!strcmp(a, "--w"))       { NEEDVAL(); o.w = atoi(argv[++i]); }
        else if (!strcmp(a, "--seed"))    { NEEDVAL(); o.seed = atol(argv[++i]); o.have_seed = 1; }
        else if (!strcmp(a, "--engine"))  { NEEDVAL(); o.engine = argv[++i]; }
        else if (!strcmp(a, "--ckpt"))    { NEEDVAL(); o.ckpt = argv[++i]; }
        else if (!strcmp(a, "--log"))     { NEEDVAL(); o.log = argv[++i]; }
        else if (!strcmp(a, "--anchor"))  { NEEDVAL(); o.anchor = argv[++i]; }
        else if (!strcmp(a, "--decode-device")) { NEEDVAL(); o.decode_device = argv[++i]; }
        else if (!strcmp(a, "--skip-te"))     o.skip_te = 1;
        else if (!strcmp(a, "--comfy-te"))    o.comfy_te = 1;
        else if (!strcmp(a, "--keep-latent")) o.keep_latent = 1;
        else if (!strcmp(a, "--no-tiling"))   o.no_tiling = 1;
        else if (!strcmp(a, "--help") || !strcmp(a, "-h")) { usage(); return 0; }
        else if (a[0] == '-') { fprintf(stderr, "unknown option %s\n", a); usage(); return 2; }
        else if (!prompt) prompt = a;
        else { fprintf(stderr, "unexpected argument %s\n", a); return 2; }
        #undef NEEDVAL
    }
    if (!prompt) { usage(); return 2; }
    if (strcmp(o.decode_device, "cpu") && strcmp(o.decode_device, "cuda")) {
        fprintf(stderr, "--decode-device must be cpu or cuda\n");
        return 2;
    }
    if (take_geometry(o.t, o.h, o.w, &o) != 0) return 2;

    /* Geometry is COMPILE-TIME in the engine: h3vk2_safetensors_v2.c has #define LATENT_T 7 / LATENT_H 16 / LATENT_W 28,
     * NUM_PATCHES falls out of them (784), and the header enforces LATENT_T = 5k+2 with even H and W. So --t/--h/--w
     * cannot change the engine's token count; they only change what the downstream stages EXPECT, and the mismatch
     * surfaces three stages later as "table too short" (875 - 74 - 1260 = -459) which blames the wrong component.
     * Refuse here and name the real remedy instead. */
    if (o.t != 7 || o.h != 16 || o.w != 28) {
        /* The defaults above are what the stock binary was compiled for. A geometry variant (build_tiled.bat 7 48 84
         * _768 -> h3vk2_pi_tiled_768.exe at 1344x768) is legitimate, so accept it when the caller DECLARES the
         * binary's geometry. That keeps one source of truth and still refuses a silent mismatch. */
        const char *et = getenv("H3_ENGINE_LATENT_T");
        const char *eh = getenv("H3_ENGINE_LATENT_H");
        const char *ew = getenv("H3_ENGINE_LATENT_W");
        int declared = et && eh && ew && atoi(et) == o.t && atoi(eh) == o.h && atoi(ew) == o.w;
        if (!declared) {
            fprintf(stderr,
                    "h3_take: --t %d --h %d --w %d is not the geometry the stock engine was compiled for (7/16/28).\n"
                    "  Geometry is build-time in the engine, so a variant needs a rebuilt binary:\n"
                    "    build_tiled.bat %d %d %d _%dp     (LATENT_T must be 5k+2, H and W even)\n"
                    "  then declare it so the stages agree with the binary:\n"
                    "    H3_ENGINE_LATENT_T=%d H3_ENGINE_LATENT_H=%d H3_ENGINE_LATENT_W=%d h3_take ... --t %d --h %d --w %d\n",
                    o.t, o.h, o.w, o.t, o.h, o.w, o.h, o.t, o.h, o.w, o.t, o.h, o.w);
            return 2;
        }
        fprintf(stderr, "h3_take: geometry %dx%dx%d matches the declared engine geometry\n", o.t, o.h, o.w);
    }

    printf("GEOMETRY %dx%dx%d -> %dx%d px, %d frames, %d audio rows, %d video patches\n",
           o.t, o.h, o.w, o.w * 16, o.h * 16, o.frames, o.audio_rows, o.patches);
    fflush(stdout);

    g_log = o.log;
    /* Debug is OFF by default because the debug path downloads tens of megabytes per block. H3_FORCE_DEBUG=1 opts
     * back in for one instrumented run. Without this, every diagnostic that lives in the engine's do_debug branch
     * (BLOCK0 INPUT, c_block_input_full.bin, c_block0_output.bin) is unreachable from this driver, which is why
     * those files were never produced by any take -- the oracle had nothing to compare against. */
    if (!getenv("H3_FORCE_DEBUG")) env_set("H3_NO_DEBUG", "1");
    char audio_path[1024];
    snprintf(audio_path, sizeof audio_path, "%s_audio.bin", o.out);
    setenv_int("H3_AUDIO_ROWS", o.audio_rows);
    /* The audio latent is a PER-RUN artefact. It used to live at one fixed path, so a concurrent
     * run with the audio stream disabled could overwrite it with NUM_PATCHES rows of video data
     * between the sample stage and the decode stage -- the take then decoded 9.80 s of video tensor
     * as audio against a 0.917 s clip, which is heard as rain. Name it after the output, hand the
     * same path to the engine and to the decoder, and tell the decoder how many rows to expect. */
    setenv("H3_AUDIO_LATENT_OUT", audio_path, 1);
    setenv_int("AUDIO_EXPECT_ROWS", o.audio_rows);
    /* Geometry must be exported BEFORE the stages run: stage 2 (the 1-step probe) is what WRITES build/c_cos_sin.bin,
     * and its token count is text + audio + video patches. Setting H3_VIDEO_PATCHES after the probe made the table
     * always use the 784-patch default, which was correct only at the 16x28 default geometry -- any --h/--w produced
     * a table the spec-rope stage then rejected with a negative text_len. */
    setenv_int("H3_VIDEO_PATCHES", o.patches);
    setenv_int("H3_LATENT_H", o.h);
    setenv_int("H3_LATENT_W", o.w);
    if (o.have_seed) setenv_int("H3_SEED", o.seed);
    if (o.anchor) env_set("H3_ANCHOR", o.anchor);

    if (!o.skip_te) {
        /* A structured H3 prompt is three newline-separated fields (integrated_multimodal_description /
         * overall_soundscape / non_diegetic_music). system() on Windows hands the string to cmd.exe,
         * which treats a newline as a command separator: measured rc=1 with only the first line
         * encoded, silently, because the encoder still wrote a file. The prompt travels in a file. */
        FILE *pf = fopen("build/_prompt.txt", "wb");
        if (!pf) {
            fprintf(stderr, "h3_take: cannot write build/_prompt.txt\n");
            return 1;
        }
        fwrite(prompt, 1, strlen(prompt), pf);
        fclose(pf);
        if (o.comfy_te) {
            /* Opt-in only: the ComfyUI text stack disagreed with the reference at cos 0.0009,
             * the local encoder is at cos 0.999988044. Kept for A/B work, never the default. */
            snprintf(cmd, sizeof cmd, "\"%s\" \"tools/h3_te_server.py\" \"%s\"", PY, prompt);
            rc = take_stage("1/4 text conditioning (ComfyUI)", cmd);
        } else {
            snprintf(cmd, sizeof cmd,
                     "\"%s\" \"tools/h3_encode_text.py\" --prompt-file \"build/_prompt.txt\" "
                     "--out \"build/text_embeds_raw.bin\"", PY);
            rc = take_stage("1/4 text conditioning (local, cos 0.999988044 vs reference)", cmd);
        }
        if (rc != 0) return rc;
    }

    snprintf(cmd, sizeof cmd, "\"%s\" \"%s\" 1 \"build/out_probe_auto.bin\"", o.engine, o.ckpt);
    if ((rc = take_stage("2/4 1-step probe (writes c_cos_sin.bin; rope depends on text_len)", cmd)) != 0)
        return rc;

    /* Geometry was exported before the stages (see the block after H3_AUDIO_ROWS); it must not be re-set here. */
    snprintf(cmd, sizeof cmd, "\"%s\" \"tools/build_spec_rope.py\"", PY);
    if ((rc = take_stage("3/4 spec rotary for the audio rows", cmd)) != 0) return rc;

    env_set("H3_SPEC_ROPE", "1");
    snprintf(cmd, sizeof cmd, "\"%s\" \"%s\" %d \"build/out_auto.bin\"", o.engine, o.ckpt, o.steps);
    if ((rc = take_stage("4/4 sample", cmd)) != 0) return rc;

    if (o.keep_latent) {
        char cp[1024];
        snprintf(cp, sizeof cp, "copy /Y \"build\\out_auto.bin\" \"%s_latent.bin\" >nul", o.out);
        if (system(cp) != 0) fprintf(stderr, "h3_take: could not copy the latent\n");
    }

    snprintf(cmd, sizeof cmd,
             "\"%s\" \"tools/make_take.py\" \"build/out_auto.bin\" --audio \"%s\" "
             "--fps 24 --out \"%s\" --h %d --w %d --device %s%s",
             PY, audio_path, o.out, o.h, o.w, o.decode_device, o.no_tiling ? " --no-tiling" : "");
    if ((rc = take_stage("decode + mux", cmd)) != 0) return rc;

    printf("\nwrote %s.mp4\n", o.out);
    return 0;
}
