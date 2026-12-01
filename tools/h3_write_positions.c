/* h3_write_positions — emit the packed layout's float64 (t,h,w) rows as `positions.txt`.
 *
 * This is the missing link between the two halves of the engine's rotary path:
 *   - src/wubumm_h3_pack_gen.c computes the layout (reference blocks, keyframe rows, text length
 *     offset, 5/3 pixel-frame clock) but had no runtime consumer;
 *   - src/wubumm_h3_engine.c now builds its 96-wide rotary tables from `<weights_dir>/positions.txt`
 *     when that file exists (see src/wubumm_h3_rope.h).
 *
 * usage:
 *   h3_write_positions OUT.txt --text N --latent-t T --latent-h H --latent-w W
 *                       [--patch pt ph pw] [--audio-t A] [--tag-audio A] [--tag-video V]
 *                       [--ref image:lh:lw | audio:at | video:lt:lh:lw | video_audio:lt:lh:lw:at]...
 *                       [--keyframe frame[:latent_t[:audio_lat]]]...
 *
 * prints "rows=<seq_len> segments=<n>" and a segment map on stdout, so a take can be checked
 * against the engine's token count before a run.
 *
 * Build: cc -std=c11 -O2 -Isrc tools/h3_write_positions.c src/wubumm_h3_pack_gen.c \
 *            src/wubumm_h3_pack.c -lm -o build/h3_write_positions.exe
 */
#include "wubumm_h3_pack_gen.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* segment kinds are ints in wubumm_h3_pack_gen.h; names come from the builder's emit order */
static const char *seg_name(int kind)
{
    switch (kind) {
    case 0: return "text";
    case 1: return "cond";
    case 2: return "cond_audio";
    case 3: return "ref_img";
    case 4: return "ref_audio";
    case 5: return "audio";
    case 6: return "video";
    default: return "?";
    }
}

static int parse_ref(const char *s, wubumm_h3_ref *r)
{
    memset(r, 0, sizeof(*r));
    if (!strncmp(s, "image:", 6)) {
        r->kind = H3_REF_IMAGE;
        return sscanf(s + 6, "%d:%d", &r->latent_h, &r->latent_w) == 2 ? 0 : -1;
    }
    if (!strncmp(s, "audio:", 6)) {
        r->kind = H3_REF_AUDIO;
        return sscanf(s + 6, "%d", &r->ref_audio_t) == 1 ? 0 : -1;
    }
    if (!strncmp(s, "video_audio:", 12)) {
        r->kind = H3_REF_VIDEO_AUDIO;
        return sscanf(s + 12, "%d:%d:%d:%d", &r->latent_t, &r->latent_h, &r->latent_w,
                      &r->ref_audio_t) == 4 ? 0 : -1;
    }
    if (!strncmp(s, "video:", 6)) {
        r->kind = H3_REF_VIDEO;
        return sscanf(s + 6, "%d:%d:%d", &r->latent_t, &r->latent_h, &r->latent_w) == 3 ? 0 : -1;
    }
    return -1;
}

static int parse_keyframe(const char *s, wubumm_h3_keyframe *k)
{
    memset(k, 0, sizeof(*k));
    int n = sscanf(s, "%lf:%d:%d", &k->frame_index, &k->latent_t, &k->audio_lat);
    if (n < 1) return -1;
    if (n == 1) { k->latent_t = 1; k->audio_lat = 0; }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s OUT.txt --text N --latent-t T --latent-h H --latent-w W "
                        "[--patch pt ph pw] [--audio-t A] [--ref ...]... [--keyframe ...]...\n", argv[0]);
        return 2;
    }
    const char *outpath = argv[1];

    wubumm_h3_gen_inputs in;
    memset(&in, 0, sizeof in);
    in.patch_t = 1;
    in.patch_h = 2;
    in.patch_w = 2;
    in.audio_tag = 0;
    in.video_tag = 1;

    wubumm_h3_ref refs[32];
    wubumm_h3_keyframe kfs[32];
    unsigned char text_tags[8192];

    int nrefs = 0, nkfs = 0;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        #define NEXT() ((i + 1 < argc) ? argv[++i] : NULL)
        if (!strcmp(a, "--text")) { const char *v = NEXT(); if (!v) return 2; in.num_text = atoi(v); }
        else if (!strcmp(a, "--latent-t")) { const char *v = NEXT(); if (!v) return 2; in.latent_t = atoi(v); }
        else if (!strcmp(a, "--latent-h")) { const char *v = NEXT(); if (!v) return 2; in.latent_h = atoi(v); }
        else if (!strcmp(a, "--latent-w")) { const char *v = NEXT(); if (!v) return 2; in.latent_w = atoi(v); }
        else if (!strcmp(a, "--audio-t")) { const char *v = NEXT(); if (!v) return 2; in.audio_t = atoi(v); }
        else if (!strcmp(a, "--tag-audio")) { const char *v = NEXT(); if (!v) return 2; in.audio_tag = atoi(v); }
        else if (!strcmp(a, "--tag-video")) { const char *v = NEXT(); if (!v) return 2; in.video_tag = atoi(v); }
        else if (!strcmp(a, "--patch")) {
            const char *v = NEXT(); if (!v) return 2;
            if (sscanf(v, "%d:%d:%d", &in.patch_t, &in.patch_h, &in.patch_w) != 3) {
                fprintf(stderr, "bad --patch (want pt:ph:pw)\n");
                return 2;
            }
        } else if (!strcmp(a, "--ref")) {
            const char *v = NEXT(); if (!v) return 2;
            if (nrefs >= 32 || parse_ref(v, &refs[nrefs]) != 0) {
                fprintf(stderr, "bad --ref '%s'\n", v);
                return 2;
            }
            nrefs++;
        } else if (!strcmp(a, "--keyframe")) {
            const char *v = NEXT(); if (!v) return 2;
            if (nkfs >= 32 || parse_keyframe(v, &kfs[nkfs]) != 0) {
                fprintf(stderr, "bad --keyframe '%s'\n", v);
                return 2;
            }
            nkfs++;
        } else {
            fprintf(stderr, "unknown argument '%s'\n", a);
            return 2;
        }
        #undef NEXT
    }

    if (in.num_text <= 0 || in.latent_t <= 0 || in.latent_h <= 0 || in.latent_w <= 0) {
        fprintf(stderr, "need --text and --latent-t/-h/-w all > 0\n");
        return 2;
    }
    if (in.num_text > (int)sizeof text_tags) {
        fprintf(stderr, "--text %d exceeds the tag buffer\n", in.num_text);
        return 2;
    }
    memset(text_tags, 0, sizeof text_tags);

    in.text_token_tags = text_tags;
    in.refs = refs;
    in.num_refs = nrefs;
    in.keyframes = kfs;
    in.num_keyframes = nkfs;

    wubumm_h3_gen_outputs out;
    memset(&out, 0, sizeof out);
    if (wubumm_h3_gen_build(&in, &out) != 0) {
        fprintf(stderr, "layout build failed\n");
        return 1;
    }

    FILE *f = fopen(outpath, "w");
    if (!f) {
        perror(outpath);
        wubumm_h3_gen_free(&out);
        return 2;
    }
    fprintf(f, "# H3 packed layout positions: one \"<t> <h> <w>\" per row, float64\n");
    fprintf(f, "# text=%d latent=%dx%dx%d audio_t=%d refs=%d keyframes=%d seq=%d\n",
            in.num_text, in.latent_t, in.latent_h, in.latent_w, in.audio_t, nrefs, nkfs, out.seq_len);
    for (int s = 0; s < out.n_segments; s++)
        fprintf(f, "# segment %d %-10s rows [%d, %d)\n", s, seg_name(out.segments[s].kind),
                out.segments[s].start, out.segments[s].stop);
    for (int i = 0; i < out.seq_len; i++)
        fprintf(f, "%.17g %.17g %.17g\n", out.position_ids[i * 3], out.position_ids[i * 3 + 1],
                out.position_ids[i * 3 + 2]);
    fclose(f);

    printf("rows=%d segments=%d\n", out.seq_len, out.n_segments);
    for (int s = 0; s < out.n_segments; s++)
        printf("  %-10s [%d, %d) n=%d\n", seg_name(out.segments[s].kind), out.segments[s].start,
               out.segments[s].stop, out.segments[s].stop - out.segments[s].start);
    wubumm_h3_gen_free(&out);
    return 0;
}
