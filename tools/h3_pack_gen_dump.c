/* h3_pack_gen_dump — print the general packed layout from a spec file, one item per line.
 *
 * spec (order-independent, '#' comments):
 *   text <n>
 *   target <latent_t> <latent_h> <latent_w>
 *   patch <pt> <ph> <pw>
 *   audio <audio_t>
 *   tags <comma tags>                       (optional; default all 1)
 *   keyframe <frame_index> <latent_t> <audio_lat>
 *   ref image <latent_h> <latent_w>
 *   ref audio <ref_audio_t>
 *   ref video <latent_t> <latent_h> <latent_w> <ref_audio_t>
 *
 * usage: h3_pack_gen_dump SPEC.txt
 */
#include "../src/wubumm_h3_pack_gen.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s SPEC.txt\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "r");
    if (!f) {
        perror("spec");
        return 2;
    }

    wubumm_h3_gen_inputs in;
    memset(&in, 0, sizeof(in));
    in.patch_t = 1;
    in.patch_h = 2;
    in.patch_w = 2;
    in.audio_tag = 1;
    in.video_tag = 0;

    wubumm_h3_keyframe kfs[16];
    wubumm_h3_ref refs[16];
    int n_kf = 0, n_ref = 0;
    unsigned char tagbuf[8192];
    int n_tags = 0;
    char line[512];

    while (fgets(line, sizeof(line), f)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\r' || !*p) continue;
        if (!strncmp(p, "text ", 5)) {
            in.num_text = atoi(p + 5);
        } else if (!strncmp(p, "target ", 7)) {
            sscanf(p + 7, "%d %d %d", &in.latent_t, &in.latent_h, &in.latent_w);
        } else if (!strncmp(p, "patch ", 6)) {
            sscanf(p + 6, "%d %d %d", &in.patch_t, &in.patch_h, &in.patch_w);
        } else if (!strncmp(p, "audio ", 6)) {
            in.audio_t = atoi(p + 6);
        } else if (!strncmp(p, "tags ", 5)) {
            char *q = p + 5;
            while (*q && n_tags < (int)sizeof(tagbuf)) {
                tagbuf[n_tags++] = (unsigned char)atoi(q);
                while (*q && *q != ',') q++;
                if (*q == ',') q++;
            }
        } else if (!strncmp(p, "keyframe ", 9)) {
            if (n_kf < 16) {
                double fi = 0;
                int lt = 0, al = 0;
                sscanf(p + 9, "%lf %d %d", &fi, &lt, &al);
                kfs[n_kf].frame_index = fi;
                kfs[n_kf].latent_t = lt;
                kfs[n_kf].audio_lat = al;
                n_kf++;
            }
        } else if (!strncmp(p, "ref ", 4)) {
            if (n_ref < 16) {
                wubumm_h3_ref *r = &refs[n_ref];
                memset(r, 0, sizeof(*r));
                if (!strncmp(p + 4, "image ", 6)) {
                    r->kind = H3_REF_IMAGE;
                    sscanf(p + 10, "%d %d", &r->latent_h, &r->latent_w);
                    n_ref++;
                } else if (!strncmp(p + 4, "audio ", 6)) {
                    r->kind = H3_REF_AUDIO;
                    r->ref_audio_t = atoi(p + 10);
                    n_ref++;
                } else if (!strncmp(p + 4, "video ", 6)) {
                    r->kind = H3_REF_VIDEO;
                    sscanf(p + 10, "%d %d %d %d", &r->latent_t, &r->latent_h, &r->latent_w,
                           &r->ref_audio_t);
                    if (r->ref_audio_t > 0) r->kind = H3_REF_VIDEO_AUDIO;
                    n_ref++;
                }
            }
        }
    }
    fclose(f);

    in.num_keyframes = n_kf;
    in.keyframes = n_kf ? kfs : NULL;
    in.num_refs = n_ref;
    in.refs = n_ref ? refs : NULL;
    if (n_tags > 0 && in.num_text > 0) {
        in.text_token_tags = tagbuf;
    }

    wubumm_h3_gen_outputs out;
    if (wubumm_h3_gen_build(&in, &out) != 0) {
        fprintf(stderr, "gen build failed\n");
        return 1;
    }

    printf("META %d %d %d %d\n", out.seq_len, out.n_img, out.n_audio_rows, out.n_segments);
    for (int i = 0; i < out.seq_len; i++)
        printf("POS %.17g %.17g %.17g %d\n", out.position_ids[i * 3 + 0], out.position_ids[i * 3 + 1],
               out.position_ids[i * 3 + 2], out.token_tags[i]);
    printf("IMG");
    for (int i = 0; i < out.n_img; i++) printf(" %d:%d", out.img_pos[i], out.img_update[i]);
    printf("\nAUD");
    for (int i = 0; i < out.n_audio_rows; i++)
        printf(" %d:%d", out.audio_pos[i], out.audio_update[i]);
    printf("\n");
    for (int i = 0; i < out.n_segments; i++)
        printf("SEG %s %d %d\n", seg_name(out.segments[i].kind), out.segments[i].start,
               out.segments[i].stop);

    wubumm_h3_gen_free(&out);
    return 0;
}
