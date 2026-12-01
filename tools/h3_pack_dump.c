/* h3_pack_dump — print the C packer's layout so the reference can be diffed against it.
 *
 * usage: h3_pack_dump N_TEXT FRAMES LATENT_H LATENT_W PATCH_T PATCH_H PATCH_W AUDIO_LAT CHANNELS
 *                     AUDIO_TAG VIDEO_TAG ANCHORS [TAGS]
 *   ANCHORS: "none" | comma list of first,last (e.g. "first,last")
 *   TAGS:    optional comma list of per-text-row tags (default: all 1)
 *
 * Output (stdout, one item per line, %.17g so the double round-trips exactly):
 *   META seq n_video n_audio n_text n_cond n_cond_audio
 *   POS  t h w tag        (seq lines, in packed order)
 *   VIDEO i ... / AUDIO i ... / TEXT i ...
 */
#include "../src/wubumm_h3_pack.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_int_list(const char *spec, int *out, int max)
{
    if (!spec || !*spec || strcmp(spec, "none") == 0) return 0;
    int n = 0;
    const char *p = spec;
    while (*p && n < max) {
        out[n++] = (int)strtol(p, (char **)&p, 10);
        if (*p == ',') p++;
        else break;
    }
    return n;
}

int main(int argc, char **argv)
{
    if (argc < 13) {
        fprintf(stderr, "usage: %s N_TEXT FRAMES LH LW PT PH PW AUDIO_LAT CHANNELS ATAG VTAG ANCHORS [TAGS]\n", argv[0]);
        return 2;
    }

    wubumm_h3_pack_inputs in;
    memset(&in, 0, sizeof(in));
    in.num_text_tokens = atoi(argv[1]);
    in.num_latent_frames = atoi(argv[2]);
    in.latent_height = atoi(argv[3]);
    in.latent_width = atoi(argv[4]);
    in.patch_t = atoi(argv[5]);
    in.patch_h = atoi(argv[6]);
    in.patch_w = atoi(argv[7]);
    in.num_audio_latents = atoi(argv[8]);
    in.audio_channels = atoi(argv[9]);
    in.audio_tag = atoi(argv[10]);
    in.video_tag = atoi(argv[11]);

    const char *anchors[2] = {NULL, NULL};
    int n_anchor = 0;
    if (argc >= 13 && strcmp(argv[12], "none") != 0) {
        static char buf[64];
        snprintf(buf, sizeof(buf), "%s", argv[12]);
        char *tok = strtok(buf, ",");
        while (tok && n_anchor < 2) {
            anchors[n_anchor++] = tok;
            tok = strtok(NULL, ",");
        }
    }
    in.num_keyframes = n_anchor;
    in.keyframe_anchors = n_anchor ? anchors : NULL;

    unsigned char *tags = NULL;
    if (argc >= 14 && in.num_text_tokens > 0) {
        tags = (unsigned char *)calloc((size_t)in.num_text_tokens, 1);
        int *tmp = (int *)calloc((size_t)in.num_text_tokens, sizeof(int));
        if (!tags || !tmp) return 3;
        int n = parse_int_list(argv[13], tmp, in.num_text_tokens);
        for (int i = 0; i < in.num_text_tokens; i++) tags[i] = (unsigned char)(i < n ? tmp[i] : 1);
        free(tmp);
        in.text_token_tags = tags;
    }

    wubumm_h3_pack_outputs out;
    if (wubumm_h3_pack_build(&in, &out) != 0) {
        fprintf(stderr, "pack build failed\n");
        free(tags);
        return 1;
    }

    printf("META %d %d %d %d %d %d\n", out.seq_len, out.n_video, out.n_audio, out.n_text,
           out.num_condition_rows, out.num_condition_audio_rows);
    for (int i = 0; i < out.seq_len; i++)
        printf("POS %.17g %.17g %.17g %d\n", out.position_ids[i * 3 + 0], out.position_ids[i * 3 + 1],
               out.position_ids[i * 3 + 2], out.token_tags[i]);
    printf("VIDEO");
    for (int i = 0; i < out.n_video; i++) printf(" %d", out.video_indices[i]);
    printf("\nAUDIO");
    for (int i = 0; i < out.n_audio; i++) printf(" %d", out.audio_indices[i]);
    printf("\nTEXT");
    for (int i = 0; i < out.n_text; i++) printf(" %d", out.text_indices[i]);
    printf("\n");

    wubumm_h3_pack_free(&out);
    free(tags);
    return 0;
}
