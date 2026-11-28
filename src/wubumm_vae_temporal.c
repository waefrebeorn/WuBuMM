/*
 * wubumm_vae_temporal.c — H3 VAE temporal chunk plan, ported 1:1 from the reference.
 *
 * The H3 VAE is a CHUNKED decoder and this file owns that spec in C11. Ported from
 * ComfyUI's comfy/ldm/minimax/vae.py (MiniMaxH3VAE, class attributes at the top of the
 * class and the _decode_temporal_* / decode_temporal methods), with the parameter names
 * kept identical so the two can be read side by side:
 *
 *     clip_length      = 17      vae_ratio_t      = 4   (prod(time_down))
 *     token_drop       = 3       tokens_chunk_size = ceil(17/4) = 5
 *     frame_pre_padding = (-17) % 4 = 3
 *     token_overlap    = (-3) % 5 = 2
 *     frame_overlap    = max(2*4 - 3, 0) = 5
 *
 * For T=7 this yields ONE chunk and TWO splits, and the correct output is 22 frames:
 *     raw[3:20]  (17 frames)  ++  raw[23:28]  (5 frames)
 * whereas a naive T->4T expansion emits 28 frames in order and scatters temporal slices
 * across the image (the vertical striations documented in tools/comfy_vae_decode.py).
 *
 * Why this is a separate module: the plan is pure integer arithmetic that can be gated
 * exhaustively against the Python reference for every T, without loading a 5.2 GB
 * checkpoint. The frame-space consumer only has to honour the segments.
 *
 * C11, no allocation, no dependencies beyond stdint.
 */

#include "wubumm_vae_temporal.h"

#define H3V_CLIP_LENGTH      17
#define H3V_TOKEN_DROP        3
#define H3V_VAE_RATIO_T       4
#define H3V_TOKENS_CHUNK_SIZE 5   /* ceil(17/4) */
#define H3V_TOKEN_OVERLAP     2   /* (-3) % 5   */
/* #define H3V_FRAME_PRE_PADDING 3  (-17) % 4 -- see wubumm_vae_temporal.h */
#define H3V_FRAME_OVERLAP     5   /* max(2*4 - 3, 0) */
#define H3V_CHUNK_DEC        20   /* tokens_chunk_size * vae_ratio_t */
#define H3V_SPLIT_COUNT       2   /* (token_drop > 0) + 1 */

/* Python: (-a) % b for positive b, i.e. a non-negative result. C's % can be negative. */
static int h3v_mod(int a, int b) {
    int r = a % b;
    return r < 0 ? r + b : r;
}

int h3v_temporal_chunks(int t_latent, int *pad_tokens, int *num_chunks) {
    if (t_latent <= 0) return -1;
    int pseudo = t_latent + H3V_TOKEN_DROP;
    int pad = h3v_mod(-pseudo, H3V_TOKENS_CHUNK_SIZE);
    pseudo += pad;
    int nch = pseudo / H3V_TOKENS_CHUNK_SIZE - (H3V_TOKEN_DROP > 0 ? 1 : 0);
    if (nch < 1) {
        /* too few tokens for one chunk: pad one extra chunk */
        pad += H3V_TOKENS_CHUNK_SIZE;
        nch += 1;
    }
    if (pad_tokens) *pad_tokens = pad;
    if (num_chunks) *num_chunks = nch;
    return 0;
}

int h3v_temporal_plan(int t_latent, h3v_seg_t *segs, int max_seg) {
    int pad = 0, nch = 0;
    if (h3v_temporal_chunks(t_latent, &pad, &nch) != 0) return -1;

    const int z_len = t_latent + pad;      /* the padded token length the reference decodes */
    int n = 0;

    for (int i = 0; i < nch; i++) {
        int t_start = i * H3V_TOKENS_CHUNK_SIZE;
        int t_end   = t_start + H3V_TOKENS_CHUNK_SIZE + H3V_TOKEN_OVERLAP;

        /* Python: clip_token_len = max(0, min(t_end, z_len) - min(t_start, z_len)) */
        int a0 = t_start < z_len ? t_start : z_len;
        int a1 = t_end   < z_len ? t_end   : z_len;
        int clip_token_len = a1 - a0;
        if (clip_token_len < 0) clip_token_len = 0;
        const int clip_frame_len = clip_token_len * H3V_VAE_RATIO_T;

        for (int j = 0; j < H3V_SPLIT_COUNT; j++) {
            int f_start = j * H3V_CHUNK_DEC;
            int f_end   = f_start + H3V_CHUNK_DEC;
            if (f_end > clip_frame_len) f_end = clip_frame_len;

            /* drop the first frame_pre_padding frames of EVERY split */
            int s0 = f_start + H3V_FRAME_PRE_PADDING;
            int s1 = f_end;
            if (s0 > s1) s0 = s1;

            /* A split>0 part is only HELD (to be blended into the next chunk's head); it becomes
             * output frames only when it belongs to the LAST chunk, where the reference writes
             * the held overlap out. Counting held parts as output overstates every extra chunk
             * by frame_overlap, which is exactly the 5-per-chunk error the gate caught. */
            const int is_overlap = (j > 0) && (i < nch - 1);
            /* An empty segment is still reported by the reference (it contributes 0 frames),
             * but we skip it so the consumer never sees a zero-length range. */
            if (s1 - s0 <= 0) continue;

            if (n < max_seg) {
                segs[n].chunk       = i;
                segs[n].split       = j;
                segs[n].raw_f0      = s0;                 /* inclusive, in this chunk's raw frames */
                segs[n].raw_f1      = s1;                 /* exclusive */
                segs[n].is_overlap  = is_overlap;
                /* frames of this segment that blend with the previously held overlap */
                segs[n].blend_frames = 0;
                if (!is_overlap && i > 0) {
                    int bf = H3V_FRAME_OVERLAP;
                    if (bf > s1 - s0) bf = s1 - s0;
                    segs[n].blend_frames = bf;
                }
            }
            n++;
        }
    }
    return n;   /* total segment count (may exceed max_seg; segs then holds the first max_seg) */
}


/* Reference _decode_temporal_pad_frames(): the padded tail tokens are repeats of the last
 * token, so the frames they produce are duplicates and are discarded from the total.
 * Returns 0 when pad_tokens <= 0, which is the case for every T = 2 (mod 5) - including
 * the production T = 7, where 7 + 3 = 10 is an exact multiple of tokens_chunk_size. */
int h3v_temporal_pad_frames(int t_latent, int pad_tokens) {
    if (pad_tokens <= 0) return 0;
    const int intra_tail = H3V_CLIP_LENGTH % H3V_VAE_RATIO_T;   /* 17 % 4 = 1 */
    if (intra_tail == 0) return pad_tokens * H3V_VAE_RATIO_T;
    const int z_len_before_pad = t_latent;                     /* z_len - pad_tokens */
    int sum = 0;
    for (int k = 0; k < pad_tokens; k++) {
        sum += (((z_len_before_pad + k) % H3V_TOKENS_CHUNK_SIZE) == 0)
                   ? intra_tail
                   : H3V_VAE_RATIO_T;
    }
    return sum;
}

static int pad_tokens_of(int t_latent);

int h3v_temporal_frame_count(int t_latent) {
    h3v_seg_t segs[H3V_MAX_SEG];
    int pad = 0, nch = 0;
    (void)pad; (void)nch;
    int n = h3v_temporal_plan(t_latent, segs, H3V_MAX_SEG);
    if (n < 0) return -1;
    if (n > H3V_MAX_SEG) return -1;    /* caller should use the plan directly for huge T */
    int total = 0;
    for (int i = 0; i < n; i++)
        if (!segs[i].is_overlap) total += segs[i].raw_f1 - segs[i].raw_f0;
    /* ...minus the duplicate frames produced by the padded tail tokens. */
    total -= h3v_temporal_pad_frames(t_latent, pad_tokens_of(t_latent));
    return total;
}

static int pad_tokens_of(int t_latent) {
    int pad = 0, nch = 0;
    if (h3v_temporal_chunks(t_latent, &pad, &nch) != 0) return 0;
    return pad;
}
