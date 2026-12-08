/*
 * h3vk2_safetensors_v2.c — H3 DiT GPU Pipeline (CORRECTED loop order)
 *
 * FIXED: outer loop = denoising steps, inner loop = transformer blocks
 * This matches the Wan2GP reference architecture.
 *
 * Also fixed:
 * - Noise initialization: standard Gaussian (sigma=1.0), no 14.6 scaling
 * - Denormalization before VAE: latents * LATENTS_STD + LATENTS_MEAN
 */

#include <stdio.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

#include "h3vk2_phase.h"   /* h3_now_s + phase_mark — split out of this file 2026-11-29 */
#include "h3vk2_rng.h"     /* spec_rng_* + gauss_rand */
#include "h3vk2_f16.h"     /* f2h + sim_i8_roundtrip_f16 */
#include "wubu_f16_bits_compat.h" /* MSVC shim for __builtin_clz; must precede the vendored header */
#include "wubu_f16_bits.h" /* one owner for f16<->f32 bit work: F16STAT classifies with the real converter */
#include "h3vk2_pi3.h"     /* pi3 adapter key mapping + LoRA application */
#include "h3_geom.h"       /* model geometry read from the checkpoint, not assumed */
#include "h3vk2_wload.h"    /* weight-store access: dtype checks, typed loads, dequant */

/* ---- VULKAN ONLY ----------------------------------------------------------------
 * Built with -DH3_VULKAN_ONLY, the CUDA objects and cudart/cublas never enter the link;
 * src/cuda_h3_stubs.c supplies the entry points the header declares, all returning -1.
 * They are unreachable by construction rather than by luck: every switch that could reach
 * one of them is forced to its Vulkan value in the same build (see H3_VULKAN_ONLY at the
 * env parsing below), so a stub can only ever be hit by a bug.
 *
 * Why bother: the CUDA path is not merely redundant here, it was actively harmful. Its
 * buffers are EXPORTED (host-visible) so CUDA can map them, which puts Q/K/V/attention in
 * system RAM and makes the attention kernel read 343 MB tensors over PCIe; and its qknorm
 * call allocates workspace on a device whose device-local heap the weight residency has
 * already filled, which is where 0xC0000409 came from.
 * ------------------------------------------------------------------------------- */
#include "h3vk2_blockw.h"    /* BlockWeights record + per-block loader */
#include "h3vk2_ubatch.h"    /* chunked weight-upload batching */
#include "h3vk2_i4pack.h"    /* W4A8: byte-identical int8 -> int4 nibble packer (G=64 group scales) */


#ifdef _WIN32
#include <windows.h>
#endif

#include "wubumm_vk2.h"

/* ---- allocation provenance ---------------------------------------------------------------
 * VRAM questions in this file keep getting answered by decoding sizes by eye, which is how a
 * 245 MB entry became "five copies of a tensor" and how a sort artefact became a phantom
 * 1.4 GB buffer. Tag the call site instead: H3_ALLOC_SITE=1 prints the line that asked for each
 * buffer, so the census names itself. Off by default; the cost is one load of a cached flag. */
static wubumm_vk_buf_t *h3_buf_at(wubumm_vk_ctx_t *vk, size_t sz, int flags, int line) {
    static int h3_alloc_site = -1;
    if (h3_alloc_site < 0) h3_alloc_site = (getenv("H3_ALLOC_SITE") != NULL);
    wubumm_vk_buf_t *b = wubumm_vk_buf_create(vk, sz, flags);
    if (h3_alloc_site)
        fprintf(stderr, "ALLOC-SITE line=%d size=%llu ok=%d type=%d\n", line,
                (unsigned long long)sz, b != NULL, flags);
    return b;
}
#define wubumm_vk_buf_create(vk, sz, flags) h3_buf_at(vk, sz, flags, __LINE__)
#include "wubu_hive.h"
#include "wubu_sha256.h"
#include "wubu_crt_guard.h"
#include "wubumm_safetensors.h"
#include "wubumm_convrot.h"
/* Upload batching (ub_begin/ub_add/ub_add_off/ub_end) moved to src/h3vk2_ubatch.c
 * (split out 2026-11-29) with its byte counter inside an opaque struct. */
#include "wubumm_h3_text.h"
#include "h3_text_cache.h"
#include "cuda_h3_attn.h"
#define SHADER_DEQUANT_I8 48
#include <windows.h>
#include "h3_blockmap.h"

/* ---- DiT dimensions (MiniMax H3 Turbo) ---- */
#define H       5376
#define IH      7168
#define FD      14336
#define TE      8
#define HEADS   56
#define HDIM    128
#define LAYERS  50  /* Full pipeline */
#define BLOCKS_PER_PASS 10  /* Split into 5 passes of 10 blocks to avoid readback NaN */
#define ADALN_GROUPS 18
#define ADALN_SZ (ADALN_GROUPS * H)

/* ---- Video latent dimensions ----
 * Every one of these is build-time overridable (-DLATENT_T=13) so a geometry experiment
 * is a build, not a code edit. The defaults are the verified 448x256 / 22-frame take.
 *
 * HISTORY, and it is a warning: LATENT_T was raised 7 -> 13 once and reverted because the
 * result decoded to "a coherent ANIME PORTRAIT instead of the prompted car", recorded as
 * "the model rejects the extended frame grid". That experiment ran while the text encoder
 * was still at cos 0.0009 with the reference, i.e. while the prompt was not steering at all
 * and the seed wrote the picture. The conclusion is therefore not evidence: re-test any
 * geometry change only with a verified conditioner. */
#define LATENT_C 24
/* Runtime geometry (was compile-time -DLATENT_T/H/W; per-geometry rebuilds are gone).
   Set from H3_LATENT_T/H/W env in h3_geometry_init() at main entry; defaults preserve the
   old verified 7/16/28 small geometry. The take script sets 7/44/78 explicitly. */
static int g_lat_t = 7, g_lat_h = 16, g_lat_w = 28;
#define LATENT_T g_lat_t
#define LATENT_H g_lat_h
#define LATENT_W g_lat_w
/* THE TEMPORAL LATTICE IS 5k+2 (validated at runtime in h3_geometry_init, was a compile gate).
 * The reference derives the video latent count from the pixel frame count
 * (comfy_extras/nodes_minimax_h3.py):
 *     frame_count  = align_frame_count(n)      # smallest n' >= n with n' % 17 == 5
 *     video_latent_t = ((frame_count - 5) // 17) * 5 + 2
 * i.e. the only valid latent counts are 2, 7, 12, 17, 22, 27, 32, 37, ... and the pixel
 * counts that go with them are 5, 22, 39, 56, 73, 90, 107, 124, ...
 *
 * LATENT_T=13 was tried once and produced "a coherent ANIME PORTRAIT"; it was written off as
 * "the model rejects the extended frame grid". 13 is not in this lattice at all, so the run
 * was out of distribution by construction -- a build that cannot be expressed is a build that
 * should not compile. Keep the gate: it turns that session's confusion into a one-line error. */
static void h3_geometry_init(void) {
    const char *e;
    if ((e = getenv("H3_LATENT_T"))) g_lat_t = atoi(e);
    if ((e = getenv("H3_LATENT_H"))) g_lat_h = atoi(e);
    if ((e = getenv("H3_LATENT_W"))) g_lat_w = atoi(e);
    if (g_lat_t < 2 || (((g_lat_t) - 2) % 5) != 0) {
        fprintf(stderr, "FATAL: LATENT_T=%d must be 5k+2 (2,7,12,17,22,27,32,37,...): that is the H3 temporal lattice\n", g_lat_t);
        exit(1);
    }
    if ((g_lat_h % 2) || (g_lat_w % 2) || g_lat_h <= 0 || g_lat_w <= 0) {
        fprintf(stderr, "FATAL: LATENT_H=%d LATENT_W=%d must be positive and even: video patches are 2x2 latent cells\n", g_lat_h, g_lat_w);
        exit(1);
    }
}
#define H3_PIXEL_FRAMES (17 * (((LATENT_T) - 2) / 5) + 5)
#define H3_PIXEL_W ((LATENT_W) * 16)
#define H3_PIXEL_H ((LATENT_H) * 16)
#define VIDEO_CH (LATENT_C * 1 * 2 * 2)  /* = 96 */
#define NUM_PATCHES (LATENT_T * (LATENT_H/2) * (LATENT_W/2))  /* = 784 */
#define AUDIO_CH 32
/* Audio latent count is not a function of LATENT_T alone: ComfyUI derives it as
 * audio_t = round(frame_count / FPS * AUDIO_LATENT_FPS) with FPS=24, AUDIO_LATENT_FPS=40
 * (comfy_extras/nodes_minimax_h3.py::temporal_shape). For the 7-latent / 22-frame clip that is
 * round(22/24*40) = round(36.67) = 37 per channel, i.e. 74 rows -- the old 6*LATENT_T = 42 was
 * wrong and stretched every audio rotary position we ever generated. */
#ifndef AUDIO_LATENTS
#define AUDIO_LATENTS ((H3_PIXEL_FRAMES * 40 + 12) / 24)   /* round(frames/24*40), from the lattice */
#endif

#define AUDIO_ROWS (2 * AUDIO_LATENTS)  /* = 84, channel-major stereo */

/* ---- Shader IDs ---- */
#define SHADER_GEMM_SIMPLE    20  /* gemm_simple: C[M,N] = A[M,K] * B^T[N,K], 3 buffers, push{6} */
#define SHADER_SWINORM        17  /* adaln_modulate: rmsnorm(x)*gamma+beta, 3 buffers, push{5} */
#define SHADER_QK_NORM_ROPE   30  /* h3_qknorm_rope_v4: 3 buffers {Q,K,cos_sin}, push{N,HEADS,HDIM,ROPE_DIM,STRIDE,total_workgroups} */
#define SHADER_RMSNORM_V2     18  /* rmsnorm_v2: per-row RMSNorm, 2 buffers, push{3} */
#define SHADER_SWIGLU         21  /* swiglu: out = SiLU(gate)*up, 3 buffers, push{4} */
#define SHADER_ELEMWISE_ADD   9
/* Row-mode elementwise shader ids: assigned at registration (positional), not hardcoded. */
extern int wubumm_vk_mul_rows_id;
extern int wubumm_vk_add_rows_id;   /* elementwise_add: c = a + b, 3 buffers, push{4} */
extern int wubumm_vk_mul_rows_seg_id;
extern int wubumm_vk_add_rows_seg_id;
#define SHADER_ELEMWISE_MUL   8   /* elementwise_mul: c = a * b, 3 buffers, push{4} */
#define SHADER_ADALN_MOD      17  /* adaln_modulate: rmsnorm(x)*gamma+beta, 3 buffers, push{5} */
#define SHADER_H3_ATTN_V6     24  /* h3_attention_v6: chunked attention, 4 buffers, push{4} */
#define SHADER_SLA_ATTN       34  /* sparse-linear attention, 7 buffers, push{8} */
#define SHADER_GEMM_I8        27  /* gemm_i8: INT8 dequant+GEMM, 4 buffers {A,B_packed,scale,C}, push{6} */
#define SHADER_ADD_BIAS       13  /* add_bias: c = a + bias, 3 buffers, push{4} */

/* pi-H3 adapter: LoRA merged into the native engine weights at load time.
 * Set H3_PI3_ADAPTER to the pi_h3_*_dwd_adapter_int8_convrot.safetensors path.
 * The pointer itself lives in src/h3vk2_pi3.c (split out 2026-11-29). */

/* INT8 overlay: a store holding the big linears as I8 with per-channel F32 scales, so
 * W8A16 works without rewriting the 37 GB checkpoint. Off unless H3_I8_STORE is set. */
static wubumm_st_t *i8_store = NULL;
static int gpu_dequant = 0;
/* Widen F16 -> F32 on the GPU instead of the CPU: the checkpoint is F16 on disk
 * (737 MB/block) but the GEMM wants F32 (1474 MB/block), so widening on the host
 * doubles the bytes that cross the PCIe link. */
static int gpu_widen = 1;
/* Comfy-Org INT8 repacks store ConvRot (Hadamard-rotated) linear weights.
 * They must be un-rotated after dequant or every quantized linear computes a
 * different map; the GPU raw-INT8 dequant shader cannot do that, so convrot
 * checkpoints use the host dequant path. */
static int convrot = 0;
/* Weight-load context (opaque): carries the INT8 overlay store + the convrot flag into
 * src/h3vk2_wload.c so the loader never touches file-scope state. Created once, after i8_store
 * and convrot are final. */
static h3vk2_wload *gw = NULL;
/* Upload batcher (opaque): byte counter + open/flush state live in the module. */
/* THREAD-LOCAL upload arena. A single shared arena meant the prefetch thread and the main thread
 * recorded their copies into the SAME staging window: the second writer clobbers the first thread's
 * pending bytes. Each thread now owns an arena and creates it lazily on first use. */
static __declspec(thread) h3vk2_ubatch *ub = NULL;
/* Model geometry, handed to the block loader so it never reads these globals itself. */
static const h3vk2_bwdims g_dims = { IH, H, FD, TE, HDIM, (ADALN_GROUPS * H) };

/* pi3 adapter state + key-dialect mapping + LoRA application moved to src/h3vk2_pi3.c
 * (split out 2026-11-29). pi3_adapter / pi3_scale / pi3_has / pi3_key / pi3_apply_lora are declared
 * in h3vk2_pi3.h, so every call site in this file is unchanged. */

/* st_is_i8 + load_float_matrix moved to src/h3vk2_wload.c (2026-11-29). */

/* pi3 LoRA application moved to src/h3vk2_pi3.c (2026-11-29). */

/* ---- Timesteps for 4-step generation ---- */
static const int timesteps_4[] = {1024, 996, 945, 819};

/* ---- Gaussian noise helpers ---- */
static unsigned int _gauss_seed = 42;

/* spec_rng_seed / spec_rng_next / spec_gauss / gauss_rand moved to src/h3vk2_rng.c
 * (split out of this 4,015-line file on 2026-11-29 — same code, one module, no duplication). */

/* load_st_i8 + load_st_f32 moved to src/h3vk2_wload.c (2026-11-29). */
/* BlockWeights record + loader/destructor moved to src/h3vk2_blockw.h/.c (2026-11-29). */

/* dequant_i8_rows moved to src/h3vk2_wload.c (2026-11-29). */

/* i8_src moved to src/h3vk2_wload.c (2026-11-29). */

/* load_block_weights moved to src/h3vk2_blockw.c (2026-11-29). */

/* free_block_weights moved to src/h3vk2_blockw.c (2026-11-29). */

/* HIVE: one arena, N slots, constant intra-slot offsets (docs/HIVE_RING_FIFO.md).
 * One slot decision per block replaces the four per-buffer parity macros that each decided
 * independently which half of VRAM they meant (L165). H3_HIVE_SLOTS=0 keeps the original
 * separate buffers, which is the byte-identical reference path. */
static wubu_hive_t *g_hive = NULL;
static size_t g_hive_slot_elems = 0;
/* LOW-VRAM level 2 (H3_GEMM_I8RAW=2) drops fc2's f16 expansion as well, which means f2_16 must not
 * exist. Set once where the hive layout is built, read at the view block and at the fc2 GEMM. */
static int g_h3_lv2 = 0;
/* Run-time step count, so the schedule can follow the checkpoint instead of a literal.
 * Distilled few-step students (pi 2-step, lightx2v turbo, FastH3) are trained at video shift 6 /
 * audio 3; only the full 20-step base is trained at 12 / 3. Evaluating a student on the teacher's
 * schedule degrades quietly -- no error, just flatter motion and less detail. */
static int    g_run_steps = 0;
static int    g_hive_slots = 0;
static size_t g_hive_off_qkv = 0, g_hive_off_fc1g = 0, g_hive_off_fc1u = 0, g_hive_off_fc2 = 0;
/* The slot is a PURE FUNCTION of the block index. It used to come from the mutable global
 * g_par_slot, and H3_DUMP_DESC/H3_DUMP_PLAN_ITEMS proved the two sides disagreed: the replay wrote
 * fg at base 308,281,344 + 770,703,360 = 1,078,984,704 (slot 1) while the GEMM descriptor for the
 * same block read offset 308,281,344 (slot 0). Deriving it from bl at every use site means the
 * writer and the reader cannot disagree, because neither consults shared state. */
static size_t slot_of(unsigned long long bl) {
    /* H3_HIVE_FORCE_SLOT0 keeps the multi-slot ALLOCATION but pins every base to slot 0. If that is
     * bit-identical while the real slot rotation is not, the slot base term is the entire fault and
     * nothing else about N>1 (buffer size, allocation, descriptor ranges) is implicated. */
    if (getenv("H3_HIVE_FORCE_SLOT0")) return 0;
    return (g_hive && g_hive_slot_elems)
        ? (size_t)wubu_hive_slot_for(g_hive, bl) * g_hive_slot_elems : 0;
}
#define HIVE_BY() (slot_of(0) * sizeof(uint16_t))
#define HIVE_EL() slot_of(0)
#define PAR_BY(bl) (slot_of((unsigned long long)(bl)) * sizeof(uint16_t))
#define PAR_EL(bl) slot_of((unsigned long long)(bl))
#define FG_BY(bl)  PAR_BY(bl)
#define F1_BY(bl)  PAR_BY(bl)
#define F2_BY(bl)  PAR_BY(bl)

/* Device weight slot (block parity) that the next prepare/read uses. Declared up here because
 * prefetch_thread stages block N+1 through prepare_block_weights, long before the block loop. */
/* THREAD-LOCAL, and it has to be: the prefetch thread prepares block n+1 (writing slot (n+1)%N)
 * while the main thread computes block n (reading slot n%N). Both used to write this one global,
 * so whichever thread ran last decided which slot the GEMMs read. With a single slot the value was
 * always 0 and the race was invisible; with 2, 3 and 4 slots it produced three different wrong
 * latents (1c98f0ef / dbef65ae / af70523e). One slot per thread, decided from that thread's own
 * block index, and the race cannot exist. */
#if defined(_MSC_VER)
static __declspec(thread) int g_par_slot = 0;
#else
static _Thread_local int g_par_slot = 0;
#endif
/* Background weight prefetch: mmap'd safetensors is read-only/thread-safe. */
typedef struct {
    wubumm_st_t *st;
    int bi;
    BlockWeights *bw;
    wubumm_vk_ctx_t *vk;     /* for R2X staging (stage mode makes no Vulkan calls) */
    const int *phys;
    int h3_f16;
    int r2x;
    int blg;                 /* LOGICAL block index: its parity selects the device slot */
    double t_start;
} PrefetchCtx;
/* Defined below, before main, so prefetch_thread can stage through it. */
static void prepare_block_weights(wubumm_vk_ctx_t *vk, wubumm_st_t *st, const BlockWeights *bw,
                                  int bl, const int *phys, int h3_f16);
/* Resident-block count, consulted by prefetch_thread(). The buffers it controls are declared further
 * down with the other GPU weight buffers; only the count is needed this early. */
static int h3_resident_n = 0;

/* Fault a whole block's 369.8 MB span in ahead of use. Measured from the checkpoint header: every
 * block's tensors occupy one contiguous span at density 0.999, so a per-tensor loop is equivalent to
 * one range and needs no layout assumptions. The accessor-level prefetch fires immediately before the
 * read and measured as a no-op; this one runs a block early, which is 367 ms of cover for 38 ms of
 * faulting at the 9.66 GB/s the arena proves is reachable. */
static void h3_prefetch_block_ahead(wubumm_st_t *st, int bi) {
    if (!getenv("H3_PREFETCH_NEXT") || !st || bi < 0 || bi >= st->num_tensors) return;
    char pre[32];
    int n = snprintf(pre, sizeof pre, "blocks.%d.", bi);
    for (int i = 0; i < st->num_tensors; i++) {
        const st_tensor_info_t *ti = &st->tensors[i];
        if (ti->name[0] && strncmp(ti->name, pre, (size_t)n) == 0)
            wubumm_st_prefetch_range(st->data + st->data_offset + ti->offset, (size_t)ti->size);
    }
}

static DWORD WINAPI prefetch_thread(LPVOID p) {
    PrefetchCtx *c = (PrefetchCtx *)p;
    c->t_start = h3_now_s();
    h3_prefetch_block_ahead(c->st, c->bi + 1);
    fprintf(stderr, "PREFETCH thread start block %d\n", c->bi+1);
    /* Split the 367 ms per-block "weights" phase: this call is disk read + INT8 dequant on the CPU,
     * and whatever the phase costs beyond it is the VRAM upload and the wait for this thread. Without
     * this stamp the loader was a single opaque number and the 3.4x decision could not be targeted. */
    double wl_t0 = h3_now_s();
    int wl_rc = h3vk2_blockw_load(gw, c->st, c->bi, &g_dims, gpu_dequant, gpu_widen, c->bw);
    double wl_ms = (h3_now_s() - wl_t0) * 1000.0;
    if (getenv("H3_WLOAD_SPLIT"))
        fprintf(stderr, "WLOAD blk=%d read+dequant %.1f ms\n", c->bi, wl_ms);
    if (wl_rc < 0) {
        fprintf(stderr, "PREFETCH: failed block %d\n", c->bi + 1);
        memset(c->bw, 0, sizeof(*c->bw));
    }
    /* R2X: move the mmap->host memcpy off the block's critical path. It runs here, under
     * the previous block's compute, instead of inline in the block loop. Stage mode makes
     * no Vulkan calls at all -- it fills the host staging region and records a plan. */
    /* Resident blocks upload once and stay pinned. Staging them through r2x would re-record copies the
     * residency path then skips, and -- decisively -- staging leaves wubumm_vk_r2x_mode == 1, which
     * blocks res_state[] from being set, making residency inert while still paying its VRAM cost.
     * Measured: per-block weight timings identical to H3_RESIDENT=0 (392 PREFETCH/R2X lines, 44 s vs
     * 45 s). Resident blocks therefore take the direct path and get pinned exactly once. */
    if (c->r2x && !(h3_resident_n > 0 && c->bi < h3_resident_n)) {
        double ts0 = h3_now_s();
        g_par_slot = g_hive ? wubu_hive_slot_for(g_hive, (unsigned long long)c->blg) : 0;
        wubumm_vk_r2x_mode = 1;
        wubumm_vk_r2x_stage_begin(c->bi & 1);   /* sets this thread's parity FIRST: set_slot indexes by it */
        wubumm_vk_r2x_set_slot(g_par_slot);   /* the read side will use exactly this */
        if (getenv("H3_DUMP_RT"))
            fprintf(stderr, "PF bi=%d parity=%d slot=%d\n", c->bi, c->bi & 1, g_par_slot);
        prepare_block_weights(c->vk, c->st, c->bw, c->bi, c->phys, c->h3_f16);
        wubumm_vk_r2x_stage_end(c->bi & 1);
        /* Submit the copy for this block now, into its OWN slot, and do not wait: the main thread is
         * still computing the previous block. It waits in wubumm_vk_upload_end when this block's
         * turn comes. Without this the transfer never overlaps anything (L182: flat 30 s). */
        if (getenv("H3_ASYNC_R2X")) wubumm_vk_r2x_replay(c->vk, c->bi & 1);
        wubumm_vk_r2x_mode = 0;
        if (getenv("H3_TIMING"))
            fprintf(stderr, "R2X-SPLIT block %d stage=%.1fms (thread total %.1fms)\n",
                    c->bi + 1, (h3_now_s() - ts0) * 1000.0, (h3_now_s() - c->t_start) * 1000.0);
    }
    else if (0) {
        /* Overlap DISABLED. MEASURED (TPROBE): main blocks 21.1 ms/block on the worker, worker takes
         * 75.7 ms/block versus 50 ms when serial, and main's own compute inflates 62 -> 87 ms. The two
         * threads fight over the SAME CPU, so the overlap is a net loss: CPU work per block is ~100 ms
         * (read 21-33 + dequant/pack 30 + staging memcpy 47) against only 62 ms of GPU compute.
         * THE ENGINE IS CPU-BOUND - speed must come from removing CPU work, not from more threads.
         * Previously measured as: with every thread-safety fix in, sync validation
         * reports ZERO threading errors, the run completes 46 blocks, but (a) the latent is
         * deterministically WRONG (952c2ecb113caefa on every run => clobber, not a race: the worker
         * uploads block N+1 into the SAME single-buffered weight buffers main computes block N from)
         * and (b) it is SLOWER: 10068 ms vs 9388, upload 50->24 but compute 60->86.5, per-block wall
         * flat at ~110 ms, so the threads contend instead of overlapping. Needs double-buffered weights
         * AND a look at what compute waits on before it can be enabled.
         * DISABLED AGAIN BY DEFAULT. SIX defects fixed, all kept; validation also
         * named the live race: both threads reach vkCmdDispatch and vkQueueSubmit (shared pools +
         * unlocked submits). Per-thread work/copy pools + submit_locked() are now in place, but the
         * overlap STILL device-losts - a seventh hazard remains, so keep it off until measured.
         * SIXTH defect fixed: the ring re-began a command buffer that up_flush() had
         * left in the recording state (validation: "Cannot be called ... while it is still recording").
         * That was UB in the single-threaded path too, and is the likely source of the device-lost.
         * Earlier, all kept:
         * 5th: submit_lock()'s double-checked lazy init - INIT_ONCE now, see wubumm_vk2.c.
         * Still device-lost at ~block 2 when enabled. Validation (H3_VK_VALIDATE=1) names two real
         * pipeline defects logged in build/val.log - those are the next lead, see skill reference.
         * Earlier, all kept:
         *  1. thread-local upload ring + per-thread VkCommandPool
         *  2. thread-local upload batch + per-thread fence (the path weights travel)
         *  3. staging growth drains only our own fences, never vkDeviceWaitIdle
         *  4. thread-local upload ARENA (`ub`) + lazy creation  <-- found this session
         * With all four, the worker reaches block 17 and then STALLS (no device-lost, no hash) inside
         * "PREFETCH consume block 17". A stall is a fifth mode: the safest reading is that main and
         * worker deadlock on a shared GPU or CPU resource that is neither pool, fence nor arena.
         * Next step is a lock/wait inventory of BOTH threads, then a targeted fix - not another
         * speculative re-enable. Every re-enable attempt so far produced no hash, i.e. no evidence.
         *  1. upload ring is thread-local + per-thread VkCommandPool,
         *  2. upload BATCH is thread-local with a per-thread fence (this is the path weights use),
         *  3. staging growth drains only our own fences instead of vkDeviceWaitIdle.
         * With those in place the worker gets further (block 15-20) before the device is lost, so a
         * FOURTH hazard remains that is not command-pool or fence related. Prime suspect now: the
         * worker calls prepare_block_weights, which reaches h3vk2's own CPU-side state (g_par_slot,
         * i4g stripe helpers, OpenMP regions) that was never written to be re-entrant. Needs a
         * host-side audit before another GPU attempt - do not re-enable on a hunch.
         * (1) the upload ring is thread-local and each thread creates its own VkCommandPool, and
         * (2) the upload BATCH is thread-local (it was the path weights actually travel) with a
         *     per-thread fence instead of vkQueueWaitIdle on the shared queue.
         * A device-lost run prints no hash, so the latent hash decides - never the wall time.
         * The per-thread command pool + thread-local ring state fixed the first failure mode, so what
         * remains is GPU-side: the worker's dequant copies run while the main thread's dispatches
         * read the same device buffers. Parity slots cover the i8 codes, the scales and the norms, but
         * bq..bf2 (the f32 dequant targets, FBCOPY 21504 B writes seen right before the first -4)
         * are still SINGLE buffers, and the worker writes them every block. Next step is to give the
         * f32 tier parity too (or prove no dispatch reads it under H3_GEMM_I4G), then re-enable.
         * Do NOT re-enable without a latent-hash pass; a device-lost run prints no hash at all. */
        double ts0 = h3_now_s();
        g_par_slot = g_hive ? wubu_hive_slot_for(g_hive, (unsigned long long)c->blg) : 0;
        prepare_block_weights(c->vk, c->st, c->bw, c->bi, c->phys, c->h3_f16);
        if (getenv("H3_TIMING"))
            fprintf(stderr, "PFUPLOAD block %d %.1f ms\n", c->bi + 1, (h3_now_s() - ts0) * 1000.0);
    }
    fprintf(stderr, "PREFETCH thread done block %d\n", c->bi+1);
    return 0;
}

/* Sparse-Linear Attention precompute: top-k key block LUT + H=K^T@V, Z=sum(K).
 * Mirrors h3_sla_attention.slang. Caller owns GPU buffers and passes their
 * byte sizes. Approximates dense attention; must be visually gated. */
#define SLA_TOPK 6
#define SLA_BLK 64
static void sla_precompute(wubumm_vk_ctx_t *vk,
                           wubumm_vk_buf_t *gq, wubumm_vk_buf_t *gk, wubumm_vk_buf_t *gv,
                           wubumm_vk_buf_t *glut, wubumm_vk_buf_t *gh, wubumm_vk_buf_t *gz,
                           int tokens, int heads, int hdim, int stride, size_t qkv_bytes)
{
    float *Q = (float *)malloc(qkv_bytes);
    float *K = (float *)malloc(qkv_bytes);
    float *V = (float *)malloc(qkv_bytes);
    if (!Q || !K || !V) { free(Q); free(K); free(V); return; }
    wubumm_vk_buf_download(vk, gq, Q, qkv_bytes);
    wubumm_vk_buf_download(vk, gk, K, qkv_bytes);
    wubumm_vk_buf_download(vk, gv, V, qkv_bytes);

    int nblk = (tokens + SLA_BLK - 1) / SLA_BLK;
    int *lut = (int *)calloc((size_t)nblk * SLA_TOPK, sizeof(int));
    float *mq = (float *)calloc((size_t)nblk * heads * hdim, sizeof(float));
    float *mk = (float *)calloc((size_t)nblk * heads * hdim, sizeof(float));
    float *hacc = (float *)calloc((size_t)heads * hdim * hdim, sizeof(float));
    float *Z = (float *)calloc((size_t)heads * hdim, sizeof(float));
    if (!lut || !mq || !mk || !hacc || !Z) goto sla_cleanup;

    /* Mean-pooled Q/K per (block, head, dim). */
    for (int b = 0; b < nblk; b++) {
        int t0 = b * SLA_BLK, t1 = t0 + SLA_BLK; if (t1 > tokens) t1 = tokens;
        int cnt = t1 - t0; if (cnt <= 0) continue;
        for (int t = t0; t < t1; t++) {
            for (int h = 0; h < heads; h++) {
                const float *q = Q + (size_t)t * stride + h * hdim;
                const float *k = K + (size_t)t * stride + h * hdim;
                float *oq = mq + ((size_t)b * heads + h) * hdim;
                float *ok = mk + ((size_t)b * heads + h) * hdim;
                for (int d = 0; d < hdim; d++) { oq[d] += q[d] / cnt; ok[d] += k[d] / cnt; }
            }
        }
    }

    /* Top-k key blocks by pooled Q·K score (summed over heads). */
    for (int b = 0; b < nblk; b++) {
        int best[SLA_TOPK]; float bestv[SLA_TOPK];
        for (int i = 0; i < SLA_TOPK; i++) { best[i] = -1; bestv[i] = -1e30f; }
        for (int kb = 0; kb < nblk; kb++) {
            float score = 0.0f;
            for (int h = 0; h < heads; h++) {
                const float *a = mq + ((size_t)b * heads + h) * hdim;
                const float *c = mk + ((size_t)kb * heads + h) * hdim;
                for (int d = 0; d < hdim; d++) score += a[d] * c[d];
            }
            for (int i = 0; i < SLA_TOPK; i++) {
                if (score > bestv[i]) {
                    for (int j = SLA_TOPK - 1; j > i; j--) { bestv[j] = bestv[j-1]; best[j] = best[j-1]; }
                    bestv[i] = score; best[i] = kb; break;
                }
            }
        }
        for (int i = 0; i < SLA_TOPK; i++) lut[(size_t)b * SLA_TOPK + i] = best[i];
    }

    /* Linear attention accumulators: H[h]=K^T@V, Z[h]=sum(K). */
    for (int h = 0; h < heads; h++) {
        float *Hh = hacc + (size_t)h * hdim * hdim;
        float *Zh = Z + (size_t)h * hdim;
        for (int t = 0; t < tokens; t++) {
            const float *k = K + (size_t)t * stride + h * hdim;
            const float *v = V + (size_t)t * stride + h * hdim;
            for (int d = 0; d < hdim; d++) Zh[d] += k[d];
            for (int i = 0; i < hdim; i++) {
                float kv = k[i];
                float *row = Hh + (size_t)i * hdim;
                for (int j = 0; j < hdim; j++) row[j] += kv * v[j];
            }
        }
    }

    wubumm_vk_buf_upload(vk, glut, lut, (size_t)nblk * SLA_TOPK * sizeof(int));
    wubumm_vk_buf_upload(vk, gh, hacc, (size_t)heads * hdim * hdim * sizeof(float));
    wubumm_vk_buf_upload(vk, gz, Z, (size_t)heads * hdim * sizeof(float));

sla_cleanup:
    free(lut); free(mq); free(mk); free(hacc); free(Z);
    free(Q); free(K); free(V);
}


/* Fill a per-token modulation buffer from a per-tag AdaLN row.
 * AdaLN params are per modality (0=video, 1=text, 2=audio) but the elementwise
 * shaders read one value per (token,dim). Expanding with a per-element loop over
 * 944*5376 floats six times per block cost ~98 ms of a 342 ms block; three
 * segment copies do the same in ~2 ms. Tag order inside params is
 * [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp] per tag --
 * this is the order ComfyUI's AdalnProj emits (expand*hidden columns chunked in
 * six, comfy/ldm/minimax/model.py) and the order the code below consumes:
 * sc_msa<-chunk0, s_msa<-chunk1, g_msa<-chunk2, sc_mlp<-chunk3, s_mlp<-chunk4, g_mlp<-chunk5.
 * An earlier revision of this comment listed gate first, which is wrong; do not
 * "fix" the code to match that old comment. */
/* Cost accumulator: this is called 6x per block and each call memcpys one row of hdim floats
 * across all total_tokens rows, i.e. 860*5376*4 = 18.5 MB per call, ~111 MB per block. Measure
 * before deciding whether to move the broadcast to the GPU or avoid materialising it at all. */
/* Provenance for diagnostic dumps.
 *
 * WHY. The take driver runs the engine more than once (a 1-step probe, then the real sampling), and every
 * invocation used to write the SAME fixed filenames. A comparison that read a dump between invocations was
 * therefore silently comparing tensors from different runs -- which produced three different "localisations" of
 * the same defect in one night, and one retraction (two files that were "byte-identical" only because they were
 * written by the same early invocation before being overwritten).
 *
 * Every dump now carries the wall time, the step, the block and a sequence number in its own filename, and
 * appends a line to build/dump_manifest.jsonl with the same fields plus the tensor's rms. A reader can then
 * assert it is comparing dumps that share a run, instead of hoping so. */
static int g_dump_seq = 0;
/* Sigma-shift constants.
 *
 * The published H3 reference schedule uses video shift 12 / audio shift 3, but the few-step
 * ecosystem (lightx2v 4-step turbo LoRA, FastH3 4/8-step) is trained at video shift 6 / audio 3.
 * A distilled student evaluated on a schedule it was not trained for degrades quietly -- no error,
 * just worse motion and detail. This value was a bare 12.0f repeated in four places (schedule warp,
 * unwarp, audio AdaLN, dual-shift mapping): a hardcode class, not a single constant.
 *
 * Defaults preserve shift 12 / 3 exactly, so existing renders are byte-identical.
 */
static int g_sched_mode = 1;   /* set at schedule selection; h3_shift_video reads it */
static float h3_shift_video(void)
{
    static int init = 0; static float v = -1.0f;
    if (!init) { const char *e = getenv("H3_SHIFT_VIDEO");
                 if (e && *e) v = (float)atof(e);
                 /* The pi-Flow grid is DEFINED at shift 12 (ModelSamplingPiFlow, shift=12):
                    its raw_t table (0.93/0.96) only reproduces the reference sigmas under
                    warp-12. The <=8-step -> 6 heuristic is for the simple/turbo schedules
                    whose students were trained at shift 6; applying it to the pi grid
                    silently re-grids the student (measured: 0.9876/0.7626 instead of the
                    reference 0.99377/0.86534 at 2 steps). */
                 else if (g_sched_mode == 3) v = 12.0f;
                 else v = (g_run_steps > 0 && g_run_steps <= 8) ? 6.0f : 12.0f; init = 1; }
    return v;
}

static float h3_shift_audio(void)
{
    static int init = 0; static float v = -1.0f;
    if (!init) { const char *e = getenv("H3_SHIFT_AUDIO");
                 if (e && *e) v = (float)atof(e);
                 else v = 3.0f; init = 1; }
    return v;
}

static void dump_prov(const char *tag, const void *data, size_t bytes, int step, int blk)
{
    char path[256];
    time_t now = time(NULL);
    snprintf(path, sizeof path, "build/%s.t%ld.s%d.b%d.n%d.bin", tag, (long)now, step, blk, g_dump_seq++);
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "DUMP %s fopen FAILED (%s)\n", tag, path); return; }
    size_t wrote = fwrite(data, 1, bytes, f);
    fclose(f);
    const float *p = (const float *)data;
    size_t n = bytes / sizeof(float);
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double)p[i] * (double)p[i];
    double rms = n ? sqrt(ss / (double)n) : 0.0;
    fprintf(stderr, "DUMP %s -> %s (%zu/%zu bytes, rms %.4f)\n", tag, path, wrote, bytes, rms);
    FILE *m = fopen("build/dump_manifest.jsonl", "a");
    if (m) {
        fprintf(m, "{\"tag\":\"%s\",\"path\":\"%s\",\"bytes\":%zu,\"step\":%d,\"block\":%d,\"rms\":%.6f,\"t\":%ld}\n",
                tag, path, wrote, step, blk, rms, (long)now);
        fclose(m);
    }
}

static double g_bcast_ms = 0.0;
static void h3_fill_bcast(float *dst, const float *params, int off, float add,
                          int total_tokens, int text_len, int video_start,
                          int audio_rows, int hdim)
{
    double bc_t0 = h3_now_s();
    float *rows = (float *)malloc((size_t)3 * hdim * sizeof(float));
    if (!rows) { fprintf(stderr, "FATAL: bcast rows malloc\n"); exit(1); }
    for (int t = 0; t < 3; t++)
        for (int i = 0; i < hdim; i++)
            rows[(size_t)t * hdim + i] = params[(size_t)t * 6 * hdim + off + i] + add;
    int mid_end = (audio_rows > 0) ? video_start : text_len;
    if (mid_end > total_tokens) mid_end = total_tokens;
    if (text_len > total_tokens) text_len = total_tokens;
    const float *r_video = rows, *r_text = rows + hdim, *r_audio = rows + 2 * hdim;
    /* One row per modality, replicated per token. */
    for (int s = 0; s < text_len; s++)
        memcpy(dst + (size_t)s * hdim, r_text, (size_t)hdim * sizeof(float));
    for (int s = text_len; s < mid_end; s++)
        memcpy(dst + (size_t)s * hdim, r_audio, (size_t)hdim * sizeof(float));
    for (int s = mid_end; s < total_tokens; s++)
        memcpy(dst + (size_t)s * hdim, r_video, (size_t)hdim * sizeof(float));
    free(rows);
    g_bcast_ms += (h3_now_s() - bc_t0) * 1000.0;
}

/* GPU replacement for h3_fill_bcast: stage only the 3 modulation rows (3*hdim floats = 64 KB,
 * not 860*hdim = 18.5 MB) and let h3_bcast replicate them into the destination VRAM buffer.
 * Same row selection as the CPU path. Saves 18.5 MB of host writes AND 18.5 MB of PCIe upload
 * per call, 6 calls per block. */
static float *g_bcast_rows_host = NULL;
static wubumm_vk_buf_t *g_bcast_rows_gpu = NULL;
static double g_bcast_gpu_ms = 0.0;
static void h3_bcast_gpu(wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *dst, const float *params,
                         int off, float add, int total_tokens, int text_len,
                         int video_start, int audio_rows, int hdim) {
    if (!g_bcast_rows_host) g_bcast_rows_host = (float *)malloc((size_t)3 * hdim * sizeof(float));
    if (!g_bcast_rows_gpu)
        g_bcast_rows_gpu = wubumm_vk_buf_create(vk, (size_t)3 * hdim * sizeof(float), 0);
    if (!g_bcast_rows_host || !g_bcast_rows_gpu) return;
    double t0 = h3_now_s();
    for (int t = 0; t < 3; t++)
        for (int i = 0; i < hdim; i++)
            g_bcast_rows_host[(size_t)t * hdim + i] = params[(size_t)t * 6 * hdim + off + i] + add;
    wubumm_vk_buf_upload(vk, g_bcast_rows_gpu, g_bcast_rows_host, (size_t)3 * hdim * sizeof(float));
    int mid_end = (audio_rows > 0) ? video_start : text_len;
    if (mid_end > total_tokens) mid_end = total_tokens;
    if (text_len > total_tokens) text_len = total_tokens;
    wubumm_vk_bcast_rows(vk, g_bcast_rows_gpu, dst, (uint32_t)hdim, (uint32_t)total_tokens,
                         (uint32_t)text_len, (uint32_t)mid_end);
    g_bcast_gpu_ms += (h3_now_s() - t0) * 1000.0;
}
/* --- AdaLN modulation fusion ---------------------------------------------------------------
 * Six tensors x [total_tokens x H] f32 = 6 x 245 MB were materialised per block by h3_bcast_gpu.
 * On an 8 GB card they did not fit: they were allocated DEVICE_LOCAL, failed, and fell back to
 * HOST_VISIBLE (the log's "VK-BUF: size=257703936 type=3"), so bcast (6 x 19.9 ms) and the
 * elementwise reads ran at 14 GB/s = PCIe 3.0 x16 line rate. But each tensor is only THREE rows
 * (text / audio / video) repeated across tokens. Stage the six 3-row tables once (387 KB) and let
 * the consumer index them by token class: no materialisation, no PCIe traffic, 1.47 GB of VRAM back.
 * The rows are laid out table-major: [m][tag][i], m in MOD_* order below. */
#define MOD_S_MSA  0
#define MOD_SC_MSA 1
#define MOD_G_MSA  2
#define MOD_S_MLP  3
#define MOD_SC_MLP 4
#define MOD_G_MLP  5
#define MOD_MID    ((audio_rows > 0) ? video_start : text_len)
/* AdaLN tag count: 3 legacy (video/text/audio); 4 when reference rows are packed
 * (tag 3 = ref params at t=0.999). Set once at pack time, before the step loop. */
static int g_mod_ntags = 3;
static int g_ref_rows_on = 0;
static wubumm_vk_buf_t *g_gpu_tags = NULL;   /* per-token AdaLN tags (seg kernels), refs only */
static wubumm_vk_buf_t *g_mod_rows = NULL;
static float *g_mod_host = NULL;
/* A view of one table inside the staged buffer (same idiom as the fg16 offset copies). */
static wubumm_vk_buf_t h3_mod_slice(int m, int hdim) {
    wubumm_vk_buf_t b = *g_mod_rows;
    b.offset += (uint32_t)((size_t)m * g_mod_ntags * hdim * sizeof(float));
    return b;
}
/* Modulate-row dispatch: legacy 3-range kernels when no refs (bit-identical path), else the
 * segment-tag kernels with the per-token tag buffer. is_mul: 1=multiply rows, 0=add rows. */
static void h3_mod_rows_op(wubumm_vk_ctx_t *vk, int is_mul, wubumm_vk_buf_t *a,
                           wubumm_vk_buf_t *rows_slice, wubumm_vk_buf_t *out,
                           int total_tokens, int hdim, int text_len, int mid_end) {
    if (g_ref_rows_on) {
        uint32_t p[] = {(uint32_t)((int64_t)total_tokens * hdim), (uint32_t)hdim, (uint32_t)total_tokens};
        wubumm_vk_buf_t *bufs[] = {a, rows_slice, out, g_gpu_tags};
        wubumm_vk_dispatch(vk, is_mul ? wubumm_vk_mul_rows_seg_id : wubumm_vk_add_rows_seg_id,
                           bufs, 4, p, 3, (uint32_t)(((int64_t)total_tokens * hdim + 255) / 256), 1, 1);
    } else {
        uint32_t p[] = {(uint32_t)((int64_t)total_tokens * hdim), (uint32_t)hdim, (uint32_t)text_len, (uint32_t)mid_end};
        wubumm_vk_buf_t *bufs[] = {a, rows_slice, out};
        wubumm_vk_dispatch(vk, is_mul ? wubumm_vk_mul_rows_id : wubumm_vk_add_rows_id,
                           bufs, 3, p, 4, (uint32_t)(((int64_t)total_tokens * hdim + 255) / 256), 1, 1);
    }
}
static void h3_mod_stage(wubumm_vk_ctx_t *vk, const float *params, int hdim) {
    const size_t bytes = (size_t)6 * g_mod_ntags * hdim * sizeof(float);
    if (!g_mod_rows) g_mod_rows = wubumm_vk_buf_create(vk, bytes, 1);
    if (!g_mod_rows) return;
    if (!g_mod_host) g_mod_host = (float *)malloc(bytes);
    if (!g_mod_host) return;
    float *D = (float *)g_mod_host;
    if (g_mod_rows->mapped) D = (float *)g_mod_rows->mapped;
    /* Six explicit per-table loops, no table of offsets, no macro, destination arithmetic spelled
     * out. Table m occupies [m*3*H, (m+1)*3*H) and holds three rows: t=0 video, t=1 text, t=2 audio,
     * exactly like h3_bcast's rows[] layout. Offsets into params: scale=1(+1.0), shift=0, gate=2,
     * scale_mlp=4(+1.0), shift_mlp=3, gate_mlp=5. */
    for (int t = 0; t < g_mod_ntags; t++) {
        const float *S = params + (size_t)t * 6 * hdim;
        float *d0 = D + (size_t)t * hdim;
        float *d1 = D + ((size_t)g_mod_ntags + t) * hdim;
        float *d2 = D + ((size_t)2 * g_mod_ntags + t) * hdim;
        float *d3 = D + ((size_t)3 * g_mod_ntags + t) * hdim;
        float *d4 = D + ((size_t)4 * g_mod_ntags + t) * hdim;
        float *d5 = D + ((size_t)5 * g_mod_ntags + t) * hdim;
        const float *p1 = S + hdim;
        const float *p4 = S + (size_t)4 * hdim;
        const float *p3 = S + (size_t)3 * hdim;
        const float *p2 = S + (size_t)2 * hdim;
        const float *p5 = S + (size_t)5 * hdim;
        for (int i = 0; i < hdim; i++) {
            d0[i] = p1[i] + 1.0f;   /* scale_msa */
            d1[i] = S[i];           /* shift_msa */
            d2[i] = p2[i];          /* gate_msa  */
            d3[i] = p4[i] + 1.0f;   /* scale_mlp */
            d4[i] = p3[i];          /* shift_mlp */
            d5[i] = p5[i];          /* gate_mlp  */
        }
    }
    if (D == g_mod_host)
        wubumm_vk_buf_upload(vk, g_mod_rows, g_mod_host, bytes);
    if (getenv("H3_MOD_VERIFY")) {
        fprintf(stderr,
                "MODX hdim=%d mapped=%d  t0r0=%.6f t1r0=%.6f t2r0=%.6f t3r0=%.6f t4r0=%.6f t5r0=%.6f"
                "  expect t0=%.6f t1=%.6f t3=%.6f\n",
                hdim, g_mod_rows->mapped ? 1 : 0,
                D[0], D[(size_t)3 * hdim], D[(size_t)6 * hdim],
                D[(size_t)9 * hdim], D[(size_t)12 * hdim], D[(size_t)15 * hdim],
                params[hdim] + 1.0f, params[0], params[(size_t)4 * hdim] + 1.0f);
    }
}
/* GPU weight buffers for one block. File-scope so prepare_block_weights() can be called
 * from the prefetch thread (R2X stage) as well as inline from the block loop. */
/* THREAD-LOCAL (measured necessity, not theory): prepare_block_weights() assigns these and the block
 * loop reads them at dispatch time. If the prefetch thread sets them while the main thread is
 * recording dispatches, the main thread can bind the WRONG block's weight buffer - a silent wrong
 * latent, no crash. Each thread therefore owns its own copy; the main thread's assignments come from
 * its own prepare_block_weights()/parity selection and are unaffected by the worker. */
static __declspec(thread) wubumm_vk_buf_t *bq, *bk, *bv, *bo, *bfg, *bf1, *bf2, *scratch_f16, *gpu_qkw,
                       *norm1_w, *norm2_w, *i8_qkv, *sc_qkv, *i8_out, *sc_out,
                       *i8_fc1, *sc_fc1, *i8_fc2, *sc_fc2, *fg16, *f1_16, *f2_16;

/* ---- Resident INT8 weight set (H3_RESIDENT=N) --------------------------------------------
 * Measured on this machine (tools/bench_int8_stream.c, 4-step take): moving all 50 blocks'
 * weights costs 40.61 s; keeping N blocks resident and streaming the rest costs 32.46 s at N=16
 * (5.75 GB, verified 7533/8192 MiB via nvidia-smi). The read side is already free (LOADSPLIT
 * read=0.0ms), so all of that time is the GPU upload -- residency is the only way to keep it.
 *
 * Only the compact INT8 + scales are held resident (385 MB/block), NOT the f16 expansion
 * (693 MB/block): the dequant dispatch is cheap and reruns each step into the shared f16
 * buffers. That is what makes 16 blocks fit in 8 GB instead of 9.
 *
 * Default 0 = the original path, unchanged. */
/* Resident-block budget: how many of the 50 blocks keep their int8 weights in VRAM at once.
 * Overridable at compile time (-DH3_RES_MAX=n) so a low-VRAM card can trade re-uploads for
 * headroom instead of thrashing the WDDM budget invisibly. */
#ifndef H3_RES_MAX
#define H3_RES_MAX 20
#endif
static wubumm_vk_buf_t *res_i8_qkv[H3_RES_MAX], *res_sc_qkv[H3_RES_MAX],
                       *res_i8_out[H3_RES_MAX], *res_sc_out[H3_RES_MAX],
                       *res_i8_fc1[H3_RES_MAX], *res_sc_fc1[H3_RES_MAX],
                       *res_i8_fc2[H3_RES_MAX], *res_sc_fc2[H3_RES_MAX];
static unsigned char res_state[H3_RES_MAX];   /* 0=absent, 1=allocated+uploaded */
/* Shared (non-resident) buffers, saved so pointers can be restored for streamed blocks. */
/* Parity-1 copies of the two INT8 buffers that had no per-block slot. With these, block N+1 can be
 * uploaded into its own slot while block N computes - the prerequisite for moving the upload into the
 * prefetch thread. The int4 codes already had two parity slots for exactly this reason. */
static wubumm_vk_buf_t *i8_qkv_p1, *i8_out_p1;
/* Canonical (NON-TLS) handles for the small per-block tensors, plus parity-1 copies. The weight
 * pointers above are thread-local, so a thread that never bound them sees NULL - which is exactly
 * what would have happened to the prefetch thread's norm1_w/sc_* after the TLS change. Canonical
 * handles are what prepare_block_weights() binds from at entry, per block parity. ~500 KB total. */
static wubumm_vk_buf_t *c_norm1_w, *c_norm2_w, *c_sc_qkv, *c_sc_out, *c_sc_fc1, *c_sc_fc2;
static wubumm_vk_buf_t *c_norm1_w_p1, *c_norm2_w_p1, *c_sc_qkv_p1, *c_sc_out_p1,
                       *c_sc_fc1_p1, *c_sc_fc2_p1;
static wubumm_vk_buf_t *sh_i8_qkv, *sh_sc_qkv, *sh_i8_out, *sh_sc_out,
                       *sh_i8_fc1, *sh_sc_fc1, *sh_i8_fc2, *sh_sc_fc2;
/* i4g pack buffers (created on main thread when H3_GEMM_I4G; bound per-thread in
 * h3_bind_block_tls so the prefetch worker's pack_upload is not silently skipped). */
static wubumm_vk_buf_t *sh_i4_fc1, *sh_scg_fc1, *sh_i4_fc2, *sh_scg_fc2;
/* Shared copies of the remaining TLS weight pointers. prepare_block_weights repoints its
 * thread-local bq..bf2 from sh_* (line ~1418) but FORGOT scratch_f16/gpu_qkw/norm1_w/
 * norm2_w/fg16/f1_16/f2_16: a prefetch WORKER thread therefore staged uploads into a NULL
 * scratch_f16 destination and the replay segfaulted reading dst->offset (addr 0x40).
 * Set once at init (main thread), read-only afterwards. */
static wubumm_vk_buf_t *sh_scratch_f16, *sh_gpu_qkw, *sh_norm1_w, *sh_norm2_w,
                       *sh_fg16, *sh_f1_16, *sh_f2_16;

/* H3_GEMM_I4G: W4A8 tier. The int8 checkpoint is repacked on the host into int4 nibbles with
 * group-wise scales (G=64, 4.5 bits/weight) and uploaded into half-size buffers, then the three
 * FFN/attn GEMMs dispatch gemm_coopmat_i4g. Verified: the C packer is byte-identical to
 * tools/pack_i4.py (0/22,020,096 bytes, 0/688,128 scales) and the kernel reproduces the double
 * reference on real H3 weights at cos 0.999999976, 10-13 TFLOP/s vs 4 for per-row i4raw.
 * Off unless H3_GEMM_I4G=1, so the int8 and f16 paths are untouched by default. */
#define H3_I4G_GROUP_DEFAULT 64u
/* Group size for the W4A8 tier. The kernel takes G as a push constant and only requires G % 32 == 0,
 * so this is a host-side knob (H3_I4G_G=32|64|128) and needs no shader rebuild. G=64 was chosen from
 * weight-space cos on the int8 checkpoint; the end-to-end cost is measured, not assumed. */
static unsigned g_i4g_group = 0;
static unsigned h3_i4g_group(void) {
    if (!g_i4g_group) {
        const char *e = getenv("H3_I4G_G");
        unsigned g = e ? (unsigned)atoi(e) : H3_I4G_GROUP_DEFAULT;
        if (g < 32u || (g % 32u) || ((unsigned)(5376u % g)) || ((unsigned)(14336u % g))) g = H3_I4G_GROUP_DEFAULT;
        g_i4g_group = g;
    }
    return g_i4g_group;
}
static __declspec(thread) wubumm_vk_buf_t *i4_fc1, *scg_fc1, *i4_fc2, *scg_fc2;

/* Pack int8 weights (+ per-row scales) into int4 nibbles + [N, K/G] group scales and upload.
 * Rows are packed in place of the int8 layout, so a fused gate/up buffer keeps its row order and
 * a caller can point at the second half with a byte offset of FD*(H/2). */
/* STRIPED CACHE READ. The int4 cache holds 115.5 MB per block (fc1 codes 77 MB + fc2 38.5 MB) and
 * was read with a single fread, which is page-fault bound exactly like the mmap loader was: one
 * sequential reader measured 2.2 GB/s on a device that does 5.75 GB/s with several readers. This
 * lives INSIDE the load+upload span but outside both instruments (LOADSPLIT covers the int8 weight
 * reader, H3_UPLOAD_SPLIT covers the staging memcpy), which is why ~53 ms/block of a 98 ms span had
 * no instrument on it. H3_I4C_PF=N sets the stripe count (default 4, 1 = the old serial read). */
/* H3_I4C_TIME=1: the three stages of the cached int4 path, so the remainder of load+upload is not
 * guessed at again. read = striped fread, up_pk/up_sc = the codes and scales going to VRAM. */
static double g_i4c_rd_ms = 0.0, g_i4c_uppk_ms = 0.0, g_i4c_upsc_ms = 0.0;
/* ub_end = batch submit + fence wait. Without this the i4c instruments explained only ~40% of
 * load+upload, so the biggest stage in the span had no name. */
static double g_i4c_ubend_ms = 0.0;
extern double h3vk2_ubadd_ms(void);
extern double h3vk2_ubadd_bytes(void);
extern double h3vk2_ubadd_calls(void);
extern double h3vk2_ubadd_small(void);
extern double h3vk2_ubadd_smallbytes(void);
extern double h3vk2_ubadd_max(void);

typedef struct { const char *path; long long off; uint8_t *dst; size_t bytes; int ok; } i4c_job_t;

static DWORD WINAPI i4c_stripe_worker(LPVOID p) {
    i4c_job_t *j = (i4c_job_t *)p;
    FILE *f = fopen(j->path, "rb");
    if (!f) { j->ok = 0; return 0; }
    if (_fseeki64(f, j->off, SEEK_SET) != 0) { fclose(f); j->ok = 0; return 0; }
    size_t got = fread(j->dst, 1, j->bytes, f);
    fclose(f);
    j->ok = (got == j->bytes);
    return 0;
}

static int i4c_read_region(const char *path, long long off, uint8_t *dst, size_t bytes) {
    static int nt = -1;
    if (nt < 0) {
        const char *e = getenv("H3_I4C_PF");
        nt = e ? atoi(e) : 8;          /* measured: 8 beats 4 by ~200 ms, 1 is the old serial read */
        if (nt < 1) nt = 1;
        if (nt > 16) nt = 16;
    }
    if (nt <= 1 || bytes < ((size_t)4 << 20)) {
        FILE *f = fopen(path, "rb");
        if (!f) return 0;
        int ok = (_fseeki64(f, off, SEEK_SET) == 0) && (fread(dst, 1, bytes, f) == bytes);
        fclose(f);
        return ok;
    }
    i4c_job_t j[16];
    HANDLE th[16];
    size_t per = (bytes / (size_t)nt) & ~(size_t)4095;   /* keep stripes page-aligned */
    int ok = 1;
    for (int i = 0; i < nt; i++) {
        size_t b = (i == nt - 1) ? (bytes - per * (size_t)(nt - 1)) : per;
        j[i].path = path; j[i].off = off + (long long)(per * (size_t)i);
        j[i].dst = dst + per * (size_t)i; j[i].bytes = b; j[i].ok = 0;
        th[i] = (i == 0) ? NULL : CreateThread(NULL, 0, i4c_stripe_worker, &j[i], 0, NULL);
    }
    i4c_stripe_worker(&j[0]);                      /* this thread takes stripe 0 */
    for (int i = 1; i < nt; i++) {
        if (th[i]) { WaitForSingleObject(th[i], INFINITE); CloseHandle(th[i]); }
        else       { i4c_stripe_worker(&j[i]); }   /* CreateThread failed: do it here, never silently skip */
    }
    for (int i = 0; i < nt; i++) if (!j[i].ok) ok = 0;
    return ok;
}

static uint8_t *g_i4c_pk[2][2];        /* [bl & 1][tidx]; tidx 0 = fc1, 1 = fc2 */
static float   *g_i4c_sc[2][2];
static size_t   g_i4c_pkc[2][2], g_i4c_scc[2][2];
static void i4c_cache_path(char *out, size_t cap, const char *cdir, int bl, int N, int K);
static const char *i4c_dir(void);

/* CODES READ-AHEAD. Reads block n+1's codes into the parity buffers while block n computes.
 * Protocol is deliberately dumb so it cannot repeat the earlier failure: state is PER PARITY and
 * holds the exact block number stored in that parity's buffers (-1 = nothing). A consumer trusts it
 * only on an exact match, and joins its own parity's worker first. Every failure path falls back to
 * the synchronous read, so a broken worker costs time, never correctness. Source-buffer reuse is
 * safe per Khronos' staging rule (see the note above the buffers). Files only; no Vulkan calls. */
static HANDLE g_pre_th[2] = { NULL, NULL };
static volatile LONG g_pre_have[2] = { -1, -1 };
static int g_i4c_dim[2][2];            /* [tidx] = {N, K}, set on first use */

static DWORD WINAPI i4c_pre_worker(LPVOID pv) {
    int bl = (int)(intptr_t)pv;
    int par = bl & 1;
    const char *cdir = i4c_dir();
    if (!cdir) return 0;
    for (int t = 0; t < 2; t++) {
        int N = g_i4c_dim[t][0], K = g_i4c_dim[t][1];
        if (N <= 0 || K <= 0) return 0;
        if (!g_i4c_pk[par][t] || !g_i4c_sc[par][t]) return 0;      /* consumer sizes them first */
        size_t pkb = (size_t)N * (size_t)(K / 2);
        size_t scb = (size_t)N * (size_t)(K / (int)h3_i4g_group()) * sizeof(float);
        char p[600];
        i4c_cache_path(p, sizeof p, cdir, bl, N, K);
        if (!i4c_read_region(p, 0, (uint8_t *)g_i4c_sc[par][t], scb)) return 0;
        if (!i4c_read_region(p, (long long)scb, g_i4c_pk[par][t], pkb)) return 0;
    }
    InterlockedExchange(&g_pre_have[par], (LONG)bl);
    return 0;
}

static void i4c_pre_start(int bl) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("H3_I4C_PRELOAD"); on = !(e && atoi(e) == 0); }
    if (!on || bl < 0) return;
    int par = bl & 1;
    if (g_pre_th[par]) { WaitForSingleObject(g_pre_th[par], INFINITE); CloseHandle(g_pre_th[par]); g_pre_th[par] = NULL; }
    g_pre_th[par] = CreateThread(NULL, 0, i4c_pre_worker, (LPVOID)(intptr_t)bl, 0, NULL);
}

/* 1 only when this block's codes are known to be sitting in its parity buffers. */
static int i4c_pre_take(int bl) {
    int par = bl & 1;
    if (g_pre_th[par]) { WaitForSingleObject(g_pre_th[par], INFINITE); CloseHandle(g_pre_th[par]); g_pre_th[par] = NULL; }
    return (g_pre_have[par] == (LONG)bl);
}

/* PERSISTENT SOURCE BUFFERS. The codes path allocated and freed ~130 MB per block. These are the
 * SOURCE of a memcpy into the upload staging buffer, and Khronos' staging guidance makes the source
 * reusable the moment that memcpy returns - only the staging side must survive until the copy
 * completes. Reused across blocks by parity, so block N and N+2 share a buffer (they are never in
 * flight together: ub_add memcpys synchronously inside the block). One change at a time: the
 * preload thread and the cache-path helper are NOT reintroduced here. */
/* Path construction, factored out and already hash-verified in isolation. */
/* H3_I4_CACHE is a DIRECTORY. Legacy boolean values "0"/"1" (old scripts) mean
 * unset -- treating "1" as a relative dir silently disabled the cache for every
 * take (555 ms/block pack + 24 s/block cold mmap faults in step 1). */
static const char *i4c_dir(void) {
    const char *d = getenv("H3_I4_CACHE");
    if (!d || !*d || !strcmp(d, "0") || !strcmp(d, "1")) return NULL;
    return d;
}
static void i4c_cache_path(char *out, size_t cap, const char *cdir, int bl, int N, int K) {
    const char *stamp = getenv("H3_I4_CACHE_STAMP");
    snprintf(out, cap, "%s/i4_%s_bl%03d_N%d_K%d_G%u.bin", cdir,
             (stamp && *stamp) ? stamp : "nostamp", bl, N, K, h3_i4g_group());
}


/* ub != NULL: the codes and scales join the caller's open ubatch and are submitted by its ub_end,
 * so they cost ZERO extra round trips. ub == NULL keeps the old pair of blocking uploads (A/B).
 * Calls come fc1 then fc2 for a block; each uploads its own codes and scales into its own VRAM slot. */
/* zero-copy bind (implemented in src/wubumm_vk2.c; proven by build/spike_zerocopy.c) */
extern int wubumm_vk_buf_import_file(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, const char *path,
                                     size_t offset, size_t size);
extern void wubumm_vk_buf_adopt(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *dst, const wubumm_vk_buf_t *src);
extern int wubumm_vk_upload_batch_add_buf(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *dst, size_t dst_off,
                                          VkBuffer src, size_t src_off, size_t size);

static void h3_i4g_pack_upload(h3vk2_ubatch *ub, wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *dst, wubumm_vk_buf_t *dsc,
                              const int8_t *w, const float *rs, int N, int K, unsigned slot, int bl, int tidx) {
    /* w/rs may be NULL: a warm H3_I4_CACHE hit supplies the codes without the int8 tensors. */
    if (!vk || !dst || !dsc || (K % (int)h3_i4g_group())) return;
    const int NG = K / (int)h3_i4g_group();
    const size_t pk_bytes = (size_t)N * (size_t)(K / 2);
    const size_t sc_bytes = (size_t)N * (size_t)NG * sizeof(float);
    int par = bl & 1;
    g_i4c_dim[tidx][0] = N; g_i4c_dim[tidx][1] = K;
    int pre = i4c_pre_take(bl);          /* joins this parity's worker, exact-match check */
    if (g_i4c_pkc[par][tidx] < pk_bytes) {
        uint8_t *np = (uint8_t *)realloc(g_i4c_pk[par][tidx], pk_bytes);
        if (!np) return;
        g_i4c_pk[par][tidx] = np; g_i4c_pkc[par][tidx] = pk_bytes;
    }
    if (g_i4c_scc[par][tidx] < sc_bytes) {
        float *ns = (float *)realloc(g_i4c_sc[par][tidx], sc_bytes);
        if (!ns) return;
        g_i4c_sc[par][tidx] = ns; g_i4c_scc[par][tidx] = sc_bytes;
    }
    uint8_t *pk = g_i4c_pk[par][tidx];
    float   *sc = g_i4c_sc[par][tidx];
    /* OFFLINE PACK CACHE (H3_I4_CACHE=<dir>). Packing 368 MB per block costs 555 ms and is the
     * entire reason the int4 tier measured 2.1x SLOWER than int8 (43.0 s vs 20.4 s, 50 blocks).
     * The codes depend only on (block, N, K, G) and the checkpoint, so they belong on disk, exactly
     * like tela's quantize.py / Nunchaku's pre-packed checkpoints. Key includes bl so blocks never
     * alias; a truncated or absent file simply falls through to pack+write. */
    const char *cdir = i4c_dir();
    char cpath[600];
    int from_cache = 0;
    if (cdir) {
        i4c_cache_path(cpath, sizeof cpath, cdir, bl, N, K);
        if (getenv("H3_ZC")) {
            /* ZERO-COPY: bind the pack file directly as the GEMM's weight buffers. Removes the
             * 47 ms/block CPU memcpy AND the pack read. Layout on disk is [scales][codes] and both
             * regions are page aligned (9,633,792 and 77,070,336 for fc1), so each side imports
             * straight from the mapping. Falls back to the copy path on any failure. */
            /* Import the file once (CPU never copies 331 MiB), then have the COPY ENGINE move it into
             * the existing VRAM buffers inside this block's upload batch. Direct shader binding of
             * imported host memory DEVICE-LOSTS on this GPU (-4), so the transfer engine must be the
             * only consumer. Requires an open batch; otherwise fall through to the CPU copy path. */
            wubumm_vk_buf_t _tsc = {0}, _tpk = {0};
            if (ub &&
                wubumm_vk_buf_import_file(vk, &_tsc, cpath, 0, sc_bytes) == 0 &&
                wubumm_vk_buf_import_file(vk, &_tpk, cpath, sc_bytes, pk_bytes) == 0 &&
                wubumm_vk_upload_batch_add_buf(vk, dst, slot ? pk_bytes : 0, _tpk.buffer, 0, pk_bytes) == 0 &&
                wubumm_vk_upload_batch_add_buf(vk, dsc, slot ? sc_bytes : 0, _tsc.buffer, 0, sc_bytes) == 0) {
                static int _zc_shown = 0;
                if (!_zc_shown) { _zc_shown = 1; fprintf(stderr, "H3-ZC: GPU-pull weights ON -> %s\n", cpath); }
                return;
            }
            static int _zc_warn = 0;
            if (!_zc_warn) { _zc_warn = 1; fprintf(stderr, "H3-ZC: import failed, using copy path\n"); }
        }
        if (pre) from_cache = 1;
        /* Layout on disk: [scales][codes]. Steady state this is a no-op (the worker already placed
         * the bytes); the striped read remains as the fallback and is itself the fast path. */
        if (!from_cache) {
            double _r0 = h3_now_s();
            int ok_s = i4c_read_region(cpath, 0, (uint8_t *)sc, sc_bytes);
            int ok_p = ok_s && i4c_read_region(cpath, (long long)sc_bytes, (uint8_t *)pk, pk_bytes);
            g_i4c_rd_ms += (h3_now_s() - _r0) * 1000.0;
            if (ok_s && ok_p) from_cache = 1;
        }
    }
    if (!from_cache) {
        if (!w || !rs) {
            static int warned = 0;
            if (!warned) { warned = 1; fprintf(stderr, "I4CACHE: miss and no int8 weights for bl=%d (skipped reads?) -- cannot pack\n", bl); }
            return;
        }
        h3vk2_i4_pack(w, rs, N, K, (int)h3_i4g_group(), pk, sc);
        if (cdir && *cdir) {
            FILE *fw = fopen(cpath, "wb");
            if (fw) {
                if (fwrite(sc, 1, sc_bytes, fw) != sc_bytes || fwrite(pk, 1, pk_bytes, fw) != pk_bytes)
                    fprintf(stderr, "I4CACHE: short write %s\n", cpath);
                fclose(fw);
            }
        }
    }
    if (getenv("H3_I4G_CACHE_TRACE") || getenv("H3_TIMING"))
        fprintf(stderr, "I4CACHE bl=%d N=%d K=%d %s\n", bl, N, K, from_cache ? "hit" : "packed");
    if (getenv("H3_I4G_CORRUPT")) {
        /* falsification probe: if the kernel really executes, scaling every group scale by 1.5 must
         * change the result. If the output stays bit-identical to v6, the dispatch performs no work. */
        for (size_t z = 0; z < sc_bytes / sizeof(float); z++) sc[z] *= 1.5f;
    }
    /* slot == block parity: block N and N+1 must never share these bytes (see the alloc note). */
    wubumm_vk_buf_t dv = *dst, sv = *dsc;
    dv.offset += (uint32_t)(slot ? pk_bytes : 0u);
    sv.offset += (uint32_t)(slot ? sc_bytes : 0u);
    {   double _u0 = h3_now_s();
        if (ub) {
            /* Recorded into the batch the caller already opened; its ub_end submits these copies
             * together with the block's other weights, so they cost no extra round trip. Khronos'
             * staging-lifetime rule is met because the batch's own fence covers its one staging
             * region before anything reuses it. */
            /* The slot-parity offset must travel as an OFFSET, not as a modified stack copy of the
             * buffer: ub_add retains the buffer pointer, so a stack copy dangles (that crashed), and
             * passing the raw buffer drops the offset (that silently shared bytes between blocks N
             * and N+1 - caught by the latent hash). add_off adds off on top of buf->offset. */
            h3vk2_ub_add_off(ub, vk, dst, slot ? (size_t)pk_bytes : (size_t)0, pk, pk_bytes);
            h3vk2_ub_add_off(ub, vk, dsc, slot ? (size_t)sc_bytes : (size_t)0, sc, sc_bytes);
            g_i4c_uppk_ms += (h3_now_s() - _u0) * 1000.0;
        } else {
            wubumm_vk_buf_upload(vk, &dv, pk, pk_bytes);
            g_i4c_uppk_ms += (h3_now_s() - _u0) * 1000.0;
            _u0 = h3_now_s();
            wubumm_vk_buf_upload(vk, &sv, sc, sc_bytes);
            g_i4c_upsc_ms += (h3_now_s() - _u0) * 1000.0;
        }
    }
    if (getenv("H3_I4C_TIME"))
        fprintf(stderr, "I4CT bl=%d N=%d K=%d %s read=%.1fms up_pk=%.1fms up_sc=%.1fms ubend=%.1fms ubadd=%.1fms ubaddMB=%.0f calls=%.0f small=%.0f/%.0fKB max=%.0fKB (cum)\n",
                bl, N, K, from_cache ? "hit" : "pack", g_i4c_rd_ms, g_i4c_uppk_ms, g_i4c_upsc_ms, g_i4c_ubend_ms,
                h3vk2_ubadd_ms(), h3vk2_ubadd_bytes() / 1048576.0,
                h3vk2_ubadd_calls(), h3vk2_ubadd_small(), h3vk2_ubadd_smallbytes() / 1024.0, h3vk2_ubadd_max() / 1024.0);
    if (getenv("H3_I4G_VERIFY")) {
        /* Round-trip what the kernel will actually read. Reasoning about the layout has been
         * wrong three times; the bytes in VRAM are the only authority. */
        uint8_t *chk = (uint8_t *)malloc(pk_bytes);
        float   *chs = (float   *)malloc(sc_bytes);
        if (chk) {
            wubumm_vk_buf_download(vk, &dv, chk, pk_bytes);
            size_t bad = 0, first = (size_t)-1;
            for (size_t z = 0; z < pk_bytes; z++) if (chk[z] != pk[z]) { if (first == (size_t)-1) first = z; bad++; }
            fprintf(stderr, "I4GVER pk N=%d K=%d slot=%u bytes=%zu bad=%zu first=%zd ",
                    N, K, slot, pk_bytes, bad, (ptrdiff_t)first);
            free(chk);
        }
        if (chs) {
            wubumm_vk_buf_download(vk, &sv, chs, sc_bytes);
            size_t nf = sc_bytes / sizeof(float), bads = 0, fs = (size_t)-1;
            for (size_t z = 0; z < nf; z++) if (chs[z] != sc[z]) { if (fs == (size_t)-1) fs = z; bads++; }
            fprintf(stderr, "I4GVER sc N=%d slot=%u n=%zu bad=%zu first=%zd ",
                    N, slot, nf, bads, (ptrdiff_t)fs);
            free(chs);
        }
    }
    /* pk/sc are g_i4c_*; never freed here. Kick the next block's read-ahead after the block's last
     * tensor, so it overlaps this block's compute and the next block's upload. */
    if (tidx == 1) i4c_pre_start(bl + 1);
}
/* The F32 dequantised tier the GEMM actually reads for an INT8 checkpoint. Pinning this is what
 * removes the per-step dequant; pinning the INT8 source (the first attempt) removed only the PCIe
 * upload, which was never the cost. 7 buffers per block, ~1.54 GB. */
static wubumm_vk_buf_t *res_f32[H3_RES_MAX][7];
static wubumm_vk_buf_t *sh_bq, *sh_bk, *sh_bv, *sh_bo, *sh_bfg, *sh_bf1, *sh_bf2;

/* Offsets of each weight matrix inside scratch_f16, PUBLISHED from prepare_block_weights so the
 * block loop can build f16 buffer views for the cooperative-matrix path.
 *
 * These must be COPIES, not the live cursors: those are per-call locals that reset to 0 for every
 * block, which is exactly what keeps every block's weights at the same stable offsets. Promoting
 * sc_elem itself to file scope made it accumulate across blocks and sent block 1's weights past
 * block 0's - a silent wrong-weights run, not a crash. */
uint32_t g_qkv_src = 0, g_out_src = 0, g_fc1_src = 0, g_fc2_src = 0;
/* Dedicated f16 out_proj weight buffer. Allocated ONCE at startup, never inside the block loop:
 * creating a buffer while a command buffer is recording can stall waiting for device idle, which
 * presents exactly like the hang this replaces. */
static wubumm_vk_buf_t *g_bo16 = NULL;
/* DEVICE-SIDE PARITY for the f16 weight scratch. Right now block N+1's weights are written into
 * the same memory block N's dispatches read, which is why the replay DMA must finish before the
 * block can start and can never overlap compute. Giving odd/even blocks their own half of the
 * buffer removes that dependency.
 *
 * The base is derived from the block index at each use site, NOT from a mutable global: the
 * prefetch thread prepares block N+1 while the main thread reads block N, so a global "current
 * parity" would race and hand one thread the other's slot - the same class of silent
 * wrong-weights failure the g_*_src comment above documents. g_par_elems is written once at
 * allocation and only read afterwards. */

int g_f16_weights_ready = 0;
/* Set once an i8 checkpoint has been dequantised into the f16 staging that the coopmat GEMMs bind.
 * On an i8 file every wubumm_st_get_raw(..., ST_DTYPE_F16) is NULL, so the guards that ask for
 * bw->*_f16 can never fire and all GEMMs fall to the fp32 shader. This flag is the i8 route into
 * the same tensor-core path. */
int g_i8_f16_ready = 0;
/* End-of-compute timestamp of the previous block, for the inter-block gap probe. */
double g_t_prev_done = 0.0;
/* End-of-body marker: separates "between iterations" from "inside the next block's head". */
double g_t_tail = 0.0;

/* Bind THIS thread's thread-local weight pointers for block bl, without uploading anything.
 * Needed because the main thread no longer runs prepare_block_weights() for blocks the prefetch
 * thread uploaded - without this it kept block 0's slot forever (measured: sha 0873a13535f0a7aa). */
static void h3_bind_block_tls(int bl) {
    int par = (bl & 1);
    norm1_w = par ? c_norm1_w_p1 : c_norm1_w;
    norm2_w = par ? c_norm2_w_p1 : c_norm2_w;
    sc_qkv  = par ? c_sc_qkv_p1  : c_sc_qkv;
    sc_out  = par ? c_sc_out_p1  : c_sc_out;
    sc_fc1  = par ? c_sc_fc1_p1  : c_sc_fc1;
    sc_fc2  = par ? c_sc_fc2_p1  : c_sc_fc2;
    i8_qkv  = par ? i8_qkv_p1 : sh_i8_qkv;
    i8_out  = par ? i8_out_p1 : sh_i8_out;
    i8_fc1  = sh_i8_fc1;
    i8_fc2  = sh_i8_fc2;
    /* i4g pack buffers: created on the init (main) thread; without this bind the prefetch
     * worker's TLS copies stay NULL and pack_upload is silently skipped there (stale VRAM). */
    i4_fc1 = sh_i4_fc1; scg_fc1 = sh_scg_fc1; i4_fc2 = sh_i4_fc2; scg_fc2 = sh_scg_fc2;
}

/* Weight preparation for one block: INT8+GPU-dequant branch, or the F16/F32 branch plus
 * the widening passes. Extracted verbatim from the block loop so the same code path can
 * run on the prefetch thread (R2X stage/replay) instead of only inline under compute. */
/* ---- CodecOPSD LoRA fold (H3_LORA=<safetensors>): W += (alpha/r) * B@A per targeted linear ---- */
static wubumm_st_t *g_lora_st = NULL;
static float g_lora_scale = 1.0f;
static float g_lora_alpha_v = 128.0f;
static int g_lora_tried = 0;
static void h3_lora_open_once(void) {
    if (g_lora_tried) return;
    g_lora_tried = 1;
    const char *lp = getenv("H3_LORA");
    if (!lp || !*lp) return;
    float alpha = 128.0f;
    FILE *fh = fopen(lp, "rb");
    if (fh) {
        uint64_t hlen = 0;
        if (fread(&hlen, 8, 1, fh) == 1 && hlen < (1u << 24)) {
            char *hdr = malloc((size_t)hlen + 1);
            if (hdr && fread(hdr, 1, (size_t)hlen, fh) == (size_t)hlen) {
                hdr[hlen] = 0;
                const char *m = strstr(hdr, "\"lora_alpha\"");
                if (m) { const char *c = strchr(m, ':'); if (c) { c++; while (*c == ' ' || *c == '"' || *c == '\t') c++; alpha = (float)atof(c); } }
            }
            free(hdr);
        }
        fclose(fh);
    }
    g_lora_st = wubumm_st_open(lp);
    if (!g_lora_st) { fprintf(stderr, "FATAL: H3_LORA=%s cannot open\n", lp); exit(2); }
    const char *sc = getenv("H3_LORA_SCALE");
    float mult = sc ? atof(sc) : 1.0f;
    fprintf(stderr, "LORA: %s alpha=%.1f mult=%.3f (scale=alpha/r per tensor)\n", lp, alpha, mult);
    g_lora_scale = mult;
    g_lora_alpha_v = alpha;
}
/* delta = B_lora[out,r] @ A_lora[r,in]; W += scale*delta. Coopmat f16cm (C=A*B^T, f32 out)
 * with shader-33 fallback; fc1's 2*FD rows split in half when the %128 guard needs it. */
static void h3_lora_add_cm(wubumm_vk_ctx_t *vk, const float *A, const float *B, float *W, int out, int in, int r, float scale) {
    uint16_t *Ah = malloc((size_t)in * r * sizeof(uint16_t));
    for (int i = 0; i < in; i++)
        for (int k = 0; k < r; k++) Ah[(size_t)i * r + k] = f2h(A[(size_t)k * in + i]);
    wubumm_vk_buf_t *gy = wubumm_vk_buf_create(vk, (size_t)in * r * sizeof(uint16_t), 0);
    wubumm_vk_buf_upload(vk, gy, Ah, (size_t)in * r * sizeof(uint16_t));
    free(Ah);
    /* Single GEMM per matrix by default (the earlier 1024-row chunking was caution from a
     * misdiagnosed OOM whose real cause was batch-record capture, fixed by the suspend
     * above). H3_LORA_CHUNK rows overrides (diagnostic A/B vs numpy reference). */
    const int CH = (getenv("H3_LORA_CHUNK") && atoi(getenv("H3_LORA_CHUNK")) > 0)
                   ? atoi(getenv("H3_LORA_CHUNK")) : (1 << 30);
    for (int m0 = 0; m0 < out; m0 += CH) {
        int rows = out - m0 < CH ? out - m0 : CH;
        uint16_t *Bh = malloc((size_t)rows * r * sizeof(uint16_t));
        for (int64_t i = 0; i < (int64_t)rows * r; i++) Bh[i] = f2h(B[(size_t)m0 * r + i]);
        wubumm_vk_buf_t *gx = wubumm_vk_buf_create(vk, (size_t)rows * r * sizeof(uint16_t), 0);
        wubumm_vk_buf_t *gc = wubumm_vk_buf_create(vk, (size_t)rows * in * sizeof(float), 0);
        if (!gx || !gc) { fprintf(stderr, "FATAL: LoRA fold buffer alloc failed (rows=%d)\n", rows); exit(2); }
        wubumm_vk_buf_upload(vk, gx, Bh, (size_t)rows * r * sizeof(uint16_t));
        free(Bh);
        int rc = wubumm_vk_gemm_coopmat_v6(vk, gc, gx, gy, (uint32_t)rows, (uint32_t)in, (uint32_t)r);
        wubumm_vk_buf_destroy(vk, gx);
        if (rc != 0) { wubumm_vk_buf_destroy(vk, gc); fprintf(stderr, "FATAL: LoRA fold GEMM rc=%d (rows=%d)\n", rc, rows); exit(2); }
        wubumm_vk_wait(vk);
        float *delta = malloc((size_t)rows * in * sizeof(float));
        wubumm_vk_buf_download(vk, gc, delta, (size_t)rows * in * sizeof(float));
        wubumm_vk_buf_destroy(vk, gc);
        float *Wt = W + (size_t)m0 * in;
        for (int64_t i = 0; i < (int64_t)rows * in; i++) Wt[i] += scale * delta[i];
        free(delta);
    }
    wubumm_vk_buf_destroy(vk, gy);
}
static void h3_lora_add(wubumm_vk_ctx_t *vk, const float *A, const float *B, float *W, int out, int in, int r, float scale) {
    if ((out % 128) == 0 && (in % 128) == 0 && (r % 16) == 0) {
        h3_lora_add_cm(vk, A, B, W, out, in, r, scale);
        return;
    }
    if ((out % 2) == 0 && ((out / 2) % 128) == 0 && (in % 128) == 0) {
        h3_lora_add_cm(vk, A, B, W, out / 2, in, r, scale);
        h3_lora_add_cm(vk, A, B + (size_t)(out / 2) * r, W + (size_t)(out / 2) * in, out / 2, in, r, scale);
        return;
    }
    /* shader-33 fallback (any shape) */
    float *At = malloc((size_t)in * r * sizeof(float));
    for (int i = 0; i < in; i++)
        for (int k = 0; k < r; k++) At[(size_t)i * r + k] = A[(size_t)k * in + i];
    wubumm_vk_buf_t *gx = wubumm_vk_buf_create(vk, (size_t)out * r * sizeof(float), 0);
    wubumm_vk_buf_t *gy = wubumm_vk_buf_create(vk, (size_t)in * r * sizeof(float), 0);
    wubumm_vk_buf_t *gc = wubumm_vk_buf_create(vk, (size_t)out * in * sizeof(float), 0);
    wubumm_vk_buf_upload(vk, gx, B, (size_t)out * r * sizeof(float));
    wubumm_vk_buf_upload(vk, gy, At, (size_t)in * r * sizeof(float));
    free(At);
    { uint32_t p[] = {(uint32_t)out, (uint32_t)in, (uint32_t)r, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {gx, gy, gc};
      wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, (in + 63) / 64, (out + 63) / 64, 1); }
    wubumm_vk_wait(vk);
    float *delta = malloc((size_t)out * in * sizeof(float));
    wubumm_vk_buf_download(vk, gc, delta, (size_t)out * in * sizeof(float));
    wubumm_vk_buf_destroy(vk, gx); wubumm_vk_buf_destroy(vk, gy); wubumm_vk_buf_destroy(vk, gc);
    for (int64_t i = 0; i < (int64_t)out * in; i++) W[i] += scale * delta[i];
    free(delta);
}
static float *h3_lora_get(const char *nm, int64_t want, const char *what) {
    int64_t cnt = 0;
    float *t = wubumm_st_get_f32(g_lora_st, nm, &cnt);
    if (!t && cnt == 0) return NULL;   /* tensor absent in this LoRA (partial block coverage): skip */
    if (!t || cnt != want) {
        fprintf(stderr, "FATAL: LoRA %s (%s) want %lld elems got %lld -- tensor map mismatch\n", what, nm, (long long)want, (long long)cnt);
        exit(2);
    }
    return t;
}
static void h3_lora_fold_block(wubumm_vk_ctx_t *vk, wubumm_st_t *st, int bi, BlockWeights *bw) {
    h3_lora_open_once();
    if (!g_lora_st || bw->lora_folded) return;
    /* Serialize folds: the prefetch worker and the main thread can prepare different blocks
     * concurrently; simultaneous fold GEMM buffer churn corrupted the allocator (SEGV). */
    static volatile long g_lora_lock_init = 0;
    static CRITICAL_SECTION g_lora_lock;
    if (InterlockedCompareExchange(&g_lora_lock_init, 1, 0) == 0) InitializeCriticalSection(&g_lora_lock);
    EnterCriticalSection(&g_lora_lock);
    wubumm_vk_batch_suspend(1);   /* fold GEMMs must execute now, not land in another thread's record batch */
    if (bw->qkv_i8 || bw->out_i8 || bw->fc1_i8 || bw->fc2_i8) {
        fprintf(stderr, "FATAL: H3_LORA requires the f32/f16 weight path (raw i8 buffers present for block %d; unset H3_DIT_I4 / gpu_dequant envs)\n", bi);
        exit(2);
    }
    char nm[256];
    const int R = 128;
    const float s = g_lora_scale * (g_lora_alpha_v / (float)R);
    /* Each family folds on a host f32 array: bw->* directly on the f32 path, or a fresh
     * f32 copy of the checkpoint tensor on the f16-widen path (converted back to a NEW
     * f16 buffer, the sim_i8_roundtrip precedent -- the mmap view itself is never written). */
    struct { const char *mod; const char *suffix; float *W; const uint16_t *W16; uint16_t **W16p; int out, in; } jobs[] = {
        { "attn.to_q", "attn.qkv_proj.weight", bw->qkv, bw->qkv_f16, (uint16_t **)&bw->qkv_f16, IH, H },
        { "attn.to_k", "attn.qkv_proj.weight", bw->qkv + (size_t)IH * H, bw->qkv_f16, NULL, IH, H },
        { "attn.to_v", "attn.qkv_proj.weight", bw->qkv + (size_t)2 * IH * H, bw->qkv_f16, NULL, IH, H },
        { "attn.to_out.0", "attn.out_proj.weight", bw->out, bw->out_f16, (uint16_t **)&bw->out_f16, H, IH },
        { "ff.net.0.proj", "mlp.fc1.weight", bw->fc1, bw->fc1_f16, (uint16_t **)&bw->fc1_f16, 2 * FD, H },
        { "ff.net.2", "mlp.fc2.weight", bw->fc2, bw->fc2_f16, (uint16_t **)&bw->fc2_f16, H, FD },
    };
    float *owned32[4] = {0, 0, 0, 0}; /* per-family f32 copies (qkv, out, fc1, fc2) */
    const int fam_of[6] = {0, 0, 0, 1, 2, 3};
    const int64_t fam_elems[4] = {(int64_t)3 * IH * H, (int64_t)H * IH, (int64_t)2 * FD * H, (int64_t)H * FD};
    for (size_t j = 0; j < sizeof jobs / sizeof jobs[0]; j++) {
        int fam = fam_of[j];
        float *W = jobs[j].W;
        if (jobs[j].W16 && !owned32[fam]) {
            /* first slice of this family: materialize the whole family in f32 */
            snprintf(nm, sizeof nm, "blocks.%d.%s", bi, jobs[j].suffix);
            int64_t cnt = 0;
            owned32[fam] = wubumm_st_get_f32(st, nm, &cnt);
            if (!owned32[fam] || cnt != fam_elems[fam]) {
                fprintf(stderr, "FATAL: LoRA fold: base tensor %s want %lld elems got %lld\n", nm, (long long)fam_elems[fam], (long long)cnt);
                exit(2);
            }
        }
        if (owned32[fam]) {
            size_t off = (j <= 2) ? (size_t)j * IH * H : 0;   /* q=0, k=IH*H, v=2*IH*H slices */
            W = owned32[fam] + off;
        }
        snprintf(nm, sizeof nm, "transformer_blocks.%d.%s.lora_A.weight", bi, jobs[j].mod);
        float *A = h3_lora_get(nm, (int64_t)R * jobs[j].in, jobs[j].mod);
        if (!A) { if (getenv("H3_LORA_DEBUG")) fprintf(stderr, "LORA: block %d %s absent, skipped\n", bi, jobs[j].mod); continue; }
        snprintf(nm, sizeof nm, "transformer_blocks.%d.%s.lora_B.weight", bi, jobs[j].mod);
        float *B = h3_lora_get(nm, (int64_t)jobs[j].out * R, jobs[j].mod);
        if (!B) { free(A); continue; }
        h3_lora_add(vk, A, B, W, jobs[j].out, jobs[j].in, R, s);
        free(A); free(B);
    }
    for (int fam = 0; fam < 4; fam++) {
        if (!owned32[fam]) continue;
        uint16_t **dst = fam == 0 ? (uint16_t **)&bw->qkv_f16 : fam == 1 ? (uint16_t **)&bw->out_f16
                       : fam == 2 ? (uint16_t **)&bw->fc1_f16 : (uint16_t **)&bw->fc2_f16;
        uint16_t *nh = malloc((size_t)fam_elems[fam] * sizeof(uint16_t));
        if (!nh) { fprintf(stderr, "FATAL: LoRA fold: OOM converting family %d (%lld elems)\n", fam, (long long)fam_elems[fam]); exit(2); }
        for (int64_t i = 0; i < fam_elems[fam]; i++) nh[i] = f2h(owned32[fam][i]);
        if (bw->lora_owned_mask & (1u << fam)) free(*dst);   /* previous folded generation */
        *dst = nh;
        bw->lora_owned_mask |= (1u << fam);
        free(owned32[fam]);
    }
    if (bi < 2 || getenv("H3_LORA_DEBUG"))
        fprintf(stderr, "LORA: folded block %d (scale=%.4f)\n", bi, s);
    if (bi == 0 && getenv("H3_LORA_DUMP")) {
        /* dump folded qkv f16 rows [0..1024) for numpy-reference adjudication */
        const char *dp = getenv("H3_LORA_DUMP");
        FILE *df = fopen(dp, "wb");
        if (df) { fwrite(bw->qkv_f16, sizeof(uint16_t), (size_t)1024 * H, df); fclose(df); }
    }
    bw->lora_folded = 1;
    wubumm_vk_batch_suspend(0);
    LeaveCriticalSection(&g_lora_lock);
}

#if defined(_M_X64)
#include <immintrin.h> /* F16C converts in pi3_fold_block_gpu */
#endif
static float pi3_h2f1(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (!mant) return sign ? -0.0f : 0.0f;
        exp = 1;
        while (!(mant & 0x400u)) { mant <<= 1; exp--; }
        mant &= 0x3ffu;
        bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &bits, 4); return f;
}
static void pi3_h2f32(const uint16_t *src, float *dst, size_t n) {
#if defined(_M_X64)
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i))));
    for (; i < n; i++) dst[i] = pi3_h2f1(src[i]);
#else
    for (size_t i = 0; i < n; i++) dst[i] = pi3_h2f1(src[i]);
#endif
}
/* Folded-pack cache (H3_PI3_PACK_DIR + H3_I4_CACHE_STAMP): after the GPU fold, fc1/fc2
 * copies are quantized to int8+row scales so h3_i4g_pack_upload packs AND writes the
 * folded packs; later runs hit i4_skip and load 150MB/block packs instead of re-folding
 * f16 views. Stamp must distinguish adapter+scale (script derives it). */
static int pi3_pack_have(int bi, int N, int K) {
    const char *dir = getenv("H3_PI3_PACK_DIR");
    if (!dir || !*dir) return 0;
    const char *stamp = getenv("H3_I4_CACHE_STAMP");
    char p[700];
    unsigned G = h3_i4g_group();
    snprintf(p, sizeof p, "%s/i4_%s_bl%03d_N%d_K%d_G%u.bin", dir,
             (stamp && *stamp) ? stamp : "nostamp", bi, N, K, G);
    FILE *f = fopen(p, "rb");
    if (!f) return 0;
    size_t expect = (size_t)N * (size_t)(K / 2) + (size_t)N * (size_t)(K / (int)G) * sizeof(float);
    int ok = 0;
    if (fseek(f, 0, SEEK_END) == 0) { long sz = ftell(f); ok = (sz >= 0 && (size_t)sz == expect); }
    fclose(f);
    return ok;
}
static void pi3_quant_i8(const float *w, int8_t *q, float *row_scale, int N, int K) {
    int n;
    #pragma omp parallel for schedule(static)
    for (n = 0; n < N; n++) {
        const float *wr = w + (size_t)n * K;
        float amax = 0.0f;
        for (int k = 0; k < K; k++) { float a = wr[k] < 0 ? -wr[k] : wr[k]; if (a > amax) amax = a; }
        float s = amax > 0.0f ? amax / 127.0f : 1.0f;
        row_scale[n] = s;
        int8_t *qr = q + (size_t)n * K;
        int k = 0;
#if defined(_M_X64)
        __m256 vs = _mm256_set1_ps(s);
        __m256i vlo = _mm256_set1_epi32(-127), vhi = _mm256_set1_epi32(127);
        for (; k + 8 <= K; k += 8) {
            __m256i iv = _mm256_cvtps_epi32(_mm256_div_ps(_mm256_loadu_ps(wr + k), vs));
            iv = _mm256_min_epi32(_mm256_max_epi32(iv, vlo), vhi);
            __m128i pk = _mm_packs_epi16(_mm256_castsi256_si128(iv), _mm256_extracti128_si256(iv, 1));
            pk = _mm_packs_epi16(pk, pk);
            _mm_storel_epi64((__m128i *)(qr + k), pk);
        }
#endif
        for (; k < K; k++) {
            int v = _mm_cvtss_si32(_mm_set_ss(wr[k] / s));
            qr[k] = (int8_t)(v < -127 ? -127 : (v > 127 ? 127 : v));
        }
    }
}

static void pi3_f32h(const float *src, uint16_t *dst, size_t n) {
#if defined(_M_X64)
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128((__m128i *)(dst + i),
                         _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
    for (; i < n; i++) dst[i] = f2h(src[i]);
#else
    for (size_t i = 0; i < n; i++) dst[i] = f2h(src[i]);
#endif
}

/* GPU pi3 fold (H3_PI3_GPU_FOLD=1): the LoRA delta GEMM runs on Vulkan via
 * h3_lora_add_cm; host work is only the f16<->f32 casts of the owned weight copy.
 * blockw_load made the owned copy (and fc1 swap) in copy-only mode. Serialized like
 * h3_lora_fold_block: prefetch worker and main thread prepare blocks concurrently. */
static void pi3_fold_block_gpu(wubumm_vk_ctx_t *vk, int bi, BlockWeights *bw) {
    if (bw->lora_folded) return; /* prepare may run twice (worker stage + main consume) */
    static volatile long pi3_lock_init = 0;
    static CRITICAL_SECTION pi3_lock;
    if (InterlockedCompareExchange(&pi3_lock_init, 1, 0) == 0) InitializeCriticalSection(&pi3_lock);
    EnterCriticalSection(&pi3_lock);
    wubumm_vk_batch_suspend(1);
    const char *only = getenv("H3_PI3_ONLY");
    struct { const char *sfx; const uint16_t **view; float *W; int out, in, is_fc1; } jobs[3] = {
        { "attn.out_proj", &bw->out_f16, bw->out, H, IH, 0 },
        { "mlp.fc1", &bw->fc1_f16, bw->fc1, 2 * FD, H, 1 },
        { "mlp.fc2", &bw->fc2_f16, bw->fc2, H, FD, 0 },
    };
    for (int j = 0; j < 3; j++) {
        char lname[256], nm[256], kb[256];
        snprintf(lname, sizeof lname, "blocks.%d.%s", bi, jobs[j].sfx);
        if (only && *only && !strstr(lname, only)) continue;
        if (j > 0 && getenv("H3_PI3_PACK_DIR") && pi3_pack_have(bi, jobs[j].out, jobs[j].in))
            continue; /* folded pack on disk: i4g upload reads it, nothing to fold */
        snprintf(nm, sizeof nm, "%s.lora_A.weight", lname);
        const char *ka = pi3_key(nm, kb, sizeof kb);
        if (!ka) {
            /* Blocks 46-49 carry full weights (already loaded/swapped by blockw): no delta
             * to fold, but the pack cache still needs their quantized copies. */
            if (j > 0 && getenv("H3_PI3_PACK_DIR") && *jobs[j].view) {
                size_t n = (size_t)jobs[j].out * jobs[j].in;
                float *tmp = (float *)malloc(n * sizeof(float));
                int8_t **qp = (j == 1) ? &bw->fc1_i8 : &bw->fc2_i8;
                float **sp = (j == 1) ? &bw->fc1_scale : &bw->fc2_scale;
                if (!tmp) { fprintf(stderr, "FATAL: pi3 pack temp alloc\n"); exit(2); }
                pi3_h2f32((const uint16_t *)*jobs[j].view, tmp, n);
                free(*qp); free(*sp);
                *qp = (int8_t *)malloc(n); *sp = (float *)malloc((size_t)jobs[j].out * sizeof(float));
                if (!*qp || !*sp) { fprintf(stderr, "FATAL: pi3 pack alloc\n"); exit(2); }
                pi3_quant_i8(tmp, *qp, *sp, jobs[j].out, jobs[j].in);
                free(tmp);
            }
            continue;
        }
        int64_t ca = 0; float *A = wubumm_st_get_f32(pi3_adapter, ka, &ca);
        snprintf(nm, sizeof nm, "%s.lora_B.weight", lname);
        const char *kbb = pi3_key(nm, kb, sizeof kb);
        int64_t cb = 0; float *B = kbb ? wubumm_st_get_f32(pi3_adapter, kbb, &cb) : NULL;
        if (!A || !B || jobs[j].in <= 0 || ca % jobs[j].in != 0 ||
            cb != (int64_t)jobs[j].out * (ca / jobs[j].in)) {
            fprintf(stderr, "FATAL: pi3 GPU fold %s: A/B shape mismatch (ca=%lld cb=%lld)\n",
                    lname, (long long)ca, (long long)cb);
            exit(2);
        }
        int rank = (int)(ca / jobs[j].in);
        if (jobs[j].is_fc1 && jobs[j].out % 2 == 0) { /* B row-halves swap: [up;gate] -> [gate;up] */
            int half = jobs[j].out / 2;
            for (int r = 0; r < rank; r++)
                for (int o = 0; o < half; o++) {
                    float t = B[(size_t)o * rank + r];
                    B[(size_t)o * rank + r] = B[(size_t)(o + half) * rank + r];
                    B[(size_t)(o + half) * rank + r] = t;
                }
        }
        if (*jobs[j].view) {
            size_t n = (size_t)jobs[j].out * jobs[j].in;
            float *tmp = (float *)malloc(n * sizeof(float));
            if (!tmp) { fprintf(stderr, "FATAL: pi3 GPU fold temp alloc (%zu MB)\n", n * 4 / 1048576); exit(2); }
            pi3_h2f32((const uint16_t *)*jobs[j].view, tmp, n);
            h3_lora_add_cm(vk, A, B, tmp, jobs[j].out, jobs[j].in, rank, pi3_get_scale());
            pi3_f32h(tmp, (uint16_t *)*jobs[j].view, n);
            { const char *dp = getenv("H3_PI3_FOLD_DUMP");
              if (dp) {
                  char dp2[600]; snprintf(dp2, sizeof dp2, "%s_%d_%c", dp, bi, "o12"[j]);
                  FILE *df = fopen(dp2, "wb");
                  if (df) { fwrite(*jobs[j].view, sizeof(uint16_t), (size_t)64 * jobs[j].in, df); fclose(df); }
              } }
            if (j > 0 && getenv("H3_PI3_PACK_DIR")) {
                int8_t **qp = (j == 1) ? &bw->fc1_i8 : &bw->fc2_i8;
                float **sp = (j == 1) ? &bw->fc1_scale : &bw->fc2_scale;
                free(*qp); free(*sp);
                *qp = (int8_t *)malloc(n); *sp = (float *)malloc((size_t)jobs[j].out * sizeof(float));
                if (!*qp || !*sp) { fprintf(stderr, "FATAL: pi3 pack alloc\n"); exit(2); }
                pi3_quant_i8(tmp, *qp, *sp, jobs[j].out, jobs[j].in);
            }
            free(tmp);
        } else {
            h3_lora_add_cm(vk, A, B, jobs[j].W, jobs[j].out, jobs[j].in, rank, pi3_get_scale());
            if (j > 0 && getenv("H3_PI3_PACK_DIR")) {
                size_t n = (size_t)jobs[j].out * jobs[j].in;
                int8_t **qp = (j == 1) ? &bw->fc1_i8 : &bw->fc2_i8;
                float **sp = (j == 1) ? &bw->fc1_scale : &bw->fc2_scale;
                free(*qp); free(*sp);
                *qp = (int8_t *)malloc(n); *sp = (float *)malloc((size_t)jobs[j].out * sizeof(float));
                if (!*qp || !*sp) { fprintf(stderr, "FATAL: pi3 pack alloc\n"); exit(2); }
                pi3_quant_i8(jobs[j].W, *qp, *sp, jobs[j].out, jobs[j].in);
            }
        }
        free(A); free(B);
    }
    wubumm_vk_batch_suspend(0);
    bw->lora_folded = 1; /* shared folded bit (reset per blockw_load); guards re-prepare */
    LeaveCriticalSection(&pi3_lock);
}

static void prepare_block_weights(wubumm_vk_ctx_t *vk, wubumm_st_t *st, const BlockWeights *bw,
                                  int bl, const int *phys, int h3_f16) {
    double _ub_t0 = 0.0, _ub_t1 = 0.0;   /* H3_WLOAD_SPLIT: split the weight phase */
    if (getenv("H3_LORA")) {
        /* bw is const here; the fold mutates the host dequantized arrays the uploads below read. */
        h3_lora_fold_block(vk, st, phys[bl], (BlockWeights *)bw);
    }
    if (pi3_adapter && getenv("H3_PI3_GPU_FOLD")) {
        /* Vulkan delta fold into the owned f16 copies / f32 arrays (blockw copy-only mode). */
        pi3_fold_block_gpu(vk, phys[bl], (BlockWeights *)bw);
    }
    /* Per-thread arena: the setup path creates the main thread's one; a prefetch worker calls this
     * first on its own thread and must get its own. */
    if (!ub) ub = h3vk2_ubatch_create();
    /* Bind THIS thread's TLS weight pointers for block bl at entry. The INT8 branch below
     * repoints bq..bf2/i8/sc from sh_* (and h3_bind_block_tls does norms/scales per parity),
     * but the F16 branch never repoints anything: on the prefetch WORKER thread every TLS
     * pointer was still NULL (init ran on main), so stage-mode uploads recorded NULL
     * destinations and replay segfaulted on dst->offset. Binding here is a no-op on main
     * (same values its init/direct path already set) and makes worker staging correct. */
    h3_bind_block_tls(bl);
    bq = sh_bq; bk = sh_bk; bv = sh_bv; bo = sh_bo;
    bfg = sh_bfg; bf1 = sh_bf1; bf2 = sh_bf2;
    scratch_f16 = sh_scratch_f16; gpu_qkw = sh_gpu_qkw;
    fg16 = sh_fg16; f1_16 = sh_f1_16; f2_16 = sh_f2_16;
    /* Audit range for this block: every large binding must fall inside its own slot. */
    if (g_hive && getenv("H3_R2X_AUDIT")) {
        const size_t sb = (size_t)g_hive_slot_elems * sizeof(uint16_t);
        wubumm_audit_lo = slot_of((unsigned long long)bl) * sizeof(uint16_t);
        wubumm_audit_hi = wubumm_audit_lo + sb;
        wubumm_audit_on = 1;
    } else wubumm_audit_on = 0;
if (gpu_dequant && bw->qkv_i8) {
    if (getenv("H3_CONVROT_TRACE"))
        fprintf(stderr, "DEQ block %d: path=INT8 gpu_dequant=%d qkv_i8=%p convrot_env=%d\n",
                bl, gpu_dequant, (void *)bw->qkv_i8,
                /* CONVROT rotation DISABLED: measured 2026-12-03, enabling it (it was presence-tested,
                 * so even =0 turned it on) gives cos -0.005348262 / maxabs 9.603e+02 against a26 while
                 * costing the same 786 ms. Broken, not an optimisation - and presence-testing made it
                 * fire for anyone who set the variable to 0 to turn it OFF. */
                0);
    /* 2026-11-26: ONE submit for the whole block's weights.
     * The old path did 8 x (vkQueueSubmit + vkQueueWaitIdle) per
     * block, serializing 385 MB of copies against every dequant
     * dispatch. The copies are independent transfer ops, so batch
     * them into one command buffer and dispatch afterwards. */
    float qkw[2*HDIM];
    memcpy(qkw, bw->norm_q, HDIM*sizeof(float));
    memcpy(qkw+HDIM, bw->norm_k, HDIM*sizeof(float));
    /* Residency: repoint the file-scope INT8 pointers at this block's pinned slot, and skip the
     * weight upload once that slot already holds the block. Only the weights are skipped -- the
     * per-block norms and q/k scales are small and are refreshed every time, because they live in
     * the shared buffers and would otherwise carry the previous block's values. */
    /* Bind this thread's TLS handles for the small per-block tensors BEFORE anything is uploaded.
     * Also repairs the TLS-NULL hazard: a prefetch thread never ran the setup that assigned them. */
    h3_bind_block_tls(bl);
    int res_on = (h3_resident_n > 0 && bl < h3_resident_n);
    int res_cached = 0;
    if (res_on) {
        /* Pinned INT8 per block is REQUIRED under r2x staging: the uploads above are recorded as a
         * plan and prepare_block_weights() returns before the dequant, so a later pass reads this
         * block's INT8 bytes. Sharing one slot let block N overwrite block N-1's source first, which
         * changed the latent (md5 30492ef6 != d4761066). Do not "optimise" this away. */
        i8_qkv = res_i8_qkv[bl]; sc_qkv = res_sc_qkv[bl];
        i8_out = res_i8_out[bl]; sc_out = res_sc_out[bl];
        i8_fc1 = res_i8_fc1[bl]; sc_fc1 = res_sc_fc1[bl];
        i8_fc2 = res_i8_fc2[bl]; sc_fc2 = res_sc_fc2[bl];
        /* The GEMM for an INT8 checkpoint consumes the F32 buffers (probed: FILL dst != scratch,
         * and the coopmat f16 view path never executes), so the tier worth pinning is bq..bf2 —
         * the dequantised weights — not the INT8 source, and not scratch_f16. */
        if (res_f32[bl][0]) {
            bq = res_f32[bl][0]; bk = res_f32[bl][1]; bv = res_f32[bl][2]; bo = res_f32[bl][3];
            bfg = res_f32[bl][4]; bf1 = res_f32[bl][5]; bf2 = res_f32[bl][6];
        }
        res_cached = (res_state[bl] != 0);
    } else {
        bq = sh_bq; bk = sh_bk; bv = sh_bv; bo = sh_bo;
        bfg = sh_bfg; bf1 = sh_bf1; bf2 = sh_bf2;
        scratch_f16 = sh_scratch_f16; gpu_qkw = sh_gpu_qkw;
        /* norm1_w/norm2_w intentionally NOT assigned here: entry bind (h3_bind_block_tls)
         * already set the parity-correct buffers; forcing sh_ (parity 0) here corrupted
         * odd blocks' norm uploads (caught by LBH identity gate). */
        fg16 = sh_fg16; f1_16 = sh_f1_16; f2_16 = sh_f2_16;
        i8_qkv = (bl & 1) ? i8_qkv_p1 : sh_i8_qkv; sc_qkv = (bl & 1) ? c_sc_qkv_p1 : sh_sc_qkv;
        i8_out = (bl & 1) ? i8_out_p1 : sh_i8_out; sc_out = (bl & 1) ? c_sc_out_p1 : sh_sc_out;
        i8_fc1 = sh_i8_fc1; sc_fc1 = sh_sc_fc1;
        i8_fc2 = sh_i8_fc2; sc_fc2 = sh_sc_fc2;
    }
    if (res_on)
        fprintf(stderr, "RES bl=%d cached=%d r2x=%d\n", bl, res_cached, wubumm_vk_r2x_mode);
    /* ONE BLOCK IS BIGGER THAN THE STAGING REGION, and the raw upload layer drops what does not
     * fit: "VK-UPLOAD: BATCH OVERFLOW (115691520 + 38535168 > 149159936) with 2 copies already
     * recorded - refusing to grow mid-batch". A refused upload is not an error return - the
     * destination simply keeps its previous contents, which on first use are zeros. Every block
     * therefore multiplied by an empty out_proj/fc1/fc2: measured i8_out = 0/4096 nonzero bytes in
     * VRAM, block-0 out_proj output exactly 0.0000, and a latent byte-identical for 1 and 50
     * blocks. The region is sized from the FIRST tensor (115 MB -> 149 MB), while a block needs
     * qkv 115 MB + out 38 MB + fc1 154 MB + fc2 77 MB ~= 385 MB. h3vk2_ub_* exists for exactly
     * this: when the region fills it ends the batch, waits, and starts a fresh one, so nothing is
     * dropped. The f16 path below already did this; the INT8 path did not. */
    double t_w0 = h3_now_s();
    h3vk2_ub_begin(ub, vk);
    if (!res_cached) {
        h3vk2_ub_add(ub, vk, i8_qkv, bw->qkv_i8, (size_t)3*IH*H);
        h3vk2_ub_add(ub, vk, sc_qkv, bw->qkv_scale, (size_t)3*IH*sizeof(float));
        h3vk2_ub_add(ub, vk, i8_out, bw->out_i8, (size_t)IH*H);
        h3vk2_ub_add(ub, vk, sc_out, bw->out_scale, (size_t)H*sizeof(float));
        /* The int4 cache-skip frees these host arrays on purpose: the codes are already in VRAM and
         * the int8 bytes are never read. Uploading them anyway is what crashed r2x with rc=139 — a
         * memcpy from a NULL source inside the staging thread. Guard rather than assume. */
        if (bw->fc1_i8) {
            h3vk2_ub_add(ub, vk, i8_fc1, bw->fc1_i8, (size_t)2*FD*H);
            h3vk2_ub_add(ub, vk, sc_fc1, bw->fc1_scale, (size_t)2*FD*sizeof(float));
        }
        if (bw->fc2_i8) {
            h3vk2_ub_add(ub, vk, i8_fc2, bw->fc2_i8, (size_t)FD*H);
            h3vk2_ub_add(ub, vk, sc_fc2, bw->fc2_scale, (size_t)H*sizeof(float));
        }
    }
    /* W4A8: the int4 codes now join the SAME batch. Previously they were uploaded after ub_end with
     * two blocking wubumm_vk_buf_upload calls, which closed the command buffer first (adding copies
     * afterwards is invalid and gives VK_ERROR_DEVICE_LOST) and cost two extra fence round trips per
     * block. The source int8 bytes are staged above and stay alive for the whole checkpoint.
     * H3_I4C_INBATCH=0 restores the old after-the-batch path for A/B. */
    {
        const char *ib = getenv("H3_I4C_INBATCH");
        h3vk2_ubatch *ubp = (ib && atoi(ib) == 0) ? NULL : ub;
        /* The int4 nibbles are NOT part of the resident set: res_* pins the INT8 sources (and the
         * f32 dequant for the int8 tier), while the int4 codes live in the shared i4_fc1/i4_fc2
         * buffers. Gating this on !res_cached meant a resident block never received its own codes
         * and the GEMM read the PREVIOUS block's nibbles - silently wrong (sha 5b9da75f..., never a
         * crash). Same rule as the norms and q/k scales above: shared buffer, refresh every block. */
        if (i4_fc1) {
            fprintf(stderr, "PARPK bl=%d slot=%u ", bl, (unsigned)(bl & 1));
            {   /* LAYOUT PROBE: the exact staging window the codes land in. Needed before a producer
                 * can be told where to write, and cheaper to print than to derive from sizes. */
                static __declspec(thread) int lay = -1;
                if (lay < 0) lay = getenv("H3_STG_LAYOUT") ? 1 : 0;
                if (lay && bl < 3)
                    fprintf(stderr, "STGLAYOUT bl=%d base=%p before=%zu cap=%zu\n", bl,
                            wubumm_vk_upload_base(), wubumm_vk_upload_used(), wubumm_vk_upload_capacity());
            }
            h3_i4g_pack_upload(ubp, vk, i4_fc1, scg_fc1, bw->fc1_i8, bw->fc1_scale, 2 * FD, H, (unsigned)(bl & 1), bl, 0);
            h3_i4g_pack_upload(ubp, vk, i4_fc2, scg_fc2, bw->fc2_i8, bw->fc2_scale, H, FD, (unsigned)(bl & 1), bl, 1);
        }
    }
    h3vk2_ub_add(ub, vk, gpu_qkw, qkw, sizeof(qkw));
    h3vk2_ub_add(ub, vk, norm1_w, bw->norm1, H*sizeof(float));
    h3vk2_ub_add(ub, vk, norm2_w, bw->norm2, H*sizeof(float));
    { double _e0 = h3_now_s(); h3vk2_ub_end(ub, vk); g_i4c_ubend_ms += (h3_now_s() - _e0) * 1000.0; }
    double t_wup = h3_now_s();
    /* Only mark resident after the bytes actually reached VRAM. In r2x STAGE mode (== 1) the
     * uploads above were recorded into a plan, not executed, so marking the block cached here
     * would make the next step skip an upload that never happened and read stale bytes. When
     * staging is active residency stays inert (re-uploads every time) rather than silently wrong. */
    if (wubumm_vk_r2x_mode == 1) return;   /* stage pass: stop before the dequant dispatches */
    /* Resident block whose weights are ALREADY dequantised in VRAM: nothing left to do. This is the
     * skip that was missing -- the previous version pinned the tier and repointed the views but still
     * ran every convrot_i8_f16 dispatch, so it paid full price and looked "worthless". */
    if (res_cached) return;
/* dequantize what we just landed, then compute
 *
 * H3_CONVROT_GPU=1 swaps the plain dequant for the fused dequant + ConvRot inverse, which is what
 * lets an int8+ConvRot checkpoint be used without paying CPU dequant and rotation per block.
 * Opt-in, because an unnecessary un-rotation is catastrophic: a checkpoint measured earlier carries
 * comfy_quant markers around weights that are NOT rotated, and un-rotating those drove a layer to
 * cos 0.0615. The gate before this becomes the default: cos >= 0.999 vs the f16 latent and
 * PHASE blocks < 2177 ms. Note k is an ELEMENT count while the row stride is in BYTES. */
    /* One dequant kernel for both paths and every width. convrot_i8_f16 wrote PACKED F16 and
     * addressed its store as dst_elem_offset + grp*256 + lane -- no row term -- so every row
     * stamped the same 256 floats; it also read scale[row] with no per-matrix offset. Every
     * destination here is f32 (the f32 upload branch memcpys into bq..bf2, wubumm_vk_widen_f16
     * writes f32 into them, gemm_tiled binds StructuredBuffer<float>), so convrot_i8_f32 stores
     * floats, includes the row*k term and takes the scale row base. Measured before the switch:
     * the i8 checkpoint through the f16 kernel gave latent cos 0.0376 vs the f16 reference.
     * H3_CONVROT_GPU now only selects the rotation, not the kernel. */
    const uint32_t rot = 0u;
    /* The ConvRot-rotation variant is disabled: measured 2026-12-03 it yields cos -0.005348262 /
     * maxabs 9.603e+02 vs a26 (garbage) at the same ~786 ms, and it used to be PRESENCE-tested, so
     * setting H3_CONVROT_GPU=0 to turn it off actually turned it on. */
    if (getenv("H3_CONVROT_GPU"))
        fprintf(stderr, "WARN H3_CONVROT_GPU ignored: rotation path is numerically broken (cos -0.0053), "
                        "plain dequant is correct.\n");
    int convrot_rc = 0;
    /* f16 tensor-core path binds scratch_f16, never bq/bk/bv, so this f32 fill is 4 x ~175 ms
     * of writes nothing reads. Fill only when the f16 path is off; H3_GEMM_F16=0 restores both. */
    if (!h3_f16) {
    for (int qi = 0; qi < 3; qi++) {
        wubumm_vk_buf_t *dq = qi==0?bq:(qi==1?bk:bv);
        if (getenv("H3_FILLPROBE") && bl == 0 && qi == 0)
            fprintf(stderr, "FILL dst=%p scratch=%p bo=%p bfg=%p\n",
                    (void *)dq->buffer, (void *)scratch_f16->buffer,
                    (void *)bo->buffer, (void *)bfg->buffer);
        /* bq/bk/bv are THREE separate buffers holding IH*H floats each, so only the SOURCE advances
         * across q/k/v; the destination offset is 0. Advancing both wrote 2x past bq and bk, i.e.
         * into whatever the allocator put next. */
        int rr = wubumm_vk_convrot_i8_f32(vk, i8_qkv, sc_qkv, dq,
                                          (uint32_t)(qi*IH*H), 0,
                                          (uint32_t)H, (uint32_t)IH, (uint32_t)H,
                                          (uint32_t)(qi*IH), rot);
        if (rr != 0) { convrot_rc = rr; fprintf(stderr, "DEQ qkv[%d] rc=%d\n", qi, rr); }
    }
    /* out_proj is [H, IH]: stride IH, H rows, k=IH. The old call passed (stride H, rows IH, k H),
     * i.e. the transposed shape. */
    convrot_rc |= wubumm_vk_convrot_i8_f32(vk, i8_out, sc_out, bo, 0, 0,
                                           (uint32_t)IH, (uint32_t)H, (uint32_t)IH, 0, rot);
    }
    /* FFN weights: when the f16 tensor-core path is on, dequantise STRAIGHT INTO the f16 staging
     * the coopmat GEMMs bind (fg16/f1_16/f2_16). Two things fall out of that:
     *   1. half the write traffic of the f32 dequant (which measured 1,800 ms/block, 8.3%);
     *   2. the FFN coopmat guards become reachable on an i8 checkpoint, where
     *      wubumm_st_get_raw(..., ST_DTYPE_F16) is NULL and every FFN GEMM otherwise falls back
     *      to fp32 shader 33 - 90.3% of device time at 2,163 ms per dispatch.
     * The f32 buffers are only filled on the actual f32 path; filling both would pay twice. */
    /* f2_16 is absent BY DESIGN at level 2, but this block also fills the QKV/out_proj f16 scratch -
     * gating the whole thing on f2_16 skipped that fill and took the model to cos 0.082 while every
     * stage reported success. The fc2 expansion is now guarded on its own, one level in. */
    if (h3_f16 && fg16 && f1_16) {
        /* LOW-VRAM MODE: when the FFN gate/up GEMMs read int8 directly, these two expansions must not
         * be built at all - spending 30.4 ms to fill a buffer nothing reads is the exact waste this
         * mode exists to remove. fc2 still needs its f16 copy, so only the first two are gated. */
        if (!getenv("H3_GEMM_I8RAW") && !getenv("H3_GEMM_I4G")) {
        convrot_rc |= wubumm_vk_convrot_i8_f16(vk, i8_fc1, sc_fc1, fg16, 0, 0,
                                               (uint32_t)H, (uint32_t)FD, (uint32_t)H, 0, rot);
        convrot_rc |= wubumm_vk_convrot_i8_f16(vk, i8_fc1, sc_fc1, f1_16, (uint32_t)(FD*H), 0,
                                               (uint32_t)H, (uint32_t)FD, (uint32_t)H, (uint32_t)FD, rot);
        }
        if (f2_16 && !getenv("H3_GEMM_I4G"))
        convrot_rc |= wubumm_vk_convrot_i8_f16(vk, i8_fc2, sc_fc2, f2_16, 0, 0,
                                               (uint32_t)FD, (uint32_t)H, (uint32_t)FD, 0, rot);
        /* QKV + out_proj into the same f16 scratch the coopmat QKV path reads. The offsets are
         * fixed by construction: the widen pass lays qkv first at element 0 and out at 3*IH*H, so
         * an i8 checkpoint can fill the identical slots without that pass ever running. Doing this
         * here (not in the widen block above) matters: the widen block sits after the r2x stage-
         * pass return, so it never executes when weights come from an i8 file - which is exactly
         * why the QKV coopmat guards were unreachable rather than merely disabled. */
        if (scratch_f16 && i8_qkv && sc_qkv) {
            const uint32_t q_el = PAR_EL(bl);
            const uint32_t o_el = PAR_EL(bl) + 3u * (uint32_t)((size_t)IH * H);
            convrot_rc |= wubumm_vk_convrot_i8_f16(vk, i8_qkv, sc_qkv, scratch_f16, 0,
                                                   q_el, (uint32_t)H, (uint32_t)IH, (uint32_t)H, 0, rot);
            convrot_rc |= wubumm_vk_convrot_i8_f16(vk, i8_qkv, sc_qkv, scratch_f16, (uint32_t)((size_t)IH * H),
                                                   q_el + (uint32_t)((size_t)IH * H), (uint32_t)H, (uint32_t)IH, (uint32_t)H, (uint32_t)IH, rot);
            convrot_rc |= wubumm_vk_convrot_i8_f16(vk, i8_qkv, sc_qkv, scratch_f16, (uint32_t)(2 * (size_t)IH * H),
                                                   q_el + (uint32_t)(2 * (size_t)IH * H), (uint32_t)H, (uint32_t)IH, (uint32_t)H, (uint32_t)(2 * IH), rot);
            convrot_rc |= wubumm_vk_convrot_i8_f16(vk, i8_out, sc_out, scratch_f16, 0,
                                                   o_el, (uint32_t)IH, (uint32_t)H, (uint32_t)IH, 0, rot);
            g_qkv_src = 0;
            g_out_src = 3u * (uint32_t)((size_t)IH * H);
            if (convrot_rc == 0) g_f16_weights_ready = 1;
        }
        if (convrot_rc == 0) g_i8_f16_ready = 1;
        else fprintf(stderr, "DEQ f16 rc=%d - FFN stays on the f32 path\n", convrot_rc);
    } else {
    /* fc1 is [2*FD, H] on disk but the two halves live in two buffers: bfg holds the gate half and
     * bf1 the up half, FD rows each. Writing 2*FD rows into bfg (sized FD*H) overran into bf1. */
    convrot_rc |= wubumm_vk_convrot_i8_f32(vk, i8_fc1, sc_fc1, bfg, 0, 0,
                                           (uint32_t)H, (uint32_t)FD, (uint32_t)H, 0, rot);
    /* fc1's second FD rows land in bf1 and their scales start at FD, not 0. */
    convrot_rc |= wubumm_vk_convrot_i8_f32(vk, i8_fc1, sc_fc1, bf1, (uint32_t)(FD*H), 0,
                                           (uint32_t)H, (uint32_t)FD, (uint32_t)H, (uint32_t)FD, rot);
    convrot_rc |= wubumm_vk_convrot_i8_f32(vk, i8_fc2, sc_fc2, bf2, 0, 0,
                                           (uint32_t)FD, (uint32_t)H, (uint32_t)FD, 0, rot);
    }
    double t_wdeq = h3_now_s();
    if (getenv("H3_TIMING"))
        fprintf(stderr, "    WSTAT bl=%d upload=%.1fms dequant=%.1fms bytes=%.1fMB\n",
                bl, (t_wup - t_w0) * 1000.0, (t_wdeq - t_wup) * 1000.0,
                h3vk2_ub_bytes(ub) / 1048576.0);
    /* Only now are the pinned buffers actually filled. Marking this earlier registered a block as
     * cached before its dequant had run. */
    if (res_on && convrot_rc == 0) res_state[bl] = 1;
    if (getenv("H3_CONVROT_TRACE"))
        fprintf(stderr, "DEQ block %d: rot=%u rc=%d (out stride=%u rows=%u k=%u)\n",
                bl, rot, convrot_rc, (unsigned)IH, (unsigned)H, (unsigned)IH);
    /* Fill audit: a dequant whose GEMM still reads zeros means the bytes never landed in the buffer
     * the GEMM binds. bo is the half of the block that showed up as exactly [0.0000, 0.0000] after
     * out_proj while the CPU path showed [-160.6, 87.0], so sample it (and its neighbour bk, which
     * is known good) at the same instant. */
    if (getenv("H3_CONVROT_TRACE") && bl == 0) {
        float *chk = malloc((size_t)4096 * sizeof(float));
        if (chk) {
            /* The host-side source first: a zero scale column turns a correct INT8 matrix into an
             * all-zero weight tensor, and that is invisible from the GPU side alone. */
            if (bw->out_i8 && bw->out_scale)
                fprintf(stderr, "HOSTSRC out_i8[0..7]=%d %d %d %d %d %d %d %d  out_scale[0..3]=%.8f %.8f %.8f %.8f  fc2_scale0=%.8f\n",
                        bw->out_i8[0], bw->out_i8[1], bw->out_i8[2], bw->out_i8[3],
                        bw->out_i8[4], bw->out_i8[5], bw->out_i8[6], bw->out_i8[7],
                        bw->out_scale[0], bw->out_scale[1], bw->out_scale[2], bw->out_scale[3],
                        bw->fc2_scale ? bw->fc2_scale[0] : -1.0f);
            else fprintf(stderr, "HOSTSRC out_i8=%p out_scale=%p\n", (void *)bw->out_i8, (void *)bw->out_scale);
            /* The source side of the same question: a zero INT8 matrix in VRAM dequantises to an
             * all-zero weight tensor and looks identical from the output side to a dispatch that
             * never ran. Read the raw bytes the shader will fetch. */
            { int8_t *ib = malloc((size_t)4096);
              if (ib) {
                  const struct { const char *nm; wubumm_vk_buf_t *b; } ir[2] = { {"i8_out", i8_out}, {"i8_qkv", i8_qkv} };
                  for (int ii = 0; ii < 2; ii++) {
                      wubumm_vk_buf_download(vk, ir[ii].b, ib, (size_t)4096);
                      int nz = 0; for (int k2 = 0; k2 < 4096; k2++) if (ib[k2]) nz++;
                      fprintf(stderr, "SRCAUDIT %s size=%zu nz=%d/4096 first8=%d %d %d %d %d %d %d %d\n",
                              ir[ii].nm, ir[ii].b->size, nz,
                              (int)ib[0], (int)ib[1], (int)ib[2], (int)ib[3],
                              (int)ib[4], (int)ib[5], (int)ib[6], (int)ib[7]);
                  }
                  free(ib);
              } }
            const struct { const char *nm; wubumm_vk_buf_t *b; } pr[3] = { {"bo", bo}, {"bk", bk}, {"sc_out", sc_out} };
            for (int pi2 = 0; pi2 < 3; pi2++) {
                wubumm_vk_buf_download(vk, pr[pi2].b, chk, (size_t)4096 * sizeof(float));
                double ss = 0; int nz = 0; float mn = 1e30f, mx = -1e30f;
                for (int i = 0; i < 4096; i++) { ss += (double)chk[i] * chk[i]; if (chk[i] != 0.0f) nz++;
                    if (chk[i] < mn) mn = chk[i]; if (chk[i] > mx) mx = chk[i]; }
                fprintf(stderr, "FILLAUDIT %s size=%zu alloc=%zu rms=%.6f nz=%d/4096 range=[%.5f, %.5f] first4=%.5f %.5f %.5f %.5f\n",
                        pr[pi2].nm, pr[pi2].b->size, pr[pi2].b->alloc, sqrt(ss / 4096.0), nz, mn, mx,
                        chk[0], chk[1], chk[2], chk[3]);
            }
            free(chk);
        }
    }
                } else {
h3vk2_ub_begin(ub, vk);
    _ub_t0 = getenv("H3_WLOAD_SPLIT") ? h3_now_s() : 0.0;
/* F16 widen bookkeeping: sc_elem is the element cursor into scratch_f16. */
uint32_t qkv_src = 0, out_src = 0, fc1_src = 0, fc2_src = 0;
uint32_t sc_elem = 0;
/* QKV: upload raw FP32 — bw->qkv is [3*IH, H] float */
{   size_t qkv_bytes = (size_t)IH * H * sizeof(float);
    fprintf(stderr, "    Uploading QKV: %zu bytes...\n", qkv_bytes);
    fprintf(stderr, "    About to call wubumm_vk_buf_upload...\n");
    if (bw->qkv_f16) {
        qkv_src = sc_elem;
        h3vk2_ub_add_off(ub, vk, scratch_f16, PAR_BY(bl) + (size_t)qkv_src * sizeof(uint16_t),
                   bw->qkv_f16, (size_t)3 * IH * H * sizeof(uint16_t));
        sc_elem += (uint32_t)((size_t)3 * IH * H);
        g_qkv_src = qkv_src;          /* publish for the cooperative-matrix view */
        g_f16_weights_ready = 1;
    } else {
        h3vk2_ub_add(ub, vk, bq, bw->qkv, qkv_bytes);
    }
    fprintf(stderr, "    W-BRANCH qkv=%s outs=%s fc1=%s fc2=%s\n",
            bw->qkv_f16 ? "f16" : "f32", bw->out_f16 ? "f16" : "f32",
            bw->fc1_f16 ? "f16" : "f32", bw->fc2_f16 ? "f16" : "f32");
    fprintf(stderr, "    QKV upload done\n");
    if (!bw->qkv_f16) h3vk2_ub_add(ub, vk, bk, bw->qkv + (size_t)IH * H, qkv_bytes);
    fprintf(stderr, "    K upload done\n");
    if (!bw->qkv_f16) h3vk2_ub_add(ub, vk, bv, bw->qkv + 2 * (size_t)IH * H, qkv_bytes);
    fprintf(stderr, "    V upload done\n");
    /* Upload norm1/norm2 weights */
    {
        float qkw[2 * HDIM];
        memcpy(qkw, bw->norm_q, HDIM * sizeof(float));
        memcpy(qkw + HDIM, bw->norm_k, HDIM * sizeof(float));
        h3vk2_ub_add(ub, vk, gpu_qkw, qkw, sizeof(qkw));
    }
    h3vk2_ub_add(ub, vk, norm1_w, bw->norm1, H * sizeof(float));
    h3vk2_ub_add(ub, vk, norm2_w, bw->norm2, H * sizeof(float));
    /* Debug: check norm weights */
    if (bl == 0 || bl == 1) {
        float nmin=1e30f, nmax=-1e30f;
        for (int i = 0; i < H; i++) {
            if (bw->norm1[i] < nmin) nmin = bw->norm1[i];
            if (bw->norm1[i] > nmax) nmax = bw->norm1[i];
        }
        fprintf(stderr, "    Block %d norm1: range=[%.6f, %.6f]\n", bl+1, nmin, nmax);
    }
}
/* Output projection: [H, IH] FP32 */
{   size_t out_bytes = (size_t)H * IH * sizeof(float);
    if (bw->out_f16) {
        out_src = sc_elem;
        h3vk2_ub_add_off(ub, vk, scratch_f16, PAR_BY(bl) + (size_t)out_src * sizeof(uint16_t),
                   bw->out_f16, (size_t)H * IH * sizeof(uint16_t));
        sc_elem += (uint32_t)((size_t)H * IH);
        g_out_src = out_src;          /* publish for the cooperative-matrix view */
    } else {
        h3vk2_ub_add(ub, vk, bo, bw->out, out_bytes);
    }
}
/* FFN fc1: [2*FD, H] - f16 straight to the tensor-core buffers when
 * H3_VK_F16 is on (no f32 widening, half the link traffic). */
{   size_t fc1_bytes = (size_t)FD * H * sizeof(float);
    if (bw->fc1_f16 && h3_f16) {
        h3vk2_ub_add_off(ub, vk, fg16, FG_BY(bl), bw->fc1_f16, (size_t)FD * H * sizeof(uint16_t));
        h3vk2_ub_add_off(ub, vk, f1_16, F1_BY(bl), bw->fc1_f16 + (size_t)FD * H,
               (size_t)FD * H * sizeof(uint16_t));
    } else if (bw->fc1_f16) {
        fc1_src = sc_elem;
        h3vk2_ub_add_off(ub, vk, scratch_f16, PAR_BY(bl) + (size_t)fc1_src * sizeof(uint16_t),
                   bw->fc1_f16, (size_t)2 * FD * H * sizeof(uint16_t));
        sc_elem += (uint32_t)((size_t)2 * FD * H);
    } else if (!i4_fc1) {
        h3vk2_ub_add(ub, vk, bfg, bw->fc1, fc1_bytes);
    }
    if (!bw->fc1_f16 && !i4_fc1) h3vk2_ub_add(ub, vk, bf1, bw->fc1 + (size_t)FD * H, fc1_bytes);
}
/* FFN fc2: [H, FD] */
{   size_t fc2_bytes = (size_t)H * FD * sizeof(float);
    if (bw->fc2_f16 && h3_f16 && f2_16) {
        h3vk2_ub_add_off(ub, vk, f2_16, F2_BY(bl), bw->fc2_f16, (size_t)H * FD * sizeof(uint16_t));
    } else if (bw->fc2_f16) {
        fc2_src = sc_elem;
        h3vk2_ub_add_off(ub, vk, scratch_f16, PAR_BY(bl) + (size_t)fc2_src * sizeof(uint16_t),
                   bw->fc2_f16, (size_t)H * FD * sizeof(uint16_t));
        sc_elem += (uint32_t)((size_t)H * FD);
    } else if (!i4_fc1) {
        h3vk2_ub_add(ub, vk, bf2, bw->fc2, fc2_bytes);
    }
}
    /* Folded-pack cache (pi3): the dequant branch above packs fc1/fc2 into i4 buffers;
     * the F16 branch must do the same or the i4g GEMM reads stale VRAM. bw->fc*_i8 are
     * the quantized folded copies (pi3_fold_block_gpu) or NULL on a pack-cache hit. */
    if (i4_fc1) {
        h3_i4g_pack_upload(ub, vk, i4_fc1, scg_fc1, bw->fc1_i8, bw->fc1_scale, 2 * FD, H, (unsigned)(bl & 1), bl, 0);
        h3_i4g_pack_upload(ub, vk, i4_fc2, scg_fc2, bw->fc2_i8, bw->fc2_scale, H, FD, (unsigned)(bl & 1), bl, 1);
    }
    _ub_t1 = getenv("H3_WLOAD_SPLIT") ? h3_now_s() : 0.0;
h3vk2_ub_end(ub, vk);
    if (getenv("H3_WLOAD_SPLIT"))
        fprintf(stderr, "PREP ub_add=%.1fms ub_end=%.1fms\n", (_ub_t1-_ub_t0)*1000.0, (h3_now_s()-_ub_t1)*1000.0);
if (wubumm_vk_r2x_mode == 1) return;   /* stage pass: stop before widen/parity */
    /* CHUNK MODE ONLY: the widens below read the region the chunk copies are filling, so drain
     * every fence and quiesce the device before they run. In the non-chunk path the replay already
     * waited inside upload_end, which is why only chunk mode can exhibit this race (L195). */
    if (wubumm_vk_r2x_mode == 2 && getenv("H3_R2X_CHUNK")) {
        wubumm_vk_r2x_wait(bl & 1);
        wubumm_vk_queue_wait(vk);
    }
/* Widening runs after the copies land (ub_end waited on the fence). SKIPPED in the f16
 * tensor-core path: it binds scratch_f16 (gpu_qkw views) and never reads bq..bo, so the
 * widen was pure dead work -- measured 73.5% of GPU time at 480p (473 s of 680 s) because
 * the f32 destination buffers fought activations for residency. Gate matches fc1/fc2 below. */
if (!h3_f16 && bw->qkv_f16) {
    wubumm_vk_widen_f16(vk, scratch_f16, bq, (uint32_t)((size_t)IH * H), PAR_EL(bl) + qkv_src, 0);
    wubumm_vk_widen_f16(vk, scratch_f16, bk, (uint32_t)((size_t)IH * H), PAR_EL(bl) + qkv_src + (uint32_t)((size_t)IH * H), 0);
    wubumm_vk_widen_f16(vk, scratch_f16, bv, (uint32_t)((size_t)IH * H), PAR_EL(bl) + qkv_src + (uint32_t)(2 * (size_t)IH * H), 0);
}
if (!h3_f16 && bw->out_f16)
    wubumm_vk_widen_f16(vk, scratch_f16, bo, (uint32_t)((size_t)H * IH), PAR_EL(bl) + out_src, 0);
if (bw->fc1_f16 && !h3_f16) {
    wubumm_vk_widen_f16(vk, scratch_f16, bfg, (uint32_t)((size_t)FD * H), PAR_EL(bl) + fc1_src, 0);
    wubumm_vk_widen_f16(vk, scratch_f16, bf1, (uint32_t)((size_t)FD * H), PAR_EL(bl) + fc1_src + (uint32_t)((size_t)FD * H), 0);
}
if (bw->fc2_f16 && !h3_f16)
    wubumm_vk_widen_f16(vk, scratch_f16, bf2, (uint32_t)((size_t)H * FD), PAR_EL(bl) + fc2_src, 0);

/* Content probe: descriptors proved identical between configs, so compare the BYTES the FFN
 * buffers actually received. Downloads the first 6 halves of each region through its own offset. */
if (getenv("H3_DUMP_W8") && bl == 5) {
    static const struct { const char *nm; wubumm_vk_buf_t *b; } t[4] = {
        {"scratch", NULL}, {"fg", NULL}, {"f1", NULL}, {"f2", NULL} };
    wubumm_vk_buf_t *vb[4] = { scratch_f16, fg16, f1_16, f2_16 };
    for (int ti = 0; ti < 4; ti++) {
        if (!vb[ti]) continue;
        uint16_t hv[6] = {0};
        wubumm_vk_buf_t v = *vb[ti];
        wubumm_vk_buf_download(vk, &v, hv, sizeof(hv));
        fprintf(stderr, "W8 %s off=%u: %04x %04x %04x %04x %04x %04x\n", t[ti].nm,
                (unsigned)vb[ti]->offset, hv[0], hv[1], hv[2], hv[3], hv[4], hv[5]);
        /* Head-only comparison proved nothing: sample three windows across the whole tensor so a
         * difference anywhere in the region shows up as a different sum. */
        {   const size_t win = 8192;                       /* halves */
            const size_t len = vb[ti]->size / sizeof(uint16_t);
            uint16_t *w = (uint16_t *)malloc(win * sizeof(uint16_t));
            if (w && len >= win) {
                const size_t offs[3] = { 0, (len / 2) & ~(size_t)7, len - win };
                unsigned long long sums[3] = {0,0,0};
                for (int k = 0; k < 3; k++) {
                    wubumm_vk_buf_t vv = *vb[ti];
                    vv.offset = vb[ti]->offset + (uint32_t)(offs[k] * sizeof(uint16_t));
                    vv.size = win * sizeof(uint16_t);
                    wubumm_vk_buf_download(vk, &vv, w, win * sizeof(uint16_t));
                    for (size_t j = 0; j < win; j++) sums[k] += w[j];
                }
                fprintf(stderr, "W8SUM %s: %llu %llu %llu\n", t[ti].nm, sums[0], sums[1], sums[2]);
                free(w);
            }
        }
    }
}
/* DECISIVE COPY CHECK: does the device slot hold THIS block's weights immediately after the
 * replay? Compares the first four halves at the slot's fg address against the first four halves of
 * the host tensor for this block. Device == host means the copy delivered the right bytes and the
 * corruption (if any) happens between here and the GEMM; device != host means the replay copied a
 * different source than the plan claims. */
if (getenv("H3_DUMP_COPY") && fg16 && bw->fc1_f16) {
    uint16_t hv[4] = {0,0,0,0};
    wubumm_vk_buf_t fv = *fg16;
    fv.offset = fg16->offset + (uint32_t)FG_BY(bl);
    fv.size = sizeof(hv);
    wubumm_vk_buf_download(vk, &fv, hv, sizeof(hv));
    {   const uint16_t *hh = (const uint16_t *)bw->fc1_f16;
        int same = (hv[0]==hh[0] && hv[1]==hh[1] && hv[2]==hh[2] && hv[3]==hh[3]);
        fprintf(stderr, "COPYCHK bl=%d slot=%d off=%llu dev=%04x %04x %04x %04x host=%04x %04x %04x %04x %s\n",
                bl, g_par_slot, (unsigned long long)fv.offset,
                hv[0],hv[1],hv[2],hv[3], hh[0],hh[1],hh[2],hh[3], same ? "MATCH" : "DIFFER"); }
}
if (getenv("H3_DUMP_WEIGHTS") && bl == 0) {
    /* Dump the engine's OWN post-dequantization f16 weights. The checkpoint's comfy_quant metadata says
     * these tensors are 'convrot' (rotated then quantized), so a Python oracle that guesses a per-row
     * weight_scale dequantizes them ~45x too small and then reports a near-identity block that is really
     * an oracle artifact. Handing the oracle the engine's own buffers removes quantization from the
     * comparison entirely: same weights both sides, only the arithmetic can differ. */
    const size_t n_fc1 = (size_t)2 * FD * H;   /* fc1 [2*ffn, hidden] */
    const size_t n_fc2 = (size_t)FD * H;       /* fc2 [hidden, ffn]  */
    if (bw->fc1_f16) {
        FILE *w = fopen("build/w_fc1.f16", "wb");
        if (w) { size_t wrote = fwrite(bw->fc1_f16, 2, n_fc1, w); fclose(w);
                 fprintf(stderr, "WDUMP fc1 %zu/%zu halves -> build/w_fc1.f16\n", wrote, n_fc1); }
        else fprintf(stderr, "WDUMP fc1 fopen FAILED\n");
    }
    if (bw->fc2_f16) {
        FILE *w = fopen("build/w_fc2.f16", "wb");
        if (w) { size_t wrote = fwrite(bw->fc2_f16, 2, n_fc2, w); fclose(w);
                 fprintf(stderr, "WDUMP fc2 %zu/%zu halves -> build/w_fc2.f16\n", wrote, n_fc2); }
        else fprintf(stderr, "WDUMP fc2 fopen FAILED\n");
    }
    /* qkv and out_proj complete the block: 3*IH*H and H*IH halves. */
    const size_t n_qkv = (size_t)3 * IH * H;
    const size_t n_out = (size_t)H * IH;
    if (bw->qkv_f16) {
        FILE *w = fopen("build/w_qkv.f16", "wb");
        if (w) { size_t wrote = fwrite(bw->qkv_f16, 2, n_qkv, w); fclose(w);
                 fprintf(stderr, "WDUMP qkv %zu/%zu halves -> build/w_qkv.f16\n", wrote, n_qkv); }
        else fprintf(stderr, "WDUMP qkv fopen FAILED\n");
    }
    if (bw->out_f16) {
        FILE *w = fopen("build/w_out.f16", "wb");
        if (w) { size_t wrote = fwrite(bw->out_f16, 2, n_out, w); fclose(w);
                 fprintf(stderr, "WDUMP out %zu/%zu halves -> build/w_out.f16\n", wrote, n_out); }
        else fprintf(stderr, "WDUMP out fopen FAILED\n");
    }
}
if (getenv("H3_DUMP_ADDR") && bl <= 1) {
    fprintf(stderr,
        "ADDR bl=%d slot=%d | scratch=%llx off=%u sz=%zu | fg=%llx off=%u sz=%zu"
        " | f1=%llx off=%u sz=%zu | f2=%llx off=%u sz=%zu\n",
        bl, g_par_slot,
        (unsigned long long)(uintptr_t)(scratch_f16 ? scratch_f16->buffer : NULL),
        scratch_f16 ? (unsigned)scratch_f16->offset : 0u, scratch_f16 ? scratch_f16->size : (size_t)0,
        (unsigned long long)(uintptr_t)(fg16 ? fg16->buffer : NULL),
        fg16 ? (unsigned)fg16->offset : 0u, fg16 ? fg16->size : (size_t)0,
        (unsigned long long)(uintptr_t)(f1_16 ? f1_16->buffer : NULL),
        f1_16 ? (unsigned)f1_16->offset : 0u, f1_16 ? f1_16->size : (size_t)0,
        (unsigned long long)(uintptr_t)(f2_16 ? f2_16->buffer : NULL),
        f2_16 ? (unsigned)f2_16->offset : 0u, f2_16 ? f2_16->size : (size_t)0);
}
/* H3_WIDEN_PARITY=1: prove the GPU widen equals the trusted CPU F32 path,
 * element for element, on block 0. One-to-one or nothing. */
if (getenv("H3_WIDEN_PARITY") && bl == 0 && bw->qkv_f16) {
    struct { wubumm_vk_buf_t *buf; const char *suffix; int64_t n; int64_t ref_off; } chk[] = {
        { bq,  "attn.qkv_proj.weight", (int64_t)IH * H,  0 },
        { bk,  "attn.qkv_proj.weight", (int64_t)IH * H,  (int64_t)IH * H },
        { bv,  "attn.qkv_proj.weight", (int64_t)IH * H,  2 * (int64_t)IH * H },
        { bo,  "attn.out_proj.weight", (int64_t)H * IH,  0 },
        { bf1, "mlp.fc1.weight",       (int64_t)FD * H,  (int64_t)FD * H },
        { bf2, "mlp.fc2.weight",       (int64_t)H * FD,  0 },
    };
    for (size_t ci = 0; ci < sizeof(chk) / sizeof(chk[0]); ci++) {
        char nm2[256];
        snprintf(nm2, 256, "blocks.%d.%s", phys[bl], chk[ci].suffix);
        int64_t cnt2 = 0;
        float *ref2 = wubumm_st_get_f32(st, nm2, &cnt2);
        float *got2 = malloc((size_t)chk[ci].n * sizeof(float));
        if (!ref2 || !got2) { printf("PARITY %s: LOAD FAIL\n", nm2); free(ref2); free(got2); continue; }
        wubumm_vk_buf_download(vk, chk[ci].buf, got2, (size_t)chk[ci].n * sizeof(float));
        double mx = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        int64_t exact = 0, nbad = 0;
        for (int64_t i = 0; i < chk[ci].n; i++) {
            double a = (double)ref2[chk[ci].ref_off + i], b = (double)got2[i];
            double d = a - b; if (d < 0) d = -d;
            if (d > mx) mx = d;
            if (d == 0.0) exact++; else if (d > 1e-6) nbad++;
            dot += a * b; na += a * a; nb += b * b;
        }
        double cos = (na > 0 && nb > 0) ? dot / (sqrt(na) * sqrt(nb)) : 0.0;
        printf("PARITY %-46s n=%lld exact=%lld bad>1e-6=%lld max_abs=%.6e cos=%.9f  %s\n",
               nm2, (long long)chk[ci].n, (long long)exact, (long long)nbad, mx, cos,
               (cos >= 0.999999 && nbad == 0) ? "OK" : "MISMATCH");
        fflush(stdout);
        free(ref2); free(got2);
    }
}

}
}

/* ---- phase timing ----------------------------------------------------------------
 * Per-block load/compute was already instrumented, but nothing separated the three things a
 * 62 s run is actually made of: everything before the diffusion loop (model open, weight
 * uploads, text encode), the diffusion loop itself, and the output path. Without that split
 * every optimisation is aimed at a guess. These stamps are cheap and print only under
 * H3_TIMING, so one run answers the question instead of three.
 */
static struct { const char *name; double t; } g_phase[16];
static int g_nphase = 0;

static void h3_phase(const char *name) {
    if (g_nphase >= 16) return;
    g_phase[g_nphase].name = name;
    g_phase[g_nphase].t = h3_now_s();
    g_nphase++;
}

static void h3_phase_dump(void) {
    if (!getenv("H3_TIMING") || g_nphase < 2) return;
    const double total = g_phase[g_nphase - 1].t - g_phase[0].t;
    fprintf(stderr, "\n=== PHASE TIMING ===\n");
    for (int i = 1; i < g_nphase; i++) {
        const double d = g_phase[i].t - g_phase[i - 1].t;
        fprintf(stderr, "  %-34s %8.2f s  %5.1f%%\n", g_phase[i].name, d,
                total > 0.0 ? 100.0 * d / total : 0.0);
    }
    fprintf(stderr, "  %-34s %8.2f s\n", "TOTAL", total);
}

/* ---- Vulkan-native qknorm+rope and attention: the CUDA-free path -------------------------------
 * Both helpers exist so the engine can run a block with NO CUDA in it at all. They take Vulkan
 * buffers directly - the CUDA versions take the interop cuda_ptr of those same buffers, which is
 * why attention used to appear as "CUDA_INTEROP: host-side call": the kernel ran on CUDA over
 * Vulkan-allocated memory. Handing the Vulkan buffer to a Vulkan dispatch removes the interop, the
 * external-memory ownership question and the cudaStreamSynchronize in one move.
 * Returns the wubumm_vk_dispatch status, or -1 if the shader is missing. */
static int dispatch_qknorm_rope_vk(wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *gq, wubumm_vk_buf_t *gk,
                                   wubumm_vk_buf_t *nq, wubumm_vk_buf_t *nk, wubumm_vk_buf_t *cs,
                                   int n_tok, int n_heads, int n_dim, int n_rot)
{
    const int id = wubumm_vk_shader_id(vk, "qknorm_rope_v1_shader");
    if (id < 0) return -1;
    uint32_t p[4] = { (uint32_t)n_tok, (uint32_t)n_heads, (uint32_t)n_dim, (uint32_t)n_rot };
    wubumm_vk_buf_t *b[5] = { gq, gk, nq, nk, cs };
    return wubumm_vk_dispatch(vk, id, b, 5, p, 4, (uint32_t)n_heads, (uint32_t)n_tok, 1);
}

static int dispatch_attn_cm_vk_named(wubumm_vk_ctx_t *vk, const char *cm_name, int atb,
                                     wubumm_vk_buf_t *gq, wubumm_vk_buf_t *gk,
                                     wubumm_vk_buf_t *gv, wubumm_vk_buf_t *go,
                                     int n_tok, int n_heads, int n_dim, int row_stride)
{
    /* Kernel and tile size are selected by env so the engine can A/B them without a rebuild, and so a
     * mismatch is one env var away from being isolated instead of needing a new binary.
     *   cm2  = BR 32 / BC 16 / 21 KB shared -> two workgroups per SM, f32 K/V   (509.7 ms, measured)
     *   cm2h = same kernel, packed-f16 K/V  -> half the bytes on the wire
     *   cm1  = BR 64 / BC 32 / 48 KB shared -> one workgroup per SM            (561.7 ms, measured)
     * BR must match the shader's BR: the grid is in units of BR and the kernel stores whole BR-row
     * tiles into O, so a mismatch writes past the buffer (the driver reports that as out-of-memory). */
    const int id = wubumm_vk_shader_id(vk, cm_name);
    if (id < 0) {
        fprintf(stderr, "ATTN-VK: shader '%s' not registered (H3_ATTN_CM_NAME/H3_ATTN_CM_BR set?)\n", cm_name);
        return -1;
    }
    const float scale = 1.0f / sqrtf((float)n_dim);
    /* cm4 reads Q as packed f16 from global (register fragments per K-step; no qs stage).
     * Convert once per dispatch into a cached grow-only buffer. Same rounding as cm2's
     * shared staging cast (f32->f16 RNE), so Q values are bit-identical. */
    if (!strcmp(cm_name, "flash_attn_cm4_shader") || !strcmp(cm_name, "flash_attn_cm5_shader") || !strcmp(cm_name, "flash_attn_cm6_shader")) {
        static wubumm_vk_buf_t *s_q16 = NULL;
        static size_t s_q16_bytes = 0;
        static const void *s_q16_vk = NULL;
        size_t need = (size_t)n_tok * (size_t)row_stride * sizeof(uint16_t);
        if (!s_q16 || s_q16_vk != (const void *)vk || need > s_q16_bytes) {
            if (s_q16) wubumm_vk_buf_destroy(vk, s_q16);
            s_q16 = wubumm_vk_buf_create(vk, need, 0);
            s_q16_bytes = need;
            s_q16_vk = (const void *)vk;
            if (!s_q16) { fprintf(stderr, "ATTN-VK cm4: Q f16 buffer alloc failed\n"); return -2; }
        }
        if (wubumm_vk_f32_to_f16(vk, s_q16, gq, (uint32_t)((size_t)n_tok * (size_t)row_stride)) != 0) {
            fprintf(stderr, "ATTN-VK cm4: Q f32->f16 convert failed\n"); return -3;
        }
        gq = s_q16;
    }
    uint32_t p[4];
    p[0] = (uint32_t)n_tok;
    p[1] = (uint32_t)row_stride;              /* heads * n_dim */
    memcpy(&p[2], &scale, 4);
    p[3] = 0;
    wubumm_vk_buf_t *b[4] = { gq, gk, gv, go };
    return wubumm_vk_dispatch(vk, id, b, 4, p, 4, (uint32_t)((n_tok + atb - 1) / atb),
                              (uint32_t)n_heads, 1);
}

/* Default attention entry: kernel and BR from the environment, so the engine can A/B builds of the
 * same binary without recompiling. */
static int dispatch_attn_cm_vk(wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *gq, wubumm_vk_buf_t *gk,
                               wubumm_vk_buf_t *gv, wubumm_vk_buf_t *go,
                               int n_tok, int n_heads, int n_dim, int row_stride)
{
    const char *cm_name = getenv("H3_ATTN_CM_NAME");
    if (!cm_name) cm_name = "flash_attn_cm2_shader";
    const int atb = getenv("H3_ATTN_CM_BR") ? atoi(getenv("H3_ATTN_CM_BR")) : 32;
    return dispatch_attn_cm_vk_named(vk, cm_name, atb, gq, gk, gv, go, n_tok, n_heads, n_dim, row_stride);
}

/* f32 -> packed f16 pairs, so attention can read K/V at half the bytes. See shaders/h3_pack_f16.comp:
 * the kernel stages K/V as float16_t regardless, so this is a pure bandwidth change, not a precision
 * one. One pass per block over K and V; measured cost is ~2 ms against ~250 ms saved. */
static int dispatch_pack_f16(wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *src, wubumm_vk_buf_t *dst,
                             size_t n_elems)
{
    const int id = wubumm_vk_shader_id(vk, "h3_pack_f16_shader");
    if (id < 0) return -1;
    if (n_elems & 3u) return -3;              /* vec4 groups: refuse to truncate a tail */
    uint32_t p[2];
    p[0] = (uint32_t)(n_elems / 4u);          /* vec4 groups; each group is 4 halves = 2 f16 pairs */
    p[1] = 0;
    wubumm_vk_buf_t *b[2] = { src, dst };
    const uint32_t per_wg = 128u;             /* one vec4 group per thread, 128 threads */
    const uint32_t groups = (uint32_t)(n_elems / 4u);
    return wubumm_vk_dispatch(vk, id, b, 2, p, 2, (groups + per_wg - 1u) / per_wg, 1, 1);
}

/* Fine-grained setup stamp. The phase marks are too coarse for the 1 s setup window and stopwatch
 * reasoning about it produced two wrong conclusions already. Opt-in only (H3_TSTAMP=1). */
static double g_tl = 0.0;
static void tstamp(const char *tag) {
    static int on = -1;
    if (on < 0) on = getenv("H3_TSTAMP") ? 1 : 0;
    double n = h3_now_s();
    if (on && g_tl > 0.0) fprintf(stderr, "TSTAMP %-26s %7.1f ms\n", tag, (n - g_tl) * 1000.0);
    g_tl = n;
}

/* MEASURED: unmapping the view on a worker thread while the VAE phase runs saves nothing - the
 * worker does run and finish, but st closed stays at 1.41 s and wall is unchanged, so the teardown
 * is not overlappable with CPU VAE work. Recorded so this is not attempted again; the serial unmap
 * below is the correct shape. */
int main(int argc, char **argv) {
    /* 8-worker staged upload is normally switched on only by the prefetch worker (line ~335),
     * which measures SLOWER and segfaults when enabled alone. The fast staging path does not
     * need that thread: unlock it independently so its measured 10.86 GB/s can be used with the
     * worker off. Single-threaded staging is ~6 GB/s, which is the whole CPU surplus. */
    if (getenv("H3_STAGE_MT")) { extern int wubumm_vk_r2x_mode; wubumm_vk_r2x_mode = 1; }
    /* CHECKPOINT STAMP for H3_I4_CACHE. The pack cache is keyed by block geometry, which is identical
     * across checkpoints, so a cache built for a different model would silently load foreign codes.
     * Publish size+mtime of the model once; both the packer and the loader fold it into the filename. */
    if (argc > 1 && i4c_dir()) {
        struct _stat64 _sb;
        if (_stat64(argv[1], &_sb) == 0) {
            char _b[64];
            snprintf(_b, sizeof _b, "%llx%llx", (unsigned long long)_sb.st_size,
                     (unsigned long long)_sb.st_mtime);
            _putenv_s("H3_I4_CACHE_STAMP", _b);
        }
    }
    wubu_crt_guard_install();  /* must be first: a silent CRT fastfail is unreadable from outside */
    h3_geometry_init();        /* runtime geometry from H3_LATENT_T/H/W (was compile-time) */
    phase_mark("start");   /* so text/weights show a split instead of the first mark reading 0.0 */
    /* Geometry banner. A geometry experiment must be identifiable from the run's own output,
     * not from which .bat was typed -- the T=13 rejection lived only in a doc comment and cost
     * a session to question. */
    fprintf(stderr, "GEOMETRY: LATENT_T=%d LATENT_H=%d LATENT_W=%d -> %dx%d px, %d frames, %d video patches\n",
            LATENT_T, LATENT_H, LATENT_W, H3_PIXEL_W, H3_PIXEL_H, H3_PIXEL_FRAMES, NUM_PATCHES);
    fprintf(stderr, "GEOMETRY: audio latents per channel = %d, so H3_AUDIO_ROWS must be %d\n",
            (H3_PIXEL_FRAMES * 40 + 12) / 24, 2 * ((H3_PIXEL_FRAMES * 40 + 12) / 24));
    /* Diagnostic for the periodic stall: the loop shows a ~535 ms gap at blocks 11, 21, 31, 41
     * - every ~3.5 s - with nothing in the code between blocks. That cadence looks like the
     * Windows balance-set manager trimming the working set of a process holding a 40 GB mapping.
     * H3_WS_MIN_MB=<mb> pins a minimum working set so the trim cannot evict us; if the stalls
     * disappear, the theory is confirmed. Opt-in because a large minimum is a real commitment. */
#ifdef _WIN32
    { const char *ws = getenv("H3_WS_MIN_MB");
      if (ws && *ws) {
          SIZE_T mb = (SIZE_T)atoi(ws) << 20;
          SIZE_T cur_min = 0, cur_max = 0;
          if (SetProcessWorkingSetSize(GetCurrentProcess(), mb, mb * 2)) {
              GetProcessWorkingSetSize(GetCurrentProcess(), &cur_min, &cur_max);
              fprintf(stderr, "H3_WS_MIN_MB: working set pinned min=%zu MB max=%zu MB\n",
                      (size_t)(cur_min >> 20), (size_t)(cur_max >> 20));
          } else {
              fprintf(stderr, "H3_WS_MIN_MB: SetProcessWorkingSetSize(%zu MB) FAILED err=%lu\n",
                      (size_t)mb, (unsigned long)GetLastError());
          }
      } }
#endif
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <safetensors_path> <num_steps>\n", argv[0]);
        return 1;
    }
    h3_phase("start");
    const char *st_path = argv[1];
    int num_steps = atoi(argv[2]);
    g_run_steps = num_steps;   /* the schedule getters below read this */
    if (num_steps < 1 || num_steps > 63) {
        fprintf(stderr, "FATAL: steps=%d out of supported range [1,63] (schedule tables are built for <=63 steps)\n", num_steps);
        return 1;
    }
    /* Tensor-core flash attention is the default: 1,344 ms vs 33,017 ms for the SIMT
     * tiled kernel at T=13190/H=56/D=128, cos 0.99999997 against it.
     * H3_ATTN_VK=1 forces the Vulkan shader; H3_CUDA_ATTN=2 selects the old tiled kernel,
     * =1 the per-(token,head) kernel, =0 no CUDA. */
    /* Default is the tensor-core flash kernel (3). It was NOT the default because it was broken:
     * the launch was async and the interop caller read O before the kernel ran, so it reported
     * 4.9 ms and wrote garbage (cos -0.079 against the tiled kernel). The launch now synchronises
     * its stream. Measured at T=13,190/H=56/D=128: attention 2,111 ms -> 406 ms, and the end-to-end
     * tensor is cos 0.999998987 / rms 6.10e-02 against the tiled kernel - a float reordering of the
     * same reduction, not a different computation. H3_CUDA_ATTN=2 restores the tiled kernel,
     * H3_ATTN_VK=1 the Vulkan shader (60 x 645 ms = 38.7 s: still the slow one). */
    /* H3_ATTN_VK=2: the Vulkan cooperative-matrix flash kernel (flash_attn_cm1). This is the mode
     * that retires the CUDA interop call rather than wrapping it: it runs on the Vulkan buffers
     * directly. Parity is gated by the naive-f32 bench (tools/bench_attn_vk.c, cos 0.999999785 at
     * T=128), not by agreement with the CUDA kernel it replaces.
     * H3_QKNORM_VK=1: qknorm+rope on Vulkan (qknorm_rope_v1), a faithful port of the CUDA reduction
     * order so it can be bit-identical. Both are VALUE-parsed: =0 means off. */
    int use_vk_attn_cm = getenv("H3_ATTN_VK") ? atoi(getenv("H3_ATTN_VK")) : 2;   /* Vulkan by default */
    if (use_vk_attn_cm == 1) use_vk_attn_cm = 0;   /* 1 was the retired h3_attn_v6: still refused */
    int use_vk_qknorm = getenv("H3_QKNORM_VK") ? atoi(getenv("H3_QKNORM_VK")) : 1;  /* Vulkan by default */
#ifdef H3_VULKAN_ONLY
    /* CUDA is not in this binary. Say so loudly rather than ignoring the env: a reader who
     * sets H3_ATTN_VK=0 expecting the CUDA kernel must learn it is gone, not wonder why the
     * numbers did not change. (use_cuda_interop is declared a few lines below; it is forced
     * to 0 right after its initialiser.) */
    if (getenv("H3_CUDA_INTEROP") || getenv("H3_ATTN_VK") || getenv("H3_QKNORM_VK")) {
        fprintf(stderr, "VULKAN-ONLY build: CUDA path not linked; forcing attn=cm2 coopmat, "
                        "qknorm=Vulkan, activation buffers device-local\n");
    }
    use_vk_attn_cm = 2;
    use_vk_qknorm = 1;
#endif
    int use_cuda_attn = getenv("H3_CUDA_ATTN") ? atoi(getenv("H3_CUDA_ATTN"))
                        : use_vk_attn_cm
                        ? 3      /* keep the mode number: the branch structure and logs still work */
                        /* H3_ATTN_VK=1 (Vulkan h3_attn_v6) is REFUSED, not offered: measured at
                         * 60 calls x 645 ms = 38.7 s/block AND cos 0.9857 - 49x slower than the
                         * CUDA flash kernel while also being numerically wrong. A switch that can
                         * only produce a wrong answer slowly is a trap, so it warns and stays on 3. */
                        : (getenv("H3_ATTN_VK") && fprintf(stderr,
                              "WARN H3_ATTN_VK ignored: the Vulkan attention shader is 38.7 s/block "
                              "and cos 0.9857 (wrong). Using CUDA flash (mode 3).\n"), 3);
    /* Vulkan is the engine's default path, not an opt-in one. CUDA is the fallback:
     * interop exists to share buffers with the legacy CUDA attention kernels, so it stays OFF
     * unless asked for -- with interop on, q/k/v/attn are allocated as EXPORTED (host-visible)
     * buffers, and attention then reads them over PCIe instead of from VRAM. That is a
     * correctness-neutral, bandwidth-hostile default and it was the reason the packed path
     * looked 8x slower than its own kernel.
     *   H3_CUDA_INTEROP=1  opt back in to CUDA-shared buffers
     *   H3_NO_CUDA_INTEROP=1  explicit off (same as the default now)
     *   H3_ATTN_VK          default 2 = coopmat cm2 (f16 tiles), 1 = cm1, 0 = CUDA
     *   H3_QKNORM_VK        default 1 = qknorm+rope on Vulkan, 0 = CUDA
     */
    int use_cuda_interop = getenv("H3_NO_CUDA_INTEROP") ? 0
                           : (getenv("H3_CUDA_INTEROP") ? atoi(getenv("H3_CUDA_INTEROP")) : 0);
#ifdef H3_VULKAN_ONLY
    use_cuda_interop = 0;   /* there is no CUDA runtime in this binary to interop with */
#endif
    int use_cuda_fp32 = getenv("H3_CUDA_FP32") ? atoi(getenv("H3_CUDA_FP32")) : 0;
    int use_cuda_exact = getenv("H3_CUDA_EXACT") ? atoi(getenv("H3_CUDA_EXACT")) : 0;
    int use_prefetch = getenv("H3_NO_PREFETCH") ? 0 : 1;
    int probe_resid = getenv("H3_PROBE_RESID") ? 1 : 0;
    /* H3_QKNORM_FAST=1: coalesced qknorm+rope. The original gives each thread one
     * (token,head) and loops over dim, so warp lanes stride by 512 bytes and it measured
     * 3.51 GB/s (30.8 ms/block). The coalesced version measures 186 GB/s (0.58 ms) - 53x.
     * It sums the RMS in a tree reduction instead of serially, so results differ at
     * 3.7e-08 absolute (3.8e-07 relative): NOT byte-identical, hence opt-in until the
     * end-to-end cosine gate is run. */
    /* Parse the VALUE, not presence: H3_QKNORM_FAST=0 must mean OFF, matching H3_VK_F16=0 and the
     * rest of this engine's convention. (Presence-testing made "=0" silently enable the fast
     * kernel, which is how a A/B could compare the fast path against itself.) */
    /* NOW DEFAULT ON. Measured: 31.212 ms -> 0.924 ms per block (34x) and the q/k tensors after
     * qknorm+rope are BIT-IDENTICAL to the scalar kernel (0 of 6164480 elements differ), so this
     * is a pure launch-geometry change with no numerical risk. An earlier measurement had it
     * opt-in only because the presence-vs-value bug above made its A/B meaningless.
     * H3_QKNORM_FAST=0 restores the old kernel for comparison. */
    const char *qk_env = getenv("H3_QKNORM_FAST");
    int qknorm_fast = (qk_env && qk_env[0] == '0' && qk_env[1] == '\0') ? 0 : 1;
    int use_batch = getenv("H3_BATCH_DISPATCH") ? atoi(getenv("H3_BATCH_DISPATCH")) : 0;
    int use_cuda_qknorm_only = getenv("H3_NO_CUDA_QKNORM") ? 0
                               : (getenv("H3_CUDA_QKNORM_ONLY") ? atoi(getenv("H3_CUDA_QKNORM_ONLY")) : 1);

    /* Open safetensors */
    wubumm_st_t *st = wubumm_st_open(st_path);
    if (!st) { fprintf(stderr, "FAIL: cannot open %s\n", st_path); return 1; }
    fprintf(stderr, "Opened %s: %d tensors\n", st_path, st->num_tensors);
    /* Geometry is read from the file, not assumed: 313 #define'd copies of H/IH/FD exist across this
     * tree and each one was correct for exactly one checkpoint. A mismatch is reported field by
     * field instead of being reinterpreted. Set H3_GEOM_STRICT=1 to refuse to run at all. */
    {
        int gv = h3_geom_check_size(st);
        if (gv > 0) {
            fprintf(stderr, "FAIL: %s is truncated - the tail of the file is missing, so some tensors "
                            "are read as garbage. Re-download it; do not debug the engine against it.\n", st_path);
            return 1;
        }
    }
    {
        int gv = h3_geom_verify(st, "checkpoint");
        if (gv < 0) { fprintf(stderr, "FAIL: checkpoint geometry unreadable\n"); return 1; }
        if (gv > 0 && getenv("H3_GEOM_STRICT")) {
            fprintf(stderr, "FAIL: H3_GEOM_STRICT=1 and the checkpoint does not match this build\n");
            return 1;
        }
    }
    h3_phase("weights mapped (st_open)");
    { const char *ap = getenv("H3_PI3_ADAPTER");
      if (ap && *ap) {
          wubumm_st_t *aptr = wubumm_st_open(ap);
          const char *sc = getenv("H3_PI3_SCALE");
          pi3_set_adapter(aptr, sc ? (float)atof(sc) : 1.0f);
          if (pi3_adapter) fprintf(stderr, "pi3: adapter %s (%d tensors), scale %.3f\n", ap, pi3_adapter_tensors(), sc ? (float)atof(sc) : 1.0f);
          else fprintf(stderr, "WARN: cannot open pi3 adapter %s\n", ap);
      }
    }
    gpu_dequant = !getenv("H3_NO_GPU_DEQUANT");
    gpu_widen = !getenv("H3_NO_GPU_WIDEN");
    /* Read the option, do not infer it from the marker's existence.
     *
     * This line used to be convrot = wubumm_st_find(st, "...comfy_quant") ? 1 : 0; and that
     * single inference is why the INT8 path measured cos 0.59 while its weights were fine.
     * Measured on minimax_h3_pi2step_i8.safetensors: its 200 comfy_quant markers are 72 bytes of
     * non-JSON binary, and its int8 linears are NOT Hadamard-rotated - dequantised with their
     * per-row scales they match the F16 checkpoint at cos 0.999896275, while un-rotating them (as
     * the existence check forced) collapses that layer to 0.06155. The weights were never wrong;
     * the loader un-rotated them because a tensor was present.
     *
     * wubumm_st_comfy_quant_flag() parses the blob and requires "convrot": true, returning 0 for a
     * missing, unreadable or non-JSON blob - the safe direction, since a spurious un-rotation
     * destroys the tensor while a skipped one is a no-op on unrotated checkpoints. */
    convrot = wubumm_st_comfy_quant_flag(st, "blocks.0.attn.qkv_proj", "convrot");
    /* The comfy_quant marker travels with the weights, so a checkpoint whose INT8 linears were
     * quantised from plain (unrotated) F16 tensors still carries it and would be un-rotated into
     * nonsense - and segfault. H3_NO_CONVROT=1 forces the plain reading. Gate for the
     * W8A16-ablation checkpoint produced by tools/quantize_i8_stream.py. */
    if (getenv("H3_NO_CONVROT") && convrot) {
        convrot = 0;
        fprintf(stderr, "CONVROT: overridden OFF by H3_NO_CONVROT (weights are plain INT8)\n");
    }
    if (convrot && gpu_dequant) {
        gpu_dequant = 0;
        fprintf(stderr, "CONVROT: INT8 linears are Hadamard-rotated; host dequant + unrotate forced (GPU INT8 dequant cannot rotate)\n");
    }
    fprintf(stderr, "WEIGHT_DEQUANT: %s%s\n", gpu_dequant ? "GPU" : "CPU", convrot ? " + CONVROT UNROTATE" : "");
    { const char *sp = getenv("H3_I8_STORE");
      if (sp) {
          i8_store = wubumm_st_open(sp);
          if (!i8_store) fprintf(stderr, "I8_STORE: FAILED to open %s\n", sp);
          else if (pi3_adapter)
              fprintf(stderr, "I8_STORE: IGNORED — the pi3 adapter applies a LoRA to the f32 "
                              "weights AFTER load, so an overlay quantised from base weights "
                              "would silently drop it. Quantise the adapter-applied weights instead.\n");
          else {
              /* Overlay weights are ours: no comfy_quant rotation to undo, so the GPU can
               * dequantise them and the block crosses the link as INT8 (half the bytes). */
              gpu_dequant = getenv("H3_NO_GPU_DEQUANT") ? 0 : 1;
              gpu_widen = 0;
              fprintf(stderr, "I8_STORE: %s opened, GPU dequant %s (W8A16 overlay)\n",
                      sp, gpu_dequant ? "ON" : "OFF");
          }
      } }

    /* Both inputs to the weight-load context are final now: create it once. */
    gw = h3vk2_wload_create(i8_store, convrot);
    ub = h3vk2_ubatch_create();
    if (!gw) { fprintf(stderr, "FAIL: cannot create weight-load context\n"); return 1; }

    /* Create Vulkan context */
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (getenv("H3_I8_SELFTEST")) {
        const int rc_gemm = wubumm_vk_i8gemm_selftest(vk);
        /* Quantiser gate: every code must dequantise to within half an int8 step of its input, and the
         * per-row scale must equal 127/amax. Anything worse means the pipeline would lose accuracy before
         * the GEMM even runs. */
        {
            const uint32_t M = 64u, K = 64u;
            uint16_t *xh = (uint16_t *)malloc((size_t)M * K * 2);
            float    *xr = (float *)malloc((size_t)M * K * sizeof(float));
            int8_t   *qh = (int8_t *)malloc((size_t)M * K);
            float    *sh = (float *)malloc((size_t)M * sizeof(float));
            int bad = 0; float worst = 0.f, worst_scale = 0.f;
            for (uint32_t i = 0; i < M; i++)
                for (uint32_t k = 0; k < K; k++) {
                    const float v = ((float)((int)((i * 13u + k * 7u) % 101u) - 50)) / 50.0f;
                    xr[(size_t)i * K + k] = v;
                    xh[(size_t)i * K + k] = f2h(v);
                }
            wubumm_vk_buf_t *bx = wubumm_vk_buf_create(vk, (size_t)M * K * 2, 1);
            wubumm_vk_buf_t *bq = wubumm_vk_buf_create(vk, (size_t)M * K, 1);
            wubumm_vk_buf_t *bs = wubumm_vk_buf_create(vk, (size_t)M * sizeof(float), 1);
            wubumm_vk_buf_upload(vk, bx, xh, (size_t)M * K * 2);
            wubumm_vk_buf_zero(vk, bq, (size_t)M * K);
            wubumm_vk_buf_zero(vk, bs, (size_t)M * sizeof(float));
            const int rc_q = wubumm_vk_quant_act_i8(vk, bq, bs, bx, M, K);
            wubumm_vk_buf_download(vk, bq, qh, (size_t)M * K);
            wubumm_vk_buf_download(vk, bs, sh, (size_t)M * sizeof(float));
            for (uint32_t i = 0; i < M; i++) {
                float am = 0.f;
                for (uint32_t k = 0; k < K; k++) am = fmaxf(am, fabsf(xr[(size_t)i * K + k]));
                const float sr = (am > 0.f) ? 127.0f / am : 0.f;
                worst_scale = fmaxf(worst_scale, fabsf(sh[i] - sr));
                for (uint32_t k = 0; k < K; k++) {
                    /* scale = 127/amax, so codes are value*scale and DEQUANT IS code/scale. The first
                     * version multiplied here and "measured" 16,457 error - the test was wrong, not
                     * the shader. */
                    const float deq = (sh[i] > 0.f) ? ((float)qh[(size_t)i * K + k] / sh[i]) : 0.f;
                    const float err = fabsf(deq - xr[(size_t)i * K + k]);
                    worst = fmaxf(worst, err);
                    /* 0.5/sh = half an int8 step; +2e-3 absorbs f16 representation of the input. */
                    if (sh[i] > 0.f && err > 0.5f / sh[i] + 2e-3f) bad++;
                }
            }
            /* A failed dispatch leaves the buffers zero, and zeros satisfy every tolerance - the first
             * version of this test printed PASS with rc=-1. A gate that cannot fail is not a gate. */
            if (rc_q != 0 || worst_scale > 1e-2f || worst == 0.f)   /* f16 amax explains ~3e-3 */ bad = bad ? bad : 1;
            fprintf(stderr, "I8QUANT rc=%d scale_err=%.6f worst_dequant=%.6f viol=%d/%u %s\n", rc_q, worst_scale, worst, bad, M * K, bad ? "FAIL" : "PASS");
        }
    }
    /* H3_GEMM_BENCH — measure the f16 (v13) and int8 cooperative-matrix GEMMs on the SAME shape, with a
     * real device wait after every launch. Without the wait a benchmark measures submission, not execution,
     * and that is how a 7x-slower kernel can look fast. Shape 2048x2048x1024 is small enough to fit beside
     * the model on an 8 GB card and large enough that launch overhead is not the number.
     * This exists because int8 was measured 3.75x slower end-to-end (H3_GEMM_I8RAW) and it is not worth
     * writing a quantised pipeline on top of a kernel nobody has timed in isolation. */
    /* H3_GEMM_BENCH — time the f16 (v13) and int8 cooperative-matrix GEMMs on the SAME shape.
     *
     * Every launch's return code is checked and any non-zero result ABORTS the timing. That is not
     * defensive style, it is the lesson from this file's first version: the int8 kernel crashed the GPU
     * (VK_ERROR_DEVICE_LOST), the fence returned immediately, and the timer happily reported 0.06 ms for
     * 8.6 GFLOP - a fake 143 TFLOP/s, 80% of the card's int8 ceiling, from a kernel that never ran.
     * A benchmark that cannot fail is a lie with a decimal point. */
    if (getenv("H3_GEMM_BENCH")) {
        const uint32_t bM = getenv("H3_BENCH_M") ? (uint32_t)atoi(getenv("H3_BENCH_M")) : 2048u;
        const uint32_t bN = getenv("H3_BENCH_N") ? (uint32_t)atoi(getenv("H3_BENCH_N")) : 2048u;
        const uint32_t bK = getenv("H3_BENCH_K") ? (uint32_t)atoi(getenv("H3_BENCH_K")) : 1024u;
        const size_t nA = (size_t)bM * bK, nW = (size_t)bN * bK, nC = (size_t)bM * bN;
        wubumm_vk_buf_t *ba16 = wubumm_vk_buf_create(vk, nA * 2u, 1);
        wubumm_vk_buf_t *bw16 = wubumm_vk_buf_create(vk, nW * 2u, 1);
        wubumm_vk_buf_t *bc32 = wubumm_vk_buf_create(vk, nC * 4u, 1);
        wubumm_vk_buf_t *ba8  = wubumm_vk_buf_create(vk, nA, 1);
        wubumm_vk_buf_t *bw8  = wubumm_vk_buf_create(vk, nW, 1);
        if (ba16 && bw16 && bc32 && ba8 && bw8) {
            uint16_t *ha = (uint16_t *)malloc(nA * 2u);
            uint16_t *hw = (uint16_t *)malloc(nW * 2u);
            int8_t   *qa = (int8_t *)malloc(nA);
            int8_t   *qw = (int8_t *)malloc(nW);
            if (ha && hw && qa && qw) {
                for (size_t i = 0; i < nA; i++) { ha[i] = (i & 1u) ? 0x3C00u : 0x3800u; qa[i] = (int8_t)((i % 7u) - 3); }
                for (size_t i = 0; i < nW; i++) { hw[i] = (i & 1u) ? 0x3800u : 0x3C00u; qw[i] = (int8_t)((i % 5u) - 2); }
                wubumm_vk_buf_upload(vk, ba16, ha, nA * 2u);
                wubumm_vk_buf_upload(vk, bw16, hw, nW * 2u);
                wubumm_vk_buf_upload(vk, ba8, qa, nA);
                wubumm_vk_buf_upload(vk, bw8, qw, nW);
                wubumm_vk_wait(vk);
                const double flops = 2.0 * (double)bM * (double)bN * (double)bK;
                const int IT = 10;
                int rc = 0;
                for (int rep = 0; rep < 2 && rc == 0; rep++) { rc = wubumm_vk_gemm_coopmat_v6(vk, bc32, ba16, bw16, bM, bN, bK); wubumm_vk_wait(vk); }
                if (rc != 0) {
                    fprintf(stderr, "GEMMBENCH f16v13 M=%u N=%u K=%u ABORT rc=%d (no timing)\n", bM, bN, bK, rc);
                } else {
                    double t0 = h3_now_s(); int ok = 1;
                    for (int it = 0; it < IT; it++) {
                        rc = wubumm_vk_gemm_coopmat_v6(vk, bc32, ba16, bw16, bM, bN, bK);
                        wubumm_vk_wait(vk);
                        if (rc != 0) { ok = 0; break; }
                    }
                    double ms = (h3_now_s() - t0) * 1000.0 / (double)IT;
                    if (ok) fprintf(stderr, "GEMMBENCH f16v13 M=%u N=%u K=%u ms=%.3f GFLOP/s=%.1f\n", bM, bN, bK, ms, flops / (ms * 1e6));
                    else    fprintf(stderr, "GEMMBENCH f16v13 M=%u N=%u K=%u ABORT mid-run rc=%d (no timing)\n", bM, bN, bK, rc);
                }
                /* int8 SSBO read at the full grid: no coopmat, no int8 arithmetic. This is the control
                 * for the device loss seen in every int8 GEMM arm. */
                rc = 0;
                for (int rep = 0; rep < 2 && rc == 0; rep++) { rc = wubumm_vk_i8ssbo_probe(vk, bc32, ba8, (uint32_t)nA); wubumm_vk_wait(vk); }
                if (rc != 0) {
                    fprintf(stderr, "GEMMBENCH i8ssbo n=%zu ABORT rc=%d (no timing)\n", nA, rc);
                } else {
                    double t0 = h3_now_s(); int ok = 1;
                    for (int it = 0; it < IT; it++) {
                        rc = wubumm_vk_i8ssbo_probe(vk, bc32, ba8, (uint32_t)nA);
                        wubumm_vk_wait(vk);
                        if (rc != 0) { ok = 0; break; }
                    }
                    double ms = (h3_now_s() - t0) * 1000.0 / (double)IT;
                    if (ok) fprintf(stderr, "GEMMBENCH i8ssbo n=%zu ms=%.3f GB/s=%.1f\n", nA, ms, (double)nA / (ms * 1e6));
                    else    fprintf(stderr, "GEMMBENCH i8ssbo n=%zu ABORT mid-run rc=%d (no timing)\n", nA, rc);
                }
                /* The probe runs BEFORE the tiled kernel: 32 threads, no shared memory, no barrier, one
                 * 16x16 tile per workgroup. If it also dies, the failure is in int8 cooperative matrices
                 * on this device and not in my staging; if only the tiled one dies, the staging is mine
                 * to fix. Order matters because a device loss kills every later arm in the process. */
                rc = 0;
                for (int rep = 0; rep < 2 && rc == 0; rep++) { rc = wubumm_vk_gemm_coopmat_i8_probe(vk, bc32, ba8, bw8, bM, bN, bK); wubumm_vk_wait(vk); }
                if (rc != 0) {
                    fprintf(stderr, "GEMMBENCH i8probe M=%u N=%u K=%u ABORT rc=%d (no timing)\n", bM, bN, bK, rc);
                } else {
                    double t0 = h3_now_s(); int ok = 1;
                    for (int it = 0; it < IT; it++) {
                        rc = wubumm_vk_gemm_coopmat_i8_probe(vk, bc32, ba8, bw8, bM, bN, bK);
                        wubumm_vk_wait(vk);
                        if (rc != 0) { ok = 0; break; }
                    }
                    double ms = (h3_now_s() - t0) * 1000.0 / (double)IT;
                    if (ok) fprintf(stderr, "GEMMBENCH i8probe M=%u N=%u K=%u ms=%.3f GFLOP/s=%.1f\n", bM, bN, bK, ms, flops / (ms * 1e6));
                    else    fprintf(stderr, "GEMMBENCH i8probe M=%u N=%u K=%u ABORT mid-run rc=%d (no timing)\n", bM, bN, bK, rc);
                }
                rc = 0;
                for (int rep = 0; rep < 2 && rc == 0; rep++) { rc = wubumm_vk_gemm_coopmat_i8(vk, bc32, ba8, bw8, bM, bN, bK); wubumm_vk_wait(vk); }
                if (rc != 0) {
                    fprintf(stderr, "GEMMBENCH i8     M=%u N=%u K=%u ABORT rc=%d (no timing)\n", bM, bN, bK, rc);
                } else {
                    double t0 = h3_now_s(); int ok = 1;
                    for (int it = 0; it < IT; it++) {
                        rc = wubumm_vk_gemm_coopmat_i8(vk, bc32, ba8, bw8, bM, bN, bK);
                        wubumm_vk_wait(vk);
                        if (rc != 0) { ok = 0; break; }
                    }
                    double ms = (h3_now_s() - t0) * 1000.0 / (double)IT;
                    if (ok) fprintf(stderr, "GEMMBENCH i8     M=%u N=%u K=%u ms=%.3f GFLOP/s=%.1f\n", bM, bN, bK, ms, flops / (ms * 1e6));
                    else    fprintf(stderr, "GEMMBENCH i8     M=%u N=%u K=%u ABORT mid-run rc=%d (no timing)\n", bM, bN, bK, rc);
                }
            }
            free(ha); free(hw); free(qa); free(qw);
        }
        wubumm_vk_buf_destroy(vk, ba16); wubumm_vk_buf_destroy(vk, bw16);
        wubumm_vk_buf_destroy(vk, bc32); wubumm_vk_buf_destroy(vk, ba8);
        wubumm_vk_buf_destroy(vk, bw8);
        return 0;
    }
    /* H3_I8_PIPE — end-to-end proof of the int8 GEMM chain: quantise activations per row, multiply int8 x
     * int8 into an exact integer, then apply sa[m]*sw[n]. Checked against a CPU reference that uses the SAME
     * quantised bytes, so this measures the plumbing (does the epilogue apply the right scales to the right
     * element?) rather than quantisation drift, which is a separate question and needs a real-model A/B.
     * Every failure mode of the earlier gates hid behind zeros, so this one compares values against a
     * reference instead of against a tolerance around zero. */
    if (getenv("H3_I8_PIPE")) {
        const uint32_t pM = 256u, pN = 256u, pK = 64u;
        wubumm_vk_buf_t *pa   = wubumm_vk_buf_create(vk, (size_t)pM * pK * 2u, 1);
        wubumm_vk_buf_t *pqa  = wubumm_vk_buf_create(vk, (size_t)pM * pK, 1);
        wubumm_vk_buf_t *psa  = wubumm_vk_buf_create(vk, (size_t)pM * 4u, 1);
        wubumm_vk_buf_t *pw   = wubumm_vk_buf_create(vk, (size_t)pN * pK, 1);
        wubumm_vk_buf_t *psw  = wubumm_vk_buf_create(vk, (size_t)pN * 4u, 1);
        wubumm_vk_buf_t *pc   = wubumm_vk_buf_create(vk, (size_t)pM * pN * 4u, 1);
        if (!pa || !pqa || !psa || !pw || !psw || !pc) { fprintf(stderr, "I8PIPE alloc FAIL\n"); }
        else {
            uint16_t *ha = (uint16_t *)malloc((size_t)pM * pK * 2u);
            int8_t   *qw = (int8_t *)malloc((size_t)pN * pK);
            float    *sw = (float *)malloc((size_t)pN * 4u);
            int8_t   *qa = (int8_t *)malloc((size_t)pM * pK);
            float    *sa = (float *)malloc((size_t)pM * 4u);
            float    *gc = (float *)malloc((size_t)pM * pN * 4u);
            if (ha && qw && sw && qa && sa && gc) {
                for (uint32_t m = 0; m < pM; m++)
                    for (uint32_t k = 0; k < pK; k++) {
                        /* Non-trivial magnitudes on purpose: a row of all-equal values would hide a
                         * misplaced scale because every code would be the same. */
                        float v = ((float)((int)((m * 37u + k * 11u) % 61) - 30)) * 0.0625f;
                        uint32_t bits;
                        memcpy(&bits, &(float){v}, 4);
                        uint32_t sgn = (bits >> 16) & 0x8000u, ex = (bits >> 23) & 0xFFu, mn = bits & 0x7FFFu;
                        int32_t e = (int32_t)ex - 127 + 15;
                        uint16_t h = (uint16_t)(sgn | ((uint32_t)(e > 0 ? e : 0) << 10) | (mn >> 13));
                        ha[(size_t)m * pK + k] = h;
                    }
                for (uint32_t n = 0; n < pN; n++) {
                    sw[n] = 0.002f + 0.001f * (float)(n % 7u);
                    for (uint32_t k = 0; k < pK; k++) qw[(size_t)n * pK + k] = (int8_t)(((n * 13u + k * 7u) % 255u) - 127);
                }
                wubumm_vk_buf_upload(vk, pa, ha, (size_t)pM * pK * 2u);
                wubumm_vk_buf_upload(vk, pw, qw, (size_t)pN * pK);
                wubumm_vk_buf_upload(vk, psw, sw, (size_t)pN * 4u);
                wubumm_vk_wait(vk);
                int rc1 = wubumm_vk_quant_act_i8(vk, pqa, psa, pa, pM, pK);
                int rc2 = wubumm_vk_gemm_coopmat_i8(vk, pc, pqa, pw, pM, pN, pK);
                int rc3 = wubumm_vk_gemm_scale_rowcol(vk, pc, psa, psw, pM, pN);
                wubumm_vk_wait(vk);
                wubumm_vk_buf_download(vk, pqa, qa, (size_t)pM * pK);
                wubumm_vk_buf_download(vk, psa, sa, (size_t)pM * 4u);
                wubumm_vk_buf_download(vk, pc, gc, (size_t)pM * pN * 4u);
                double worst = 0.0; uint32_t bad = 0; double worst_abs = 0.0;
                for (uint32_t m = 0; m < pM; m++)
                    for (uint32_t n = 0; n < pN; n++) {
                        int64_t acc = 0;
                        for (uint32_t k = 0; k < pK; k++) acc += (int64_t)qa[(size_t)m * pK + k] * (int64_t)qw[(size_t)n * pK + k];
                        const double ref = (double)sa[m] * (double)sw[n] * (double)acc;
                        const double got = (double)gc[(size_t)m * pN + n];
                        const double ad = fabs(got - ref);
                        const double rd = ad / (fabs(ref) > 1e-6 ? fabs(ref) : 1e-6);
                        if (rd > worst) worst = rd;
                        if (ad > worst_abs) worst_abs = ad;
                        if (rd > 1e-4) bad++;
                    }
                fprintf(stderr, "I8PIPE rc=%d/%d/%d worst_rel=%.3e worst_abs=%.3e bad=%u/%u %s\n",
                        rc1, rc2, rc3, worst, worst_abs, bad, pM * pN,
                        (rc1 == 0 && rc2 == 0 && rc3 == 0 && bad == 0) ? "PASS" : "FAIL");
            }
            free(ha); free(qw); free(sw); free(qa); free(sa); free(gc);
        }
        wubumm_vk_buf_destroy(vk, pa); wubumm_vk_buf_destroy(vk, pqa); wubumm_vk_buf_destroy(vk, psa);
        wubumm_vk_buf_destroy(vk, pw); wubumm_vk_buf_destroy(vk, psw); wubumm_vk_buf_destroy(vk, pc);
        return 0;
    }
    if (!vk) { fprintf(stderr, "FAIL: no Vulkan\n"); return 1; }
    fprintf(stderr, "VK device: %s\n", wubumm_vk_device_name(vk));
    /* Any dispatch whose buffer count disagrees with the registered descriptor set is a drifted
     * shader id. Abort instead of returning -1 into a caller that keeps going: this engine writes
     * build artifacts, and a silently-uncomputed block already shipped once. */
    wubumm_vk_set_strict(1);
    h3_phase("vulkan device ready");
    fflush(stderr);
    fprintf(stderr, "DEBUG: Starting text embedding load...\n");
    fflush(stderr);
    /* Load constant weights */
    /* Load text embedding from file if available */
    int text_len = 0;
    float *text_emb = NULL;
    {
        fprintf(stderr, "DEBUG: Trying text_embeds_cond.bin...\n");
        fflush(stderr);
        FILE *f_text = fopen("build/text_embeds_cond.bin", "rb");
        if (f_text) {
            fprintf(stderr, "DEBUG: Found text_embeds_cond.bin, reading...\n");
            fflush(stderr);
            /* Read seq_len from meta file */
            FILE *f_meta = fopen("build/text_embeds_cond_meta.txt", "r");
            int seq_len = 0;
            if (f_meta) {
                char line[256];
                while (fgets(line, sizeof(line), f_meta)) {
                    if (strncmp(line, "seq_len=", 8) == 0)
                        seq_len = atoi(line + 8);
                }
                fclose(f_meta);
            }
            fprintf(stderr, "DEBUG: seq_len=%d\n", seq_len);
            fflush(stderr);
            /* Size wins over the meta copy: a stale cond file from an older prompt silently
               binds the run to that prompt's length and rows (measured: a Dec-5 seq_len=128
               file hijacked a 14-token run). Derived count must match the meta exactly or the
               cond path is skipped loudly and the raw path below takes over. */
            int cond_ok = 0;
            if (seq_len > 0 && fseek(f_text, 0, SEEK_END) == 0) {
                long long bytes = _ftelli64(f_text);
                long long derived = (H > 0) ? bytes / ((long long)H * 4) : 0;
                if (derived == seq_len && bytes == derived * (long long)H * 4) cond_ok = 1;
                else fprintf(stderr, "TEXT_EMBED: stale text_embeds_cond.bin (meta seq_len=%d, file holds %lld rows) -- ignoring, falling back to raw\n", seq_len, derived);
                fseek(f_text, 0, SEEK_SET);
            }
            if (cond_ok) {
                text_len = seq_len;
                size_t embed_size = (size_t)text_len * H * sizeof(float);
                text_emb = malloc(embed_size);
                fread(text_emb, sizeof(float), (size_t)text_len * H, f_text);
                fprintf(stderr, "DEBUG: Loaded text embedding: %d tokens\n", text_len);
                fflush(stderr);
            }
            fclose(f_text);
        } else {
            fprintf(stderr, "DEBUG: No text_embeds_cond.bin, trying raw...\n");
            fflush(stderr);
        }
    }

    /* If no pre-computed embedding, try loading raw text embedding and applying condition_proj */
    if (text_len == 0) {
        fprintf(stderr, "DEBUG: Opening text_embeds_raw.bin...\n");
        fflush(stderr);
        FILE *f_raw = fopen("build/text_embeds_raw.bin", "rb");
        if (f_raw) {
            fprintf(stderr, "DEBUG: Opened raw file, reading meta...\n");
            fflush(stderr);
            /* Read metadata */
            FILE *f_meta = fopen("build/text_embeds_raw_meta.txt", "rb");
            int seq_len = 0;
            if (f_meta) {
                char line[256];
                while (fgets(line, sizeof(line), f_meta)) {
                    if (strncmp(line, "shape=", 6) == 0) {
                        int dims[3] = {0, 0, 0};
                        int ndim = 0;
                        char *p = line + 6;
                        while (*p && ndim < 3 && *p != '\r' && *p != '\n') {
                            dims[ndim++] = atoi(p);
                            while (*p && *p != 'x' && *p != '\n' && *p != '\r') p++;
                            if (*p == 'x') p++;
                        }
                        seq_len = 1;
                        for (int i = 0; i < ndim - 1; i++)
                            seq_len *= dims[i];
                    }
                }
                fclose(f_meta);
            }
            fprintf(stderr, "DEBUG: seq_len=%d, loading raw embedding...\n", seq_len);
            fflush(stderr);
            /* The token count must agree with the file itself. The meta file is a separate copy
             * that nothing keeps in sync, and a stale one silently binds the run to the *previous*
             * prompt's length: the 43-token rooftop prompt ran as 34 tokens ("total_tokens will be
             * 902") purely because build/text_embeds_raw_meta.txt still said shape=34x5120. Size
             * wins; the meta is only used when the file size is not a multiple of the width. */
            {
                FILE *f_sz = fopen("build/text_embeds_raw.bin", "rb");
                if (f_sz) {
                    if (fseek(f_sz, 0, SEEK_END) == 0) {
                        /* long is 32 bits on Windows: ftell() overflows past 2 GB and would report a
                         * garbage size. This file is small today, but the same expression over a
                         * checkpoint is the difference between "all models load" and a shape error. */
#ifdef _WIN32
                        long long bytes = _ftelli64(f_sz);
#else
                        long long bytes = (long long)ftello(f_sz);
#endif
                        if (bytes > 0 && (bytes % (long long)(5120 * sizeof(float))) == 0) {
                            int from_size = (int)(bytes / (long long)(5120 * sizeof(float)));
                            if (from_size != seq_len) {
                                fprintf(stderr,
                                        "TEXT_EMBED: meta says %d tokens but the file holds %d -- "
                                        "using the file\n", seq_len, from_size);
                                seq_len = from_size;
                            }
                        }
                    }
                    fclose(f_sz);
                }
            }
            if (seq_len == 0) {
                /* A present-but-unreadable conditioning file must never degrade to a
                 * textless run: that exact silent path produced a "reference" latent
                 * conditioned on nothing. Refuse loudly with both sizes. */
                long long fbytes = 0;
                if (fseek(f_raw, 0, SEEK_END) == 0) { fbytes = _ftelli64(f_raw); fseek(f_raw, 0, SEEK_SET); }
                fprintf(stderr, "FATAL: text_embeds_raw.bin present (%lld bytes) but token count could not be derived "
                                "(meta missing/stale and size not a multiple of %d bytes -- tap header left in?) -- refusing a textless run\n",
                        fbytes, 5120 * (int)sizeof(float));
                return 1;
            }
            if (seq_len > 0) {
                float *raw_emb = malloc((size_t)seq_len * 5120 * sizeof(float));
                fprintf(stderr, "DEBUG: malloc'd raw_emb, reading...\n");
                fflush(stderr);
                fread(raw_emb, sizeof(float), (size_t)seq_len * 5120, f_raw);
                fclose(f_raw);
                /* Guard against a silent change of conditioning SPACE.
                 *
                 * The Plato's Key target is Qwen3-VL-32B layer 50 UNNORMALISED (its target_mean
                 * has std 4.72 and values to 318), and the pk output lands at rms ~13. The older
                 * 100-token fixture sat at rms 1.06 - a 12.6x smaller space - and nothing in the
                 * pipeline noticed when the file changed underneath it, so the DiT was silently
                 * conditioned on a differently-scaled tensor. The refiner cannot catch this: it is
                 * RMSNorm-normalised internally, so it happily refines whatever scale it is given
                 * and the error only appears in the rendered video. docs/TEXT_SEAM.md. */
                {
                    double ss = 0.0;
                    const size_t nev = (size_t)seq_len * 5120;
                    for (size_t i = 0; i < nev; i++) ss += (double)raw_emb[i] * raw_emb[i];
                    const double erms = sqrt(ss / (double)nev);
                    fprintf(stderr, "TEXT_EMBED: %d tokens, rms %.4f\n", seq_len, erms);
                    if (erms < 3.0 || erms > 60.0) {
                        fprintf(stderr, "TEXT_EMBED: WARNING rms %.4f is far from the unnormalised "
                                        "layer-50 scale (~13); this looks like a normalised embedding "
                                        "or a different encoder. The DiT expects the unnormalised "
                                        "space - see docs/TEXT_SEAM.md\n", erms);
                    }
                }
                fprintf(stderr, "DEBUG: raw embedding loaded, applying condition_proj...\n");
                fflush(stderr);

                /* Spec conditioning: the reference does NOT feed raw Qwen hidden
                 * states to the DiT. It runs condition_proj -> 2 token-refiner
                 * transformer blocks -> final_norm (runtime/dit/_impl.py
                 * refine_prompt_embeds). Skipping this yields mosaic video. */
                text_len = seq_len;
                text_emb = malloc((size_t)text_len * H * sizeof(float));
                /* Refiner result cache (H3_TEXT_CACHE=1). The refiner is 88-90% of setup, so
                 * re-running it for identical conditioning is the single most expensive avoidable
                 * thing in the engine. The key is the raw embedding file's identity plus shape;
                 * any mismatch is a miss, never a guess. A miss falls through to the real refiner,
                 * so a bad cache can only cost time, not correctness. */
                float *refined = NULL;
                h3_text_cache_key_t tck;
                memset(&tck, 0, sizeof tck);
                tck.tokens = text_len;
                tck.hidden = H;
                { /* FNV-1a over the raw embedding in memory: exact, ~1 ms, and immune to the
                   * same-second/same-size stale hit that mtime alone allows. */
                  const unsigned char *pb = (const unsigned char *)raw_emb;
                  const size_t nb = (size_t)seq_len * 5120u * sizeof(float);
                  unsigned long long hh = 1469598103934665603ULL;
                  for (size_t ii = 0; ii < nb; ii++) { hh ^= pb[ii]; hh *= 1099511628211ULL; }
                  tck.src_hash = hh; }
                const int cache_on = (getenv("H3_TEXT_CACHE") != NULL &&
                                      !(getenv("H3_TEXT_CACHE")[0] == '0' &&
                                        getenv("H3_TEXT_CACHE")[1] == '\0'));
                if (cache_on && h3_text_cache_stat("build/text_embeds_raw.bin", &tck) == 0) {
                    refined = malloc((size_t)text_len * H * sizeof(float));
                    if (refined && h3_text_cache_load("build/c_text_refined_cache.bin", &tck,
                                                      refined) == 0) {
                        fprintf(stderr, "TEXT CACHE: hit (%d tok x %d)\n", text_len, H);
                    } else {
                        free(refined);
                        refined = NULL;
                        fprintf(stderr, "TEXT CACHE: miss, running refiner\n");
                    }
                }
                if (!refined) {
                    refined = wubumm_h3_text_refine(st, raw_emb, seq_len, 5120,
                                                    H, HEADS, HDIM, FD, 1e-5f);
                    if (cache_on && refined)
                        h3_text_cache_store("build/c_text_refined_cache.bin", &tck, refined);
                }
                if (text_emb && refined) {
                    memcpy(text_emb, refined, (size_t)text_len * H * sizeof(float));
                    free(refined);
                    { double acc = 0; float amax = 0;
                      for (size_t ii = 0; ii < (size_t)text_len * H; ii++) { acc += (double)text_emb[ii]*text_emb[ii]; if (fabsf(text_emb[ii]) > amax) amax = text_emb[ii]; }
                    { FILE *ft = fopen("build/c_text_refined.bin", "wb"); if (ft) { fwrite(text_emb, sizeof(float), (size_t)text_len*H, ft); fclose(ft); } }
                      fprintf(stderr, "Text conditioning: refiner out rms=%.4f absmax=%.2f (%d tokens)\n", sqrt(acc/((double)text_len*H)), amax, text_len); }
                } else {
                    fprintf(stderr, "WARN: token refiner unavailable, falling back to condition_proj only\n");
                    free(refined);
                    float *tw = malloc((size_t)H * 5120 * sizeof(float));
                    float *tb = malloc(H * sizeof(float));
                    int ret_w = wubumm_st_get_bf16_as_f32(st, "condition_proj.weight", tw, H * 5120);
                    int ret_b = wubumm_st_get_bf16_as_f32(st, "condition_proj.bias", tb, H);
                    fprintf(stderr, "DEBUG: condition_proj load ret=%d,%d\n", ret_w, ret_b);
                    for (int i = 0; i < text_len; i++)
                        for (int j = 0; j < H; j++) {
                            float s = tb[j];
                            for (int k = 0; k < 5120; k++)
                                s += raw_emb[i * 5120 + k] * tw[j * 5120 + k];
                            text_emb[i * H + j] = s;
                        }
                    free(tw); free(tb);
                }
                fprintf(stderr, "Computed text embedding: %d tokens from raw embedding\n", text_len);
                phase_mark("text");
                { char fp[17]; wubu_sha256_fp(text_emb, (size_t)text_len * H * sizeof(float), fp);
                  fprintf(stderr, "PROV text_embedding src=build/text_embeds_raw.bin tokens=%d fp=%s\n",
                          text_len, fp); }
                if (getenv("H3_DEBUG_TEXT")) {
                    FILE *ft = fopen("build/c_text_emb.bin", "wb");
                    if (ft) { fwrite(text_emb, sizeof(float), (size_t)text_len * H, ft); fclose(ft); }
                }
                fflush(stderr);
                free(raw_emb);
            } else {
                fprintf(stderr, "DEBUG: seq_len=0, skipping\n");
                fflush(stderr);
            }
        } else {
            fprintf(stderr, "DEBUG: No text_embeds_raw.bin\n");
                if (getenv("H3_STRICT_INPUTS")) {
                    fprintf(stderr, "FATAL: no text conditioning available and H3_STRICT_INPUTS is set. "
                                    "Refusing to run with a silently substituted input.\n");
                    exit(2);
                }
            fflush(stderr);
        }
    }

    int audio_rows = AUDIO_ROWS;   /* compiled lattice default; env overrides (loudly, above) */
    { const char *ea = getenv("H3_AUDIO_ROWS");
      if (ea) {
          int want = atoi(ea);
          if (want < 0 || (want & 1)) {
              fprintf(stderr, "H3_AUDIO_ROWS=%d rejected: audio rows are channel-major stereo, "
                              "so the count must be even (or 0 to disable the audio stream)\n", want);
              return 2;
          }
          /* This used to be if (want != AUDIO_ROWS) want = AUDIO_ROWS; -- a silent override.
           * It made a T=12 run with H3_AUDIO_ROWS=130 build a 1493-token rope table while
           * claiming 1549, i.e. every audio row rotated from the wrong base, with no error.
           * An environment parameter that is quietly ignored is worse than one that is absent:
           * honour it, and say out loud when it disagrees with the compiled lattice value. */
          if (want != AUDIO_ROWS)
              fprintf(stderr, "AUDIO_ROWS: H3_AUDIO_ROWS=%d (per channel %d) overrides the "
                              "compiled lattice value %d -- the rope table and the decode split "
                              "must agree with this number\n", want, want / 2, AUDIO_ROWS);
          audio_rows = want;
      } }
    /* Reference conditioning (G1 ref2va): optional encoded latent packed between text and
       audio, exactly as comfy/ldm/minimax/model.py PackedLayout: [text | ref | audio | video].
       H3_REF_LATENT=<f32 [24,RT,RH,RW]> + H3_REF_T/H/W (required, loud); H3_REF_KIND=image|video
       (default: image iff RT==1). Ref rows: AdaLN tag 3 at t=max(t_v,0.999), rope cursor spans
       per _ref_t_span (image 1.0; video sum of FRAME_RESCALE*FRAME_PER_TOKEN). */
    /* Reference latents + kept-row table (multi-ref + codec pruning, G1):
       H3_REF_LATENT="f1,f2,..." H3_REF_KIND="image,video,..." H3_REF_DIMS="TxHxW,..."
       (legacy single-ref H3_REF_T/H/W/KIND still accepted). Optional H3_REF_MASK=<u8 file>
       with one keep-flag per UNPRUNED row (concatenated refs, t-major) -- written by
       tools/h3_ref_prune (CodecOPSD-style codec pruning). The kept-row table carries each
       row's rope (t,h,w) and its source patch index; rope builder and pack both iterate it,
       so pruning/multi-ref need no other changes downstream. */
    float **ref_latents = NULL;
    int ref_nrefs = 0;
    int *ref_patch_off = NULL;      /* per-ref start index in the concatenated patch array */
    int ref_dims[16][3];            /* per-ref (T,H,W) latent dims */
    int ref_rows_total = 0;         /* unpruned row count */
    int ref_rows = 0;               /* kept row count */
    double ref_span = 0.0;          /* total cursor advance over all refs */
    float *g_refrow_pos = NULL;     /* [kept][3] rope (t,h,w) */
    int *g_refrow_src = NULL;       /* [kept] source patch index */
    {
        const char *rp = getenv("H3_REF_LATENT");
        if (rp) {
            /* split comma lists (files, kinds, dims) */
            static char rpbuf[8192];
            snprintf(rpbuf, sizeof rpbuf, "%s", rp);
            char *files[16]; int nfiles = 0;
            for (char *tk = strtok(rpbuf, ","); tk && nfiles < 16; tk = strtok(NULL, ",")) files[nfiles++] = tk;
            const char *ek = getenv("H3_REF_KIND");
            const char *ed = getenv("H3_REF_DIMS");
            char ekbuf[512] = "", edbuf[1024] = "";
            const char *ek_all = ek ? ek : "";
            const char *ed_all = ed ? ed : "";
            if (ek) snprintf(ekbuf, sizeof ekbuf, "%s", ek);
            if (ed) snprintf(edbuf, sizeof edbuf, "%s", ed);
            char *kinds[16]; int nkinds = 0;
            if (ek) for (char *tk = strtok(ekbuf, ","); tk && nkinds < 16; tk = strtok(NULL, ",")) kinds[nkinds++] = tk;
            int dims[16][3]; int ndims = 0;
            if (ed) {
                for (char *tk = strtok(edbuf, ","); tk && ndims < 16; tk = strtok(NULL, ",")) {
                    int a = 0, b = 0, c = 0;
                    if (sscanf(tk, "%dx%dx%d", &a, &b, &c) != 3) { fprintf(stderr, "FATAL: H3_REF_DIMS entry '%s' not TxHxW\n", tk); return 2; }
                    dims[ndims][0] = a; dims[ndims][1] = b; dims[ndims][2] = c; ndims++;
                }
            }
            if (nfiles == 1 && ndims == 0) {
                /* legacy single-ref env */
                const char *et = getenv("H3_REF_T"), *eh = getenv("H3_REF_H"), *ew = getenv("H3_REF_W");
                if (!et || !eh || !ew) { fprintf(stderr, "FATAL: H3_REF_LATENT requires H3_REF_DIMS or H3_REF_T/H/W\n"); return 2; }
                dims[0][0] = atoi(et); dims[0][1] = atoi(eh); dims[0][2] = atoi(ew); ndims = 1;
            }
            if (ndims != nfiles) { fprintf(stderr, "FATAL: H3_REF_LATENT lists %d files but H3_REF_DIMS lists %d (kinds='%s')\n", nfiles, ndims, ek_all); return 2; }
            if (nkinds != 0 && nkinds != nfiles) { fprintf(stderr, "FATAL: H3_REF_KIND lists %d but %d files\n", nkinds, nfiles); return 2; }
            (void)ed_all;
            ref_nrefs = nfiles;
            memcpy(ref_dims, dims, sizeof dims);
            ref_latents = calloc(ref_nrefs, sizeof(float *));
            ref_patch_off = calloc(ref_nrefs + 1, sizeof(int));
            static const double FPT[5] = {1.0, 4.0, 4.0, 4.0, 4.0};
            for (int ri = 0; ri < ref_nrefs; ri++) {
                int RT = dims[ri][0], RH = dims[ri][1], RW = dims[ri][2];
                int is_video = nkinds ? (strcmp(kinds[ri], "video") == 0) : (RT > 1);
                if (nkinds && strcmp(kinds[ri], "image") && strcmp(kinds[ri], "video")) { fprintf(stderr, "FATAL: H3_REF_KIND[%d]=%s (want image|video)\n", ri, kinds[ri]); return 2; }
                if (RT < 1 || RH < 2 || RW < 2 || (RH % 2) || (RW % 2)) { fprintf(stderr, "FATAL: ref %d bad dims %dx%dx%d\n", ri, RT, RH, RW); return 2; }
                const int64_t want = (int64_t)24 * RT * RH * RW;
                ref_latents[ri] = malloc((size_t)want * sizeof(float));
                FILE *fr = fopen(files[ri], "rb");
                if (!fr || fread(ref_latents[ri], sizeof(float), (size_t)want, fr) != (size_t)want || fgetc(fr) != EOF) {
                    fprintf(stderr, "FATAL: ref %d (%s) size != 24*%d*%d*%d floats\n", ri, files[ri], RT, RH, RW);
                    return 2;
                }
                fclose(fr);
                ref_patch_off[ri] = ref_rows_total;
                ref_rows_total += RT * (RH / 2) * (RW / 2);
                if (is_video) { for (int k = 0; k < RT; k++) ref_span += (5.0 / 3.0) * FPT[k % 5]; }
                else ref_span += 1.0;
                fprintf(stderr, "REF[%d]: %s kind=%s latent %dx%dx%d rows=%d\n", ri, files[ri], is_video ? "video" : "image", RT, RH, RW, RT * (RH / 2) * (RW / 2));
            }
            ref_patch_off[ref_nrefs] = ref_rows_total;
            /* optional pruning mask */
            uint8_t *mask = NULL;
            const char *mp = getenv("H3_REF_MASK");
            if (mp) {
                mask = malloc(ref_rows_total);
                FILE *fm = fopen(mp, "rb");
                if (!fm || fread(mask, 1, ref_rows_total, fm) != (size_t)ref_rows_total || fgetc(fm) != EOF) {
                    fprintf(stderr, "FATAL: H3_REF_MASK=%s size != %d bytes (one keep-flag per ref row)\n", mp, ref_rows_total);
                    return 2;
                }
                fclose(fm);
            }
            g_refrow_pos = malloc((size_t)(ref_rows_total ? ref_rows_total : 1) * 3 * sizeof(float));
            g_refrow_src = malloc((size_t)(ref_rows_total ? ref_rows_total : 1) * sizeof(int));
            double cursor_r = (double)text_len;
            for (int ri = 0; ri < ref_nrefs; ri++) {
                int RT = dims[ri][0], RH = dims[ri][1], RW = dims[ri][2];
                int is_video = nkinds ? (strcmp(kinds[ri], "video") == 0) : (RT > 1);
                const int rnh = RH / 2, rnw = RW / 2;
                const double rarea = sqrt((double)RH * (double)RW);
                const double rhr = (double)RH / rarea, rwr = (double)RW / rarea;
                double *rhpos = malloc((rnh + 2) * sizeof(double));
                double *rwpos = malloc((rnw + 2) * sizeof(double));
                for (int i = 0; i < rnh; i++) rhpos[i] = ((double)i * (rhr / rnh) + (1.0 - rhr) / 2.0) * 32.0;
                for (int i = 0; i < rnw; i++) rwpos[i] = ((double)i * (rwr / rnw) + (1.0 - rwr) / 2.0) * 32.0;
                double rt0 = cursor_r;
                for (int k = 0; k < RT; k++) {
                    double tk = is_video ? rt0 : cursor_r;
                    if (is_video && k > 0) { /* exclusive cumsum */ tk = rt0; for (int j = 0; j < k; j++) tk += (5.0 / 3.0) * FPT[j % 5]; }
                    for (int rem = 0; rem < rnh * rnw; rem++) {
                        int src = ref_patch_off[ri] + k * rnh * rnw + rem;
                        if (mask && !mask[src]) continue;
                        g_refrow_pos[(size_t)ref_rows * 3 + 0] = (float)tk;
                        g_refrow_pos[(size_t)ref_rows * 3 + 1] = (float)rhpos[rem / rnw];
                        g_refrow_pos[(size_t)ref_rows * 3 + 2] = (float)rwpos[rem % rnw];
                        g_refrow_src[ref_rows] = src;
                        ref_rows++;
                    }
                }
                free(rhpos); free(rwpos);
                if (is_video) { for (int k = 0; k < RT; k++) cursor_r += (5.0 / 3.0) * FPT[k % 5]; }
                else cursor_r += 1.0;
            }
            free(mask);
            g_mod_ntags = 4;
            g_ref_rows_on = 1;
            fprintf(stderr, "REF: %d refs, %d/%d rows kept, total span %.3f\n", ref_nrefs, ref_rows, ref_rows_total, ref_span);
        }
    }
    int audio_start = text_len + ref_rows;
    /* FL2VA keyframe conditioning (production path): cond latent rows pack between text and
       refs, sharing the TARGET spatial grid, at t = target_origin + FRAME_RESCALE*frame_idx.
       Target rows in cond frames get the pinned timestep (tag 3 params at max(t_v,0.999))
       via the denoise mask -- same params row as refs. H3_COND_LATENT=<f32 [24,1,LH,LW]>
       (target-grid latent, e.g. from our VAE encoder) + H3_COND_FRAME (default 0); optional
       second keyframe H3_COND_LATENT2/H3_COND_FRAME2 (last-frame follower). */
    float *cond_latent = NULL, *cond_latent2 = NULL;
    int cond_rows = 0, cond_frame = 0, cond_frame2 = -1;
    double cond_span = 0.0;   /* cursor does NOT advance for cond rows (Comfy: cond_t from target origin) */
    {
        const char *cp = getenv("H3_COND_LATENT");
        if (cp) {
            cond_frame = getenv("H3_COND_FRAME") ? atoi(getenv("H3_COND_FRAME")) : 0;
            const int64_t want = (int64_t)24 * 1 * LATENT_H * LATENT_W;
            cond_latent = malloc((size_t)want * sizeof(float));
            FILE *fc = fopen(cp, "rb");
            if (!fc || fread(cond_latent, sizeof(float), (size_t)want, fc) != (size_t)want || fgetc(fc) != EOF) {
                fprintf(stderr, "FATAL: H3_COND_LATENT=%s size != 24*1*%d*%d floats (must be target-grid single-frame latent)\n", cp, LATENT_H, LATENT_W);
                return 2;
            }
            fclose(fc);
            if (cond_frame < 0 || cond_frame >= LATENT_T) { fprintf(stderr, "FATAL: H3_COND_FRAME=%d outside [0,%d)\n", cond_frame, LATENT_T); return 2; }
            cond_rows += (LATENT_H / 2) * (LATENT_W / 2);
            const char *cp2 = getenv("H3_COND_LATENT2");
            if (cp2) {
                cond_frame2 = getenv("H3_COND_FRAME2") ? atoi(getenv("H3_COND_FRAME2")) : (LATENT_T - 1);
                cond_latent2 = malloc((size_t)want * sizeof(float));
                FILE *fc2 = fopen(cp2, "rb");
                if (!fc2 || fread(cond_latent2, sizeof(float), (size_t)want, fc2) != (size_t)want || fgetc(fc2) != EOF) {
                    fprintf(stderr, "FATAL: H3_COND_LATENT2=%s size != 24*1*%d*%d floats\n", cp2, LATENT_H, LATENT_W);
                    return 2;
                }
                fclose(fc2);
                if (cond_frame2 < 0 || cond_frame2 >= LATENT_T) { fprintf(stderr, "FATAL: H3_COND_FRAME2=%d outside [0,%d)\n", cond_frame2, LATENT_T); return 2; }
                cond_rows += (LATENT_H / 2) * (LATENT_W / 2);
            }
            g_mod_ntags = 4;
            g_ref_rows_on = 1;
            fprintf(stderr, "COND: first_frame=%s @frame %d rows=%d (latent2 @%d)\n", cp, cond_frame, cond_rows, cond_frame2);
        }
    }
    int cond_start = text_len;
    int ref_start = cond_start + cond_rows;
    audio_start = ref_start + ref_rows;
    int video_start = audio_start + audio_rows;
    float *audio_latents = NULL;  /* [AUDIO_ROWS,AUDIO_CH], Euler-updated */
    /* audio_patch_proj kept alive: the audio rows must be re-projected into the residual
     * stream every step, see the REPACK block in the step loop. */
    float *audio_pw = NULL, *audio_pb = NULL;
    fprintf(stderr, "DEBUG: text_len=%d, audio_rows=%d, total_tokens will be %d\n", text_len, audio_rows, NUM_PATCHES + video_start);
    fflush(stderr);

    int total_tokens = NUM_PATCHES + video_start;
    if (g_ref_rows_on) {
        uint32_t *tags = malloc((size_t)total_tokens * sizeof(uint32_t));
        for (int i = 0; i < text_len; i++) tags[i] = 1;
        for (int i = cond_start; i < ref_start; i++) tags[i] = 3;
        for (int i = ref_start; i < audio_start; i++) tags[i] = 3;
        for (int i = audio_start; i < video_start; i++) tags[i] = 2;
        for (int i = video_start; i < total_tokens; i++) tags[i] = 0;
        if (cond_latent) {
            const int pf = (LATENT_H / 2) * (LATENT_W / 2);
            for (int i = 0; i < pf; i++) tags[video_start + cond_frame * pf + i] = 3;
            if (cond_latent2)
                for (int i = 0; i < pf; i++) tags[video_start + cond_frame2 * pf + i] = 3;
        }
        g_gpu_tags = wubumm_vk_buf_create(vk, (size_t)total_tokens * sizeof(uint32_t), 0);
        if (!g_gpu_tags) { fprintf(stderr, "FATAL: tags buf_create failed\n"); return 2; }
        wubumm_vk_buf_upload(vk, g_gpu_tags, tags, (size_t)total_tokens * sizeof(uint32_t));
        free(tags);
        fprintf(stderr, "REF: tags uploaded (%d tokens: text=1 ref=3 audio=2 video=0)\n", total_tokens);
    }
    size_t x_bytes = (size_t)total_tokens * H * sizeof(float);
    /* Size the qkv buffers at the 64-row padding the cooperative-matrix path requires (M % 64 == 0,
     * so 860 -> 896) even though the shader-33 path only writes total_tokens rows. The extra rows
     * are never read downstream: the attention kernels are called with total_tokens and stride IH.
     * This has to be done HERE because the buffers are created below, while pad_rows appears 200
     * lines later. Every consumer of qkv_bytes either sizes a buffer (bigger is fine) or
     * downloads/uploads the whole buffer, so a padded allocation is consistent. */
    /* 256-aligned: the int8/int4 raw GEMMs need M % 128, and the v13 coopmat GEMM
     * (256x128 tile, DEFAULT in vk2 dispatch when tileable) needs M % 256 -- at a
     * 128-row pad every real token count silently fell through to v10 (~24% slower
     * GEMM, author-measured at T=11984). Extra rows are never read downstream. */
    const int pad_rows_qkv = ((total_tokens + 255) / 256) * 256;
    size_t qkv_bytes = (size_t)pad_rows_qkv * IH * sizeof(float);
    int wq_bytes = IH * H, wf_bytes = FD * H;

    float *adaln_table = malloc(1025 * TE * sizeof(float));
    wubumm_st_get_f32_direct(st, "adaln_t_table", adaln_table, 1025 * TE);

    /* float *rope_inv_freq = malloc(16 * sizeof(float));  // Removed - computed locally */
    /* wubumm_st_get_f32_direct(st, "rope.inv_freq", rope_inv_freq, 16); */

    float *text_emb_backup = malloc((size_t)text_len * H * sizeof(float));
    memset(text_emb_backup, 0, (size_t)text_len * H * sizeof(float));
    if (text_emb && text_len > 0) {
        memcpy(text_emb_backup, text_emb, (size_t)text_len * H * sizeof(float));
    }

    /* Text conditioning done: if this stamp dominates setup, the culprit is the CPU token
     * refiner (wubumm_h3_text_refine), not weight mapping or uploads. */
    h3_phase("text conditioning done");

    h3_phase("  A: text/cond setup");
    /* Final layer weights (used per-step for Euler update) */
    /* pi-H3 replaces the whole final layer (distilled heads + AdaLN table). */
    wubumm_st_t *fl_st = pi3_has("final_layer.video_out.weight") ? pi3_adapter : st;
    if (fl_st != st) fprintf(stderr, "pi3: final layer from adapter\n");
    float *final_layer_weight = malloc((size_t)VIDEO_CH * H * sizeof(float));
    { int64_t vc = 0; char fb[256];
      const char *kw = (fl_st != st) ? pi3_key("final_layer.video_out.weight", fb, sizeof(fb)) : "final_layer.video_out.weight";
      float *vw = kw ? wubumm_st_get_f32(fl_st, kw, &vc) : NULL;
      if (vw && vc == (int64_t)VIDEO_CH * H) memcpy(final_layer_weight, vw, (size_t)VIDEO_CH * H * sizeof(float));
      else fprintf(stderr, "FAIL: final_layer.video_out.weight from %s (count %lld)\n", fl_st == st ? "base" : "adapter", (long long)vc);
      free(vw); }
    float *final_layer_bias = malloc(VIDEO_CH * sizeof(float));
    { int64_t vc = 0; char fb2[256];
      const char *kb = (fl_st != st) ? pi3_key("final_layer.video_out.bias", fb2, sizeof(fb2)) : "final_layer.video_out.bias";
      float *vb = kb ? wubumm_st_get_f32(fl_st, kb, &vc) : NULL;
      if (vb && vc == (int64_t)VIDEO_CH) memcpy(final_layer_bias, vb, VIDEO_CH * sizeof(float));
      else fprintf(stderr, "FAIL: final_layer.video_out.bias (count %lld)\n", (long long)vc);
      free(vb); }
    /* Audio head (spec FinalLayer): norm + AdaLN + audio_out [32,H] */
    /* These tensors can be F16/BF16 in the checkpoint: use dtype-aware loader. */
    int64_t audio_cnt = 0;
    char fbn[256];
    #define FL_GET(dst, nm) do { const char *k_ = (fl_st != st) ? pi3_key((nm), fbn, sizeof(fbn)) : (nm); \
        (dst) = k_ ? wubumm_st_get_f32(fl_st, k_, &audio_cnt) : NULL; } while (0)
    float *fl_norm_w; float *fl_adaln_w; float *fl_adaln_b; float *audio_out_w; float *audio_out_b;
    FL_GET(fl_norm_w,   "final_layer.norm.weight");
    FL_GET(fl_adaln_w,  "final_layer.adaln_proj.linear.weight");
    FL_GET(fl_adaln_b,  "final_layer.adaln_proj.linear.bias");
    FL_GET(audio_out_w, "final_layer.audio_out.weight");
    FL_GET(audio_out_b, "final_layer.audio_out.bias");
    #undef FL_GET

    /* Load text embeddings - condition_proj applied later (only if not already computed from raw file above) */
    if (!text_emb) {
        text_emb = malloc((size_t)text_len * H * sizeof(float));
        memset(text_emb, 0, (size_t)text_len * H * sizeof(float));
    }
    {
        float *te = malloc((size_t)text_len * 5120 * sizeof(float));
        if (wubumm_st_get_f32_direct(st, "text_embeds", te, text_len * 5120) == 0) {
            float *proj = malloc((size_t)text_len * H * sizeof(float));
            float *tw = malloc((size_t)H * 5120 * sizeof(float));
            float *tb = malloc(H * sizeof(float));
            wubumm_st_get_f16_as_f32(st, "text_proj.weight", tw, H * 5120);
            wubumm_st_get_f16_as_f32(st, "text_proj.bias", tb, H);
            for (int i = 0; i < text_len; i++)
                for (int j = 0; j < H; j++) {
                    float s = tb[j];
                    for (int k = 0; k < 5120; k++)
                        s += te[i * 5120 + k] * tw[j * 5120 + k];
                    proj[i * H + j] = s;
                }
            memcpy(text_emb, proj, (size_t)text_len * H * sizeof(float));
            memcpy(text_emb_backup, proj, (size_t)text_len * H * sizeof(float));
            free(proj); free(tw); free(tb);
        }
        free(te);
    }

    /* Initialize video latent with standard Gaussian noise (sigma=1.0) */
    size_t latent_elems = (size_t)LATENT_C * LATENT_T * LATENT_H * LATENT_W;
    float *latent = malloc(latent_elems * sizeof(float));
    
    /* One generator, draw order: video latent tensor, then audio rows. */
    const char *seed_env = getenv("H3_SEED");
    int spec_seed = seed_env ? atoi(seed_env) : 0;
    const char *nsrc = "gauss_rand(seed=42)";
    if (spec_seed > 0) {
        nsrc = "H3_SEED";
        spec_rng_seed((uint32_t)spec_seed);
        for (size_t i = 0; i < latent_elems; i++) latent[i] = spec_gauss();
        fprintf(stderr, "Spec noise: single generator seed %d -> video %zu elems first\n", spec_seed, latent_elems);
    } else {
        FILE *f_noise = fopen("build/c_noise_input.bin", "rb");
        if (f_noise) {
            fread(latent, sizeof(float), latent_elems, f_noise);
            fclose(f_noise);
            nsrc = "build/c_noise_input.bin";
            fprintf(stderr, "Loaded noise from file: %zu elements\n", latent_elems);
        } else {
            srand(42);
            for (size_t i = 0; i < latent_elems; i++) latent[i] = gauss_rand();
            fprintf(stderr, "Generated noise with gauss_rand()\n");
        }
    }
    /* PROVENANCE: hash the bytes actually consumed, not the path they came from. A leftover
     * build/c_noise_input.bin used to be loaded silently and changed every downstream hash while
     * the "bit-identical" gate compared the OUTPUT (L204). */
    { char fp[17]; wubu_sha256_fp(latent, latent_elems * sizeof(float), fp);
      fprintf(stderr, "PROV noise src=%s elems=%zu fp=%s\n", nsrc, latent_elems, fp); }

    // Save latent for Python reference comparison
    FILE *f_latent = fopen("build/c_latent.bin", "wb");
    fwrite(latent, sizeof(float), latent_elems, f_latent);
    fclose(f_latent);

    /* Patchify: [24,7,16,28] -> [784, 96] */
    float *patches = malloc((size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
    int pidx = 0;
    for (int t = 0; t < LATENT_T; t++)
        for (int h = 0; h < LATENT_H; h += 2)
            for (int w = 0; w < LATENT_W; w += 2) {
                int idx = 0;
                for (int c = 0; c < LATENT_C; c++)
                    for (int dh = 0; dh < 2; dh++)
                        for (int dw = 0; dw < 2; dw++)
                            patches[pidx * VIDEO_CH + idx++] = latent[((size_t)c * LATENT_T + t) * LATENT_H * LATENT_W + (h+dh) * LATENT_W + (w+dw)];
                pidx++;
            }
    free(latent);
    /* FL2VA: initialize the target keyframe patches from the encoded cond latent (Comfy
       re-injects cond rows every step; target rows keep the clean init via pinned timestep). */
    float *cond_patches_host = NULL;
    if (cond_latent) {
        const int pf = (LATENT_H / 2) * (LATENT_W / 2);
        cond_patches_host = malloc((size_t)cond_rows * VIDEO_CH * sizeof(float));
        for (int kk2 = 0; kk2 < (cond_latent2 ? 2 : 1); kk2++) {
            const float *cl = kk2 ? cond_latent2 : cond_latent;
            int fidx = kk2 ? cond_frame2 : cond_frame;
            int base = kk2 * pf;
            float *dst = cond_patches_host + (size_t)base * VIDEO_CH;
            int pi2 = 0;
            for (int h = 0; h < LATENT_H; h += 2)
                for (int w = 0; w < LATENT_W; w += 2) {
                    int idx = 0;
                    for (int c = 0; c < LATENT_C; c++)
                        for (int dh = 0; dh < 2; dh++)
                            for (int dw = 0; dw < 2; dw++)
                                dst[pi2 * VIDEO_CH + idx++] = cl[((size_t)c * LATENT_H + (h + dh)) * LATENT_W + (w + dw)];
                    pi2++;
                }
            memcpy(patches + (size_t)fidx * pf * VIDEO_CH, dst, (size_t)pf * VIDEO_CH * sizeof(float));
            fprintf(stderr, "COND: target latent frame %d initialized from cond latent\n", fidx);
        }
    }

    // Save patches for Python reference comparison
    FILE *f_patches = fopen("build/c_patches.bin", "wb");
    fwrite(patches, sizeof(float), NUM_PATCHES * VIDEO_CH, f_patches);
    fclose(f_patches);

    h3_phase("  B: final layer + text proj");
    /* Create GPU buffers: DEVICE_LOCAL for GPU compute, staging in HOST_VISIBLE for CPU uploads */
    wubumm_vk_buf_t *gpu_x = wubumm_vk_buf_create(vk, x_bytes, 0); /* DEVICE_LOCAL */
    wubumm_vk_buf_t *gpu_x_staging = wubumm_vk_buf_create(vk, x_bytes, 1); /* HOST_VISIBLE staging */
    fprintf(stderr, "gpu_x: DEVICE_LOCAL, staging mapped=%d\n", gpu_x_staging->mapped ? 1 : 0);
    wubumm_vk_buf_t *gpu_rms_out = wubumm_vk_buf_create(vk, x_bytes, 0); /* RMSNorm output */
    wubumm_vk_buf_t *gpu_res = wubumm_vk_buf_create(vk, x_bytes, 0); /* block residual input */
    h3_phase("  C: GPU buffers created");
    /* RMS weight buffer: filled with target_rms for per-block normalization */
    wubumm_vk_buf_t *gpu_rms_weight = wubumm_vk_buf_create(vk, H * sizeof(float), 1);
    {
        float *rms_w = malloc(H * sizeof(float));
        for (int i = 0; i < H; i++) rms_w[i] = 2.0f;  /* target RMS */
        memcpy(gpu_rms_weight->mapped, rms_w, H * sizeof(float));
        wubumm_vk_buf_flush(vk, gpu_rms_weight);
        free(rms_w);
    }
    wubumm_vk_buf_t *gpu_q = use_cuda_interop ? wubumm_vk_buf_create_exported(vk, qkv_bytes)
                                                : wubumm_vk_buf_create(vk, qkv_bytes, 0);
    wubumm_vk_buf_t *gpu_k = use_cuda_interop ? wubumm_vk_buf_create_exported(vk, qkv_bytes)
                                                : wubumm_vk_buf_create(vk, qkv_bytes, 0);
    wubumm_vk_buf_t *gpu_v = use_cuda_interop ? wubumm_vk_buf_create_exported(vk, qkv_bytes)
                                                : wubumm_vk_buf_create(vk, qkv_bytes, 0);
    gpu_qkw = wubumm_vk_buf_create(vk, 2 * HDIM * sizeof(float), 0); /* q_norm + k_norm */
    wubumm_vk_buf_t *gpu_attn_buf = use_cuda_interop ? wubumm_vk_buf_create_exported(vk, qkv_bytes)
                                                      : wubumm_vk_buf_create(vk, qkv_bytes, 0);
    if (use_cuda_interop) {
        wubumm_vk_buf_t *ex[] = {gpu_q, gpu_k, gpu_v, gpu_attn_buf};
        for (int i = 0; i < 4; i++) {
            void *h = wubumm_vk_buf_export_win32(vk, ex[i]);
            int irc = h ? cuda_h3_import_win32(h, qkv_bytes, &ex[i]->cuda_ptr) : -999;
            if (!h || irc != 0) {
                fprintf(stderr, "CUDA_INTEROP: export/import failed buffer %d h=%p rc=%d\n", i, h, irc);
                use_cuda_interop = 0;
                break;
            }
            fprintf(stderr, "CUDA_INTEROP: buffer %d imported devptr=%p\n", i, ex[i]->cuda_ptr);
        }
    }
    int sla_nblk = (total_tokens + SLA_BLK - 1) / SLA_BLK;
    wubumm_vk_buf_t *gpu_sla_lut = wubumm_vk_buf_create(vk, (size_t)sla_nblk * SLA_TOPK * sizeof(int), 0);
    wubumm_vk_buf_t *gpu_sla_h = wubumm_vk_buf_create(vk, (size_t)HEADS * HDIM * HDIM * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_sla_z = wubumm_vk_buf_create(vk, (size_t)HEADS * HDIM * sizeof(float), 0);
    int use_sla = getenv("H3_SLA") ? atoi(getenv("H3_SLA")) : 0;
    /* Sized at pad_rows, not total_tokens: the cooperative-matrix out_proj stores full 16x16 tiles,
     * so it writes rows total_tokens..pad_rows-1 unconditionally. Allocating at x_bytes (860 rows)
     * made that a 1 MB write past the end, which took the device down with VK_ERROR_DEVICE_LOST
     * rather than producing a wrong number. */
    static wubumm_vk_buf_t *s_gpu_o = NULL; static size_t s_gpu_o_rows = 0; static const void *s_gpu_o_vk = NULL;
    if (s_gpu_o_vk != (const void *)vk || s_gpu_o_rows != (size_t)pad_rows_qkv) {
        s_gpu_o = wubumm_vk_buf_create(vk, (size_t)pad_rows_qkv * H * sizeof(float), 0);
        s_gpu_o_rows = (size_t)pad_rows_qkv; s_gpu_o_vk = (const void *)vk;
    }
    wubumm_vk_buf_t *gpu_o = s_gpu_o;
    /* H3_VK_F16=1: run the three big FFN GEMMs on the tensor-core f16 kernel (v5,
     * 7.72 TFLOPS measured vs ~4.05 for shader 33). v5 needs M % 64 == 0, so the
     * activations and the outputs get padded rows; every downstream stage addresses by
     * explicit (total_tokens * N) counts and only ever reads the real rows.
     * Default OFF - the FP32 path below stays exactly as validated. */
    /* Default ON (H3_VK_F16=0 disables). Measured after the scheduling work:
     * wall 67.85 -> 62.02 s (-8.6%), compute 260 -> ~206 ms/block, and load+upload
     * 146 -> 106 ms/block because the f16 path stops widening the checkpoint to f32.
     * Quality gate vs the byte-identical golden latent: cos 0.999893010,
     * max|diff| 4.77e-01, rel rms 1.462e-02; earlier VAE check gave PSNR 39.44 dB
     * (worst frame 35.66 dB). This is a precision change, not a scheduling change. */
    /* TURING COOPMAT: measured, and NOT our problem. The NVIDIA Turing miscompile of some
     * cooperative-matrix shaders is real (llama.cpp#19075), but our shaders do not hit it:
     * with the tiled register-stacked GEMM forced, the result is BIT-IDENTICAL to the
     * coopmat_v10 build - cos 1.000000000, maxabs 0.000e+00 (b44 vs ref_default, 2026-12-03).
     * Forcing tiling would cost 2x (1469 vs 777 ms/block) for zero correctness gain, so
     * cooperative matrices stay on. The 0.228 outlier was a26.bin, produced two minutes
     * before 2a3cb6b "the flash kernel was async, not fast; sync it and make it the
     * default" - a race artifact, not a kernel difference. Do not reintroduce a guard here
     * without a measurement that shows a divergence between the two paths.
     * Reasoning and retraction: docs/LILYPAD_TURING_COOPMAT.md. */
    const char *f16env = getenv("H3_VK_F16");
    int h3_f16 = ((f16env && atoi(f16env) == 0) ? 0 : 1) && wubumm_vk_has_coopmat();
    /* R2X: stage weights on the prefetch thread, replay them as pure DMA. Measured worth
     * 75 ms/block (docs/H3_TIME_PATH_PLAN.md section 8). Off by default until the
     * byte-identical gate passes; H3_R2X=1 enables. ~820 MB of host-visible memory. */
    /* H3_HOSTIMP=1: DMA straight out of the page-cached safetensors mapping. The copy
     * engine reads host memory directly, so there is no CPU staging pass at all. */
    { const char *hi = getenv("H3_HOSTIMP");
      if (hi && atoi(hi) != 0) { wubumm_vk_hostimp_on = 1;
          fprintf(stderr, "HOSTIMP: enabled, alignment %llu\n",
                  (unsigned long long)wubumm_vk_hostimp_alignment()); } }
    { const char *ph = getenv("H3_PROBE_HOSTIMP");
      if (ph) { wubumm_vk_hostimp_on = 1;
          wubumm_vk_probe_hostimp(vk, (size_t)(atoi(ph) > 0 ? atoi(ph) : 256) << 20); } }
    int r2x_on = 0;
    { const char *r2 = getenv("H3_R2X");
      if (r2 && atoi(r2) != 0) {
          /* The INT8 path used to be excluded here, on the theory that its dequant needs its own
           * dispatches. It does - and it already has them: the dequant site returns early in stage mode
           * (wubumm_vk_r2x_mode == 1) and the replay pass runs them once the copy has landed. Staging is
           * a host-side route for the same bytes, so there was never a reason to refuse it. */
          if (0) fprintf(stderr, "R2X: disabled (INT8 dequant path needs its own dispatches)\n");
          /* TWO blocks of staging, not one: parity 0 and parity 1 each own a half (see
           * wubumm_vk_r2x_stage_begin). Reserving one block and resetting the cursor to 0 for both
           * parities made the two in-flight blocks alias in staging. Host memory only - the reserve
           * is HOST_VISIBLE|COHERENT|CACHED, no DEVICE_LOCAL, so VRAM is unaffected. */
          else if (wubumm_vk_r2x_reserve(vk, (size_t)820 * 2 << 20) == 0) r2x_on = 1;
          else fprintf(stderr, "R2X: staging reserve failed, staying immediate\n");
      } }
    int pad_rows = ((total_tokens + 255) / 256) * 256;   /* 256-aligned: v13 GEMM tile (see pad_rows_qkv) */

    /* Activation buffers NEVER grow with the block: their size is a function of total_tokens
     * alone, which is fixed for the whole run. They were allocated per block and never destroyed,
     * which cost 1-2 GB of vkAllocateMemory per block, pinned VRAM at 7.6 of 8.2 GB, and drove
     * block upload from 124 ms to 24,000 ms (measured: TIMING block 19 load+upload=22856 ms).
     * Allocate once for the run and reuse for every block. */
    int ffn_chunk_env = 0;
    { const char *_e = getenv("H3_FFN_CHUNK"); int _c = _e ? atoi(_e) : 0; ffn_chunk_env = (_c > 0) ? (_c & ~127) : 0; }
    /* ALLOC SLACK (2026-12-08): with exact-fit chunk buffers (alloc == run chunk) the
     * FFN staging contents corrupt deterministically (chunk512/1024 wrong at every
     * chunk; chunk2048+ clean; x16 convert output itself differs under H3_NO_RECORD).
     * Some consumer reads/writes past the logical extent and lands in the neighbouring
     * allocation when there is no slack. Slack on the f16 convert pair (x16/ff16,
     * +2048 rows) absorbs it at 256p (chunk1024 bit-identical); the f32 gate/up/ff
     * buffers get +256 rows (720p chunk8192 still diverged with x16/ff16-only slack).
     * Full +2048 slack everywhere device-loses at 720p (VRAM), hence the split. */
    int ffn_alloc_rows = (ffn_chunk_env > 0) ? ffn_chunk_env + 2048 : 0;
    int ffn_alloc_rows_f32 = (ffn_chunk_env > 0) ? ffn_chunk_env + 256 : 0;
    static wubumm_vk_buf_t *s_gpu_temp = NULL, *s_gpu_gate = NULL, *s_gpu_up = NULL, *s_gpu_ff = NULL;
    static size_t s_buf_tokens = 0; static const void *s_buf_vk = NULL;
    if (s_buf_vk != (const void *)vk || s_buf_tokens != (size_t)total_tokens) {
        s_gpu_temp = wubumm_vk_buf_create(vk, x_bytes, 0);
        s_gpu_gate = wubumm_vk_buf_create(vk, (size_t)(ffn_alloc_rows_f32 > 0 ? ffn_alloc_rows_f32 : total_tokens) * FD * sizeof(float), 0);
        s_gpu_up   = wubumm_vk_buf_create(vk, (size_t)(ffn_alloc_rows_f32 > 0 ? ffn_alloc_rows_f32 : total_tokens) * FD * sizeof(float), 0);
        s_gpu_ff   = wubumm_vk_buf_create(vk, (size_t)(ffn_alloc_rows_f32 > 0 ? ffn_alloc_rows_f32 : total_tokens) * FD * sizeof(float), 0);
        s_buf_tokens = (size_t)total_tokens; s_buf_vk = (const void *)vk;
    }
    wubumm_vk_buf_t *gpu_temp = s_gpu_temp;
    /* The fp32 FFN intermediates are allocated ONLY for the fp32 path. Under h3_f16 the tensor-core
     * block below rebinds gpu_gate/gpu_up/gpu_ff to the padded buffers (gpu_*_p), so the unpadded
     * 3 x 755 MB allocations were never touched. They still occupied 2.26 GB of an 8 GB card, which
     * pushed the AdaLN modulation tensors (6 x 283 MB) into system RAM - and every shader reading
     * them ran at 14 GB/s, which is PCIe 3.0 x16 speed (measured: bcast 20.2 ms for 283 MB). */
    /* Allocated unconditionally: the ELSE33 fallback dispatches into gpu_gate/gpu_up even when
     * h3_f16 is set (it is entered from paths the f16 gate does not cover), and a NULL here is a
     * hard access-violation inside wubumm_vk_dispatch — caught by ASan at wubumm_vk2.c:4895 on the
     * int8 convrot checkpoint at block 0. Guarding by h3_f16 assumed those buffers are only touched
     * on the non-f16 route; the int8 route disproves that. */
    wubumm_vk_buf_t *gpu_gate = s_gpu_gate;
    wubumm_vk_buf_t *gpu_up   = s_gpu_up;
    /* gpu_ff stays unconditional: under h3_f16 the FFN rebinds gate and up to the padded buffers but
     * swiglu still writes the UNPADDED gpu_ff, so this one is real. (Proved by the first attempt at
     * this patch segfaulting with gpu_ff = NULL: swiglu indexed past the end of a padded row count.) */
    wubumm_vk_buf_t *gpu_ff   = s_gpu_ff;
    /* f16 tensor-core FFN buffers (only allocated when H3_VK_F16 is on) */
    fg16 = NULL; f1_16 = NULL; f2_16 = NULL;
    wubumm_vk_buf_t *x16 = NULL, *ff16 = NULL;
    wubumm_vk_buf_t *gpu_gate_p = NULL, *gpu_up_p = NULL, *gpu_o_p = NULL;
    if (h3_f16) {
        /* TWO slots, and the second one is not optional - it is a correctness requirement, not a
         * prefetch luxury. One slot looks 92 ms/block faster (1,130 vs 1,242 ms) and passes a
         * single-block parity check, but two independent 2-block runs at slots=1 both give
         * cos 0.119 against the slots=2 result (which reproduces the pre-change reference at
         * cos 1.000000000, maxabs 0). With one slot, block N+1 dequantises into the same 735 MB
         * while block N's GEMMs are still reading it: a cross-block race, invisible to the
         * one-block gate. Do not shrink this until the double buffer is replaced by something
         * that is still two buffers. */
        { const char *hs = getenv("H3_HIVE_SLOTS");
          g_hive_slots = hs ? atoi(hs) : 2;
          wubu_hive_layout_t lay;
          const int layout_ok = (g_hive_slots > 0 && wubu_hive_layout_h3(&lay, IH, H, FD) == 0);
          if (layout_ok && getenv("H3_GEMM_I8RAW")) {
              /* LOW-VRAM MODE, done the hive way: drop fc1's f16 expansion from the LAYOUT instead of
               * allocating it and ignoring it. The gate/up GEMMs read int8 + scale directly, so those
               * two tensors genuinely do not need to exist in the slot.
               *
               * fc1_gate and fc1_up are FD*H elements each at f16 = 154 MB each, per SLOT; the slot
               * was ~694 MB, so this takes it to ~540 MB and the 2-slot hive from ~1.79 GB to
               * ~1.39 GB - the 616 MB this mode is for. The fields are cumulative offsets, so fc2 and
               * slot_elems move down by the same amount to keep the slot contiguous.
               */
              const size_t drop1 = (size_t)2 * FD * H;
              /* Level 2 also drops fc2: another H*FD elements. f2_16 is NULLed after the view block
               * below, because a view whose offset+size exceeds the shrunken slot is an invalid
               * Vulkan range even if it is never dispatched. */
              const char *lv = getenv("H3_GEMM_I8RAW");
              /* Level 2 (drop fc2 too) SEGFAULTED on the first run (a73, rc=139) right after the
               * layout shrank to 588.0 MB, so it is hard-disabled here rather than left reachable.
               * The crash is a real finding, not a theory: something below still dereferences f2_16 or
               * writes fc2's region through a view that assumes the old slot size. Level 1 (fc1 only,
               * 588 MiB freed, bit-identical) is unaffected and stays on. */
              /* Level 2 reads fc2 straight from int8 as well, so its f16 expansion leaves the layout
               * too. Parsed by VALUE: H3_GEMM_I8RAW=1 must stay level 1 - presence-testing here
               * would silently promote every level-1 run to level 2.
               * This was hard-disabled after a73 segfaulted (rc=139) the first time it ran. The
               * cause was a view whose offset+size exceeded the shrunken slot; the guard below now
               * frees f2_16 when level 2 is on, so the view cannot outlive its region. */
              const int lv_n = atoi(lv);
              g_h3_lv2 = (lv_n >= 2) ? 1 : 0;
              const size_t drop_fc2 = g_h3_lv2 ? (size_t)H * FD : 0u;
              const size_t drop = drop1 + drop_fc2;
              if (lay.slot_elems > drop) {
                  /* fc2 is the START of the last region, not the slot end - subtracting drop
                   * from slot_elems instead of from fc2 shifted every offset by H*FD and
                   * segfaulted level 1, which had been working. Keep the arithmetic that was
                   * measured bit-identical and only change what drop contains. */
                  lay.fc1_gate = lay.fc2 - drop;
                  lay.fc1_up   = lay.fc2 - drop;
                  lay.fc2      = lay.fc2 - drop;
                  lay.slot_elems = lay.slot_elems - drop;
                  fprintf(stderr, "HIVE: LOW-VRAM layout - f16 expansions removed (fc1%s), "
                                  "%.1f MB/slot freed\n", g_h3_lv2 ? "+fc2" : "", (double)drop * sizeof(uint16_t) / 1048576.0);
              } else {
                  fprintf(stderr, "HIVE: LOW-VRAM layout requested but slot_elems=%zu too small\n",
                          lay.slot_elems);
              }
          }
          if (layout_ok && (g_hive = wubu_hive_create(g_hive_slots, &lay)) != NULL) {
              g_hive_slot_elems = lay.slot_elems;
              g_hive_off_qkv = lay.qkv; g_hive_off_fc1g = lay.fc1_gate;
              g_hive_off_fc1u = lay.fc1_up; g_hive_off_fc2 = lay.fc2;
              const size_t hb_bytes = wubu_hive_bytes(g_hive, WUBU_PACK_F16);
              /* Hive census: the packing table is the memory budget. Same slot layout costs
               * 2x at i8 and 4x less at i4, so the question "how many blocks can be resident"
               * is answered before a single VkBuffer exists. */
              {
                  const size_t per_i8 = wubu_pack_bytes(lay.slot_elems, WUBU_PACK_I8);
                  const size_t per_i4 = wubu_pack_bytes(lay.slot_elems, WUBU_PACK_I4);
                  fprintf(stderr, "HIVE CENSUS slots=%d elems/slot=%zu | f16 %.1f MB (%.1f MB/slot) "
                                  "| i8 %.1f MB (%.1f) | i4 %.1f MB (%.1f)\n",
                          g_hive_slots, lay.slot_elems,
                          (double)hb_bytes / 1048576.0, (double)(hb_bytes / (size_t)g_hive_slots) / 1048576.0,
                          (double)(per_i8 * (size_t)g_hive_slots) / 1048576.0, (double)per_i8 / 1048576.0,
                          (double)(per_i4 * (size_t)g_hive_slots) / 1048576.0, (double)per_i4 / 1048576.0);
              }
              wubumm_vk_buf_t *hb = wubumm_vk_buf_create(vk, hb_bytes, 0);
              if (!hb) { fprintf(stderr, "HIVE: alloc failed, using separate buffers\n"); g_hive_slots = 0; g_hive = NULL; }
              else {
                  const size_t s1 = (size_t)FD * H * sizeof(uint16_t);
                  const size_t s2 = (size_t)H  * FD * sizeof(uint16_t);
                  fg16  = (wubumm_vk_buf_t *)malloc(sizeof(*fg16));
                  f1_16 = (wubumm_vk_buf_t *)malloc(sizeof(*f1_16));
                  f2_16 = (wubumm_vk_buf_t *)malloc(sizeof(*f2_16));
                  *fg16 = *hb; *f1_16 = *hb; *f2_16 = *hb;
                  fg16->offset  = (uint32_t)(g_hive_off_fc1g * sizeof(uint16_t)); fg16->size  = s1;
                  f1_16->offset = (uint32_t)(g_hive_off_fc1u * sizeof(uint16_t)); f1_16->size = s1;
                  f2_16->offset = (uint32_t)(g_hive_off_fc2  * sizeof(uint16_t)); f2_16->size = s2;
                  /* Level 2 dropped fc2 from the layout, so this view would exceed the slot. It is
                   * not merely unused - an out-of-range view is invalid at bind time - so it must not
                   * exist at all. */
                  if (g_h3_lv2) { free(f2_16); f2_16 = NULL; }
                  /* Bisect: share ONLY scratch_f16, keep the three FFN buffers separate. If this
                   * reproduces 4a18d01e then the divergence comes from the FFN tensors aliasing
                   * one handle, not from the scratch view. */
                  if (getenv("H3_HIVE_SEP_FFN")) {
                      free(fg16); free(f1_16); free(f2_16);
                      fg16  = wubumm_vk_buf_create(vk, s1, 0);
                      f1_16 = wubumm_vk_buf_create(vk, s1, 0);
                      f2_16 = wubumm_vk_buf_create(vk, s2, 0);
                      fprintf(stderr, "HIVE: FFN buffers kept separate (bisect)\n");
                  }
                  fprintf(stderr, "HIVE: %d slot(s) x %.1f MB = %.1f MB\n", g_hive_slots,
                          g_hive_slot_elems * sizeof(uint16_t) / 1048576.0, hb_bytes / 1048576.0);
              }
          }
          if (g_hive_slots <= 0) {
              fg16  = wubumm_vk_buf_create(vk, (size_t)FD * H * sizeof(uint16_t), 0);
              f1_16 = wubumm_vk_buf_create(vk, (size_t)FD * H * sizeof(uint16_t), 0);
              f2_16 = wubumm_vk_buf_create(vk, (size_t)H  * FD * sizeof(uint16_t), 0);
          } }
        /* Sized by IH, not H: out_proj consumes an activation row of width IH (56 heads x 128), so an
         * arena of pad_rows*H is 13 MB short at T=32 and the GEMM reads past it - a device loss with no
         * message. pad_rows >= total_tokens, so this covers every consumer including the qkv CM path. */
        /* Same rule as gpu_temp/gate/up/ff above: these depend only on pad_rows, which is fixed for
         * the whole run, but they were created per block and never destroyed. At 6,208 tokens that
         * is x16 89 MB + ff16 178 MB + gate_p 356 MB + up_p 356 MB + o_p 133 MB = 1.1 GB per block;
         * after a few blocks VRAM was full and every later block ran at PCIe speed (measured:
         * block 1 155 ms -> block 50 30,015 ms at 986 tokens). Cache by (vk, pad_rows). */
        static wubumm_vk_buf_t *s_x16 = NULL, *s_ff16 = NULL, *s_gate_p = NULL, *s_up_p = NULL, *s_o_p = NULL;
        static size_t s_pad_rows = 0; static const void *s_p16_vk = NULL;
        if (s_p16_vk != (const void *)vk || s_pad_rows != (size_t)pad_rows) {
            s_x16    = wubumm_vk_buf_create(vk, (size_t)(ffn_alloc_rows > 0 ? ffn_alloc_rows : pad_rows) * IH * sizeof(uint16_t), 0);
            s_ff16   = wubumm_vk_buf_create(vk, (size_t)(ffn_alloc_rows > 0 ? ffn_alloc_rows : pad_rows) * FD * sizeof(uint16_t), 0);
            s_gate_p = wubumm_vk_buf_create(vk, (size_t)(ffn_alloc_rows_f32 > 0 ? ffn_alloc_rows_f32 : pad_rows) * FD * sizeof(float), 0);
            s_up_p   = wubumm_vk_buf_create(vk, (size_t)(ffn_alloc_rows_f32 > 0 ? ffn_alloc_rows_f32 : pad_rows) * FD * sizeof(float), 0);
            s_o_p    = wubumm_vk_buf_create(vk, (size_t)pad_rows * H  * sizeof(float), 0);
            s_pad_rows = (size_t)pad_rows; s_p16_vk = (const void *)vk;
        }
        x16   = s_x16;
        if (!g_bo16)
            g_bo16 = wubumm_vk_buf_create(vk, (size_t)H * IH * sizeof(uint16_t), 0);
        ff16  = s_ff16;
        gpu_gate_p = s_gate_p;
        gpu_up_p   = s_up_p;
        gpu_o_p    = s_o_p;
        /* Level 2 removes f2_16 FROM THE LAYOUT on purpose, so its absence is a design fact, not an
         * allocation failure. Testing it unconditionally demoted the engine to the FP32 path, which
         * then segfaulted on f16 weight buffers that level 2 also never creates. */
        if (!fg16 || !f1_16 || (!g_h3_lv2 && !f2_16) || !x16 || !ff16 ||
            !gpu_gate_p || !gpu_up_p || !gpu_o_p) {
            fprintf(stderr, "H3: H3_VK_F16 alloc failed - staying on the FP32 path (lv2=%d fg=%p f1=%p f2=%p)\n", g_h3_lv2, (void*)fg16, (void*)f1_16, (void*)f2_16);
            h3_f16 = 0;
        } else {
            fprintf(stderr, "H3: f16 tensor-core FFN ON (pad_rows=%d, f16 weights in VRAM, "
                            "%.0f MB)\n", pad_rows,
                    (double)((size_t)2*FD*H + (size_t)H*FD) * 2.0 / 1048576.0);
        }
    }
    /* Self-labelling: the binary states which path it is on, so no one has to infer it
     * from env defaults or from a doc that may be stale. Vulkan is the canonical path;
     * CUDA attention is an optional accelerator selected by H3_CUDA_ATTN.
     *
     * This line used to print "gemm=gemm_tiled(f32,shader33)" unconditionally, which was a lie on
     * every default run: the dispatch selects coopmat v10 (128x128, 16 warps) unless H3_NO_CMAT_V10
     * is set. A label that cannot be wrong is worse than no label - it makes the profile look like
     * the f32 path while the tensor-core one does the work. */
    {
        const char *k = getenv("H3_GEMM_KERNEL");
        const char *gemm = k ? k
            : (getenv("H3_NO_CMAT_V10")
                  ? (getenv("H3_NO_CMAT_V9") ? "gemm_tiled(shader33,f32)" : "coopmat_v9(128x64,8w)")
                  : "coopmat_v10(128x128,16w)");
        fprintf(stderr, "H3: PATHS vulkan=canonical attention=%s gemm=%s ffn=%s ffn_gemm=%s\n",
                use_cuda_attn >= 3 ? "cuda-flash" : use_cuda_attn == 2 ? "cuda-tiled" :
                use_cuda_attn == 1 ? "cuda-perhead" : "vulkan-shader",
                gemm,
                h3_f16 ? "f16-tensor-core" : "f32",
                h3_f16 ? "coopmat_v6(f16)" : "shader33(f32)");
    }

    wubumm_vk_buf_t *gpu_temb = wubumm_vk_buf_create(vk, TE * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_cos_sin = wubumm_vk_buf_create(vk, (size_t)total_tokens * 96 * sizeof(float), 0);
    /* gpu_fn removed - final layer now done on CPU per-step */

    /* AdaLN param buffers (broadcast to total_tokens * H) */
    size_t adaln_bytes = (size_t)total_tokens * H * sizeof(float);
    /* 6 x adaln_bytes = 1.47 GB that never fit and fell back to system RAM (PCIe-speed reads).
     * The compute path indexes the staged 3-row tables instead; these exist only for the debug
     * downloads, which are off by default anyway (do_debug costs ~80x). */
    wubumm_vk_buf_t *gpu_s_msa  = getenv("H3_DEBUG") ? wubumm_vk_buf_create(vk, adaln_bytes, 0) : NULL;
    wubumm_vk_buf_t *gpu_sc_msa = getenv("H3_DEBUG") ? wubumm_vk_buf_create(vk, adaln_bytes, 0) : NULL;
    wubumm_vk_buf_t *gpu_g_msa  = getenv("H3_DEBUG") ? wubumm_vk_buf_create(vk, adaln_bytes, 0) : NULL;
    wubumm_vk_buf_t *gpu_s_mlp  = getenv("H3_DEBUG") ? wubumm_vk_buf_create(vk, adaln_bytes, 0) : NULL;
    wubumm_vk_buf_t *gpu_sc_mlp = getenv("H3_DEBUG") ? wubumm_vk_buf_create(vk, adaln_bytes, 0) : NULL;
    wubumm_vk_buf_t *gpu_g_mlp  = getenv("H3_DEBUG") ? wubumm_vk_buf_create(vk, adaln_bytes, 0) : NULL;

    /* Upload video patches and apply video_patch_proj */
    wubumm_vk_buf_t *gpu_patches = wubumm_vk_buf_create(vk, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float), 0);
    wubumm_vk_buf_upload(vk, gpu_patches, patches, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
    /* Keep a CPU copy for Euler step updates */
    float *patches_cpu = malloc((size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
    memcpy(patches_cpu, patches, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
    free(patches);
    /* LBH resume: replace the fresh noise with a saved mid-sampling state (written by a
     * low-res phase-1 run, spatially resized by tools/h3_latent_resize). Header {T,Hp,Wp,CH}. */
    if (getenv("H3_DIT_RESUME_STATE")) {
        char path[512];
        snprintf(path, sizeof path, "%s_patches.f32", getenv("H3_DIT_RESUME_STATE"));
        FILE *fr = fopen(path, "rb");
        if (!fr) { fprintf(stderr, "FATAL: resume state %s missing\n", path); return 1; }
        int rh[4] = {0, 0, 0, 0};
        if (fread(rh, sizeof(int), 4, fr) != 4) { fprintf(stderr, "FATAL: resume header\n"); return 1; }
        if (rh[0] != LATENT_T || rh[1] != LATENT_H / 2 || rh[2] != LATENT_W / 2 || rh[3] != VIDEO_CH) {
            fprintf(stderr, "FATAL: resume geometry {%d,%d,%d,%d} != current {%d,%d,%d,%d} (resize the state first)\n",
                    rh[0], rh[1], rh[2], rh[3], LATENT_T, LATENT_H / 2, LATENT_W / 2, VIDEO_CH);
            return 1;
        }
        if (fread(patches_cpu, sizeof(float), (size_t)NUM_PATCHES * VIDEO_CH, fr) != (size_t)NUM_PATCHES * VIDEO_CH) {
            fprintf(stderr, "FATAL: resume patches short read\n"); return 1;
        }
        fclose(fr);
        fprintf(stderr, "LBH: resumed video state %s (step %s)\n", path, getenv("H3_DIT_START_STEP") ? getenv("H3_DIT_START_STEP") : "1");
    }

    /* Debug: check input patches */
    {
        float pmin=1e30f, pmax=-1e30f;
        for (int i = 0; i < 100; i++) { if (patches_cpu[i]<pmin) pmin=patches_cpu[i]; if (patches_cpu[i]>pmax) pmax=patches_cpu[i]; }
        fprintf(stderr, "Input patches: first 100 vals range=[%.4f, %.4f]\n", pmin, pmax);
    fprintf(stderr, "Input patches[0..9]: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
        patches_cpu[0], patches_cpu[1], patches_cpu[2], patches_cpu[3], patches_cpu[4],
        patches_cpu[5], patches_cpu[6], patches_cpu[7], patches_cpu[8], patches_cpu[9]);
    }

    h3_phase("  D: rms + hive + adaln");
    /* Check patch_w before upload */
    {
        float *pw_check = malloc((size_t)H * VIDEO_CH * sizeof(float));
        wubumm_st_get_f32_direct(st, "video_patch_proj.weight", pw_check, H * VIDEO_CH);
        float pmin=1e30f, pmax=-1e30f;
        for (int i = 0; i < 100; i++) { if (pw_check[i]<pmin) pmin=pw_check[i]; if (pw_check[i]>pmax) pmax=pw_check[i]; }
        fprintf(stderr, "Patch weight: first 100 vals range=[%.6f, %.6f]\n", pmin, pmax);
        free(pw_check);
    }

    tstamp("E1 start");
    h3_phase("  E1: pw check + get");
    /* gpu_x = patches @ patch_w^T (FP32 GEMM) */
    /* GEMM shader expects B in [N, K] = [out, in] layout */
    /* video_patch_proj.weight is F32 in this checkpoint */
    float *patch_w = malloc((size_t)H * VIDEO_CH * sizeof(float));
    wubumm_st_get_f32_direct(st, "video_patch_proj.weight", patch_w, H * VIDEO_CH);
    float *patch_b = malloc(H * sizeof(float));
    wubumm_st_get_f32_direct(st, "video_patch_proj.bias", patch_b, H);

    wubumm_vk_buf_t *gpu_patch_w = wubumm_vk_buf_create(vk, (size_t)H * VIDEO_CH * sizeof(float), 0);
    wubumm_vk_buf_upload(vk, gpu_patch_w, patch_w, (size_t)H * VIDEO_CH * sizeof(float));
    /* Debug: check weight */
    {
        float pmin=1e30f, pmax=-1e30f;
        for (int i = 0; i < 100; i++) { if (patch_w[i]<pmin) pmin=patch_w[i]; if (patch_w[i]>pmax) pmax=patch_w[i]; }
        fprintf(stderr, "Patch weight (CPU): first 100 vals range=[%.6f, %.6f]\n", pmin, pmax);
    fprintf(stderr, "Patch weight[0..9]: %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
        patch_w[0], patch_w[1], patch_w[2], patch_w[3], patch_w[4],
        patch_w[5], patch_w[6], patch_w[7], patch_w[8], patch_w[9]);
    }
    tstamp("patch_w get+upload");
    free(patch_w);

    { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)H, (uint32_t)VIDEO_CH, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {gpu_patches, gpu_patch_w, gpu_x};
      /* Shader 33 (tiled GEMM), not 20 (one thread per output element).
       *
       * Measured with VkQueryPool timestamps: shader 20 took 39.55 ms for M=784 N=5376 K=96 =
       * 0.405 GMAC, i.e. 20 GFLOPS, while the same shader-33 path achieves ~2.9 TFLOPS on the
       * qkv GEMM - roughly 100x off for this one dispatch.
       *
       * It is also an inconsistency, not just a slow choice: the per-step re-projection inside the
       * sampler ALREADY dispatches shader 33 with these exact buffers, so step 0 and steps 1+ were
       * computing the same projection with different kernels. Using 33 here makes the run
       * self-consistent. Grid order matches the existing shader-33 call site: (ceil(N/64),
       * ceil(M/64), 1). */
      tstamp("pre patch gemm");
      /* Shader 20 vs 33 measured IDENTICAL here (489/489 ms waits, same hash), so the ~1 s is not
       * this kernel - it is the GPU draining ~1.5 GB of queued uploads, surfacing at the next
       * sync point. Kept at 33 for consistency with the sampler path. */
      int gemm_ret = wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, (H + 63) / 64,
                                        (NUM_PATCHES + 63) / 64, 1);
      fprintf(stderr, "Patch proj GEMM dispatch (shader 33) returned: %d\n", gemm_ret); }
    tstamp("patch gemm dispatched");
    
    /* Debug: check patch projection output. OPT-IN: this readback is a full GPU sync and it makes the
     * engine wait on everything already queued, which turns overlappable GPU work into serialized
     * wall time (measured ~490 ms here). Production runs do not read these numbers. */
    if (getenv("H3_DEBUG"))
    {
        float *dbg = malloc(x_bytes);
        wubumm_vk_buf_copy(vk, gpu_x_staging, gpu_x, x_bytes);
        tstamp("debug copy back (waits for GEMM)");
        memcpy(dbg, gpu_x_staging->mapped, x_bytes);
        float dmin=1e30f, dmax=-1e30f;
        int zero_cnt = 0;
        for (int i = 0; i < NUM_PATCHES * H; i++) {
            if (dbg[i] < dmin) dmin = dbg[i];
            if (dbg[i] > dmax) dmax = dbg[i];
            if (dbg[i] == 0.0f) zero_cnt++;
        }
        fprintf(stderr, "After patch_proj: range=[%.4f, %.4f], zeros=%d / %d\n", dmin, dmax, zero_cnt, NUM_PATCHES*H);
        free(dbg);
    }

    /* Reference rows: patchify the encoded ref latent and project with the SAME patch embed
       (shader 33, no bias -- exactly the video path). Rows land in gpu_x[text_len..audio_start)
       during the CPU assembly below and persist across steps (REPACK/Euler never touch them). */
    float *ref_emb_host = NULL;
    if (ref_rows > 0) {
        /* patchify ALL refs concatenated, then gather the kept rows */
        float *allp = malloc((size_t)ref_rows_total * VIDEO_CH * sizeof(float));
        for (int ri = 0; ri < ref_nrefs; ri++) {
            const int RT = ref_dims[ri][0], RH = ref_dims[ri][1], RW = ref_dims[ri][2];
            const float *rlat = ref_latents[ri];
            int base = ref_patch_off[ri];
            int lp = 0;
            for (int t = 0; t < RT; t++)
                for (int h = 0; h < RH; h += 2)
                    for (int w = 0; w < RW; w += 2) {
                        int idx = 0;
                        for (int c = 0; c < LATENT_C; c++)
                            for (int dh = 0; dh < 2; dh++)
                                for (int dw = 0; dw < 2; dw++)
                                    allp[(base + lp) * VIDEO_CH + idx++] = rlat[((size_t)c * RT + t) * RH * RW + (h+dh) * RW + (w+dw)];
                        lp++;
                    }
        }
        float *rpatches = malloc((size_t)ref_rows * VIDEO_CH * sizeof(float));
        for (int i = 0; i < ref_rows; i++)
            memcpy(rpatches + (size_t)i * VIDEO_CH, allp + (size_t)g_refrow_src[i] * VIDEO_CH, VIDEO_CH * sizeof(float));
        free(allp);
        wubumm_vk_buf_t *gpu_rpatches = wubumm_vk_buf_create(vk, (size_t)ref_rows * VIDEO_CH * sizeof(float), 0);
        wubumm_vk_buf_upload(vk, gpu_rpatches, rpatches, (size_t)ref_rows * VIDEO_CH * sizeof(float));
        free(rpatches);
        wubumm_vk_buf_t *gpu_refemb = wubumm_vk_buf_create(vk, (size_t)ref_rows * H * sizeof(float), 0);
        { uint32_t p[] = {(uint32_t)ref_rows, (uint32_t)H, (uint32_t)VIDEO_CH, 0, 0, 0};
          wubumm_vk_buf_t *bufs[] = {gpu_rpatches, gpu_patch_w, gpu_refemb};
          wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, (H + 63) / 64, (ref_rows + 63) / 64, 1); }
        wubumm_vk_wait(vk);
        ref_emb_host = malloc((size_t)ref_rows * H * sizeof(float));
        wubumm_vk_buf_download(vk, gpu_refemb, ref_emb_host, (size_t)ref_rows * H * sizeof(float));
        wubumm_vk_buf_destroy(vk, gpu_rpatches);
        wubumm_vk_buf_destroy(vk, gpu_refemb);
        fprintf(stderr, "REF: projected %d ref rows -> host staging\n", ref_rows);
    }

    /* FL2VA cond rows: same patch-proj GEMM on the (already patchified) cond patches. */
    if (cond_rows > 0 && cond_patches_host) {
        wubumm_vk_buf_t *gpu_cpatches = wubumm_vk_buf_create(vk, (size_t)cond_rows * VIDEO_CH * sizeof(float), 0);
        wubumm_vk_buf_upload(vk, gpu_cpatches, cond_patches_host, (size_t)cond_rows * VIDEO_CH * sizeof(float));
        wubumm_vk_buf_t *gpu_condemb = wubumm_vk_buf_create(vk, (size_t)cond_rows * H * sizeof(float), 0);
        { uint32_t p[] = {(uint32_t)cond_rows, (uint32_t)H, (uint32_t)VIDEO_CH, 0, 0, 0};
          wubumm_vk_buf_t *bufs[] = {gpu_cpatches, gpu_patch_w, gpu_condemb};
          wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, (H + 63) / 64, (cond_rows + 63) / 64, 1); }
        wubumm_vk_wait(vk);
        float *cond_emb_host = malloc((size_t)cond_rows * H * sizeof(float));
        wubumm_vk_buf_download(vk, gpu_condemb, cond_emb_host, (size_t)cond_rows * H * sizeof(float));
        wubumm_vk_buf_destroy(vk, gpu_cpatches);
        wubumm_vk_buf_destroy(vk, gpu_condemb);
        /* insert into gpu_x at cond_start (own cycle; disjoint from ref/audio regions) */
        float *cpu_x = malloc(x_bytes);
        wubumm_vk_buf_copy(vk, gpu_x_staging, gpu_x, x_bytes);
        memcpy(cpu_x, gpu_x_staging->mapped, x_bytes);
        memcpy(cpu_x + (size_t)cond_start * H, cond_emb_host, (size_t)cond_rows * H * sizeof(float));
        memcpy(gpu_x_staging->mapped, cpu_x, x_bytes);
        wubumm_vk_buf_flush(vk, gpu_x_staging);
        wubumm_vk_buf_copy(vk, gpu_x, gpu_x_staging, x_bytes);
        free(cpu_x);
        free(cond_emb_host);
        fprintf(stderr, "COND: projected %d cond rows into gpu_x\n", cond_rows);
    }

    /* Add text embeddings to gpu_x at the beginning (text tokens come first) */
    if (text_emb && text_len > 0) {
        float *cpu_x = malloc(x_bytes);
        wubumm_vk_buf_copy(vk, gpu_x_staging, gpu_x, x_bytes);
        tstamp("text-emb readback (2nd copy)");
        memcpy(cpu_x, gpu_x_staging->mapped, x_bytes);
        // Shift patch data to make room for text embeddings
        memmove(cpu_x + (size_t)video_start * H, cpu_x, (size_t)NUM_PATCHES * H * sizeof(float));
        // Scale text embeddings to match video token magnitude
        /* The reference adds the refined text rows un-scaled
         * (_impl.py::_embed does embeddings.index_add_(text_positions, text_embeddings)).
         * H3_TEXT_SCALE exists only as a diagnostic for conditioning-strength probes. */
        const float text_scale = getenv("H3_TEXT_SCALE") ? atof(getenv("H3_TEXT_SCALE")) : 1.0f;
        for (int i = 0; i < (size_t)text_len * H; i++)
            cpu_x[i] = text_emb[i] * text_scale;
        tstamp("text-emb scale loop");
        // Copy to GPU via staging buffer (CPU write → staging → vkCmdCopyBuffer → gpu_x)
        memcpy(gpu_x_staging->mapped, cpu_x, x_bytes);
        wubumm_vk_buf_flush(vk, gpu_x_staging);
        wubumm_vk_buf_copy(vk, gpu_x, gpu_x_staging, x_bytes);
        { double acc = 0; float amx = 0;
          for (size_t ii = 0; ii < (size_t)text_len * H; ii++) { acc += (double)cpu_x[ii]*cpu_x[ii]; if (fabsf(cpu_x[ii])>amx) amx=cpu_x[ii]; }
          fprintf(stderr, "Added %d text tokens (scale=%.4f) rms=%.4f absmax=%.2f\n", text_len, text_scale, sqrt(acc/((double)text_len*H)), amx); }
        free(cpu_x);
    }

    /* Insert reference rows between text and audio (pack order [text | ref | audio | video]). */
    if (ref_rows > 0 && ref_emb_host) {
        float *cpu_x = malloc(x_bytes);
        wubumm_vk_buf_copy(vk, gpu_x_staging, gpu_x, x_bytes);
        memcpy(cpu_x, gpu_x_staging->mapped, x_bytes);
        memcpy(cpu_x + (size_t)ref_start * H, ref_emb_host, (size_t)ref_rows * H * sizeof(float));
        memcpy(gpu_x_staging->mapped, cpu_x, x_bytes);
        wubumm_vk_buf_flush(vk, gpu_x_staging);
        wubumm_vk_buf_copy(vk, gpu_x, gpu_x_staging, x_bytes);
        free(cpu_x);
        free(ref_emb_host); ref_emb_host = NULL;
        fprintf(stderr, "Added %d reference rows\n", ref_rows);
    }

    /* Optional H3 audio rows: channel-major noise projected by audio_patch_proj.
     * Sequence order per spec: text rows, audio rows, video rows. */
    if (audio_rows > 0) {
        int64_t acnt = 0;
        float *aw = wubumm_st_get_f32(st, "audio_patch_proj.weight", &acnt);   /* [H,AUDIO_CH] */
        float *ab = wubumm_st_get_f32(st, "audio_patch_proj.bias", &acnt);     /* [H] */
        if (aw && ab) {
            float *an = audio_latents = malloc((size_t)audio_rows * AUDIO_CH * sizeof(float));
            if (spec_seed > 0) {
                for (size_t i = 0; i < (size_t)audio_rows * AUDIO_CH; i++) an[i] = spec_gauss();
                fprintf(stderr, "Spec noise: single generator -> audio %d rows after video\n", audio_rows);
            } else {
                FILE *f_an = fopen("build/c_noise_audio.bin", "rb");
                if (f_an) {
                    if (fread(an, sizeof(float), (size_t)audio_rows * AUDIO_CH, f_an)
                        == (size_t)audio_rows * AUDIO_CH)
                        fprintf(stderr,
                                "Loaded audio noise from build/c_noise_audio.bin (%d rows)\n",
                                audio_rows);
                    fclose(f_an);
                    goto audio_noise_done;
                }
                uint32_t seed = 1234;
                for (size_t i = 0; i < (size_t)audio_rows * AUDIO_CH; i += 2) {
                    seed = seed * 1664525u + 1013904223u;
                    double u1 = (double)(seed >> 8) / 16777216.0; if (u1 < 1e-7) u1 = 1e-7;
                    seed = seed * 1664525u + 1013904223u;
                    double u2 = (double)(seed >> 8) / 16777216.0;
                    double mag = sqrt(-2.0 * log(u1));
                    an[i] = (float)(mag * cos(2.0 * 3.141592653589793 * u2));
                    if (i + 1 < (size_t)audio_rows * AUDIO_CH)
                        an[i+1] = (float)(mag * sin(2.0 * 3.141592653589793 * u2));
                }
            }
        h3_phase("  E2: patch_w upload");
        tstamp("audio get + noise gen");
        audio_noise_done:
            { FILE *f = fopen("build/audio_noise.bin", "wb");
              fwrite(an, sizeof(float), (size_t)audio_rows * AUDIO_CH, f); fclose(f); }
            /* LBH resume (MUST sit below the goto landing pad: the noise-file branch jumps
             * straight here, and an earlier placement above the label was silently skipped
             * whenever build/c_noise_audio.bin existed -- audio then resumed from noise). */
            if (getenv("H3_DIT_RESUME_STATE")) {
                char path[512];
                snprintf(path, sizeof path, "%s_audio.f32", getenv("H3_DIT_RESUME_STATE"));
                FILE *fr = fopen(path, "rb");
                if (!fr) { fprintf(stderr, "FATAL: resume audio state %s missing\n", path); return 1; }
                int rh[2] = {0, 0};
                if (fread(rh, sizeof(int), 2, fr) != 2 || rh[0] != audio_rows || rh[1] != AUDIO_CH) {
                    fprintf(stderr, "FATAL: resume audio header {%d,%d} != {%d,%d}\n", rh[0], rh[1], audio_rows, AUDIO_CH);
                    return 1;
                }
                if (fread(audio_latents, sizeof(float), (size_t)audio_rows * AUDIO_CH, fr) != (size_t)audio_rows * AUDIO_CH) {
                    fprintf(stderr, "FATAL: resume audio short read\n"); return 1;
                }
                fclose(fr);
                fprintf(stderr, "LBH: resumed audio state %s\n", path);
            }
            float *ae = calloc((size_t)audio_rows * H, sizeof(float));
            /* Loop order swapped to (r, i, c). Each element still accumulates in ASCENDING c, so the
             * arithmetic - and therefore the output - is bit-identical; MSVC does not reassociate
             * floats at /O2 without /fp:fast. What changes is locality: aw[] row i is now walked
             * contiguously once, instead of a fresh cache line per multiply-add. The old order did
             * audio_rows x AUDIO_CH x H strided FMAs and measured 0.98 s - essentially the whole
             * 1.0 s setup phase. */
            for (int r = 0; r < audio_rows; r++) {
                const float *anr = an + (size_t)r * AUDIO_CH;
                float *aer = ae + (size_t)r * H;
                for (int i = 0; i < H; i++) {
                    const float *awr = aw + (size_t)i * AUDIO_CH;
                    float acc = 0.0f;
                    for (int c = 0; c < AUDIO_CH; c++) acc += anr[c] * awr[c];
                    aer[i] = acc;
                }
            }
            tstamp("audio proj loop");
            for (int r = 0; r < audio_rows; r++)
                for (int i = 0; i < H; i++) ae[(size_t)r * H + i] += ab[i];
            tstamp("audio bias");
            float *cpu_x = malloc(x_bytes);
            wubumm_vk_buf_copy(vk, gpu_x_staging, gpu_x, x_bytes);
            memcpy(cpu_x, gpu_x_staging->mapped, x_bytes);
            h3_phase("  E3: gpu_x copy + back");
            for (int r = 0; r < audio_rows; r++)
                memcpy(cpu_x + (size_t)(audio_start + r) * H, ae + (size_t)r * H, H * sizeof(float));
            memcpy(gpu_x_staging->mapped, cpu_x, x_bytes);
            wubumm_vk_buf_flush(vk, gpu_x_staging);
            wubumm_vk_buf_copy(vk, gpu_x, gpu_x_staging, x_bytes);
            free(cpu_x); free(ae);
            fprintf(stderr, "Added %d audio rows (audio_patch_proj)\n", audio_rows);
        } else fprintf(stderr, "WARNING: audio_patch_proj weights missing\n");
        audio_pw = aw; audio_pb = ab;   /* kept: re-packed each step */
    }

    /* Debug: check x after text upload. OPT-IN for the same reason as the block above. */
    if (getenv("H3_DEBUG"))
    {
        float *dbg = malloc(x_bytes);
        wubumm_vk_buf_copy(vk, gpu_x_staging, gpu_x, x_bytes);
        tstamp("2nd readback (sync point)");
        memcpy(dbg, gpu_x_staging->mapped, x_bytes);
        fprintf(stderr, "After text upload: text[0..2] = %.4f %.4f %.4f, video[0..2] = %.4f %.4f %.4f\n",
            dbg[0], dbg[1], dbg[2],
            dbg[text_len*H], dbg[text_len*H+1], dbg[text_len*H+2]);
        /* Are the text rows actually distinct? If the upload tiled one row, the prompt never reaches
         * the transformer however good the encoder is. */
        {
            double r0 = 0.0;
            for (int d = 0; d < H; d++) r0 += (double)dbg[d] * dbg[d];
            r0 = sqrt(r0 / H);
            double dd = 0.0;
            for (int r = 1; r < text_len; r++) {
                double s = 0.0;
                for (int d = 0; d < H; d++) s += fabs((double)dbg[(size_t)r*H+d] - (double)dbg[d]);
                dd += s / H;
            }
            if (text_len > 1) dd /= (text_len - 1);
            fprintf(stderr, "TEXT ROWS on GPU: %d rows, rms(row0)=%.4f, mean|row_i-row0|=%.5f (%.2f%%)\n",
                    text_len, r0, dd, r0 > 0 ? 100.0*dd/r0 : 0.0);
        }
        float dmin=1e30f, dmax=-1e30f;
        int zero_count = 0;
        for (int i = 0; i < NUM_PATCHES * H; i++) {
            if (dbg[i] < dmin) dmin = dbg[i];
            if (dbg[i] > dmax) dmax = dbg[i];
            if (dbg[i] == 0.0f) zero_count++;
        }
        fprintf(stderr, "After text upload: range=[%.4f, %.4f], zeros=%d / %d (%.1f%%)\n",
            dmin, dmax, zero_count, NUM_PATCHES * H, 100.0f * zero_count / (NUM_PATCHES * H));
        free(dbg);
    }

    /* Ensure GPU is idle before block loop */
    wubumm_vk_wait(vk);

    /* Patch bias already included in GEMM. Text embeddings already uploaded above. */


    /* Precompute DiT RoPE cos/sin
     * Wan2GP uses: inv_freq[i] = 1/(theta^(2i/2*freq_dim))
     * angles = position * inv_freq (no 2pi scaling)
     * positions are actual token indices [t, h, w]
     * Output: [cos_0..cos_47, sin_0..sin_47] per token
     */
    float rope_inv_freq[16];
    for (int i = 0; i < 16; i++)
        rope_inv_freq[i] = 1.0f / powf(10000.0f, (float)i / 16.0f);
    
    tstamp("gpu_x copy + writeback");
    h3_phase("  E4: write-back + patches");
    float *dit_rope_cos_sin = malloc((size_t)total_tokens * 96 * sizeof(float));
    /* Exact ComfyUI position scheme (comfy/ldm/minimax/model.py::PackedLayout):
     *   text rows   : (t=i, h=0, w=0) for i < text_len
     *   audio rows  : (t=cursor+frame, h=0, w=w_grid[0] for ch0 / w_grid[-1] for ch1)
     *   video rows  : (t=cursor + exclusive-cumsum(FRAME_RESCALE*FRAME_PER_TOKEN[k%5]),
     *                  h/w from the sqrt-area-normalised 32-scaled patch grid)
     * with cursor = text_len, FRAME_PER_TOKEN=(1,4,4,4,4), FRAME_RESCALE=5/3.
     * The old integer (t, h, w) indices are a different RoPE entirely. */
    {
        const int nh = LATENT_H / 2, nw = LATENT_W / 2;
        const double area = sqrt((double)LATENT_H * (double)LATENT_W);
        const double hr = (double)LATENT_H / area, wr = (double)LATENT_W / area;
        /* Runtime-sized (geometry is runtime now; MSVC /std:c11 rejects VLAs). Sized by the
         * geometry, not a magic 64 -- the latent halves are LATENT_H/2 and LATENT_W/2, so a
         * fixed 64 capped the engine at a 1024 px axis even though the model officially renders up to 2K. */
        double *hpos = malloc((LATENT_H / 2 + 2) * sizeof(double));
        double *wpos = malloc((LATENT_W / 2 + 2) * sizeof(double));
        double *tpos = malloc((LATENT_T + 2) * sizeof(double));
        for (int i = 0; i < nh; i++) hpos[i] = ((double)i * (hr / nh) + (1.0 - hr) / 2.0) * 32.0;
        for (int i = 0; i < nw; i++) wpos[i] = ((double)i * (wr / nw) + (1.0 - wr) / 2.0) * 32.0;
        static const double frame_per_token[5] = {1.0, 4.0, 4.0, 4.0, 4.0};
        const double frame_rescale = 5.0 / 3.0;
        const double cursor = (double)text_len + ref_span;   /* audio/video origin (ref span advances it) */
        double acc = cursor;
        for (int k = 0; k < LATENT_T; k++) {
            tpos[k] = acc;
            acc += frame_rescale * frame_per_token[k % 5];
        }
        /* Reference rope positions come from the kept-row table built at load time. */
        if (getenv("H3_DEBUG_POS")) {
            fprintf(stderr, "POS: h[0..%d]=%.3f..%.3f w[0..%d]=%.3f..%.3f t[0..%d]=%.3f..%.3f cursor=%.1f\n",
                    nh - 1, hpos[0], hpos[nh - 1], nw - 1, wpos[0], wpos[nw - 1],
                    LATENT_T - 1, tpos[0], tpos[LATENT_T - 1], cursor);
        }
        for (int n = 0; n < total_tokens; n++) {
            double pos[3] = {0.0, 0.0, 0.0};
            if (n < text_len) {
                pos[0] = (double)n;
            } else if (n < ref_start) {
                /* FL2VA cond rows: target grid, pinned at the keyframe's target-timeline slot */
                const int pf = (LATENT_H / 2) * (LATENT_W / 2);
                int cn = n - cond_start;
                int kf = cn / pf;
                int rem = cn % pf;
                int fidx = (kf == 0) ? cond_frame : cond_frame2;
                pos[0] = cursor + frame_rescale * (double)fidx;
                pos[1] = hpos[rem / (LATENT_W / 2)];
                pos[2] = wpos[rem % (LATENT_W / 2)];
            } else if (n < audio_start) {
                /* reference rows: kept-row table (multi-ref + pruning aware) */
                int rn = n - ref_start;
                pos[0] = g_refrow_pos[(size_t)rn * 3 + 0];
                pos[1] = g_refrow_pos[(size_t)rn * 3 + 1];
                pos[2] = g_refrow_pos[(size_t)rn * 3 + 2];
            } else if (n < video_start) {
                int ai = n - audio_start;
                /* per-channel count is a RUNTIME quantity: H3_AUDIO_ROWS rows are split into two
                 * channel-major halves. Using the compile-time AUDIO_LATENTS here made a
                 * non-default row count rotate every audio row onto the wrong frame. */
                int per_ch = audio_rows / 2 > 0 ? audio_rows / 2 : 1;
                int lat = ai % per_ch;
                int ch = ai / per_ch;
                pos[0] = cursor + (double)lat;
                pos[1] = 0.0;
                pos[2] = (ch == 0) ? wpos[0] : wpos[nw - 1];
            } else {
                int vn = n - video_start;
                int per_frame = nh * nw;
                int k = vn / per_frame;
                int rem = vn % per_frame;
                if (k >= LATENT_T) k = LATENT_T - 1;
                pos[0] = tpos[k];
                pos[1] = hpos[rem / nw];
                pos[2] = wpos[rem % nw];
            }
            float angles[48];
            for (int ax = 0; ax < 3; ax++)
                for (int f = 0; f < 16; f++)
                    angles[ax * 16 + f] = (float)pos[ax] * rope_inv_freq[f];
            for (int i = 0; i < 48; i++) {
                dit_rope_cos_sin[n * 96 + i] = cosf(angles[i]);
                dit_rope_cos_sin[n * 96 + 48 + i] = sinf(angles[i]);
            }
        }
        free(hpos); free(wpos); free(tpos);
    }
    if (getenv("H3_DUMP_POS")) {
        /* Position-id dump for PackedLayout oracle compares (ref-segment verification). */
        FILE *fp_ = fopen("build/c_pos.bin", "wb");
        if (fp_) {
            /* recompute per-token positions with the same branch logic as the builder above */
            const int nh_ = LATENT_H / 2, nw_ = LATENT_W / 2;
            const double area_ = sqrt((double)LATENT_H * (double)LATENT_W);
            const double hr_ = (double)LATENT_H / area_, wr_ = (double)LATENT_W / area_;
            static const double FPT_[5] = {1.0, 4.0, 4.0, 4.0, 4.0};
            double *hp_ = malloc((nh_+2)*sizeof(double)), *wp_ = malloc((nw_+2)*sizeof(double));
            for (int i=0;i<nh_;i++) hp_[i] = ((double)i*(hr_/nh_) + (1.0-hr_)/2.0)*32.0;
            for (int i=0;i<nw_;i++) wp_[i] = ((double)i*(wr_/nw_) + (1.0-wr_)/2.0)*32.0;
            double *rp_h = NULL, *rp_w = NULL, *rp_t = NULL; (void)rp_h; (void)rp_w; (void)rp_t;
            double acc_ = (double)text_len + ref_span;
            for (int n = 0; n < total_tokens; n++) {
                double pos[3] = {0.0, 0.0, 0.0};
                if (n < text_len) {
                    pos[0] = (double)n;
                } else if (n < ref_start) {
                    const int pf_ = (LATENT_H/2)*(LATENT_W/2);
                    int cn = n - cond_start;
                    int fidx = (cn/pf_ == 0) ? cond_frame : cond_frame2;
                    pos[0] = acc_ + (5.0/3.0) * (double)fidx;
                    pos[1] = hp_[(cn%pf_)/(LATENT_W/2)];
                    pos[2] = wp_[(cn%pf_)%(LATENT_W/2)];
                } else if (n < audio_start) {
                    int rn = n - ref_start;
                    pos[0] = g_refrow_pos[(size_t)rn*3+0];
                    pos[1] = g_refrow_pos[(size_t)rn*3+1];
                    pos[2] = g_refrow_pos[(size_t)rn*3+2];
                } else if (n < video_start) {
                    int ai = n - audio_start;
                    int per_ch = audio_rows/2 > 0 ? audio_rows/2 : 1;
                    pos[0] = acc_ + (double)(ai % per_ch);
                    pos[2] = (ai/per_ch == 0) ? wp_[0] : wp_[nw_-1];
                } else {
                    int vn = n - video_start, pf = nh_*nw_;
                    int k = vn/pf, rem = vn%pf;
                    if (k >= LATENT_T) k = LATENT_T-1;
                    double tp = acc_;
                    for (int kk = 0; kk < k; kk++) tp += (5.0/3.0)*FPT_[kk%5];
                    pos[0] = tp;
                    pos[1] = hp_[rem/nw_]; pos[2] = wp_[rem%nw_];
                }
                float pf3[3] = {(float)pos[0], (float)pos[1], (float)pos[2]};
                fwrite(pf3, sizeof(float), 3, fp_);
            }
            fclose(fp_);
            free(hp_); free(wp_); free(rp_h); free(rp_w); free(rp_t);
            fprintf(stderr, "POSDUMP: %d tokens -> build/c_pos.bin\n", total_tokens);
        }
    }
    if (audio_rows > 0 && getenv("H3_SPEC_ROPE")) {
        FILE *fsp = fopen("build/c_cos_sin_spec.bin", "rb");
        if (fsp) {
            size_t need = (size_t)total_tokens * 96 * sizeof(float);
            if (fread(dit_rope_cos_sin, 1, need, fsp) == need)
                fprintf(stderr, "Loaded spec rotary table (%d tokens)\\n", total_tokens);
            else fprintf(stderr, "WARNING: spec rotary table short\\n");
            fclose(fsp);
        } else fprintf(stderr, "WARNING: spec rotary table missing\\n");
    }
    wubumm_vk_buf_upload(vk, gpu_cos_sin, dit_rope_cos_sin, (size_t)total_tokens * 96 * sizeof(float));

    // Save cos_sin for debugging
    FILE *f_cs = fopen("build/c_cos_sin.bin", "wb");
    fwrite(dit_rope_cos_sin, sizeof(float), total_tokens * 96, f_cs);
    fclose(f_cs);
    /* v4 shader expects ROPE_DIM=96 with cos[0..95], sin[0..95].
     * Authoritative convention: 48 pairs (d, d+48) sharing the same (c,s). */
    h3_phase("  E: audio proj + pre-rope");
    wubumm_vk_buf_t *gpu_cos_sin96 = wubumm_vk_buf_create(vk, (size_t)total_tokens * 192 * sizeof(float), 0);
    {
        float *cs96 = (float*)malloc((size_t)total_tokens * 192 * sizeof(float));
        for (int n = 0; n < total_tokens; n++) {
            for (int d = 0; d < 96; d++) {
                cs96[n*192 + d] = dit_rope_cos_sin[n*96 + (d % 48)];
                cs96[n*192 + 96 + d] = dit_rope_cos_sin[n*96 + 48 + (d % 48)];
            }
        }
        wubumm_vk_buf_upload(vk, gpu_cos_sin96, cs96, (size_t)total_tokens * 192 * sizeof(float));
        free(cs96);
    }
    // Don't free dit_rope_cos_sin here — it's used by the CPU QK norm + RoPE step below
    // free(dit_rope_cos_sin);

    /* Final layer weights are used per-step on CPU (see Euler step below) */
    /* No need to upload to GPU since we removed the GPU final layer dispatch */

    /* Weight buffers for blocks (reused per block) */
    /* INT8 packed: 4 bytes per uint32 */
    size_t qkv_packed_elems = (size_t)(IH * H + 3) / 4;
    size_t out_packed_elems = (size_t)(H * IH + 3) / 4;
    size_t fc1_packed_elems = (size_t)(FD * H + 3) / 4;
    size_t fc2_packed_elems = (size_t)(H * FD + 3) / 4;
    /* Weight buffers — device-local for fast GPU reads during GEMM.
     *
     * CELL WIDTH IS sizeof(float), and it is load-bearing. Two writers and one reader, all 4 B/elem:
     *   - f32 checkpoints: h3vk2_ub_add(ub, vk, bq, bw->qkv, IH*H*sizeof(float)) copies f32 in;
     *   - f16 checkpoints: wubumm_vk_widen_f16() WIDENS f16 -> f32 into bq..bf2 (its dst is f32 by
     *     contract, see src/wubumm_vk2.c:2103 "Widen src_f16 into dst_f32");
     *   - the GEMM reads them: gemm_tiled (shader 33) declares StructuredBuffer<float> B.
     *
     * dc0dc62 sized these sizeof(uint16_t) by reasoning only about convrot_i8_f16's packed-f16
     * output, and that was a 2x under-allocation of all seven matrices (IH*H = 38,535,168 elems,
     * so each was 77 MB short). Every widen then ran 77 MB past the end of its buffer -- silent
     * VRAM corruption, measured as the 16-px mosaic: T=7 latent neighbour-cos 0.517 against 0.905
     * for the healthy build one commit earlier. Pinning resident blocks in the same commit is what
     * made the smaller number look like a VRAM-budget decision rather than a bug.
     *
     * The INT8 dequant path is the outlier: convrot_i8_f16 writes PACKED F16. It must dequantise to
     * an f16 staging region and then widen into these f32 buffers (or gain an f32 output variant).
     * Never resize the GEMM's buffers to match a writer that disagrees with the reader. */
    const size_t wcell = sizeof(float);
    h3_phase("  F: rope built");
    bq = wubumm_vk_buf_create(vk, (size_t)IH * H * wcell, 0);
    bk = wubumm_vk_buf_create(vk, (size_t)IH * H * wcell, 0);
    bv = wubumm_vk_buf_create(vk, (size_t)IH * H * wcell, 0);
    bo = wubumm_vk_buf_create(vk, (size_t)H * IH * wcell, 0);
    bfg = wubumm_vk_buf_create(vk, (size_t)FD * H * wcell, 0);
    bf1 = wubumm_vk_buf_create(vk, (size_t)FD * H * wcell, 0);
    bf2 = wubumm_vk_buf_create(vk, (size_t)H * FD * wcell, 0);

    /* F16 scratch for the GPU widen path: holds one block's F16 weights (QKV + out
     * + fc1 + fc2 = ~514 MB) so they cross the link at half size and get widened
     * in VRAM instead of on the CPU. */
    size_t f16_scratch_elems = (size_t)3 * IH * H + (size_t)H * IH
                             + (size_t)2 * FD * H + (size_t)H * FD;
    /* Two slots, one per block parity, so the next block's weights can be in flight while this
     * block computes. ~514 MB more VRAM; peak was 4523 MiB of 8192 with 735 MB of that headroom
     * already proven. */
    /* Parity is a PREREQUISITE for overlapping the replay DMA with compute, but on its own it
     * only costs: two slots spread the weights over 2x the address range and measured 29.83 /
     * 30.06 / 30.39 s against 28.35-28.94 s with one slot, all bit-identical. So it is opt-in
     * (H3_PARITY=1) until the scheduling change that uses it lands; with g_par_elems = 0 every
     * PAR_EL/PAR_BY evaluates to 0 and behaviour is exactly the single-slot path. */
    {   static wubumm_vk_buf_t scratch_view;
        /* Mirror bisect: with H3_HIVE_SEP_SCRATCH the hive owns the FFN buffers but scratch_f16
         * stays a normally created buffer, which is the configuration that separates "the hive
         * cannot own scratch because the coopmat views derive from it" from "the FFN views are
         * wrong". */
        const int sep_scratch = getenv("H3_HIVE_SEP_SCRATCH") != NULL;
        if (gpu_widen && g_hive && fg16 && !sep_scratch) {
            scratch_view = *fg16;
            scratch_view.offset = (uint32_t)(g_hive_off_qkv * sizeof(uint16_t));
            scratch_view.size = wubu_hive_total_elems(g_hive) * sizeof(uint16_t) - scratch_view.offset;
            scratch_f16 = &scratch_view;
        } else {
            scratch_f16 = gpu_widen
                ? wubumm_vk_buf_create(vk, f16_scratch_elems * sizeof(uint16_t), 0)
                : NULL;
            if (gpu_widen && g_hive && sep_scratch && scratch_f16)
                fprintf(stderr, "HIVE: scratch_f16 created normally (mirror bisect)\n");
        } }
    if (gpu_widen && !scratch_f16) {
        fprintf(stderr, "H3: F16 scratch alloc failed - falling back to CPU widen\n");
        gpu_widen = 0;
    } else if (gpu_widen) {
        fprintf(stderr, "H3: GPU widen ON (F16 scratch %.0f MB)\n",
                (double)f16_scratch_elems * 2.0 / 1048576.0);
    }
    norm1_w = wubumm_vk_buf_create(vk, (size_t)H * sizeof(float), 0);
    norm2_w = wubumm_vk_buf_create(vk, (size_t)H * sizeof(float), 0);
    /* Raw INT8 weight + scale buffers for GPU dequant */
    i8_qkv = wubumm_vk_buf_create(vk, (size_t)3 * IH * H, 0);
    i8_out = wubumm_vk_buf_create(vk, (size_t)IH * H, 0);
    /* +147 MiB of parity-1 slots so a later block's upload never clobbers the current block's bytes. */
    i8_qkv_p1 = wubumm_vk_buf_create(vk, (size_t)3 * IH * H, 0);
    i8_out_p1 = wubumm_vk_buf_create(vk, (size_t)IH * H, 0);
    i8_fc1 = wubumm_vk_buf_create(vk, (size_t)2 * FD * H, 0);
    i8_fc2 = wubumm_vk_buf_create(vk, (size_t)FD * H, 0);
    h3_phase("  G: per-block weight buffers");
    sc_qkv = wubumm_vk_buf_create(vk, (size_t)3 * IH * sizeof(float), 0);
    sc_out = wubumm_vk_buf_create(vk, (size_t)H * sizeof(float), 0);
    sc_fc1 = wubumm_vk_buf_create(vk, (size_t)2 * FD * sizeof(float), 0);
    sc_fc2 = wubumm_vk_buf_create(vk, (size_t)H * sizeof(float), 0);
    /* Canonical handles + parity-1 copies: the worker writes N+1's scales/norms into its own slot
     * while block N's compute reads slot N&1. Without these the scales are a shared-buffer race. */
    c_norm1_w = norm1_w; c_norm2_w = norm2_w;
    c_sc_qkv = sc_qkv; c_sc_out = sc_out; c_sc_fc1 = sc_fc1; c_sc_fc2 = sc_fc2;
    c_norm1_w_p1 = wubumm_vk_buf_create(vk, (size_t)H * sizeof(float), 0);
    c_norm2_w_p1 = wubumm_vk_buf_create(vk, (size_t)H * sizeof(float), 0);
    c_sc_qkv_p1  = wubumm_vk_buf_create(vk, (size_t)3 * IH * sizeof(float), 0);
    c_sc_out_p1  = wubumm_vk_buf_create(vk, (size_t)H * sizeof(float), 0);
    c_sc_fc1_p1  = wubumm_vk_buf_create(vk, (size_t)2 * FD * sizeof(float), 0);
    c_sc_fc2_p1  = wubumm_vk_buf_create(vk, (size_t)H * sizeof(float), 0);
    /* W4A8 tier: int4 halves the weight bytes and the [N, K/64] scale tables add 6.2%, so all four
     * buffers together are ~130 MB where the pinned F32 tier is 1.54 GB per block. */
    if (getenv("H3_GEMM_I4G") && getenv("H3_RESIDENT")) {
        fprintf(stderr, "H3_GEMM_I4G: ignored - the W4A8 buffers are shared slots, which cannot coexist\n"
                        "             with pinned per-block weights (H3_RESIDENT). Unset H3_RESIDENT.\n");
    } else if (getenv("H3_GEMM_I4G")) {
        /* TWO slots, one per block parity - same reason res_i8_* is pinned per block: the prefetch
         * thread prepares block N+1 while the main thread still reads block N's weights. With one
         * shared slot the next block's repack lands in the middle of the current block's GEMMs; that
         * measured cos 0.6417 against the v6 reference, which is the signature of reading someone
         * else's weights, not of quantisation error. Two slots cost ~130 MB and remove the race. */
        i4_fc1  = wubumm_vk_buf_create(vk, (size_t)2 * FD * (size_t)H, 0);
        scg_fc1 = wubumm_vk_buf_create(vk, (size_t)2 * (size_t)(2 * FD) * (size_t)(H / h3_i4g_group()) * sizeof(float), 0);
        i4_fc2  = wubumm_vk_buf_create(vk, (size_t)2 * (size_t)FD * (size_t)H / 2u, 0);
        scg_fc2 = wubumm_vk_buf_create(vk, (size_t)2 * (size_t)H * (size_t)(FD / h3_i4g_group()) * sizeof(float), 0);
        if (!i4_fc1 || !scg_fc1 || !i4_fc2 || !scg_fc2) {
            fprintf(stderr, "H3_GEMM_I4G: buffer alloc failed - staying on the int8/f16 path\n");
            i4_fc1 = NULL; scg_fc1 = NULL; i4_fc2 = NULL; scg_fc2 = NULL;
        } else {
            sh_i4_fc1 = i4_fc1; sh_scg_fc1 = scg_fc1; sh_i4_fc2 = i4_fc2; sh_scg_fc2 = scg_fc2;
            fprintf(stderr, "H3_GEMM_I4G: W4A8 buffers ON (%.0f MB weights + %.0f MB group scales)\n",
                    (double)((long long)FD * H + ((long long)FD * H) / 2) / 1048576.0,
                    (double)((2LL * FD * (H / h3_i4g_group()) + (long long)H * (FD / h3_i4g_group())) * 4) / 1048576.0);
        }
    }
    /* Remember the shared slots: prepare_block_weights() repoints these for resident blocks. */
    sh_i8_qkv = i8_qkv; sh_sc_qkv = sc_qkv; sh_i8_out = i8_out; sh_sc_out = sc_out;
    sh_i8_fc1 = i8_fc1; sh_sc_fc1 = sc_fc1; sh_i8_fc2 = i8_fc2; sh_sc_fc2 = sc_fc2;
    sh_bq = bq; sh_bk = bk; sh_bv = bv; sh_bo = bo; sh_bfg = bfg; sh_bf1 = bf1; sh_bf2 = bf2;
    sh_scratch_f16 = scratch_f16; sh_gpu_qkw = gpu_qkw; sh_norm1_w = norm1_w; sh_norm2_w = norm2_w;
    sh_fg16 = fg16; sh_f1_16 = f1_16; sh_f2_16 = f2_16;

    /* H3_RESIDENT=N: pre-allocate the resident INT8 slots for blocks [0,N). Allocation up front
     * means the first step does not pay a vkCreateBuffer stall mid-block. */
    {
        const char *rs = getenv("H3_RESIDENT");
        h3_resident_n = rs ? atoi(rs) : 0;
        if (h3_resident_n < 0) h3_resident_n = 0;
        if (h3_resident_n > H3_RES_MAX) {
            fprintf(stderr, "H3_RESIDENT=%d exceeds compiled cap %d; refusing rather than clamping.\n",
                    h3_resident_n, H3_RES_MAX);
            return 1;
        }
        if (h3_resident_n > LAYERS) h3_resident_n = LAYERS;
        if (h3_resident_n > 0) {
            size_t res_bytes = 0;
            double res_f32_bytes = 0.0;
            for (int i = 0; i < h3_resident_n; i++) {
                /* Only the F16 tier is pinned; see prepare_block_weights() for why the INT8 source
                 * is not (it is read once per block and never again). */
                res_state[i] = 0;
                res_i8_qkv[i] = wubumm_vk_buf_create(vk, (size_t)3 * IH * H, 0);
                res_sc_qkv[i] = wubumm_vk_buf_create(vk, (size_t)3 * IH * sizeof(float), 0);
                res_i8_out[i] = wubumm_vk_buf_create(vk, (size_t)IH * H, 0);
                res_sc_out[i] = wubumm_vk_buf_create(vk, (size_t)H * sizeof(float), 0);
                res_i8_fc1[i] = wubumm_vk_buf_create(vk, (size_t)2 * FD * H, 0);
                res_sc_fc1[i] = wubumm_vk_buf_create(vk, (size_t)2 * FD * sizeof(float), 0);
                res_i8_fc2[i] = wubumm_vk_buf_create(vk, (size_t)FD * H, 0);
                res_sc_fc2[i] = wubumm_vk_buf_create(vk, (size_t)H * sizeof(float), 0);
                if (!res_i8_qkv[i] || !res_sc_qkv[i] || !res_i8_out[i] || !res_sc_out[i] ||
                    !res_i8_fc1[i] || !res_sc_fc1[i] || !res_i8_fc2[i] || !res_sc_fc2[i]) {
                    fprintf(stderr, "H3_RESIDENT=%d: VRAM allocation failed at block %d. "
                                    "Lower H3_RESIDENT; do not assume the allocation succeeded.\n",
                            h3_resident_n, i);
                    return 1;
                }
                res_bytes += (size_t)3*IH*H + (size_t)IH*H + (size_t)2*FD*H + (size_t)FD*H;
                /* The tier the GEMM reads: 7 FLOATS per weight element, not halves. The GEMM
                 * (gemm_tiled, shader 33) binds StructuredBuffer<float> B, and widen_f16 writes
                 * f32 here, so sizeof(uint16_t) under-allocated this tier by 2x as well -- and
                 * because these are the buffers that actually get pinned, an H3_RESIDENT run
                 * corrupted exactly the blocks it cached. Sized as the consumer reads them. */
                res_f32[i][0] = wubumm_vk_buf_create(vk, (size_t)IH * H * sizeof(float), 0);
                res_f32[i][1] = wubumm_vk_buf_create(vk, (size_t)IH * H * sizeof(float), 0);
                res_f32[i][2] = wubumm_vk_buf_create(vk, (size_t)IH * H * sizeof(float), 0);
                res_f32[i][3] = wubumm_vk_buf_create(vk, (size_t)H * IH * sizeof(float), 0);
                res_f32[i][4] = wubumm_vk_buf_create(vk, (size_t)FD * H * sizeof(float), 0);
                res_f32[i][5] = wubumm_vk_buf_create(vk, (size_t)FD * H * sizeof(float), 0);
                res_f32[i][6] = wubumm_vk_buf_create(vk, (size_t)H * FD * sizeof(float), 0);
                for (int q = 0; q < 7; q++) {
                    if (!res_f32[i][q]) {
                        fprintf(stderr, "H3_RESIDENT=%d: F32 tier allocation failed at block %d slot %d. "
                                        "Each block needs ~1.5 GB; lower H3_RESIDENT.\n", h3_resident_n, i, q);
                        return 1;
                    }
                }
                res_f32_bytes += (double)((size_t)3*IH*H + (size_t)IH*H + (size_t)2*FD*H + (size_t)FD*H)
                                 * sizeof(float);
            }
            fprintf(stderr, "H3_RESIDENT=%d: %.2f GB of INT8 weights pinned in VRAM "
                            "(f16 expansion stays shared, dequant reruns per step)\n",
                    h3_resident_n, (double)res_bytes / (1024.0 * 1024.0 * 1024.0));
        }
    }

    /* ===== Compute sigmas for flow matching (shift=12) ===== */
    const int *t_ptr = timesteps_4;
    int t_count = num_steps;
    float *sigmas = malloc((size_t)(t_count + 1) * sizeof(float));
    /* Sigma grid, in three modes.
     *
     * simple (default) -- ComfyUI's basic_scheduler + SigmaShift, which is what
     *   the released H3 workflows run: sigma_k = warp_t(k/N), warp_t(x) =
     *   shift*x/(1+(shift-1)*x), shift = 12. Verified against ComfyUI:
     *   sigma(timestep) = time_snr_shift(shift, timestep/multiplier) and
     *   simple_scheduler indexes that table down from 1.0, so a 10-step grid
     *   ends 1.0 .. 0.5714 .. 0 (warp_t(0.1) = 0.5714 exactly).
     * lowbias -- the same shift applied to 1 - t instead, so the fine steps sit
     *   at low sigma (warp_t(0.9) = 0.9877 -> sigma 0.0123). An experiment, not
     *   the reference grid.
     * pi -- LakonLab's pi-Flow scheduler for the pi-H3 adapters:
     *   raw_t = linspace(max_raw_t, (max-min)*fss/(N-1+fss)+min, N),
     *   sigma = warp_t(raw_t), then 0. max_raw_t is 0.93 for 2 steps,
     *   0.96 for 4 steps, fss = 0.6 (ComfyUI-piFlow get_piflow_schedule).
     */
    const char *sched_env = getenv("H3_SCHED");
    /* Default is the pi-Flow grid, because the delivery path ships the pi-H3 adapters and their
     * 2-step distillation was trained on THAT grid. The old "simple" default gives
     * 1.0 -> 0.9231 -> 0 for 2 steps; the reference scheduler (ComfyUI-piFlow) gives
     * 0.99377 -> 0.86534 -> 0, which puts 13.5% of the sigma budget in the first step instead of
     * 7.7%. Running a distilled adapter on the wrong grid costs image quality for free.
     * H3_SCHED=simple restores the old behaviour. */
    int sched_mode = 3;
    if (sched_env && !strcmp(sched_env, "sigma")) sched_mode = 1;      /* the pre-2026-11-24 grid */
    else if (sched_env && !strcmp(sched_env, "simple")) sched_mode = 1; /* documented above; the old default */
    else if (sched_env && !strcmp(sched_env, "lowbias")) sched_mode = 2;
    else if (sched_env && !strcmp(sched_env, "pi")) sched_mode = 3;
    else if (sched_env && !strcmp(sched_env, "pi15")) sched_mode = 3;   /* pi-H3 1.5 grid, see below */
    else if (sched_env && *sched_env)
        fprintf(stderr, "H3 WARNING: unknown H3_SCHED='%s' (valid: simple, sigma, lowbias, pi); using pi\n",
                sched_env);
    g_sched_mode = sched_mode;
    if (sched_mode == 3) {
        /* The pi grid is built FOR the distilled adapters. Selecting it with no adapter loaded silently
         * pairs the base model with a grid it was never trained on -- a whole session of step-count
         * comparisons was run that way because nothing said so. Say so.
         *
         * But a checkpoint produced by tools/merge_pih3_lora.py already HAS the adapter baked into the
         * main weights (the v2 merge has 1,253 tensors, 171 dwd_*, and no adapter-named tensor), and
         * this warning fired on those runs too, asserting a degradation that was not happening. State
         * the condition, not a verdict: the code cannot see inside the merge. */
        if (!pi3_adapter)
            fprintf(stderr, "H3 NOTE: pi-Flow sigma grid is active with no external pi-H3 adapter "
                            "(H3_PI3_ADAPTER unset).\n"
                            "  - If this checkpoint came from tools/merge_pih3_lora.py, the adapter is baked into\n"
                            "    the main weights and this is expected; ignore.\n"
                            "  - If it is the un-merged base model, the pairing is mismatched and degrades the\n"
                            "    image: set H3_PI3_ADAPTER, or H3_SCHED=simple.\n");
        /* LakonLab/WanGP pi_h3_sigmas: PI_MAX_RAW_T = {2: 0.93, 4: 0.96}. The 2-step value was
         * hardcoded here, so a 4-step run started from the wrong raw time and silently used a grid
         * the student was never trained on. Step counts with no trained entry are refused rather
         * than guessed. H3_MAX_RAW_T still overrides for experiments. */
        float def_max_raw;
        float def_fss = 0.6f;
        /* pi-H3 1.5's card: "pi-H3 1.5 also uses a simplified sampling schedule,
         * max_raw_t=1.0 and final_step_size_scale=0.5 for both 2 and 4 steps."
         * Running the 1.5 adapter on the 1.0 grid (0.93/0.96, fss 0.6) is the same
         * mistake the 4-step note above records - a student on a grid it was never
         * trained on. H3_SCHED=pi15 or H3_PI15=1 selects it. */
        const int pi15 = (getenv("H3_PI15") && atoi(getenv("H3_PI15")) != 0) ||
                         (sched_env && !strcmp(sched_env, "pi15"));
        if (pi15) {
            def_max_raw = 1.0f;
            def_fss = 0.5f;
            fprintf(stderr, "H3: pi-H3 1.5 grid (max_raw_t=1.0, fss=0.5)\n");
        } else if (t_count == 2) def_max_raw = 0.93f;
        else if (t_count == 4) def_max_raw = 0.96f;
        else if (t_count == 6) def_max_raw = 0.96f;   /* Pika/6-step adapters reuse the 4-step start */
        else {
            fprintf(stderr, "H3: pi schedule has no trained max_raw_t for %d steps "
                            "(trained: 2 -> 0.93, 4 -> 0.96); pass H3_MAX_RAW_T to override\n", t_count);
            def_max_raw = 0.96f;
        }
        float max_raw = getenv("H3_MAX_RAW_T") ? (float)atof(getenv("H3_MAX_RAW_T")) : def_max_raw;
        float min_raw = getenv("H3_MIN_RAW_T") ? (float)atof(getenv("H3_MIN_RAW_T")) : 0.0f;
        float fss = getenv("H3_FINAL_STEP_SCALE") ? (float)atof(getenv("H3_FINAL_STEP_SCALE")) : def_fss;
        float denom = (t_count > 1) ? ((float)t_count - 1.0f + fss) : fss;
        float raw_end = (max_raw - min_raw) * fss / denom + min_raw;
        for (int i = 0; i <= t_count; i++) {
            if (i == t_count) { sigmas[i] = 0.0f; break; }
            float frac = (t_count > 1) ? (float)i / ((float)t_count - 1.0f) : 0.0f;
            float raw_t = max_raw + (raw_end - max_raw) * frac;
            sigmas[i] = h3_shift_video() * raw_t / (1.0f + (h3_shift_video() - 1.0f) * raw_t);
        }
    } else {
        for (int i = 0; i <= t_count; i++) {
            float base = 1.0f - (float)i / (float)t_count;
            if (sched_mode == 2) base = (float)i / (float)t_count;
            float ts = h3_shift_video() * base / (1.0f + (h3_shift_video() - 1.0f) * base);
            sigmas[i] = (sched_mode == 2) ? (1.0f - ts) : ts;
        }
    }
    fprintf(stderr, "H3: shift_video=%.2f shift_audio=%.2f sched_mode=%d\n", h3_shift_video(), h3_shift_audio(), sched_mode);
    fprintf(stderr, "Sigmas: ");
    for (int i = 0; i <= t_count; i++) fprintf(stderr, "%.4f ", sigmas[i]);
    fprintf(stderr, "\n");

    /* Text embeddings will be added inside the step loop */

    /* RES multistep state (optional H3_RES=1); arrays follow patches_cpu row count. */
    int use_res = getenv("H3_RES") ? atoi(getenv("H3_RES")) : 0;
    float *denoised = use_res ? malloc((size_t)NUM_PATCHES * VIDEO_CH * sizeof(float)) : NULL;
    float *old_denoised = use_res ? calloc((size_t)NUM_PATCHES * VIDEO_CH, sizeof(float)) : NULL;

    /* ===== MAIN DENOISING LOOP: outer=steps, inner=blocks ===== */
    h3_phase("setup done (layer weights, adaln table, buffers, uploads)");
    tstamp("post-setup");

    /* H3_ROT_SELFTEST=1: validate the h3_rot_x shader against the CPU butterfly ON REAL DATA,
     * before it is wired into the model path. Takes a slice of gpu_x, rotates a copy on the CPU
     * with the engine's own wubumm_convrot_group256, runs the shader on the same slice, and
     * compares. Prints only; the model output is untouched. */
    tstamp("pre-gemm-bench");
    /* H3_GEMM_BENCH=1: measure the coopmat kernel in ISOLATION across shapes, so its scaling law
     * comes from data instead of from reading the source. Four successive models of this kernel
     * have been wrong this session; this prints TFLOPS and effective GB/s per shape, varying M
     * (which sets the number of workgroups) at fixed N,K and then N,K at fixed M. */
    if (getenv("H3_GEMM_BENCH")) {
        struct { uint32_t M, N, K; } shapes[] = {
            { 896, 7168, 5376 },   /* qkv           */
            { 896, 5376, 7168 },   /* out_proj      */
            { 896, 14336, 5376 },  /* ffn up/gate   */
            { 896, 5376, 14336 },  /* ffn down      */
            { 64,  7168, 5376 },   /* 1 M-tile      */
            { 256, 7168, 5376 },   /* 4 M-tiles     */
            { 512, 7168, 5376 },   /* 8 M-tiles     */
        };
        for (unsigned si = 0; si < sizeof(shapes)/sizeof(shapes[0]); si++) {
            uint32_t M = shapes[si].M, N = shapes[si].N, K = shapes[si].K;
            wubumm_vk_buf_t *ba = wubumm_vk_buf_create(vk, (size_t)M * K * sizeof(uint16_t), 0);
            wubumm_vk_buf_t *bw2 = wubumm_vk_buf_create(vk, (size_t)N * K * sizeof(uint16_t), 0);
            wubumm_vk_buf_t *bc = wubumm_vk_buf_create(vk, (size_t)M * N * sizeof(float), 0);
            if (!ba || !bw2 || !bc) { fprintf(stderr, "GEMM_BENCH: alloc failed\n"); break; }
            /* Populate the operands. Fresh device buffers read back as ZERO, so a numeric A/B on
             * them compares 0 against 0 and "passes" - which is exactly what the first version of
             * this check did. Deterministic pseudo-random halves in [-1,1) make the comparison (and
             * the timings) represent real data. */
            {
                size_t an = (size_t)M * K, wn = (size_t)N * K;
                uint16_t *ha = (uint16_t *)malloc(an * sizeof(uint16_t));
                uint16_t *hw = (uint16_t *)malloc(wn * sizeof(uint16_t));
                if (!ha || !hw) { fprintf(stderr, "GEMM_BENCH: host alloc failed\n"); break; }
                for (size_t i = 0; i < an; i++) {
                    uint32_t r = (uint32_t)((i * 2654435761u) >> 8);
                    ha[i] = f2h((float)((int32_t)(r & 0xFFFFu) - 32768) / 32768.0f);
                }
                for (size_t i = 0; i < wn; i++) {
                    uint32_t r = (uint32_t)((i * 40503u + 12345u) >> 7);
                    hw[i] = f2h((float)((int32_t)(r & 0xFFFFu) - 32768) / 32768.0f);
                }
                wubumm_vk_buf_upload(vk, ba, ha, an * sizeof(uint16_t));
                wubumm_vk_buf_upload(vk, bw2, hw, wn * sizeof(uint16_t));
                free(ha); free(hw);
            }
            /* Warm the shape first: the very first cooperative-matrix dispatch in a process pays a
             * large one-time cost (the first shape read 61 ms against 10.4 ms in-engine, which is
             * pipeline/cache warm-up, not the kernel). Time the second call only. */
            int rr = 0;
            double dt = 0.0;
            for (int rep = 0; rep < 2; rep++) {
                double t0 = h3_now_s();
                rr = wubumm_vk_gemm_coopmat_v6(vk, bc, ba, bw2, M, N, K);
                wubumm_vk_wait(vk);
                dt = h3_now_s() - t0;
            }
            /* traffic: A read once per N/64 workgroup column, W once per M/64 row block */
            double gb = ((double)(M/64)*(N/64)*2.0*(64.0*K)*2.0) / 1e9;
            double gf = 2.0*M*N*K/1e9;
            fprintf(stderr, "GEMM_BENCH M=%u N=%u K=%u rc=%d %.2f ms  %.2f TFLOPS  %.0f GB/s eff\n",
                    M, N, K, rr, dt*1000.0, gf/dt/1000.0, gb/dt);
            /* H3_GEMM_CHECK=1: run the SAME buffers through v6 and v9 and compare the results.
             * Without this the bench measures throughput and never correctness, so a kernel that
             * computed garbage in 7.46 ms scored a fine 9.26 TFLOPS and was reported as progress.
             * The inputs are whatever the freshly created buffers contain, which is fine for an
             * A/B: both implementations see identical bytes. */
            if (getenv("H3_GEMM_CHECK") && !(M % 128u) && !(N % 64u) && !(K % 32u)) {
                size_t cn = (size_t)M * N;
                float *h6 = (float *)malloc(cn * sizeof(float));
                float *h9 = (float *)malloc(cn * sizeof(float));
                wubumm_vk_gemm_force(1);
                int r6 = wubumm_vk_gemm_coopmat_v6(vk, bc, ba, bw2, M, N, K);
                wubumm_vk_wait(vk);
                wubumm_vk_buf_download(vk, bc, h6, cn * sizeof(float));
                wubumm_vk_gemm_force(2);
                int r9 = wubumm_vk_gemm_coopmat_v6(vk, bc, ba, bw2, M, N, K);
                wubumm_vk_wait(vk);
                wubumm_vk_buf_download(vk, bc, h9, cn * sizeof(float));
                wubumm_vk_gemm_force(0);
                double mx = 0.0, n6 = 0.0, n9 = 0.0, dot = 0.0;
                for (size_t i = 0; i < cn; i++) {
                    double a = h6[i], b = h9[i], d = fabs(a - b);
                    if (d > mx) mx = d;
                    n6 += a * a; n9 += b * b; dot += a * b;
                }
                double cs = (n6 > 0 && n9 > 0) ? dot / (sqrt(n6) * sqrt(n9)) : 0.0;
                fprintf(stderr, "GEMM_CHECK M=%u N=%u K=%u v6rc=%d v9rc=%d max_abs=%.6e cos=%.9f %s\n",
                        M, N, K, r6, r9, mx, cs,
                        (r9 == 0 && mx == 0.0) ? "IDENTICAL" : (cs > 0.999999 ? "close" : "MISMATCH"));
                /* v10 check compares against the SAME v6 reference, so it must run while h6 is
                 * still alive - an earlier revision downloaded into h6 after freeing it. */
                if (!(N % 128u)) {
                    float *h10 = (float *)malloc(cn * sizeof(float));
                    wubumm_vk_gemm_force(3);
                    int r10 = wubumm_vk_gemm_coopmat_v6(vk, bc, ba, bw2, M, N, K);
                    wubumm_vk_wait(vk);
                    wubumm_vk_buf_download(vk, bc, h10, cn * sizeof(float));
                    wubumm_vk_gemm_force(0);
                    double mx10 = 0.0, n10 = 0.0, dt10 = 0.0;
                    for (size_t i = 0; i < cn; i++) {
                        double a = h6[i], b = h10[i];
                        double d = fabs(a - b);
                        if (d > mx10) mx10 = d;
                        n6 += 0.0; n10 += b * b; dt10 += a * b;
                    }
                    fprintf(stderr, "GEMM_CHECK10 M=%u N=%u K=%u v10rc=%d max_abs=%.6e %s\n",
                            M, N, K, r10, mx10, (r10 == 0) ? (mx10 == 0.0 ? "IDENTICAL" : "DIFFERS") : "FAILED");
                    free(h10);
                }
                free(h6); free(h9);
            }
            wubumm_vk_buf_destroy(vk, ba); wubumm_vk_buf_destroy(vk, bw2); wubumm_vk_buf_destroy(vk, bc);
        }
    }

    if (getenv("H3_ROT_SELFTEST")) {
        const int st_rows = 8, st_cols = 1024;          /* 4 column groups per row */
        size_t n_f = (size_t)st_rows * st_cols;
        if ((size_t)st_rows * st_cols * sizeof(float) <= gpu_x->size) {
            float *h = (float *)malloc(n_f * sizeof(float));
            float *ref = (float *)malloc(n_f * sizeof(float));
            uint16_t *got = (uint16_t *)malloc(n_f * sizeof(uint16_t));
            wubumm_vk_buf_t *s_buf = wubumm_vk_buf_create(vk, n_f * sizeof(float), 0);
            wubumm_vk_buf_t *d_buf = wubumm_vk_buf_create(vk, n_f * sizeof(uint16_t), 0);
            wubumm_vk_buf_download(vk, gpu_x, h, n_f * sizeof(float));
            memcpy(ref, h, n_f * sizeof(float));
            for (int r = 0; r < st_rows; r++)
                for (int g = 0; g < st_cols / 256; g++)
                    wubumm_convrot_group256(ref + (size_t)r * st_cols + g * 256);
            wubumm_vk_buf_upload(vk, s_buf, h, n_f * sizeof(float));
            int rr = wubumm_vk_rot_x_f16(vk, s_buf, d_buf, st_rows, st_cols);
            wubumm_vk_buf_download(vk, d_buf, got, n_f * sizeof(uint16_t));
            /* decode f16 -> float */
            double worst = 0.0, worst_rel = 0.0;
            for (size_t i = 0; i < n_f; i++) {
                uint16_t u = got[i];
                int sign = (u >> 15) & 1, exp = (u >> 10) & 0x1F, man = u & 0x3FF;
                double v;
                if (exp == 0) v = (man / 1024.0) * pow(2.0, -14);
                else if (exp == 31) v = man ? NAN : INFINITY;
                else v = (1.0 + man / 1024.0) * pow(2.0, exp - 15);
                if (sign) v = -v;
                double d = fabs(v - ref[i]);
                double rel = d / (fabs(ref[i]) > 1e-6 ? fabs(ref[i]) : 1e-6);
                if (d > worst) worst = d;
                if (rel > worst_rel) worst_rel = rel;
            }
            fprintf(stderr, "ROT_SELFTEST: rc=%d rows=%d cols=%d max_abs=%.3e max_rel=%.3e (f16 eps ~5e-4)\n",
                    rr, st_rows, st_cols, worst, worst_rel);
            fprintf(stderr, "ROT_SELFTEST: %s\n", worst_rel < 5e-3 ? "PASS" : "FAIL");
            free(h); free(ref); free(got);
            wubumm_vk_buf_destroy(vk, s_buf); wubumm_vk_buf_destroy(vk, d_buf);
        }
    }

    /* H3_DEQ_SELFTEST=1: validate dequant_i8_f16 against the CPU formula val*scale, exercising
     * the byte unpacking and sign extension that are the risky parts of that shader. */
    if (getenv("H3_DEQ_SELFTEST")) {
        const uint32_t dq_count = 4096, dq_cols = 512;      /* 8 rows */
        int8_t  *qi = (int8_t *)malloc(dq_count);
        float   *qs = (float *)malloc((dq_count / dq_cols) * sizeof(float));
        float   *qref = (float *)malloc(dq_count * sizeof(float));
        uint16_t *qgot = (uint16_t *)malloc(dq_count * sizeof(uint16_t));
        for (uint32_t i = 0; i < dq_count; i++) qi[i] = (int8_t)((int)((i * 37u) % 256u) - 128);  /* full -128..127 range */
        for (uint32_t r = 0; r < dq_count / dq_cols; r++) qs[r] = 0.01f * (float)(r + 1);
        for (uint32_t i = 0; i < dq_count; i++) qref[i] = (float)qi[i] * qs[i / dq_cols];
        wubumm_vk_buf_t *bi = wubumm_vk_buf_create(vk, dq_count, 0);
        wubumm_vk_buf_t *bs = wubumm_vk_buf_create(vk, (dq_count / dq_cols) * sizeof(float), 0);
        wubumm_vk_buf_t *bo = wubumm_vk_buf_create(vk, dq_count * sizeof(uint16_t), 0);
        wubumm_vk_buf_upload(vk, bi, qi, dq_count);
        wubumm_vk_buf_upload(vk, bs, qs, (dq_count / dq_cols) * sizeof(float));
        int dr = wubumm_vk_dequant_i8_f16(vk, bi, bs, bo, dq_count, dq_cols);
        wubumm_vk_buf_download(vk, bo, qgot, dq_count * sizeof(uint16_t));
        double dw = 0.0, dwr = 0.0; int exact = 0;
        for (uint32_t i = 0; i < dq_count; i++) {
            uint16_t u = qgot[i];
            int sg = (u >> 15) & 1, ex = (u >> 10) & 0x1F, mn = u & 0x3FF;
            double v;
            if (ex == 0) v = (mn / 1024.0) * pow(2.0, -14);
            else v = (1.0 + mn / 1024.0) * pow(2.0, ex - 15);
            if (sg) v = -v;
            double d = fabs(v - qref[i]);
            double rel = d / (fabs(qref[i]) > 1e-9 ? fabs(qref[i]) : 1e-9);
            if (d == 0.0) exact++;
            if (d > dw) dw = d;
            if (rel > dwr) dwr = rel;
        }
        fprintf(stderr, "DEQ_SELFTEST: rc=%d count=%u cols=%u max_abs=%.3e max_rel=%.3e exact=%d/%u\n",
                dr, dq_count, dq_cols, dw, dwr, exact, dq_count);
        fprintf(stderr, "DEQ_SELFTEST: %s\n", dwr < 5e-3 ? "PASS" : "FAIL");
        free(qi); free(qs); free(qref); free(qgot);
        wubumm_vk_buf_destroy(vk, bi); wubumm_vk_buf_destroy(vk, bs); wubumm_vk_buf_destroy(vk, bo);
    }
    /* H3_SETUP_ONLY=1 stops here and prints the phase table.
     *
     * Setup is CPU- and disk-bound (weight mapping, the CPU token refiner, buffer allocation) with
     * only brief device work, so this measures the ~32 s that block timing never accounted for
     * WITHOUT putting a sustained load on the card. Everything after this point - the diffusion
     * loop - is the part that actually keeps the GPU busy. */
    if (getenv("H3_SETUP_ONLY")) {
        h3_phase_dump();
        return 0;
    }

    /* ---- first-frame anchor (the fl2va half the engine did not have) ----
     * H3_ANCHOR=<file>: {int32 n_patches, int32 ch} then n_patches*ch f32 in the engine's own
     * patch layout (patch index 0..n-1 is latent frame 0, channels c*4+dh*2+dw). The values are
     * the VAE-encoded first frame in NORMALISED latent space -- exactly what the sampler works
     * in. The reference re-injects the keyframe latent every step and never denoises it; so does
     * this: the anchor rows are restored at the top of every step, before the patch projection.
     * Without this the engine cannot hold an identity at all, which is why every take it ever
     * produced was a stranger. */
    float *anchor = NULL;
    int anchor_n = 0;
    { const char *apth = getenv("H3_ANCHOR");
      if (apth && *apth) {
          FILE *fa_ = fopen(apth, "rb");
          if (!fa_) { fprintf(stderr, "H3_ANCHOR: cannot open %s\n", apth); return 2; }
          int hdr[2] = {0, 0};
          if (fread(hdr, sizeof(int), 2, fa_) != 2) {
              fprintf(stderr, "H3_ANCHOR: %s is not a header+patches file\n", apth);
              fclose(fa_); return 2;
          }
          const int want_n = (LATENT_H / 2) * (LATENT_W / 2);
          if (hdr[0] != want_n || hdr[1] != VIDEO_CH) {
              fprintf(stderr, "H3_ANCHOR: %s holds %dx%d, this build needs %dx%d "
                              "(latent %dx%d, VIDEO_CH %d)\n",
                      apth, hdr[0], hdr[1], want_n, VIDEO_CH, LATENT_H, LATENT_W, VIDEO_CH);
              fclose(fa_); return 2;
          }
          anchor = malloc((size_t)want_n * VIDEO_CH * sizeof(float));
          if (!anchor || fread(anchor, sizeof(float), (size_t)want_n * VIDEO_CH, fa_)
                          != (size_t)want_n * VIDEO_CH) {
              fprintf(stderr, "H3_ANCHOR: short read from %s\n", apth);
              fclose(fa_); return 2;
          }
          fclose(fa_);
          anchor_n = want_n;
          fprintf(stderr, "ANCHOR: %s -> %d patches x %d ch, frame 0 pinned at every step\n",
                  apth, anchor_n, VIDEO_CH);
      } }

    tstamp("step loop entry");
    h3_lora_open_once();   /* eager: prefetch workers must not race the lazy open */
    int start_step = 0;
    { const char *ss = getenv("H3_DIT_START_STEP"); if (ss) start_step = atoi(ss); }
    if (start_step < 0 || start_step >= t_count) { fprintf(stderr, "FATAL: H3_DIT_START_STEP=%d outside [0,%d)\n", start_step, t_count); return 1; }
    for (int step = start_step; step < t_count; step++) {
        float sigma = sigmas[step];
        float sigma_next = sigmas[step + 1];
        /* AdaLN curve timestep. The reference feeds t = 1 - sigma (sampler_core:
         * video_timestep = 1.0 - sigma_video) and adaln_t_table is [1025, k]
         * sampled on t in [0,1] (adaln_curve.py). The old code indexed a
         * hardcoded 4-entry table by step number — inverted, and out of bounds
         * for any step count > 4. */
        /* REPACK the audio rows: they sit in the residual stream between audio_patch_proj and the
         * audio head, but they were written once before the loop from the initial noise. Their
         * latent is Euler-updated at the end of each step (audio_latents), so without this the model
         * re-reads the *initial* noise on every step after the first. Evidence: audio latent cos
         * 0.9809 after one step, 0.7840 after two, and the step-2 velocity at 0.3736 with rms 47 %
         * too high -- while every piece of arithmetic that produces it (head 1.0, adaLN rows
         * 1.00000000 at row 393, shift-3 schedule) checks out. Video is unaffected because
         * patches_cpu -> gpu_patches is re-uploaded each step. */
        if (audio_rows > 0 && audio_latents && audio_pw && audio_pb && step > 0) {
            float *ae = calloc((size_t)audio_rows * H, sizeof(float));
            for (int r = 0; r < audio_rows; r++)
                for (int c = 0; c < AUDIO_CH; c++) {
                    const float v = audio_latents[(size_t)r * AUDIO_CH + c];
                    for (int i = 0; i < H; i++)
                        ae[(size_t)r * H + i] += v * audio_pw[(size_t)i * AUDIO_CH + c];
                }
            for (int r = 0; r < audio_rows; r++)
                for (int i = 0; i < H; i++) ae[(size_t)r * H + i] += audio_pb[i];
            float *cx2 = malloc(x_bytes);
            wubumm_vk_buf_copy(vk, gpu_x_staging, gpu_x, x_bytes);
            memcpy(cx2, gpu_x_staging->mapped, x_bytes);
            for (int r = 0; r < audio_rows; r++)
                memcpy(cx2 + (size_t)(audio_start + r) * H, ae + (size_t)r * H, H * sizeof(float));
            memcpy(gpu_x_staging->mapped, cx2, x_bytes);
            wubumm_vk_buf_flush(vk, gpu_x_staging);
            wubumm_vk_buf_copy(vk, gpu_x, gpu_x_staging, x_bytes);
            free(cx2); free(ae);
            if (getenv("H3_AUDIO_REPACK_DEBUG"))
                fprintf(stderr, "    AUDIO-REPACK step %d: rows %d..%d re-projected\n",
                        step, audio_start, audio_start + audio_rows - 1);
        }
        float t_norm = 1.0f - sigma;
        if (t_norm < 0.0f) t_norm = 0.0f;
        if (t_norm > 1.0f) t_norm = 1.0f;
        int t_idx = (int)lroundf(t_norm * 1024.0f);
        if (t_idx < 0) t_idx = 0;
        if (t_idx > 1024) t_idx = 1024;
        fprintf(stderr, "\n=== Step %d/%d (sigma=%.4f -> %.4f) ===\n", step+1, t_count, sigma, sigma_next);

        /* Keyframe re-injection: frame 0 is conditioning, not a variable. Restored before the
         * patch projection so every step sees the same clean anchor. */
        if (anchor) {
            memcpy(patches_cpu, anchor, (size_t)anchor_n * VIDEO_CH * sizeof(float));
        }

        /* Re-apply patch projection with updated patches (Euler-updated from previous step) */
        /* Dump the latent as it is about to be uploaded for this step. Because the loop re-uploads at the top of
         * every step, the step-1 entry here IS step 0's Euler output -- so a single dump site answers the whole
         * question: if step 0 uploads rms ~2.09 and step 1 uploads rms ~3, the state is fine and the 965 seen at
         * block 0 of step 1 comes from somewhere after this point (the upload/copy or the anchor re-injection).
         * If step 1 already uploads ~965, the Euler update itself produced it. */
        if (getenv("H3_DUMP_STAGE")) {
            dump_prov("latent_up", patches_cpu, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float), step, 0);
        }
        /* Re-inject the frozen text embeddings at the top of every step.
         *
         * gpu_x is the residual stream: every one of the 50 blocks mutates it in place. The previous
         * comment here ("Text embeddings are preserved in gpu_x") was only true across the patch
         * projection dispatch, not across the transformer -- so from step 1 onward the text rows held
         * block-48 output instead of the text conditioning. Measured directly: block_input text rows
         * rms 2.2283 at step 0 (matches the reference 2.23), then 6930.69 with absmax 107172.52 at
         * step 1, while audio (0.76) and video (2.25) stayed healthy. That is the whole defect: a
         * 3500x blow-up confined to the 17 conditioning rows, which is what turned 768p takes into
         * confetti.
         *
         * text_emb_backup is written once (after any refinement) and never mutated, so it is the
         * correct source of truth to restore from. */
        {
            wubumm_vk_buf_t gx_text = *gpu_x;   /* copy struct: do not disturb the shared handle */
            gx_text.offset = 0;
            wubumm_vk_buf_upload(vk, &gx_text, text_emb_backup,
                                 (size_t)text_len * H * sizeof(float));
        }

        wubumm_vk_buf_upload(vk, gpu_patches, patches_cpu, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
        { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)H, (uint32_t)VIDEO_CH, 0, 0, 0};
        /* Write to gpu_x starting at text_len*H offset to preserve text embeddings */
        {
            wubumm_vk_buf_t gpu_x_video = *gpu_x;  /* copy struct */
            gpu_x_video.offset = (uint32_t)((size_t)video_start * H * sizeof(float));
            wubumm_vk_buf_t *bufs[] = {gpu_patches, gpu_patch_w, &gpu_x_video};
            wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, (H + 63) / 64, (NUM_PATCHES + 63) / 64, 1);
        } }
        /* Add bias on CPU (only to video tokens, offset by text_len) */
        {
            float *cpu_x = malloc(x_bytes);
            wubumm_vk_buf_copy(vk, gpu_x_staging, gpu_x, x_bytes);
            memcpy(cpu_x, gpu_x_staging->mapped, x_bytes);
            for (int i = 0; i < NUM_PATCHES; i++)
                for (int j = 0; j < H; j++)
                    cpu_x[(video_start + i) * H + j] += patch_b[j];
            memcpy(gpu_x_staging->mapped, cpu_x, x_bytes);
            wubumm_vk_buf_flush(vk, gpu_x_staging);
            wubumm_vk_buf_copy(vk, gpu_x, gpu_x_staging, x_bytes);
            free(cpu_x);
        }
        /* Add text embeddings if not already done after patch projection */
        /* Text rows were re-injected from text_emb_backup immediately above. They must be restored
         * at the top of EVERY step, because gpu_x is the residual stream and all 50 blocks mutate it
         * in place -- the previous claim that text "is preserved in gpu_x" held only across the
         * patch-projection dispatch, and cost a 3500x blow-up of the 17 conditioning rows from
         * step 1 (rms 2.2283 -> 6930.69). Reference behaviour: comfy/ldm/minimax/model.py
         * _embed_and_pack() allocates a fresh packed tensor per forward and re-assigns text rows
         * from text_states every call. */

        /* Compute time embedding */
        {
            float *dbg_x = malloc(x_bytes);
            wubumm_vk_buf_download(vk, gpu_x, dbg_x, x_bytes);
            int nan_cnt = 0;
            for (int i = 0; i < NUM_PATCHES * H; i++)
                if (isnan(dbg_x[i]) || isinf(dbg_x[i])) nan_cnt++;
            if (nan_cnt > 0)
                fprintf(stderr, "    INPUT NaN: %d in gpu_x at start of step %d\n", nan_cnt, step+1);
            free(dbg_x);
        }

        /* Time embedding: the pruned curve-table checkpoint stores the already
         * SiLU-activated curve in adaln_t_table [1025, k]; the reference passes
         * apply_silu=False in that case (runtime/dit/_impl.py, adaln_curve.py),
         * so do NOT apply SiLU again here. */
        /* Curve lookup is LINEARLY INTERPOLATED, not rounded to the nearest row. Reference contract:
         * interpolate_curve_table() in runtime/adaln_curve.py -- pos = t*(grid-1), lower =
         * floor(pos).clamp(max:grid-2), then lerp(table[lower], table[lower+1], pos-lower).
         * Rounding to the nearest row quantises every modulation coefficient by up to half a grid
         * step, which is a systematic bias on all six AdaLN outputs of all 50 blocks. */
        float emb[TE];
        {
            float pos = t_norm * 1024.0f;
            if (pos < 0.0f) pos = 0.0f;
            int lo = (int)floorf(pos);
            if (lo > 1023) lo = 1023;
            if (lo < 0) lo = 0;
            float w = pos - (float)lo;
            if (w < 0.0f) w = 0.0f;
            if (w > 1.0f) w = 1.0f;
            const float *r0 = adaln_table + (size_t)lo * TE;
            const float *r1 = r0 + TE;
            for (int i = 0; i < TE; i++)
                emb[i] = r0[i] + (r1[i] - r0[i]) * w;
        }

        /* Audio rows run on their own schedule (comfy/ldm/minimax/model.py:
         * time_shift_sigma(sigma, from_shift=12, to_shift=3)); their AdaLN rows
         * must use t_audio = 1 - sigma_audio, not the video timestep. */
        float emb_a[TE];
        {
            float sv_a = h3_shift_video(), sav_a = h3_shift_audio();
            float base_a = sigma / (sv_a + sigma * (1.0f - sv_a));
            float sa = sav_a * base_a / (1.0f + (sav_a - 1.0f) * base_a);
            float ta = 1.0f - sa;
            if (ta < 0.0f) ta = 0.0f;
            if (ta > 1.0f) ta = 1.0f;
            /* Same linear interpolation as the video curve above (adaln_curve.py). */
            float pos_a = ta * 1024.0f;
            if (pos_a < 0.0f) pos_a = 0.0f;
            int ia = (int)floorf(pos_a);
            if (ia > 1023) ia = 1023;
            if (ia < 0) ia = 0;
            float wa = pos_a - (float)ia;
            if (wa < 0.0f) wa = 0.0f;
            if (wa > 1.0f) wa = 1.0f;
            {
                const float *r0 = adaln_table + (size_t)ia * TE;
                const float *r1 = r0 + TE;
                for (int i = 0; i < TE; i++)
                    emb_a[i] = r0[i] + (r1[i] - r0[i]) * wa;
            }
            if (getenv("H3_DEBUG_ADA")) 
                fprintf(stderr, "    adaL: sigma=%.4f t_video=%.4f t_audio=%.4f (row %d)\n",
                        sigma, (double)t_idx / 1024.0, (double)ta, ia);
        }
        wubumm_vk_buf_upload(vk, gpu_temb, emb, TE * sizeof(float));
        /* H3_DUMP_TEMB=1: dump the REAL time embedding so the torch block reference can be run on
         * the engine's actual inputs rather than a synthetic temb. AdaLN modulation could not be
         * verified externally without this (L210 remaining items: RoPE, AdaLN, real temb). */
        if (getenv("H3_DUMP_TEMB")) {
            char fn[128]; snprintf(fn, sizeof(fn), "build/temb_real.bin");
            FILE *ft = fopen(fn, "wb");
            if (ft) { size_t wr = fwrite(emb, sizeof(float), TE, ft); fclose(ft);
                      fprintf(stderr, "DUMP temb_real %zu floats -> %s\n", wr, fn); }
        }

        /* ===== Inner loop: over blocks (50) ===== */
        /* Two-pass split: readback after CHECKPOINT_BLOCK avoids Turing L2 cache issue.
         * H3_DROP_BLOCKS is a comma-separated list of PHYSICAL block indices to
         * skip (H3-Tiny reference plan: 6,7,8,9,10,11,13,15). Logical block
         * indices map through phys[] so the loop count stays contiguous. */
        int block_split = BLOCKS_PER_PASS;
        /* H3_BPP overrides the split so it can be BISECTED rather than assumed. The comment on
         * BLOCKS_PER_PASS says 10 passes exist "to avoid readback NaN" -- if that NaN was really the
         * truncated checkpoint or the dtype misread (both since fixed), this split is pure weight
         * traffic, up to 5x per step. Gate: same seed, cos >= 0.999 and max|d| = 0 vs bench_f16.bin. */
        if (getenv("H3_BPP")) {
            long bpp = strtol(getenv("H3_BPP"), NULL, 10);
            if (bpp > 0 && bpp <= 50) {
                block_split = (int)bpp;
                fprintf(stderr, "BPP: blocks-per-pass %d (from env)\n", block_split);
            }
        }
        int *drop = calloc(LAYERS, sizeof(int));
        int *phys = malloc(LAYERS * sizeof(int));
        if (!drop || !phys) { fprintf(stderr, "FATAL: block map alloc (%d layers)\n", LAYERS); return 1; }
        const char *drop_spec = getenv("H3_DROP_BLOCKS");
        int n_phys = h3_build_block_map(drop_spec, LAYERS, LAYERS, drop, phys);
        int n_layers = n_phys;
        int start_bl = 0;
        { const char *env_nb = getenv("H3_NBLOCKS");
          if (env_nb && atoi(env_nb) > 0 && atoi(env_nb) < n_layers) n_layers = atoi(env_nb); }
        { const char *env_sb = getenv("H3_START_BLOCK"); if (env_sb) start_bl = atoi(env_sb); }
        if (start_bl > 0) n_layers = start_bl + n_layers;
        if (n_layers > n_phys) n_layers = n_phys;
        fprintf(stderr, "Using logical blocks: %d..%d (%d of %d physical)\n",
                start_bl, n_layers - 1, n_layers, n_phys);
        if (drop[0] || drop[LAYERS-1]) {
            fprintf(stderr, "WARNING: H3-Tiny plan must never drop block 0 or the final block\n");
        }
        HANDLE hPrefetch = NULL;
        BlockWeights prefetch_bw;
        int prefetch_bi = -1;
        int n_passes = ((n_layers - start_bl) + block_split - 1) / block_split;
        for (int pass = 0; pass < n_passes; pass++) {
            int bl_start = start_bl + pass * block_split;
            int bl_end = start_bl + (pass + 1) * block_split;
            if (bl_end > n_layers) bl_end = n_layers;
            fprintf(stderr, "  === Pass %d: logical blocks %d-%d ===\n", pass+1, bl_start+1, bl_end);
            for (int bl_logical = bl_start; bl_logical < bl_end; bl_logical++) {
               tstamp("blk gap");
            phase_mark("weights");
            int bl = phys[bl_logical];
            /* Where does the mystery 9 s go? Split it: this stamp is the first statement of the
             * iteration, so (head - previous tail) is pure inter-iteration time and (t_load0 - head)
             * is the loop head's own work. */
            { double t_head = h3_now_s();
              if (getenv("H3_TIMING") && g_t_tail > 0.0)
                  fprintf(stderr, "    HEAD block %d iter_gap=%.2fms head_to_load=%.2fms\n",
                          bl_logical + 1, (t_head - g_t_tail) * 1000.0,
                          (h3_now_s() - t_head) * 1000.0); }
            /* S1.5 overlap probe (docs/H3_TIME_PATH_PLAN.md): fire once, mid-run, while the
             * compute queue is genuinely busy. If the copy lands in ~64 ms the copy engine
             * runs beside the SMs and the double-buffered trade plan is viable. */
            { static int probe_done = 0;
              if (!probe_done && getenv("H3_PROBE_OVERLAP") && bl_logical == start_bl + 5) {
                  probe_done = 1;
                  wubumm_vk_probe_copy_async(vk, (size_t)768 << 20);
              } }
            /* OPT-IN. This dump downloads GPU buffers to the host and syncs on the first block, and
             * measured 1.3 s of pure wall time per run (10,347/10,371 ms with it off vs
             * 11,783/11,603 with it on, identical latent). Diagnostics that cost more than the thing
             * they diagnose must be asked for: H3_DEBUG=1. */
            int do_debug = (bl_logical == start_bl) && getenv("H3_DEBUG");
            fprintf(stderr, "    logical %d -> physical %d\n", bl_logical + 1, bl + 1);
                if (do_debug) {
                    float *xin = malloc(x_bytes);
                    wubumm_vk_buf_download(vk, gpu_x, xin, x_bytes);
                    { double acc = 0; float amx = 0;
                      for (size_t ii = 0; ii < (size_t)text_len * H; ii++) { acc += (double)xin[ii]*xin[ii]; if (fabsf(xin[ii])>amx) amx=xin[ii]; }
                      fprintf(stderr, "BLOCK0 INPUT: text rows rms=%.4f absmax=%.2f (text_len=%d video_start=%d total=%d)\n",
                              sqrt(acc/((double)text_len*H)), amx, text_len, video_start, total_tokens); }
                    if (bl_logical == 0 && (step == 0 || getenv("H3_DUMP_STAGE"))) {
                        /* Dumped for EVERY step, not just step 0. The original step == 0 gate hid exactly the
                         * thing that mattered: step 0 enters block 0 at rms 2.09 and step 1's residual explodes to
                         * 965, but we never observed what step 1 actually fed in. If this reads ~2.1 at step 1 too,
                         * the corruption is inside the block; if it reads ~336 or worse, gpu_x was only partially
                         * overwritten from the fresh latent and stale residuals leaked into the stream. */
                        dump_prov("block_input", xin, x_bytes, step, bl_logical);
                    }
                    free(xin);
                }
                { const char *db = getenv("H3_DUMP_BLOCKS");
                  if (db && bl_logical > 0) {
                      char list[128]; snprintf(list, sizeof(list), ",%s,", db);
                      char tok[16]; snprintf(tok, sizeof(tok), ",%d,", bl_logical);
                      if (strstr(list, tok)) {
                          float *xin2 = malloc(x_bytes);
                          wubumm_vk_buf_download(vk, gpu_x, xin2, x_bytes);
                          char fn[128]; snprintf(fn, sizeof(fn), "build/c_bin_blk%02d.bin", bl_logical);
                          FILE *f2 = fopen(fn, "wb"); fwrite(xin2, 1, x_bytes, f2); fclose(f2);
                          fprintf(stderr, "DUMP block %d input -> ", bl_logical); fputs(fn, stderr); fputc(10, stderr);
                          free(xin2);
                      }
                  } }
            if (bl < start_bl) continue;
            fprintf(stderr, "  Block %d/%d: loading...\n", bl+1, LAYERS);
            double t_load0 = h3_now_s();
            /* Reset the per-dispatch host timers so the block printout attributes the gap between
             * the compute bracket (180 ms) and device time (96.5 ms): descriptor setup, recording,
             * submit, fence wait, cleanup. Each dispatch does ALL FIVE, 26 times per block. */
            { extern void wubumm_vk_dp_reset(void); wubumm_vk_dp_reset(); }
            /* Inter-block gap: the loop measures 353 ms/block but load+upload and compute only
             * account for 272 of it. Whatever runs between the previous block's compute finishing
             * and this block's load starting is invisible to both timers, so time it explicitly. */
            if (getenv("H3_TIMING") && g_t_prev_done > 0.0)
                fprintf(stderr, "    GAP block %d prev_done_to_load=%.2fms\n",
                        bl + 1, (t_load0 - g_t_prev_done) * 1000.0);

            /* Load block weights (one block ahead, overlapped with compute) */
            BlockWeights bw;
            int pf_did_upload = 0;
            if (hPrefetch && prefetch_bi == bl) {
                fprintf(stderr, "PREFETCH consume block %d\n", bl+1);
                WaitForSingleObject(hPrefetch, INFINITE);
                CloseHandle(hPrefetch); hPrefetch = NULL;
                bw = prefetch_bw;
                pf_did_upload = 0;   /* worker off: CPU-bound, overlap is a net loss (see comment above) */
            } else if (h3vk2_blockw_load(gw, st, bl, &g_dims, gpu_dequant, gpu_widen, &bw) < 0) {
                fprintf(stderr, "  ERROR: failed to load block %d\n", bl);
                break;
            }

            double t_read_done = h3_now_s();
            fprintf(stderr, "LOADSPLIT block %d read=%.1fms\n", bl+1, (t_read_done-t_load0)*1000.0);
            /* Upload block weights: INT8 + GPU dequant, or legacy FP32 */
            if (getenv("H3_DUMP_RT") && bl <= 6)
                fprintf(stderr, "BLK bl=%d parity=%d ready=%d mode=%d\n", bl, bl & 1,
                        wubumm_vk_r2x_stage_ready(bl & 1), r2x_on ? 2 : 0);
            if (r2x_on && wubumm_vk_r2x_stage_ready(bl & 1) &&
                !(pass == 0 && bl_logical == start_bl)) {
                /* The prefetch thread staged this block under the previous block's compute;
                 * replay records the DMA only, so no mmap->staging memcpy happens here. */
                wubumm_vk_r2x_mode = 2;
                wubumm_vk_r2x_set_parity(bl & 1);
                /* Single source of truth: take the slot the write side actually filled for this
                 * parity, instead of deriving a second opinion from this thread's block index. */
                g_par_slot = g_hive ? wubumm_vk_r2x_get_slot(bl & 1) : 0;
                if (getenv("H3_DUMP_RT"))
                    fprintf(stderr, "RP bl=%d parity=%d slot=%d staged_slot=%d\n", bl, bl & 1,
                            g_par_slot, wubumm_vk_r2x_get_slot(bl & 1));
                prepare_block_weights(vk, st, &bw, bl, phys, h3_f16);
                wubumm_vk_r2x_mode = 0;
            } else {
                g_par_slot = g_hive ? wubu_hive_slot_for(g_hive, (unsigned long long)bl) : 0;
                if (!pf_did_upload) prepare_block_weights(vk, st, &bw, bl, phys, h3_f16);
                else h3_bind_block_tls(bl);   /* worker uploaded it; still bind OUR pointers */
            }
            double t_upload_done = h3_now_s();
            /* Prefetch across pass boundaries too (bl_logical+1 may equal bl_end):
             * without this, every pass's first block has no staged plan and falls back. */
            if (use_prefetch && bl_logical + 1 < n_layers && !hPrefetch) {
                PrefetchCtx *pc = (PrefetchCtx *)malloc(sizeof(*pc));
                pc->st = st; pc->bi = phys[bl_logical + 1]; pc->bw = &prefetch_bw; pc->blg = bl_logical + 1;
                pc->vk = vk; pc->phys = phys; pc->h3_f16 = h3_f16; pc->r2x = r2x_on;
                prefetch_bi = pc->bi;
                fprintf(stderr, "PREFETCH start physical %d\n", pc->bi + 1);
                hPrefetch = CreateThread(NULL, 0, prefetch_thread, pc, 0, NULL);
                if (!hPrefetch) { fprintf(stderr, "PREFETCH: CreateThread failed\n"); free(pc); }
            }
            double t_compute0 = t_upload_done;
            /* BLOCK BATCHING. Measured before this change: 31 dispatches per block, each with its
             * own vkAllocateDescriptorSets + vkCreateFence + vkQueueSubmit + vkWaitForFences, and
             * DP accounting showed wait=285 ms/block while the kernels themselves totalled far
             * less - the GPU drained after every kernel by construction. Recording the whole block
             * into one command buffer turns 31 submits into one. Readbacks and queue waits flush an
             * open session implicitly (vk_rec_flush_if_open), so debug paths stay correct.
             * H3_NO_BLOCK_BATCH=1 restores one-submit-per-dispatch for A/B. */
            /* OPT-IN ONLY (H3_BLOCK_BATCH=1). Measured 2026-12-02: batching the block changed the
             * latent md5 a8e6515d.. -> ce11a6aa.. for ZERO speedup (23,883 ms vs 23,074 ms), which
             * reproduces the race already documented in wubumm_vk_batch_add ("stable maxdiff 57 vs
             * 6e-5 per dispatch"). A default that silently changes output bytes is not acceptable,
             * so the per-dispatch path stays the shipped path until the batch barrier problem is
             * actually solved. */
            if (getenv("H3_BLOCK_BATCH")) wubumm_vk_record_begin(vk);

            /* Compute AdaLN params: params[i] = adaln_b[i] + sum_k adaln_w[i*TE+k]*emb[k] */
            float *params = malloc((ADALN_SZ + (g_ref_rows_on ? 6 * H : 0)) * sizeof(float));
            float *params_a = NULL;   /* audio-modality rows use the audio timestep */
            for (int i = 0; i < ADALN_SZ; i++) {
                float sum = bw.adaln_b[i];
                for (int k = 0; k < TE; k++)
                    sum += bw.adaln_w[i * TE + k] * emb[k];
                params[i] = sum;
            }
            if (audio_rows > 0) {
                params_a = malloc(ADALN_SZ * sizeof(float));
                for (int i = 0; i < ADALN_SZ; i++) {
                    float sum = bw.adaln_b[i];
                    for (int k = 0; k < TE; k++)
                        sum += bw.adaln_w[i * TE + k] * emb_a[k];
                    params_a[i] = sum;
                }
                /* Audio rows select modality tag 2; every broadcast site reads
                 * params[go*6*H + ...], so fold the audio-timestep parameters
                 * into the tag-2 block instead of touching six loops. */
                memcpy(params + 2 * 6 * H, params_a + 2 * 6 * H, 6 * H * sizeof(float));
                free(params_a);
                params_a = NULL;
            }
            if (g_ref_rows_on) {
                /* Reference rows: tag-3 params = tag-0 block at t_ref = max(t_v, 0.999)
                 * (comfy seg_t: ref_img -> max(t_v, VISUAL_COND_TIMESTEP)). Same adaln
                 * linear, evaluated at the ref timestep embedding. */
                float emb_r[TE];
                {
                    float tr = t_norm > 0.999f ? t_norm : 0.999f;
                    float pos_r = tr * 1024.0f;
                    int ir = (int)floorf(pos_r);
                    if (ir > 1023) ir = 1023;
                    if (ir < 0) ir = 0;
                    float wr = pos_r - (float)ir;
                    if (wr > 1.0f) wr = 1.0f;
                    const float *r0 = adaln_table + (size_t)ir * TE;
                    const float *r1 = r0 + TE;
                    for (int i = 0; i < TE; i++) emb_r[i] = r0[i] + (r1[i] - r0[i]) * wr;
                }
                float *params_r = malloc(ADALN_SZ * sizeof(float));
                for (int i = 0; i < ADALN_SZ; i++) {
                    float sum = bw.adaln_b[i];
                    for (int k = 0; k < TE; k++)
                        sum += bw.adaln_w[i * TE + k] * emb_r[k];
                    params_r[i] = sum;
                }
                memcpy(params + 3 * 6 * H, params_r, 6 * H * sizeof(float));
                free(params_r);
            }
            /* Debug: check AdaLN params */
            if (do_debug) {
                FILE *fp = fopen("build/c_block_params.bin", "wb");
                fwrite(params, sizeof(float), ADALN_SZ, fp);
                fclose(fp);
            }
            {
                fprintf(stderr, "    AdaLN params: params[0]=%.6f, params[H-1]=%.6f, params[H]=%.6f, params[2H-1]=%.6f\n",
                    params[0], params[H-1], params[H], params[2*H-1]);
                fprintf(stderr, "    AdaLN params: params[3H]=%.6f, params[4H]=%.6f, params[5H]=%.6f\n",
                    params[3*H], params[4*H], params[5*H]);
                /* Check for NaN/Inf */
                int nan_cnt = 0;
                for (int i = 0; i < 6*H; i++) {
                    if (isnan(params[i]) || isinf(params[i])) nan_cnt++;
                }
                fprintf(stderr, "    AdaLN NaN/Inf count: %d in first 6*H=%d elements\n", nan_cnt, 6*H);
            }
            /* Double-check: print same values again */
            {
                fprintf(stderr, "    AdaLN verify: params[0]=%.6f, params[H-1]=%.6f\n",
                    params[0], params[H-1]);
            }
            /* _modulate: x = x * (1 + scale) + shift */
            /* Upload (1+scale) so elementwise_mul does x *= (1+scale) */
            /* Broadcast shift/scale across all tokens (repeat H values total_tokens times) */
            {
                /* No host buffer: h3_bcast_gpu replicates the modulation rows on the GPU. */

                /* Debug */
                {
                    float bmin=1e30f, bmax=-1e30f;
                    for (int i = 0; i < H; i++) {
                        if (params[1*H+i]+1.0f < bmin) bmin = params[1*H+i]+1.0f;
                        if (params[1*H+i]+1.0f > bmax) bmax = params[1*H+i]+1.0f;
                    }
                    fprintf(stderr, "    scale_msa (1+scale): range=[%.6f, %.6f]\n", bmin, bmax);
                }

                /* Debug */
                {
                    float bmin=1e30f, bmax=-1e30f;
                    for (int i = 0; i < H; i++) {
                        if (params[0*H+i] < bmin) bmin = params[0*H+i];
                        if (params[0*H+i] > bmax) bmax = params[0*H+i];
                    }
                    fprintf(stderr, "    shift_msa: range=[%.6f, %.6f]\n", bmin, bmax);
                }


            }
            /* Gate values (per-token, but same for all tokens) */
            {


            }
            /* Debug: check gate values */
            {
                float gmin=1e30f, gmax=-1e30f;
                for (int i = 0; i < H; i++) {
                    float g = params[2*H+i];
                    if (g < gmin) gmin = g;
                    if (g > gmax) gmax = g;
                }
                fprintf(stderr, "    gate_msa: range=[%.6f, %.6f]\n", gmin, gmax);
                gmin=1e30f; gmax=-1e30f;
                for (int i = 0; i < H; i++) {
                    float g = params[5*H+i];
                    if (g < gmin) gmin = g;
                    if (g > gmax) gmax = g;
                }
                fprintf(stderr, "    gate_mlp: range=[%.6f, %.6f]\n", gmin, gmax);
            }
            /* Stage the six AdaLN tables HERE, before params is freed. The call used to sit
             * further down the block, after free(params) at this line - a use-after-free that read
             * whatever the allocator had put back on the heap. That is why the staged tables held
             * plausible-looking but wrong values (table 0 the shift row, params[0] sometimes 1e22)
             * and why every diagnostic printed different numbers on every run. */
            h3_mod_stage(vk, params, H);
            if (getenv("H3_MOD_VERIFY")) fprintf(stderr, "MODGEO total=%d text_len=%d video_start=%d audio_rows=%d H=%d\n", total_tokens, text_len, video_start, audio_rows, H);
            free(params);

            
/* XSTAT: print the residual stream's rms split by modality at a named point inside block 0. This exists
 * because the engine's block 0 turns text rows from rms 2.15 into 289.58 (134x) while a faithful block
 * with the engine's own gates (~5e-4) is near-identity - so the question is WHICH stage does it, and the
 * only way to answer it is to measure at the boundaries instead of reasoning about the sum. */
#define XSTAT(tag) do { if (getenv("H3_XSTAT") && bl_logical == start_bl) { \
    size_t _n = (size_t)total_tokens * (size_t)H; float *_t = malloc(_n * sizeof(float)); \
    wubumm_vk_buf_download(vk, gpu_x, _t, _n * sizeof(float)); \
    double _a = 0.0, _b = 0.0; \
    for (size_t _i = 0; _i < (size_t)text_len * (size_t)H; _i++) _a += (double)_t[_i] * _t[_i]; \
    for (size_t _i = (size_t)text_len * (size_t)H; _i < _n; _i++) _b += (double)_t[_i] * _t[_i]; \
    fprintf(stderr, "XSTAT %-14s text %10.4f  video %10.4f\n", tag, \
            sqrt(_a / ((double)text_len * H)), \
            sqrt(_b / (((double)total_tokens - text_len) * H))); \
    free(_t); } } while (0)

/* F16STAT: how much of the residual stream has left the f16 representable set at this point.
 *
 * The GPU activation path casts f32 -> f16 with a raw cast (src/wubumm_vk2.c: wubumm_vk_f32_to_f16) and f16
 * spans only [2^-24, 65504] with 11 significand bits. Above the ceiling the cast yields inf, and inf in a
 * residual stream becomes NaN at the next subtraction; below the floor it flushes to zero. Both are silent.
 *
 * The classification is done by wubu_f16_bits_from_f32 (src/wubu_f16_bits.h) rather than by comparing against
 * literals, so this reports what the converter actually does. Called at the ENTRY of every block, which is the
 * exit of the previous one, so one call site profiles the whole depth. Gated on H3_F16STAT because each call
 * downloads the entire residual stream ((total_tokens * H) floats). */
#define F16STAT(tag) do { if (getenv("H3_F16STAT")) { \
    size_t _n = (size_t)total_tokens * (size_t)H; float *_t = malloc(_n * sizeof(float)); \
    wubumm_vk_buf_download(vk, gpu_x, _t, _n * sizeof(float)); \
    long _over = 0, _nf = 0, _sub = 0; double _mx = 0.0, _ss = 0.0; \
    for (size_t _i = 0; _i < _n; _i++) { \
        uint32_t _b; memcpy(&_b, &_t[_i], 4); \
        const uint16_t _h = wubu_f16_bits_from_f32(_b); \
        const uint32_t _e = (_h >> 10) & 0x1Fu; \
        const double _a = fabs((double)_t[_i]); \
        if (_a > _mx) _mx = _a; _ss += (double)_t[_i] * (double)_t[_i]; \
        if (_e == 0x1Fu) _over++;                 /* saturated to inf or NaN */ \
        else if (_e == 0u && (_h & 0x3FFu) != 0u) _sub++;   /* subnormal: losing significand */ \
        if (!isfinite((double)_t[_i])) _nf++; } \
    fprintf(stderr, "F16STAT bl=%2d %-8s max|x| %12.4f rms %10.4f  >65504 %ld  subnormal %ld  nonfinite %ld\n", \
            (int)bl_logical, tag, _mx, sqrt(_ss / (double)_n), _over, _sub, _nf); \
    free(_t); } } while (0)
            XSTAT("entry");
            F16STAT("entry");
            /* === ATTENTION BRANCH === */
            if (getenv("H3_SYNC_STAGES")) wubumm_vk_queue_wait(vk);
            double p_ada = h3_now_s();
            /* Preserve block input for the gated residual (spec: add to res, not h1) */
            wubumm_vk_buf_copy(vk, gpu_res, gpu_x, x_bytes);
            if (getenv("H3_SYNC_STAGES")) wubumm_vk_queue_wait(vk);
            double p_copy = h3_now_s();
            /* 1a. RMSNorm (norm1) — GPU shader 43 (rmsnorm_generic, supports H>4096) */
            wubumm_vk_rmsnorm(vk, gpu_x, norm1_w, gpu_rms_out, (uint32_t)total_tokens, H);
            if (getenv("H3_SYNC_STAGES")) wubumm_vk_queue_wait(vk);
            double p_norm = h3_now_s();
            /* Swap: gpu_x = gpu_rms_out for subsequent operations */
            { wubumm_vk_buf_t *tmp = gpu_x; gpu_x = gpu_rms_out; gpu_rms_out = tmp; }

            /* Debug: after RMSNorm */
            if (do_debug) {
                float *dbg = malloc(x_bytes);
                wubumm_vk_buf_copy(vk, gpu_x_staging, gpu_x, x_bytes);
                memcpy(dbg, gpu_x_staging->mapped, x_bytes);
                float dmin=1e30f, dmax=-1e30f;
                int zero_count = 0;
                for (int i = 0; i < NUM_PATCHES * H; i++) {
                    if (dbg[i] < dmin) dmin = dbg[i];
                    if (dbg[i] > dmax) dmax = dbg[i];
                    if (dbg[i] == 0.0f) zero_count++;
                }
                fprintf(stderr, "    After RMSNorm: range=[%.4f, %.4f], zeros=%d (%.1f%%)\n", dmin, dmax, zero_count, 100.0f*zero_count/(NUM_PATCHES*H));
                fprintf(stderr, "    After RMSNorm[0..9]: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
                    dbg[0], dbg[1], dbg[2], dbg[3], dbg[4], dbg[5], dbg[6], dbg[7], dbg[8], dbg[9]);
                FILE *f = fopen("build/c_rmsnorm_output.bin", "wb");
                fwrite(dbg, sizeof(float), NUM_PATCHES * H, f);
                fclose(f);
                free(dbg);
            }

            /* 1b. Modulate: x = x * (1 + scale_msa) + shift_msa */
            /* First: x *= (1 + scale) using elementwise_mul with (1+scale) */
            { wubumm_vk_buf_t ms_ = h3_mod_slice(MOD_S_MSA, H);
              h3_mod_rows_op(vk, 1, gpu_x, &ms_, gpu_x, total_tokens, H, text_len, MOD_MID); }
            { wubumm_vk_buf_t ms_ = h3_mod_slice(MOD_SC_MSA, H);
              h3_mod_rows_op(vk, 0, gpu_x, &ms_, gpu_x, total_tokens, H, text_len, MOD_MID); }

            /* H3_XH1=1: dump h1, the attention branch's modulated input (the tensor the QKV GEMM consumes).
             * This is the last uncompared tensor in the block: h2 (MLP modulation) was proven exact, rope and
             * norm change nothing, and the 2% deficit is already present in q - so h1 is where it must enter
             * if the attention branch's shift/scale or modality row differs from the MLP branch's. */
            if (getenv("H3_XH1") && bl_logical == start_bl) {
                size_t _n1 = (size_t)total_tokens * (size_t)H;
                float *_h1 = malloc(_n1 * sizeof(float));
                wubumm_vk_buf_download(vk, gpu_x, _h1, _n1 * sizeof(float));
                { FILE *f1 = fopen("build/x_h1.bin", "wb"); fwrite(_h1, 1, _n1 * sizeof(float), f1); fclose(f1); }
                free(_h1);
            }
            /* Debug: after scale */
            if (do_debug) {
                float *dbg = malloc(x_bytes);
                wubumm_vk_buf_download(vk, gpu_x, dbg, x_bytes);
                float dmin=1e30f, dmax=-1e30f;
                for (int i = 0; i < 100; i++) { if (dbg[i]<dmin) dmin=dbg[i]; if (dbg[i]>dmax) dmax=dbg[i]; }
                fprintf(stderr, "    After scale: first 100 vals range=[%.4f, %.4f]\n", dmin, dmax);
                free(dbg);
            }

            /* Debug: after shift */
            if (do_debug) {
                float *dbg = malloc(x_bytes);
                wubumm_vk_buf_download(vk, gpu_x, dbg, x_bytes);
                float dmin=1e30f, dmax=-1e30f;
                for (int i = 0; i < 100; i++) { if (dbg[i]<dmin) dmin=dbg[i]; if (dbg[i]>dmax) dmax=dbg[i]; }
                fprintf(stderr, "    After shift: first 100 vals range=[%.4f, %.4f]\n", dmin, dmax);
                free(dbg);
            }

            /* Debug: save modulated input for QKV */
            if (do_debug) {
                float *dbg = malloc(x_bytes);
                wubumm_vk_buf_download(vk, gpu_x, dbg, x_bytes);
                /* video rows start at video_start; the buffer also holds text+audio */
                if (step == 0 && bl_logical == 0) {
                    FILE *f = fopen("build/c_modulated.bin", "wb");
                    if (f) {
                        fwrite(dbg + (size_t)video_start * H, sizeof(float),
                               (size_t)NUM_PATCHES * H, f);
                        fclose(f);
                    }
                }
                fprintf(stderr, "    Saved c_modulated.bin (first 10: %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f)\n",
                    dbg[0], dbg[1], dbg[2], dbg[3], dbg[4], dbg[5], dbg[6], dbg[7], dbg[8], dbg[9]);
                free(dbg);
            }

            if (getenv("H3_SYNC_STAGES")) wubumm_vk_queue_wait(vk);
            double p_mod = h3_now_s();
            double t_qkv0 = h3_now_s();
            /* 2. QKV projections */
            /* Cooperative-matrix f16 path (H3_QKV_CMAT=1). QKV is 78 ms/block at 2.96 TFLOPS on the
             * f32 tiled shader; the same coopmat kernel measures 5.57-6.11 TFLOPS on the FFN shapes,
             * which bracket this one, so 34.5 GMAC/GEMM projects to ~12.5 ms instead of 26.
             *
             * Weights come straight out of scratch_f16 (where the raw f16 upload already lives) via
             * buffer offsets, so this skips the f32 widen entirely. Activations go through x16.
             * Outputs stay f32. Only the INPUTS are f16: measured 2.4e-4 relative, cos 0.99999988.
             *
             * The padded rows (860..pad_rows-1) read stale x16 contents and write stale outputs;
             * nothing downstream reads past total_tokens, and the buffers are sized at pad_rows. */
            int qkv_cmat_done = 0;
            {
                static int qkv_cmat = -1;
                if (qkv_cmat < 0) {
                    const char *e = getenv("H3_QKV_CMAT");
                    /* Always ON, and NOT switchable. Measured 2026-12-03 on one block:
                     *   coopmat path   compute   787.40 ms
                     *   H3_QKV_CMAT=0  compute 8,774.40 ms  (11.1x slower)
                     * and the old path is not merely slow, it is WRONG: against the coopmat output,
                     * cos -0.079154707, maxabs 8.299e+02. A fallback that silently produces garbage
                     * behind an env var is a trap, not an option, so the env is ignored and the reason
                     * is recorded here instead of leaving a switch that can only make things worse.
                     * (It used to be opt-in, which meant the default binary ran shader 33 at
                     * 1,238 ms/block; that has been default-on since 067ac44.) */
                    qkv_cmat = 1;
                    if (e && e[0] == '0') fprintf(stderr,
                        "WARN H3_QKV_CMAT=0 ignored: the shader-33 fallback is 11.1x slower AND numerically "
                        "wrong (cos -0.079 vs coopmat). Staying on the coopmat path.\n");
                }
                if (qkv_cmat && scratch_f16 && x16 && g_f16_weights_ready && pad_rows >= 64) {
                    const size_t slice = (size_t)IH * H;
                    wubumm_vk_f32_to_f16(vk, x16, gpu_x, (uint32_t)((size_t)total_tokens * H));
                if (pad_rows > total_tokens && x16) {
                    /* x16 holds only total_tokens*H f16 - the 128-row pad is still DISPATCHED by the
                     * CM/int4 GEMMs, which then read rows nobody wrote. Vulkan calls that poison and
                     * consuming it is undefined behaviour, so the pad tail is zeroed explicitly
                     * instead of being whatever the arena last held. */
                    wubumm_vk_buf_t xt = *x16;
                    xt.offset += (uint32_t)((size_t)total_tokens * H * sizeof(uint16_t));
                    wubumm_vk_buf_zero(vk, &xt, (size_t)(pad_rows - total_tokens) * H * sizeof(uint16_t));
                }
                    wubumm_vk_buf_t wq = *scratch_f16, wk = *scratch_f16, wv = *scratch_f16;
                    if (getenv("H3_FILLPROBE") && bl == 0)
                        fprintf(stderr, "VIEW base=%p qkv_src=%u\n",
                                (void *)wq.buffer, (unsigned)g_qkv_src);
                    const uint32_t par = (uint32_t)PAR_BY(bl);
                    /* VUID-VkDescriptorBufferInfo-range-00342: range must be <= size - offset.
                     * These views kept the WHOLE-buffer range while advancing the offset, so
                     * offset+range ran past the end of the allocation - invalid usage, undefined
                     * behaviour, and the reason identical code behaved differently once the
                     * tensors shared one buffer. Each slice gets its own length. */
                    const size_t slice_bytes = (size_t)IH * H * sizeof(uint16_t);
                    if (getenv("H3_DUMP_ADDR") && bl <= 1)
                        fprintf(stderr, "ADDRVIEW bl=%d par=%u qkv_src=%u wq_off=%u wk_off=%u wv_off=%u\n",
                                bl, par, g_qkv_src,
                                (unsigned)(par + (uint32_t)((size_t)g_qkv_src * sizeof(uint16_t))),
                                (unsigned)(par + (uint32_t)(((size_t)g_qkv_src + slice) * sizeof(uint16_t))),
                                (unsigned)(par + (uint32_t)(((size_t)g_qkv_src + 2 * slice) * sizeof(uint16_t))));
                    wq.offset += par + (uint32_t)((size_t)g_qkv_src * sizeof(uint16_t));
                    wk.offset += par + (uint32_t)(((size_t)g_qkv_src + slice) * sizeof(uint16_t));
                    wv.offset += par + (uint32_t)(((size_t)g_qkv_src + 2 * slice) * sizeof(uint16_t));
                    wq.size = slice_bytes; wk.size = slice_bytes; wv.size = slice_bytes;
                    const double tq0 = h3_now_s();
                    const int r1 = wubumm_vk_gemm_coopmat_v6(vk, gpu_q, x16, &wq,
                                                             (uint32_t)pad_rows, (uint32_t)IH, (uint32_t)H);
                    const int r2 = wubumm_vk_gemm_coopmat_v6(vk, gpu_k, x16, &wk,
                                                             (uint32_t)pad_rows, (uint32_t)IH, (uint32_t)H);
                    const int r3 = wubumm_vk_gemm_coopmat_v6(vk, gpu_v, x16, &wv,
                                                             (uint32_t)pad_rows, (uint32_t)IH, (uint32_t)H);
                if (getenv("H3_GEMM_T"))
                        fprintf(stderr, "GT bl=%d qkv=%.1fms\n", bl, (h3_now_s() - tq0) * 1000.0);
                    if (r1 == 0 && r2 == 0 && r3 == 0) qkv_cmat_done = 1;
                    else fprintf(stderr, "QKV-CMAT: coopmat failed (%d/%d/%d) - falling back\n",
                                 r1, r2, r3);
                }
            }
            if (qkv_cmat_done) {
                /* already computed above */
            } else if (use_batch) {
                uint32_t pq[] = {(uint32_t)total_tokens, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
                wubumm_vk_batch_t *bt = wubumm_vk_batch_begin(vk);
                wubumm_vk_buf_t *bqb[] = {gpu_x, bq, gpu_q};
                wubumm_vk_buf_t *bkb[] = {gpu_x, bk, gpu_k};
                wubumm_vk_buf_t *bvb[] = {gpu_x, bv, gpu_v};
                wubumm_vk_batch_add(bt, 33, bqb, 3, pq, 6, (IH+63)/64, (total_tokens+63)/64, 1);
                wubumm_vk_batch_add(bt, 33, bkb, 3, pq, 6, (IH+63)/64, (total_tokens+63)/64, 1);
                wubumm_vk_batch_add(bt, 33, bvb, 3, pq, 6, (IH+63)/64, (total_tokens+63)/64, 1);
                wubumm_vk_batch_submit(bt);
            } else {
                { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
                  wubumm_vk_buf_t *bufs[] = {gpu_x, bq, gpu_q};
                  int ret = wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, (IH + 63) / 64, (total_tokens + 63) / 64, 1);
                  if (bl == 0) fprintf(stderr, "    Q GEMM dispatch returned %d\n", ret); }
            }
            if (getenv("H3_SYNC_STAGES")) wubumm_vk_queue_wait(vk);
            double t_att0 = h3_now_s();
            /* Debug: check Q weight */
            if (do_debug) {
                float *dbg_x = malloc(x_bytes);
                wubumm_vk_buf_download(vk, gpu_x, dbg_x, x_bytes);
                float xmin=1e30f, xmax=-1e30f;
                for (int i = 0; i < 100; i++) { if (dbg_x[i]<xmin) xmin=dbg_x[i]; if (dbg_x[i]>xmax) xmax=dbg_x[i]; }
                fprintf(stderr, "    Input x: first 100 vals range=[%.6f, %.6f]\n", xmin, xmax);
                free(dbg_x);
                // Check dequantized weight (from CPU buffer)
                fprintf(stderr, "    QKV dequantized (first 10): %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
                    bw.qkv[0], bw.qkv[1], bw.qkv[2], bw.qkv[3], bw.qkv[4],
                    bw.qkv[5], bw.qkv[6], bw.qkv[7], bw.qkv[8], bw.qkv[9]);
                fprintf(stderr, "    QKV scales (first 10): %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f\n",
                    bw.qkv_scale[0], bw.qkv_scale[1], bw.qkv_scale[2], bw.qkv_scale[3], bw.qkv_scale[4],
                    bw.qkv_scale[5], bw.qkv_scale[6], bw.qkv_scale[7], bw.qkv_scale[8], bw.qkv_scale[9]);
                fprintf(stderr, "    QKV raw bytes (first 10): %d %d %d %d %d %d %d %d %d %d\n",
                    (int)(uint8_t)bw.qkv[0], (int)(uint8_t)bw.qkv[1], (int)(uint8_t)bw.qkv[2],
                    (int)(uint8_t)bw.qkv[3], (int)(uint8_t)bw.qkv[4], (int)(uint8_t)bw.qkv[5],
                    (int)(uint8_t)bw.qkv[6], (int)(uint8_t)bw.qkv[7], (int)(uint8_t)bw.qkv[8],
                    (int)(uint8_t)bw.qkv[9]);
                // Check more values
                fprintf(stderr, "    QKV dequantized (100-110): %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
                    bw.qkv[100], bw.qkv[101], bw.qkv[102], bw.qkv[103], bw.qkv[104],
                    bw.qkv[105], bw.qkv[106], bw.qkv[107], bw.qkv[108], bw.qkv[109]);
                // Check RMS
                double rms = 0;
                for (int i = 0; i < IH * H; i++) rms += bw.qkv[i] * bw.qkv[i];
                fprintf(stderr, "    QKV RMS: %.6f\n", sqrt(rms / (IH * H)));
                float *dbg_w = malloc((size_t)IH * H * sizeof(float));
                wubumm_vk_buf_download(vk, bq, dbg_w, (size_t)IH * H * sizeof(float));
                float wmin=1e30f, wmax=-1e30f, wsum=0;
                for (int i = 0; i < IH * H; i++) { if (dbg_w[i]<wmin) wmin=dbg_w[i]; if (dbg_w[i]>wmax) wmax=dbg_w[i]; wsum += dbg_w[i]*dbg_w[i]; }
                fprintf(stderr, "    Q weight: range=[%.6f, %.6f], rms=%.6f\n", wmin, wmax, sqrtf(wsum/(IH*H)));
                free(dbg_w);
            }
            /* Debug: check Q output */
            if (do_debug) {
                float *dbg = malloc((size_t)total_tokens * IH * sizeof(float));
                wubumm_vk_buf_download(vk, gpu_q, dbg, (size_t)total_tokens * IH * sizeof(float));
                float dmin=1e30f, dmax=-1e30f;
                for (int i = 0; i < 100; i++) { if (dbg[i]<dmin) dmin=dbg[i]; if (dbg[i]>dmax) dmax=dbg[i]; }
                fprintf(stderr, "    Q output: first 100 vals range=[%.4f, %.4f]\n", dmin, dmax);
                fprintf(stderr, "    Q output[0..9]: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
                    dbg[0], dbg[1], dbg[2], dbg[3], dbg[4], dbg[5], dbg[6], dbg[7], dbg[8], dbg[9]);
                FILE *f = fopen("build/c_q_output.bin", "wb");
                fwrite(dbg, sizeof(float), total_tokens * IH, f);
                fclose(f);
                free(dbg);
            }
            /* K and V live outside the Q branch above, so the coopmat path must suppress them here
             * too - otherwise QKV is computed twice (once by coopmat, once by shader 33) and the
             * run gets slower, not faster. That is exactly what the first CMAT measurement showed. */
            if (!qkv_cmat_done && !use_batch) {
                { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
                  wubumm_vk_buf_t *bufs[] = {gpu_x, bk, gpu_k};
                  wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, (IH + 63) / 64, (total_tokens + 63) / 64, 1); }
                { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
                  wubumm_vk_buf_t *bufs[] = {gpu_x, bv, gpu_v};
                  wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, (IH + 63) / 64, (total_tokens + 63) / 64, 1); }
            }

            /* Debug: check Q output */
            if (do_debug) {
                float *dbg = malloc((size_t)total_tokens * IH * sizeof(float));
                wubumm_vk_buf_download(vk, gpu_q, dbg, (size_t)total_tokens * IH * sizeof(float));
                float dmin=1e30f, dmax=-1e30f;
                for (int i = 0; i < 100; i++) { if (dbg[i]<dmin) dmin=dbg[i]; if (dbg[i]>dmax) dmax=dbg[i]; }
                fprintf(stderr, "    Q output: first 100 vals range=[%.4f, %.4f]\n", dmin, dmax);
                fprintf(stderr, "    Q output[0..9]: ");
                for (int i = 0; i < 10; i++) fprintf(stderr, "%.4f ", dbg[i]);
                fprintf(stderr, "\n");
                free(dbg);
            }

            /* Debug: check input x before QKV */
            if (do_debug) {
                float *dbg = malloc(x_bytes);
                wubumm_vk_buf_download(vk, gpu_x, dbg, x_bytes);
                fprintf(stderr, "    x input[0..9]: ");
                for (int i = 0; i < 10; i++) fprintf(stderr, "%.4f ", dbg[i]);
                fprintf(stderr, "\n");
                free(dbg);
            }

            /* 2b. QK norm + RoPE. CUDA interop runs this on-GPU; otherwise CPU spec path. */
            if (!use_cuda_interop && !use_vk_qknorm) {
                size_t qk_bytes = (size_t)total_tokens * IH * sizeof(float);
                float *hq = (float*)malloc(qk_bytes), *hk = (float*)malloc(qk_bytes);
                wubumm_vk_buf_download(vk, gpu_q, hq, qk_bytes);
                wubumm_vk_buf_download(vk, gpu_k, hk, qk_bytes);
                for (int n = 0; n < total_tokens; n++) {
                    for (int h = 0; h < HEADS; h++) {
                        float *q = hq + (size_t)n * IH + h * HDIM;
                        float *k = hk + (size_t)n * IH + h * HDIM;
                        float sq = 0.0f, sk = 0.0f;
                        for (int d = 0; d < HDIM; d++) { sq += q[d]*q[d]; sk += k[d]*k[d]; }
                        float nq = 1.0f / sqrtf(sq / HDIM + 1e-5f);
                        float nk = 1.0f / sqrtf(sk / HDIM + 1e-5f);
                        for (int d = 0; d < HDIM; d++) {
                            q[d] = q[d] * nq * bw.norm_q[d];
                            k[d] = k[d] * nk * bw.norm_k[d];
                        }
                        for (int d = 0; d < 48; d++) {
                            float c = dit_rope_cos_sin[n*96 + d], sn = dit_rope_cos_sin[n*96 + 48 + d];
                            float q0=q[d], q1=q[d+48], k0=k[d], k1=k[d+48];
                            q[d] = q0*c - q1*sn; q[d+48] = q1*c + q0*sn;
                            k[d] = k0*c - k1*sn; k[d+48] = k1*c + k0*sn;
                        }
                    }
                }
                wubumm_vk_buf_upload(vk, gpu_q, hq, qk_bytes);
                wubumm_vk_buf_upload(vk, gpu_k, hk, qk_bytes);
                free(hq); free(hk);
            }

            /* Debug: save Q after QK norm + RoPE */
            if (do_debug) {
                float *dbg_q = malloc((size_t)total_tokens * IH * sizeof(float));
                wubumm_vk_buf_download(vk, gpu_q, dbg_q, (size_t)total_tokens * IH * sizeof(float));
                FILE *f_q = fopen("build/c_q_post_rope.bin", "wb");
                fwrite(dbg_q, sizeof(float), total_tokens * IH, f_q);
                fclose(f_q);
                { FILE *fk=fopen("build/c_k_post_rope.bin","wb");
                  wubumm_vk_buf_download(vk, gpu_k, dbg_q, (size_t)total_tokens*IH*sizeof(float));
                  fwrite(dbg_q, 1, (size_t)total_tokens*IH*sizeof(float), fk); fclose(fk); }
                { FILE *fv=fopen("build/c_v.bin","wb");
                  wubumm_vk_buf_download(vk, gpu_v, dbg_q, (size_t)total_tokens*IH*sizeof(float));
                  fwrite(dbg_q, 1, (size_t)total_tokens*IH*sizeof(float), fv); fclose(fv); }
                fprintf(stderr, "    Saved c_q_post_rope.bin (first 10: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f)\n",
                    dbg_q[0], dbg_q[1], dbg_q[2], dbg_q[3], dbg_q[4], dbg_q[5], dbg_q[6], dbg_q[7], dbg_q[8], dbg_q[9]);
                free(dbg_q);
            }

            /* H3_XQK=1: dump the FINAL q and k. THIS MUST SIT AFTER THE QK-NORM + ROPE CALLS - the first
             * version of this probe was placed before them, captured pre-norm/pre-rope tensors, and
             * produced a bogus "Q cos 0.273 with 3x the expected norms" (L252). A post-norm q has per-head
             * norm ~sqrt(HD)*weight ~ 11.3; that is the check that identifies the stage. */
            if (getenv("H3_XQK") && bl_logical == start_bl) {
                size_t _nq = (size_t)total_tokens * (size_t)IH;
                float *_q = malloc(_nq * sizeof(float)), *_k = malloc(_nq * sizeof(float));
                wubumm_vk_buf_download(vk, gpu_q, _q, _nq * sizeof(float));
                wubumm_vk_buf_download(vk, gpu_k, _k, _nq * sizeof(float));
                { FILE *fq = fopen("build/x_q.bin", "wb"); fwrite(_q, 1, _nq * sizeof(float), fq); fclose(fq); }
                { FILE *fk = fopen("build/x_k.bin", "wb"); fwrite(_k, 1, _nq * sizeof(float), fk); fclose(fk); }
                free(_q); free(_k);
            }
            if (getenv("H3_XQK_PRE") && bl_logical == start_bl) {
                /* Pre-NORM q: the raw QKV projection output. The fused qknorm+rope shader makes the
                 * normalised tensor hard to isolate, but the raw GEMM output is what settles whether the
                 * remaining 2.4% is in the projection or in the norm (L257). */
                size_t _nq = (size_t)total_tokens * (size_t)IH;
                float *_q = malloc(_nq * sizeof(float));
                wubumm_vk_buf_download(vk, gpu_q, _q, _nq * sizeof(float));
                { FILE *fq = fopen("build/x_q_prenorm.bin", "wb"); fwrite(_q, 1, _nq * sizeof(float), fq); fclose(fq); }
                free(_q);
            }
            /* 3. Dense or Sparse-Linear Attention */
            if (use_cuda_interop && use_cuda_qknorm_only && !use_cuda_attn) {
                int nr = (qknorm_fast ? cuda_h3_qknorm_rope_fast : cuda_h3_qknorm_rope)(gpu_q->cuda_ptr, gpu_k->cuda_ptr,
                                             bw.norm_q, bw.norm_k, dit_rope_cos_sin,
                                             total_tokens, HEADS, HDIM, 48);
                if (nr) fprintf(stderr, "CUDA_INTEROP: qknorm-only failed rc=%d\n", nr);
            }
            /* Attention runs on whichever backend was selected. It used to live entirely inside
             * use_cuda_interop && use_cuda_attn, which meant a Vulkan build (interop off) took
             * the else-chain below and never executed the coopmat kernel at all -- and the
             * else-chain's first arm is a CUDA host-f32 call. Silent-wrong is worse than slow:
             * the block still "succeeded", it just had no attention in it. */
            if (use_vk_attn_cm || (use_cuda_interop && use_cuda_attn)) {
                double tc0 = h3_now_s();
                wubumm_vk_queue_wait(vk);
                double t_wait1 = h3_now_s();
                int nr;
                if (use_vk_qknorm) {
                    /* CUDA-free qknorm+rope. norm_q/norm_k are per-block host weights (HDIM floats each),
                     * so they are re-uploaded per block - 512 B, i.e. noise next to the q/k traffic. */
                    static wubumm_vk_buf_t *g_nq = NULL, *g_nk = NULL;
                    if (!g_nq) {
                        g_nq = wubumm_vk_buf_create(vk, (size_t)HDIM * sizeof(float), 1);
                        g_nk = wubumm_vk_buf_create(vk, (size_t)HDIM * sizeof(float), 1);
                    }
                    wubumm_vk_buf_upload(vk, g_nq, bw.norm_q, (size_t)HDIM * sizeof(float));
                    wubumm_vk_buf_upload(vk, g_nk, bw.norm_k, (size_t)HDIM * sizeof(float));
                    if (getenv("H3_SKIP_QKNORM_VK")) {
                        nr = 0; fprintf(stderr, "DBG: qknorm_vk dispatch SKIPPED\n");
                    } else {
                        nr = dispatch_qknorm_rope_vk(vk, gpu_q, gpu_k, g_nq, g_nk, gpu_cos_sin,
                                                     total_tokens, HEADS, HDIM, 48);
                    }
                    if (nr) fprintf(stderr, "VK_QKNORM: failed rc=%d (shader registered?)\n", nr);
                } else {
                    nr = (qknorm_fast ? cuda_h3_qknorm_rope_fast : cuda_h3_qknorm_rope)(gpu_q->cuda_ptr, gpu_k->cuda_ptr,
                                                 bw.norm_q, bw.norm_k, dit_rope_cos_sin,
                                                 total_tokens, HEADS, HDIM, 48);
                    if (nr) fprintf(stderr, "CUDA_INTEROP: qknorm failed rc=%d\n", nr);
                }
                if (do_debug && step == 0) {
                    float *dq = malloc((size_t)total_tokens*IH*sizeof(float));
                    wubumm_vk_buf_download(vk, gpu_q, dq, (size_t)total_tokens*IH*sizeof(float));
                    FILE *fq=fopen("build/c_cuda_q.bin","wb"); fwrite(dq,4,(size_t)total_tokens*IH,fq); fclose(fq);
                    wubumm_vk_buf_download(vk, gpu_k, dq, (size_t)total_tokens*IH*sizeof(float));
                    FILE *fk=fopen("build/c_cuda_k.bin","wb"); fwrite(dq,4,(size_t)total_tokens*IH,fk); fclose(fk);
                    /* V as well: without it the kernel cannot be replayed on the engine's own tensors,
                     * so a kernel-vs-engine disagreement can only be argued about, not isolated. */
                    wubumm_vk_buf_download(vk, gpu_v, dq, (size_t)total_tokens*IH*sizeof(float));
                    FILE *fv=fopen("build/c_cuda_v.bin","wb"); fwrite(dq,4,(size_t)total_tokens*IH,fv); fclose(fv);
                    free(dq);
                }
                double tk0 = h3_now_s();
/* Same kernel, second compilation with a 16-wide K/V block. MEASURED 2026-12-03 against
 * the default build of the SAME commit (def19/def42, cos 1.000000000, maxabs 0.000e+00 to
 * each other): fast vs default = cos 1.000000000, maxabs 3.036e-02. That is the online
 * softmax partial-sum re-association, nothing more - it is a valid faster mode.
 * The earlier note in this spot claimed cos 0.228 and called it broken; that number came
 * from comparing against cache/a26.bin, which the ORIGINAL b19 binary also fails to
 * reproduce (0.227981612). a26 is a mismatched reference, not a regression. */
extern int cuda_h3_attn_device_flash_bn16(const void *, const void *, const void *, void *,
                                          int, int, int);
                static int s_attn_fast = -1;
                /* Parse the VALUE, not presence: H3_ATTN_FAST=0 must mean OFF. Presence-testing made
                 * "=0" silently enable the fast kernel - the exact trap this file already documents
                 * for H3_QKNORM_FAST, and it bit this branch on the first A/B run. */
                if (s_attn_fast < 0) { const char *e = getenv("H3_ATTN_FAST"); s_attn_fast = (e && *e && *e != '0') ? 1 : 0; }
                /* Cross-API fence before any Vulkan dispatch that consumes CUDA-written Q/K.
                 * cuda_h3_qknorm_rope* enqueue and return; only the attention entries synchronise.
                 * With CUDA attention that was harmless (same stream, ordered). With Vulkan attention
                 * the dispatch raced the normalisation and read pre-qknorm Q/K: cos 0.743 end to end,
                 * every row tile wrong, plausible magnitudes. Fence it explicitly. */
                fprintf(stderr, "MARK: pre-attn-fence\n");
                if (use_vk_attn_cm && use_cuda_interop && !use_vk_qknorm) {
                    extern int cuda_h3_sync(void);
                    int sr = cuda_h3_sync();
                    if (sr) fprintf(stderr, "ATTN-VK: pre-attention cuda fence failed rc=%d\n", sr);
                }
                fprintf(stderr, "MARK: post-attn-fence\n");
                /* Half-precision K/V staging. MEASURED 2026-12-03: flash_attn_cm2 sustains 506 GB/s
                 * against this card's 496 GB/s peak, i.e. it is purely bandwidth-bound, and the whole
                 * of that traffic is re-reading fp32 K/V once per 32-row tile (258 GB per block at
                 * T=11984/H=56). The kernel stages K/V as float16_t either way, so packing the halves
                 * once per block is a pure bandwidth change, not a precision one: f16 -> f32 -> f16 is
                 * exact, and packHalf2x16 rounds ties-to-even like the hardware conversion it replaces.
                 * Two dispatches (~2 ms) buy back roughly half of a ~510 ms kernel. */
                static int s_kvhalf = -1;
                if (s_kvhalf < 0) { const char *e = getenv("H3_ATTN_KVHALF"); s_kvhalf = (e && *e && *e != '0') ? 1 : 0; }
                static wubumm_vk_buf_t *gpu_k16 = NULL, *gpu_v16 = NULL;
                static size_t g_kv16_cap = 0;
                const size_t n_kv_elems = (size_t)total_tokens * (size_t)IH;
                int kv_half_ok = 0;
                if (use_vk_attn_cm && s_kvhalf && (n_kv_elems & 1u) == 0) {
                    if (g_kv16_cap < n_kv_elems) {
                        if (gpu_k16) { wubumm_vk_buf_destroy(vk, gpu_k16); gpu_k16 = NULL; }
                        if (gpu_v16) { wubumm_vk_buf_destroy(vk, gpu_v16); gpu_v16 = NULL; }
                        gpu_k16 = wubumm_vk_buf_create(vk, n_kv_elems * 2, 0);
                        gpu_v16 = wubumm_vk_buf_create(vk, n_kv_elems * 2, 0);
                        g_kv16_cap = (gpu_k16 && gpu_v16) ? n_kv_elems : 0;
                        if (!g_kv16_cap) { fprintf(stderr, "ATTN-KVHALF: buffer alloc failed, using f32 K/V\n"); }
                    }
                    if (gpu_k16 && gpu_v16) {
                        const double tp0 = h3_now_s();
                        int rk = dispatch_pack_f16(vk, gpu_k, gpu_k16, n_kv_elems);
                        int rv = dispatch_pack_f16(vk, gpu_v, gpu_v16, n_kv_elems);
                        const double dtp = h3_now_s() - tp0;
                        if (bl_logical < 3 || getenv("H3_PACK_TIMING"))
                            fprintf(stderr, "KVHALF pack: %.2f ms for 1030.8 MB moved -> %.0f MB/s (rk=%d rv=%d)\n",
                                    dtp * 1000.0, 1030.8 / (dtp > 1e-9 ? dtp : 1e-9), rk, rv);
                        if (rk || rv) fprintf(stderr, "ATTN-KVHALF: pack failed rk=%d rv=%d\n", rk, rv);
                        else kv_half_ok = 1;
                    }
                }
                /* Which f16-K/V kernel and in what row-tile size is a benchmark dial, not a constant:
                 * cm2h (BR=32) and cm3h (BR=64) share the same maths and the same kv_fetch(), so
                 * only the traffic differs. Default stays cm2h/32. */
                const char *cmh_name = getenv("H3_ATTN_CMH_NAME");
                if (!cmh_name || !*cmh_name) cmh_name = "flash_attn_cm2h_shader";
                const int cmh_br = getenv("H3_ATTN_CMH_BR") ? atoi(getenv("H3_ATTN_CMH_BR")) : 32;
                if (use_vk_attn_cm && kv_half_ok)
                    fprintf(stderr, "MARK: dispatch %s (BR=%d)\n", cmh_name, cmh_br);
                int rc = (use_vk_attn_cm && kv_half_ok)
                    ? dispatch_attn_cm_vk_named(vk, cmh_name, cmh_br,
                                                gpu_q, gpu_k16, gpu_v16, gpu_attn_buf,
                                                total_tokens, HEADS, HDIM, IH)
                    : use_vk_attn_cm
                    ? dispatch_attn_cm_vk(vk, gpu_q, gpu_k, gpu_v, gpu_attn_buf,
                                          total_tokens, HEADS, HDIM, IH)
                    : (use_cuda_attn >= 3)
                    ? (s_attn_fast
                       ? cuda_h3_attn_device_flash_bn16(gpu_q->cuda_ptr, gpu_k->cuda_ptr,
                                                        gpu_v->cuda_ptr, gpu_attn_buf->cuda_ptr,
                                                        total_tokens, HEADS, HDIM)
                       : cuda_h3_attn_device_flash(gpu_q->cuda_ptr, gpu_k->cuda_ptr,
                                                   gpu_v->cuda_ptr, gpu_attn_buf->cuda_ptr,
                                                   total_tokens, HEADS, HDIM))
                    : (use_cuda_attn >= 2)
                    ? cuda_h3_attn_device_tiled(gpu_q->cuda_ptr, gpu_k->cuda_ptr,
                                                gpu_v->cuda_ptr, gpu_attn_buf->cuda_ptr,
                                                total_tokens, HEADS, HDIM)
                    : use_cuda_exact
                    ? cuda_h3_attn_device_exact(gpu_q->cuda_ptr, gpu_k->cuda_ptr,
                                                gpu_v->cuda_ptr, gpu_attn_buf->cuda_ptr,
                                                total_tokens, HEADS, HDIM, IH)
                    : use_cuda_fp32
                    ? cuda_h3_attn_device_f32(gpu_q->cuda_ptr, gpu_k->cuda_ptr,
                                              gpu_v->cuda_ptr, gpu_attn_buf->cuda_ptr,
                                              total_tokens, HEADS, HDIM)
                    : cuda_h3_attn_device(gpu_q->cuda_ptr, gpu_k->cuda_ptr,
                                          gpu_v->cuda_ptr, gpu_attn_buf->cuda_ptr,
                                          total_tokens, HEADS, HDIM);
                fprintf(stderr, "CUDA_INTEROP: attn call %.2f ms (mode=%d)\n",
                        (h3_now_s()-tk0)*1000.0, use_cuda_attn);
                if (rc) fprintf(stderr, "CUDA_INTEROP: attention failed rc=%d\n", rc);
                /* attn_out (post-softmax, pre-out_proj) for the video rows: the one tensor that
                 * separates "our softmax/V differ" from "our out_proj differs" when the block-0
                 * harness disagrees. Guarded by step/block and offset like every other dump. */
                if (getenv("H3_DUMP_ATTN_OUT") && step == 0 && bl_logical == 0) {
                    float *ao = malloc((size_t)total_tokens * IH * sizeof(float));
                    if (ao) {
                        wubumm_vk_buf_download(vk, gpu_attn_buf, ao, (size_t)total_tokens * IH * sizeof(float));
                        FILE *fa = fopen("build/c_attn_out.bin", "wb");
                        if (fa) {
                            fwrite(ao + (size_t)video_start * IH, sizeof(float),
                                   (size_t)NUM_PATCHES * IH, fa);
                            fclose(fa);
                        }
                        free(ao);
                    }
                }
                double t_pre2 = h3_now_s();
                wubumm_vk_queue_wait(vk);
                double t_end = h3_now_s();
                /* A2 falsification: split the non-kernel time into the two drains and the CUDA
                 * span between them. If the drains are cheap, the 53 ms is not synchronisation
                 * and the timeline-semaphore design is unnecessary. */
                if (getenv("H3_TIMING"))
                    fprintf(stderr, "ATTN-SYNC: drain1=%.2fms cuda_span=%.2fms drain2=%.2fms total=%.2fms\n",
                            (t_wait1 - tc0) * 1000.0, (t_pre2 - t_wait1) * 1000.0,
                            (t_end - t_pre2) * 1000.0, (t_end - tc0) * 1000.0);
                fprintf(stderr, "CUDA_INTEROP: host-side call %.1f ms\n", (h3_now_s()-tc0)*1000.0);
            } else if (use_cuda_attn) {
                size_t ab = qkv_bytes;
                float *hq = (float *)malloc(ab), *hk = (float *)malloc(ab),
                      *hv = (float *)malloc(ab), *ho = (float *)malloc(ab);
                if (hq && hk && hv && ho) {
                    wubumm_vk_buf_download(vk, gpu_q, hq, ab);
                    wubumm_vk_buf_download(vk, gpu_k, hk, ab);
                    wubumm_vk_buf_download(vk, gpu_v, hv, ab);
                    int rc = cuda_h3_attn_f32(hq, hk, hv, ho, total_tokens, HEADS, HDIM);
                    if (rc == 0) wubumm_vk_buf_upload(vk, gpu_attn_buf, ho, ab);
                    else fprintf(stderr, "CUDA_ATTN: failed rc=%d\n", rc);
                }
                free(hq); free(hk); free(hv); free(ho);
            } else if (use_sla) {
                sla_precompute(vk, gpu_q, gpu_k, gpu_v, gpu_sla_lut, gpu_sla_h, gpu_sla_z,
                               total_tokens, HEADS, HDIM, IH, qkv_bytes);
                { int N = total_tokens;
                  int chunk_N = getenv("H3_ATTN_CHUNK") ? atoi(getenv("H3_ATTN_CHUNK")) : 200;
                  if (chunk_N < 1) chunk_N = 200;
                  int n_chunks = (N + chunk_N - 1) / chunk_N;
                  for (int c = 0; c < n_chunks; c++) {
                      int sq = c * chunk_N, eq = sq + chunk_N; if (eq > N) eq = N;
                      uint32_t sp[] = {(uint32_t)sq, (uint32_t)eq, (uint32_t)HEADS, (uint32_t)HDIM,
                                       (uint32_t)IH, (uint32_t)N, (uint32_t)SLA_TOPK, (uint32_t)SLA_BLK};
                      wubumm_vk_buf_t *sb[] = {gpu_q, gpu_k, gpu_v, gpu_sla_lut,
                                               gpu_sla_h, gpu_sla_z, gpu_attn_buf};
                      wubumm_vk_dispatch(vk, SHADER_SLA_ATTN, sb, 7, sp, 8, eq-sq, HEADS, 1);
                  }
                }
            } else {
                { int N = total_tokens;
              int chunk_N = getenv("H3_ATTN_CHUNK") ? atoi(getenv("H3_ATTN_CHUNK")) : 200;
              if (chunk_N < 1) chunk_N = 200;
              int n_chunks = (N + chunk_N - 1) / chunk_N;
              for (int c = 0; c < n_chunks; c++) {
                  int sq = c * chunk_N, eq = sq + chunk_N; if (eq > N) eq = N;
                  uint32_t p[] = {(uint32_t)sq, (uint32_t)eq, (uint32_t)HEADS, (uint32_t)HDIM, (uint32_t)IH, (uint32_t)N};
                  wubumm_vk_buf_t *bufs[] = {gpu_q, gpu_k, gpu_v, gpu_attn_buf};
                      wubumm_vk_dispatch(vk, SHADER_H3_ATTN_V6, bufs, 4, p, 6, eq-sq, HEADS, 1);
              }
            }
            }
                  { static int attnstat_done = 0;
                  if (!attnstat_done && getenv("H3_ATTNSTAT")) {
                      attnstat_done = 1;
                      /* Does the attention output actually depend on the token? If every row is the
                       * same, attention is a no-op and each token only sees position-wise ops. */
                      float *st = (float*)malloc((size_t)total_tokens * IH * sizeof(float));
                      wubumm_vk_buf_download(vk, gpu_attn_buf, st, (size_t)total_tokens * IH * sizeof(float));
                      double ss = 0; for (long i = 0; i < (long)total_tokens * IH; i++) ss += (double)st[i]*st[i];
                      double r0 = 0, dd = 0;
                      for (int d = 0; d < IH; d++) r0 += (double)st[d]*st[d];
                      r0 = sqrt(r0 / IH);
                      for (int r = 1; r < total_tokens; r++) {
                          double s2 = 0; for (int d = 0; d < IH; d++) s2 += fabs(st[(size_t)r*IH+d] - st[d]);
                          dd += s2 / IH;
                      }
                      dd /= (double)(total_tokens - 1);
                      fprintf(stderr, "ATTNSTAT block0: rms(all)=%.4f rms(row0)=%.5f mean|row_i-row0|=%.5f (%.2f%%)\n",
                              sqrt(ss / ((double)total_tokens * IH)), r0, dd, r0 > 0 ? 100.0*dd/r0 : 0.0);
                      free(st);
                  }
                  }
                  if (getenv("H3_SYNC_STAGES")) wubumm_vk_queue_wait(vk);
                  double t_out0 = h3_now_s();

                  /* Debug: after attention */
            if (do_debug) {
                float *dbg = malloc((size_t)total_tokens * IH * sizeof(float));
                wubumm_vk_buf_download(vk, gpu_attn_buf, dbg, (size_t)total_tokens * IH * sizeof(float));
                float dmin=1e30f, dmax=-1e30f;
                for (int i = 0; i < 100; i++) { if (dbg[i]<dmin) dmin=dbg[i]; if (dbg[i]>dmax) dmax=dbg[i]; }
                fprintf(stderr, "    After attention: first 100 vals range=[%.4f, %.4f]\n", dmin, dmax);
                FILE *fa = fopen("build/c_attn_buf.bin", "wb");
                fwrite(dbg, sizeof(float), NUM_PATCHES * IH, fa); fclose(fa);
                free(dbg);
            }

            /* 4. Output projection.
             * Same treatment as QKV: out_proj is the identical GEMM class (f32 tiled, ~23 ms/block)
             * and the coopmat path already runs this exact shape family at 6.11 TFLOPS as FFN-down
             * (M=896 N=5376 K=14336). ff16 is free at this point in the block and is large enough
             * (pad_rows*FD) to hold the pad_rows*IH f16 activation, so no new buffer is needed. */
            if (qkv_cmat_done && scratch_f16 && ff16 && g_f16_weights_ready) {
                const size_t o_slice = (size_t)H * IH;
                wubumm_vk_buf_t wo = *scratch_f16;
                wo.offset += (uint32_t)PAR_BY(bl) + (uint32_t)((size_t)g_out_src * sizeof(uint16_t));
                wo.size = (size_t)H * IH * sizeof(uint16_t);   /* VUID-00342 */
                wubumm_vk_f32_to_f16(vk, ff16, gpu_attn_buf, (uint32_t)((size_t)total_tokens * IH));
                const double to0 = h3_now_s();
                const int ro = wubumm_vk_gemm_coopmat_v6(vk, gpu_o, ff16, &wo,
                                                         (uint32_t)pad_rows, (uint32_t)H, (uint32_t)IH);
                if (getenv("H3_GEMM_T"))
                    fprintf(stderr, "GT bl=%d out=%.1fms\n", bl, (h3_now_s() - to0) * 1000.0);
                if (ro != 0) {
                    fprintf(stderr, "OUT-CMAT: coopmat failed (%d) - falling back\n", ro);
                    uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)H, (uint32_t)IH, 0, 0, 0};
                    wubumm_vk_buf_t *bufs[] = {gpu_attn_buf, bo, gpu_o};
                    wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, (H + 63) / 64,
                                       (total_tokens + 63) / 64, 1);
                }
                (void)o_slice;
            } else {
              uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)H, (uint32_t)IH, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_attn_buf, bo, gpu_o};
              if (getenv("H3_CONVROT_CALLS") && bl == 0)
                  fprintf(stderr, "OUTGEMM bo=%p buf=%p range=%zu A=%p C=%p\n", (void *)bo,
                          (void *)bo->buffer, bo->size, (void *)gpu_attn_buf->buffer, (void *)gpu_o->buffer);
              /* H3_GEMM_F16=1: run out_proj on gemm_tiled_f16_shader (half A, half B, float C).
               * The shader's push block is {M, N, K, offset_A, offset_B, offset_C} in ELEMENTS, so B
               * can read straight out of the shared scratch_f16 at out_src instead of needing its own
               * buffer - which is what the widen step already prepared. Default OFF: the default bytes
               * must not move, and this is the first call site wired, not a proven path. */
              /* out_proj is [H out, IH in]: A is the attention output, total_tokens wide by IH, and
               * B is the weight, H rows by IH - so K is IH, NOT H. Widening only total_tokens*H
               * elements leaves the shader reading A[row*IH + k] far past the buffer: that is an
               * out-of-bounds read and it kills the run with no message, which is exactly what
               * happened on the first attempt. Check the arena size and say so instead. */
              const char *kname = getenv("H3_GEMM_KERNEL");
              const int use_g16 = kname || (getenv("H3_GEMM_F16") ? atoi(getenv("H3_GEMM_F16")) : 0);
              int sid16 = -1;
              if (use_g16) {
                  const size_t need_a = (size_t)total_tokens * IH * sizeof(uint16_t);
                  if (!x16 || !scratch_f16) {
                      if (bl == 0) fprintf(stderr,
                          "GEMM16 SKIP: f16 activation arena absent (x16=%p scratch_f16=%p) - staying on 33\n",
                          (void *)x16, (void *)scratch_f16);
                  } else if (x16->size < need_a) {
                      if (bl == 0) fprintf(stderr,
                          "GEMM16 SKIP: activation arena too small (%zu < %zu needed for %u x %u) - staying on 33\n",
                          (size_t)x16->size, need_a, (uint32_t)total_tokens, (uint32_t)IH);
                  } else {
                      sid16 = wubumm_vk_shader_id_by_name(vk, kname ? kname : "gemm_tiled_f16_shader");
                      if (sid16 <= 0 && bl == 0)
                          fprintf(stderr, "GEMM16 SKIP: no shader named %s - staying on 33\n",
                                  kname ? kname : "gemm_tiled_f16_shader");
                  }
              }
              if (sid16 > 0) {
                  /* Dedicated f16 weight buffer with offset_B = 0, NOT a view into scratch_f16.
                   * Binding the whole ~770 MB block scratch and addressing into it is the
                   * maxStorageBufferRange hazard; every shader-33 call uses a dedicated weight buffer
                   * and the standalone bench that passes v7 does too. Make this call structurally
                   * identical to the passing case before blaming the kernel again. */
                  wubumm_vk_buf_t *bo16 = g_bo16;
                  if (!bo16 && bl == 0)
                      fprintf(stderr, "GEMM16 SKIP: dedicated f16 weight buffer alloc failed - staying on 33\n");
                  uint32_t pf[] = {(uint32_t)total_tokens, (uint32_t)H, (uint32_t)IH,
                                   0u, 0u, 0u};
                  wubumm_vk_buf_t *bf[] = {x16, bo16, gpu_o};
                  /* H3_GEMM_F32IN=1 selects a kernel whose A/B are float storage buffers. It binds the raw
                   * attention output and the raw f32 weights, so both widens are skipped entirely. */
                  static int g_f32in = -1;
                  if (g_f32in < 0) { const char *e = getenv("H3_GEMM_F32IN"); g_f32in = e ? atoi(e) : 0; }
                  if (g_f32in) { bf[0] = gpu_attn_buf; bf[1] = bo; }
                  if (bo16) {
                      if (bl == 0) fprintf(stderr, "GEMM16 T1 f32in=%d\n", g_f32in);
                      if (!g_f32in)
                      wubumm_vk_widen_f16(vk, x16, gpu_attn_buf,
                                          (uint32_t)((size_t)total_tokens * IH), 0, 0);
                      /* Force the fence wait here, not at the end: "dispatch returned" only proves
                       * submission. If this never returns, the widen reading CUDA-written memory is the
                       * call that never retires - not the GEMM. */
                      wubumm_vk_queue_wait(vk);
                      if (bl == 0) fprintf(stderr, "GEMM16 T2 widen A RETIRED\n");
                      if (!g_f32in)
                      wubumm_vk_widen_f16(vk, bo16, bo, (uint32_t)((size_t)H * IH), 0, 0);
                      /* NO fence here. The weight buffer was written by Vulkan, not by CUDA, and the
                       * widen and the GEMM that consumes it go to the same queue, which executes in
                       * submission order - so the dependency is already guaranteed. This fence was
                       * diagnostic scaffolding and cost a full GPU drain on every block; keep it only
                       * when explicitly tracing. The A-widen above DOES keep its fence because that
                       * source buffer is written by the CUDA interop path. */
                      if (getenv("H3_GEMM_TRACE")) {
                          wubumm_vk_queue_wait(vk);
                      }
                      if (bl == 0) fprintf(stderr,
                          "GEMM16 T3 widen W done, dispatching %dx%d | bytes A=%zu (need %zu) W=%zu (need %zu) C=%zu (need %zu)\n",
                          (H + 127) / 128, (total_tokens + 127) / 128,
                          (size_t)x16->size, (size_t)total_tokens * IH * 2,
                          (size_t)bo16->size, (size_t)H * IH * 2,
                          (size_t)gpu_o->size, (size_t)total_tokens * H * 4);
                      if (bl == 0) fprintf(stderr,
                          "GEMM16 push M=%u N=%u K=%u (IH=%u tokens=%u H=%u)\n",
                          pf[0], pf[1], pf[2], (uint32_t)IH, (uint32_t)total_tokens, (uint32_t)H);
                      /* Launch the tile size the selected kernel actually uses; v7 is 128, v8 and
                       * the f16 kernel are 64. Wrong tile = uncovered outputs, so this is read from
                       * the environment next to the kernel name rather than assumed. */
                      static uint32_t g_tile16 = 0;
                      if (!g_tile16) {
                          const char *ts = getenv("H3_GEMM_TILE");
                          g_tile16 = ts ? (uint32_t)atoi(ts) : 64u;
                          if (!g_tile16) g_tile16 = 64u;
                      }
                      wubumm_vk_dispatch(vk, sid16, bf, 3, pf, 6,
                                         (H + g_tile16 - 1) / g_tile16,
                                         (total_tokens + g_tile16 - 1) / g_tile16, 1);
                      if (bl == 0) { wubumm_vk_queue_wait(vk);
                          fprintf(stderr, "GEMM16 T4b GEMM RETIRED\n"); }
                      if (bl == 0) { fprintf(stderr, "GEMM16 T4 dispatch returned\n"); fflush(stderr); }
                  } else {
                      /* never leave the GEMM unexecuted: fall back to the reference kernel */
                      wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, (H + 63) / 64, (total_tokens + 63) / 64, 1);
                  }
                  if (bl == 0) {
                      /* Flush every step: with stderr redirected, the CRT block-buffers it, so a missing
                       * print proves nothing about how far the code got. That ambiguity cost a diagnosis. */
                      /* A/B RESULT: with this %s removed the run completed; with it as a plain %s the
                       * run died inside vfprintf (ASAN: h3vk2_safetensors_v2.c:3671). Every name
                       * registered is a string literal, so the argument cannot dangle - which leaves a
                       * runaway scan: vfprintf walks a string with no terminator it can trust. Bounding
                       * the conversion at 63 characters makes that impossible while keeping the
                       * diagnostic, so the next run tells us whether the string was the cause or whether
                       * this call was merely where unrelated corruption surfaced. */
                      const char *nm16 = wubumm_vk_shader_name(sid16);
                      fprintf(stderr, "GEMM16: out_proj on shader %d (%.63s) offB=%u\n",
                              sid16, nm16 ? nm16 : "?", (uint32_t)g_out_src);
                      fflush(stderr);
                  }
              } else {
                  wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, (H + 63) / 64, (total_tokens + 63) / 64, 1);
              }
            }
            if (getenv("H3_SYNC_STAGES")) wubumm_vk_queue_wait(vk);
            double t_ffn0 = h3_now_s();

            /* Debug: after output proj */
            if (do_debug) {
                float *dbg = malloc(x_bytes);
                wubumm_vk_buf_download(vk, gpu_o, dbg, x_bytes);
                if (step == 0 && bl_logical == 0) { FILE *fd = fopen("build/c_outproj_full.bin", "wb");
                  if (fd) { fwrite(dbg, 1, x_bytes, fd); fclose(fd); } }
                float dmin=1e30f, dmax=-1e30f;
                for (int i = 0; i < 100; i++) { if (dbg[i]<dmin) dmin=dbg[i]; if (dbg[i]>dmax) dmax=dbg[i]; }
                fprintf(stderr, "    After out_proj: first 100 vals range=[%.4f, %.4f]\n", dmin, dmax);
                if (step == 0 && bl_logical == 0) { FILE *fo = fopen("build/c_out_proj.bin", "wb");
                  if (fo) { fwrite(dbg + (size_t)video_start * H, sizeof(float), (size_t)NUM_PATCHES * H, fo); fclose(fo); } }
                free(dbg);
            }

            /* 5. Gated residual: x += gate * o */
            /* multiply is commutative, so the table takes the b slot and o the a slot */
            { wubumm_vk_buf_t ms_ = h3_mod_slice(MOD_G_MSA, H);
              h3_mod_rows_op(vk, 1, gpu_o, &ms_, gpu_temp, total_tokens, H, text_len, MOD_MID); }
            { uint32_t p[] = {(uint32_t)(total_tokens * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_res, gpu_temp, gpu_x};
              wubumm_vk_dispatch(vk, SHADER_ELEMWISE_ADD, bufs, 3, p, 4, (total_tokens*H+255)/256, 1, 1); }
            wubumm_vk_buf_copy(vk, gpu_res, gpu_x, x_bytes); /* keep res1 for MLP residual */

            /* Debug: after attn residual */
            if (do_debug) {
                float *dbg = malloc(x_bytes);
                wubumm_vk_buf_download(vk, gpu_x, dbg, x_bytes);
                /* H3_DUMP_STAGE: write the residual after the attention branch (x1 = x + gate_msa*attn). This is
                 * the boundary that splits any block-level error into "attention side" vs "MLP side": the oracle
                 * recomputes x1 from the same weights and inputs, and whichever side diverges first is the defect. */
                if (getenv("H3_DUMP_STAGE")) {
                    dump_prov("x1_attn", dbg, x_bytes, step, bl_logical);
                }
                float dmin=1e30f, dmax=-1e30f;
                for (int i = 0; i < NUM_PATCHES * H; i++) {
                    if (dbg[i] < dmin) dmin = dbg[i];
                    if (dbg[i] > dmax) dmax = dbg[i];
                }
                fprintf(stderr, "    After attn residual: full range=[%.4f, %.4f]\n", dmin, dmax);
                /* video rows start at video_start; dumping from offset 0 mixes text rows into the
                 * file, which compares as cos 0.42 against a correctly-sliced reference and looks
                 * exactly like an attention bug. c_modulated already offsets this way. */
                FILE *fr = (step == 0 && bl_logical == 0) ? fopen("build/c_res1.bin", "wb") : NULL;
                if (fr) {
                    fwrite(dbg + (size_t)video_start * H, sizeof(float), (size_t)NUM_PATCHES * H, fr);
                    fclose(fr);
                }
                free(dbg);
            }

                        XSTAT("after-attn");
            /* === MLP BRANCH === */
            /* 6a. RMSNorm (norm2) — GPU shader 43 (rmsnorm_generic, supports H>4096) */
            /* H3_XH2=1 also dumps the PRE-modulation stream. h2 is computed from this array, not from the
             * block input, so evaluating a modulation formula against the block input (L242) was invalid -
             * rmsnorm drops magnitude but not direction. This gives the array the formulas actually see. */
            if (getenv("H3_XH2") && bl_logical == start_bl) {
                size_t _n = (size_t)total_tokens * (size_t)H;
                float *_p = malloc(_n * sizeof(float));
                wubumm_vk_buf_download(vk, gpu_x, _p, _n * sizeof(float));
                { FILE *fp = fopen("build/x_premlp.bin", "wb"); fwrite(_p, 1, _n * sizeof(float), fp); fclose(fp); }
                free(_p);
            }
            wubumm_vk_rmsnorm(vk, gpu_x, norm2_w, gpu_rms_out, (uint32_t)total_tokens, H);
            /* Swap: gpu_x = gpu_rms_out for subsequent operations */
            { wubumm_vk_buf_t *tmp = gpu_x; gpu_x = gpu_rms_out; gpu_rms_out = tmp; }
            /* 6b. Modulate: x = x * (1 + scale_mlp) + shift_mlp */
            { wubumm_vk_buf_t ms_ = h3_mod_slice(MOD_S_MLP, H);
              h3_mod_rows_op(vk, 1, gpu_x, &ms_, gpu_x, total_tokens, H, text_len, MOD_MID); }
            { wubumm_vk_buf_t ms_ = h3_mod_slice(MOD_SC_MLP, H);
              h3_mod_rows_op(vk, 0, gpu_x, &ms_, gpu_x, total_tokens, H, text_len, MOD_MID); }

            /* Debug: after second AdaLN modulate */
            if (do_debug) {
                float *dbg = malloc(x_bytes);
                wubumm_vk_buf_download(vk, gpu_x, dbg, x_bytes);
                { FILE *fh = fopen("build/c_h2.bin", "wb");
                  fwrite(dbg, 1, x_bytes, fh); fclose(fh); }
                float dmin=1e30f, dmax=-1e30f;
                for (int i = 0; i < NUM_PATCHES * H; i++) { if (dbg[i]<dmin) dmin=dbg[i]; if (dbg[i]>dmax) dmax=dbg[i]; }
                fprintf(stderr, "    After AdaLN MLP: full range=[%.4f, %.4f]\n", dmin, dmax);
                free(dbg);
            }

            double ff0 = h3_now_s();
            /* H3_XH2=1: dump the modulated FFN input. The MLP branch normalises into gpu_x and then does
             * MUL by gpu_s_mlp followed by ADD of gpu_sc_mlp - that is h2 = norm*shift + scale, whereas the
             * reference computes h2 = norm*(1+scale) + shift. If the engine's h2 is ~3.6x the reference's
             * 0.0779 for block 0, the modulation operand order is the defect. */
            if (getenv("H3_XH2") && bl_logical == start_bl) {
                size_t _n = (size_t)total_tokens * (size_t)H;
                float *_h = malloc(_n * sizeof(float));
                wubumm_vk_buf_download(vk, gpu_x, _h, _n * sizeof(float));
                { FILE *fh = fopen("build/xh2.bin", "wb"); fwrite(_h, 1, _n * sizeof(float), fh); fclose(fh); }
                free(_h);
            }
            /* 7. FFN gate + up */
            /* The int8 request must select this branch on its own. At low-VRAM level 2 the f16
             * expansion of fc1 does not exist by design, so bw.fc1_f16 is null and the old
             * condition fell through to the shader-33 path, which binds bfg/bf1 - buffers that
             * also do not exist - and segfaulted on the null handle. A mode defined by the
             * ABSENCE of a tensor cannot be gated on the presence of that tensor. */
            /* FFN token chunking (H3_FFN_CHUNK rows, 128-multiple): the staging buffers
             * (x16/ff16/gate_p/up_p/gpu_ff) are sized by chunk rows at alloc; sweep row
             * chunks with offset views so 720p staging drops 5.8 GB -> ~2 GB. All FFN
             * math is row-local, so results are bit-identical per row. do_debug/H3_CANARY
             * force a single chunk (their full-buffer dump/poison paths assume whole rows). */
            const uint32_t ffn_chunk = (ffn_chunk_env > 0 && !getenv("H3_CANARY") && !(do_debug && !getenv("H3_FFN_CHUNK")))
                                       ? (uint32_t)ffn_chunk_env : (uint32_t)pad_rows;
            double ff1 = 0, ff2 = 0;  /* declared here: TIMING reads them after the loop */
            for (uint32_t r0 = 0; r0 < (uint32_t)pad_rows; r0 += ffn_chunk) {
                uint32_t rows_c = ffn_chunk;
                if (r0 + rows_c > (uint32_t)pad_rows) rows_c = (uint32_t)pad_rows - r0;
                uint32_t real_c = 0;
                if (r0 < (uint32_t)total_tokens) {
                    real_c = rows_c;
                    if (r0 + real_c > (uint32_t)total_tokens) real_c = (uint32_t)total_tokens - r0;
                }
                /* Chunk staging buffers (x16/ff16/gate_p/up_p/gpu_ff) are chunk-SIZED:
                 * offset 0, reused every chunk. Only gpu_o_p and gpu_x are full-size. */
                wubumm_vk_buf_t x16v = *x16;
                wubumm_vk_buf_t ff16v = *ff16;
                wubumm_vk_buf_t gatev = *gpu_gate_p;
                wubumm_vk_buf_t upv = *gpu_up_p;
                wubumm_vk_buf_t ffv = *gpu_ff;
                wubumm_vk_buf_t ov = *gpu_o_p;     ov.offset += r0 * (uint32_t)H * 4u;
                wubumm_vk_buf_t xxv = *gpu_x;      xxv.offset += r0 * (uint32_t)H * 4u;
                wubumm_vk_buf_t *x16 = &x16v;
                wubumm_vk_buf_t *ff16 = &ff16v;
                wubumm_vk_buf_t *gpu_gate = &gatev;
                wubumm_vk_buf_t *gpu_up = &upv;
                wubumm_vk_buf_t *gpu_ff = &ffv;
                wubumm_vk_buf_t *gpu_o = &ov;
                wubumm_vk_buf_t *gpu_x = &xxv;
            const int i8raw_on = getenv("H3_GEMM_I8RAW") != NULL;
            if ((bw.fc1_f16 || g_i8_f16_ready || i8raw_on) && h3_f16) {
                if (getenv("H3_FFNSEL") || getenv("H3_TIMING"))
                    fprintf(stderr, "FFNSEL bl=%d h3_f16=%d fc1_f16=%p i8_ready=%d i8raw=%d -> branch=CM\n",
                            bl, h3_f16, (void *)bw.fc1_f16, g_i8_f16_ready, i8raw_on);
                /* tensor-core f16: one activation cast serves both gate and up.
                 * v6 zero-initialises the accumulator in-register, so no C clear is needed. */
                wubumm_vk_f32_to_f16(vk, x16, gpu_x, real_c * (uint32_t)H);
                if (rows_c > real_c) {
                    /* pad tail of this chunk (GEMMs run at rows_c incl. pad): zero the
                     * unwritten rows explicitly (same contract as the unchunked path). */
                    wubumm_vk_buf_t xt = *x16;
                    xt.offset += real_c * (uint32_t)H * sizeof(uint16_t);
                    wubumm_vk_buf_zero(vk, &xt, (size_t)(rows_c - real_c) * H * sizeof(uint16_t));
                }
                if (getenv("H3_DUMP_RT") && bl < 6)
                    fprintf(stderr, "GEMM bl=%d slot_of=%llu FG_BY=%llu fg16off=%llu -> %llu\n", bl,
                            (unsigned long long)slot_of((unsigned long long)bl),
                            (unsigned long long)FG_BY(bl),
                            (unsigned long long)fg16->offset,
                            (unsigned long long)(fg16->offset + FG_BY(bl)));
                const double tf0 = h3_now_s();
                { wubumm_vk_buf_t fg_par = *fg16; fg_par.offset += (uint32_t)FG_BY(bl);
                  if (getenv("H3_F16_VERIFY") && do_debug) {
                      /* Is the f16 weight buffer actually this block's weights? The kernel is 1e-8
                       * accurate in the bench, so production inputs are the suspect. */
                      size_t nb = (size_t)FD * H * sizeof(uint16_t);
                      wubumm_vk_queue_wait(vk);   /* instrument validity: read AFTER the work lands */
                      {
                          size_t xb = (size_t)real_c * H * sizeof(uint16_t);
                          uint16_t *dx = (uint16_t *)malloc(xb);
                          if (dx) {
                              wubumm_vk_buf_download(vk, x16, dx, xb);
                              FILE *fx = fopen("build/x16_vram.bin", "wb");
                              if (fx) { fwrite(dx, 1, xb, fx); fclose(fx); }
                              free(dx);
                          }
                      }
                      {   /* base-vs-view discriminator: same size read from fg16 offset 0 */
                          uint16_t *dvb = (uint16_t *)malloc(nb);
                          if (dvb) {
                              wubumm_vk_buf_download(vk, fg16, dvb, nb);
                              FILE *fb = fopen("build/fg16_base.bin", "wb");
                              if (fb) { fwrite(dvb, 1, nb, fb); fclose(fb); }
                              free(dvb);
                          }
                      }
                      uint16_t *dvw = (uint16_t *)malloc(nb);
                      if (dvw) {
                          wubumm_vk_buf_download(vk, &fg_par, dvw, nb);
                          FILE *fv = fopen("build/fg16_vram.bin", "wb");
                          if (fv) { fwrite(dvw, 1, nb, fv); fclose(fv); }
                          free(dvw);
                      }
                      FILE *fh2 = fopen("build/fg16_host.bin", "wb");
                      if (fh2) { fwrite(bw.fc1_f16, 1, nb, fh2); fclose(fh2); }
                  }
                  /* LOW-VRAM MODE (H3_GEMM_I8RAW=1), not a speed path. Measured: bit-identical to
                   * v10 (cos 1.000000000 / maxabs 0.000e+00) but 1,023 -> 3,094 ms per block, because
                   * a 128-row M tile re-reads the weight tile M/128 = 93 times, so the dequant is
                   * paid 93x instead of once. On a card where the 616 MB of f16 expansion is what
                   * forces x onto the PCIe bus, that trade is worth taking; on a card with room it
                   * never is. Gate half: int8 bytes [0, FD*H), scale row 0. */
                  int r_i8 = -1;
                  if (i4_fc1 && getenv("H3_GEMM_I4G") && !getenv("H3_I4G_NOGATE")) {
                      /* parity slot: block N+1 is packed into the other half, so this block's GEMMs
                       * must read the half that matches its own parity. */
                      wubumm_vk_buf_t w4g = *i4_fc1, s4g = *scg_fc1;
                      if (bl & 1) {
                          w4g.offset += (uint32_t)((size_t)FD * (size_t)H);
                          s4g.offset += (uint32_t)((size_t)(2 * FD) * (size_t)(H / h3_i4g_group()) * sizeof(float));
                      }
                      fprintf(stderr, "PARG bl=%d slot=%u ", bl, (unsigned)(bl & 1));
                      r_i8 = wubumm_vk_gemm_cmat_i4g(vk, gpu_gate, x16, &w4g, &s4g,
                                                     rows_c, FD, H, 0u, h3_i4g_group());
                      fprintf(stderr, "GTRC gate=%d ", r_i8);
                      if (getenv("H3_I4G_IMMDUMP") && do_debug) {   /* do_debug == bl_logical == start_bl, so this is the SAME block the c_ffn_gate.bin dump uses */
                          /* does the dispatch land AT ALL? wait the queue and read the buffer back right
                           * here, before SwiGLU, then compare with the post-stage dump (which equals v6). */
                          wubumm_vk_queue_wait(vk);
                          {   /* AFTER the dispatch: this is what the GEMM actually consumed */
                              size_t nb2 = (size_t)FD * H * sizeof(uint16_t);
                              uint16_t *dwa = (uint16_t *)malloc(nb2);
                              if (dwa) {
                                  wubumm_vk_buf_download(vk, &fg_par, dwa, nb2);
                                  FILE *fa = fopen("build/fg16_after.bin", "wb");
                                  if (fa) { fwrite(dwa, 1, nb2, fa); fclose(fa); }
                                  free(dwa);
                              }
                          }
                          float *dq = (float *)malloc((size_t)total_tokens * FD * sizeof(float));
                          if (dq) {
                              wubumm_vk_buf_download(vk, gpu_gate, dq, (size_t)total_tokens * FD * sizeof(float));
                              FILE *fq = fopen("build/gate_i4_imm.bin", "wb");
                              if (fq) { fwrite(dq, sizeof(float), (size_t)total_tokens * FD, fq); fclose(fq); }
                              free(dq);
                          }
                      }
                  }
                  else if (getenv("H3_GEMM_I8RAW"))
                      r_i8 = wubumm_vk_gemm_cmat_i8raw(vk, gpu_gate, x16, i8_fc1, sc_fc1,
                                                       rows_c, FD, H, 0u);
                  if (getenv("H3_FFNSEL") || getenv("H3_TIMING"))
                      fprintf(stderr, "GATER r_i8=%d i4_fc1=%p\n", r_i8, (void *)i4_fc1);
                  if (r_i8 != 0) {
                      if (getenv("H3_GEMM_I8RAW"))
                          fprintf(stderr, "I8RAW gate rc=%d - falling back to v6\n", r_i8);
                      wubumm_vk_gemm_coopmat_v6(vk, gpu_gate, x16, &fg_par, rows_c, FD, H);
                  } }
                if (getenv("H3_BFG_DUMP") && do_debug) {
                /* The tensor-core FFN binds bfg/bf1 (widened f16), NOT fg16. Dump the real store. */
                wubumm_vk_queue_wait(vk);
                size_t nbb = (size_t)FD * H * sizeof(uint16_t);
                uint16_t *dbg2 = (uint16_t *)malloc(nbb);
                if (dbg2) {
                    wubumm_vk_buf_download(vk, bfg, dbg2, nbb);
                    FILE *fb2 = fopen("build/bfg_dump.bin", "wb");
                    if (fb2) { fwrite(dbg2, 1, nbb, fb2); fclose(fb2); }
                    free(dbg2);
                    fprintf(stderr, "HANDLES bfg=(%p,%zu) f1=(%p,%zu) f2=(%p,%zu) fg16=(%p,%zu) scratch=(%p,%zu)\n",
                            bfg ? (void *)bfg->buffer : NULL, bfg ? (size_t)bfg->offset : (size_t)0,
                            f1_16 ? (void *)f1_16->buffer : NULL, f1_16 ? (size_t)f1_16->offset : (size_t)0,
                            f2_16 ? (void *)f2_16->buffer : NULL, f2_16 ? (size_t)f2_16->offset : (size_t)0,
                            fg16 ? (void *)fg16->buffer : NULL, fg16 ? (size_t)fg16->offset : (size_t)0,
                            scratch_f16 ? (void *)scratch_f16->buffer : NULL, scratch_f16 ? (size_t)scratch_f16->offset : (size_t)0);
                    fprintf(stderr, "BFGDUMP done (%zu bytes)\n", nbb);
                }
            }
            if (getenv("H3_CANARY")) {
                /* Discriminator: poison gpu_gate AFTER the FFN branch. If the final latent contains
                 * NaN, this branch is the live producer of gpu_ff. If it is finite, the branch is
                 * dead code and the real FFN producer is elsewhere. */
                size_t nbcan = (size_t)pad_rows * FD * sizeof(float);
                float *nanc = (float *)malloc(nbcan);
                if (nanc) {
                    for (size_t z = 0; z < nbcan / sizeof(float); z++) { unsigned bits = 0x7FC00000u; float fv; memcpy(&fv, &bits, 4); nanc[z] = fv; }
                    wubumm_vk_buf_upload(vk, gpu_gate, nanc, nbcan);
                    free(nanc);
                    fprintf(stderr, "CANARY gpu_gate poisoned (%.1f MB)\n", (double)nbcan / 1048576.0);
                }
            }
            if (getenv("H3_F16_AFTER_DUMP") && do_debug) {
                /* after the gate GEMM has been recorded for whichever path ran: what did it consume? */
                wubumm_vk_queue_wait(vk);
                size_t nb3 = (size_t)FD * H * sizeof(uint16_t);
                uint16_t *dwx = (uint16_t *)malloc(nb3);
                if (dwx) {
                    wubumm_vk_buf_t fgv = *fg16; fgv.offset += (uint32_t)FG_BY(bl);
                    wubumm_vk_buf_download(vk, &fgv, dwx, nb3);
                    FILE *fa = fopen("build/fg16_after.bin", "wb");
                    if (fa) { fwrite(dwx, 1, nb3, fa); fclose(fa); }
                    free(dwx);
                }
            }
            { wubumm_vk_buf_t f1_par = *f1_16; f1_par.offset += (uint32_t)F1_BY(bl);
                  /* up half: int8 bytes [FD*H, 2*FD*H), scale rows start at FD */
                  wubumm_vk_buf_t w8u = *i8_fc1; w8u.offset += (uint32_t)(FD * H);
                  int r_i8u = -1;
                  if (i4_fc1 && getenv("H3_GEMM_I4G") && !getenv("H3_I4G_NOUP")) {
                      /* W4A8: rows FD..2FD of the packed fc1, i.e. FD*(H/2) bytes in; scale rows
                       * start at FD because the scale table is [2*FD, H/64]. */
                      wubumm_vk_buf_t w4u = *i4_fc1, s4u = *scg_fc1;
                      const uint32_t ng1 = (uint32_t)(H / h3_i4g_group());
                      /* the packed WEIGHTS are split by row (up lives at row FD), but the SCALE table is
                       * addressed by pc.scale_row_offset inside the kernel - shifting the buffer as well
                       * made the kernel read row 2*FD and wrap into the other slot (cos 0.6417 -> 0.9829
                       * only after the parity fix; this is the second half of that bug). */
                      w4u.offset += (uint32_t)((size_t)FD * (size_t)(H / 2));
                      if (bl & 1) {
                          w4u.offset += (uint32_t)((size_t)FD * (size_t)H);
                          s4u.offset += (uint32_t)((size_t)(2 * FD) * ng1 * sizeof(float));
                      }
                      r_i8u = wubumm_vk_gemm_cmat_i4g(vk, gpu_up, x16, &w4u, &s4u,
                                                      rows_c, FD, H, (uint32_t)FD, h3_i4g_group());
                      fprintf(stderr, "GTRC up=%d ", r_i8u);
                  } else if (getenv("H3_GEMM_I8RAW"))
                      r_i8u = wubumm_vk_gemm_cmat_i8raw(vk, gpu_up, x16, &w8u, sc_fc1,
                                                        rows_c, FD, H, (uint32_t)FD);
                  if (r_i8u != 0) {
                      if (getenv("H3_GEMM_I8RAW"))
                          fprintf(stderr, "I8RAW up rc=%d - falling back to v6\n", r_i8u);
                      wubumm_vk_gemm_coopmat_v6(vk, gpu_up, x16, &f1_par, rows_c, FD, H);
                  } }
                if (getenv("H3_GEMM_T"))
                    fprintf(stderr, "GT bl=%d fc1=%.1fms\n", bl, (h3_now_s() - tf0) * 1000.0);
            } else {
            { uint32_t p[] = {real_c, (uint32_t)FD, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bfg, gpu_gate};
              fprintf(stderr, "ELSE33 bl=%d ", bl);
              wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, (FD + 63) / 64, (real_c + 63) / 64, 1); }
            { uint32_t p[] = {real_c, (uint32_t)FD, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bf1, gpu_up};
              wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, (FD + 63) / 64, (real_c + 63) / 64, 1); }
            }

            if (getenv("H3_SYNC_STAGES")) wubumm_vk_queue_wait(vk);
            ff1 = h3_now_s();
            /* Debug: after FFN gate/up */
            if (do_debug) {
                float *dbg = malloc((size_t)total_tokens * FD * sizeof(float));
                wubumm_vk_buf_download(vk, gpu_gate, dbg, (size_t)real_c * FD * sizeof(float));
                float dmin=1e30f, dmax=-1e30f;
                for (int i = 0; i < (int)real_c * FD; i++) { if (dbg[i]<dmin) dmin=dbg[i]; if (dbg[i]>dmax) dmax=dbg[i]; }
                fprintf(stderr, "    After FFN gate: full range=[%.4f, %.4f]\n", dmin, dmax);
                { FILE *fg = fopen("build/c_ffn_gate.bin", "wb");
                  fwrite(dbg, sizeof(float), (size_t)real_c * FD, fg); fclose(fg); }
                wubumm_vk_buf_download(vk, gpu_up, dbg, (size_t)real_c * FD * sizeof(float));
                { FILE *fu = fopen("build/c_ffn_up.bin", "wb");
                  fwrite(dbg, 1, (size_t)real_c * FD * sizeof(float), fu); fclose(fu); }
                dmin=1e30f; dmax=-1e30f;
                for (int i = 0; i < (int)real_c * FD; i++) { if (dbg[i]<dmin) dmin=dbg[i]; if (dbg[i]>dmax) dmax=dbg[i]; }
                fprintf(stderr, "    After FFN up: full range=[%.4f, %.4f]\n", dmin, dmax);
                free(dbg);
            }

            /* 8. SwiGLU */
            { uint32_t p[] = {(uint32_t)((size_t)real_c * FD), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_gate, gpu_up, gpu_ff};
              wubumm_vk_dispatch(vk, SHADER_SWIGLU, bufs, 3, p, 4, ((size_t)real_c*FD+255)/256, 1, 1); }

            if (getenv("H3_SYNC_STAGES")) wubumm_vk_queue_wait(vk);
            ff2 = h3_now_s();
            /* Debug: after SwiGLU */
            if (do_debug) {
                float *dbg = malloc((size_t)total_tokens * FD * sizeof(float));
                wubumm_vk_buf_download(vk, gpu_ff, dbg, (size_t)real_c * FD * sizeof(float));
                { FILE *fs = fopen("build/c_swiglu.bin", "wb");
                  fwrite(dbg, 1, (size_t)real_c * FD * sizeof(float), fs); fclose(fs); }
                float dmin=1e30f, dmax=-1e30f;
                for (int i = 0; i < (int)real_c * FD; i++) { if (dbg[i]<dmin) dmin=dbg[i]; if (dbg[i]>dmax) dmax=dbg[i]; }
                fprintf(stderr, "    After SwiGLU: full range=[%.4f, %.4f]\n", dmin, dmax);
                free(dbg);
            }

            /* 9. FFN down */
            if ((bw.fc2_f16 || g_i8_f16_ready) && h3_f16) {
                wubumm_vk_f32_to_f16(vk, ff16, gpu_ff, real_c * (uint32_t)FD);
                /* gpu_o is the chunk-loop shadow (ov, offset into full gpu_o_p) */
                const double t2f0 = h3_now_s();
                { /* Level 2 reads fc2 straight from int8, so f2_16 does not exist and must never be
                   * dereferenced - take the branch before touching the view. */
                  int r_fc2 = -1;
                  /* H3_FC2_I8RAW runs the fc2-from-int8 GEMM at level 1 too, where f2_16 DOES
                   * exist and the coopmat_v6 result is the known-good answer. If level 1 with
                   * this flag still matches a26, the kernel is fine at N=H/K=FD and level 2's
                   * divergence is elsewhere; if it breaks, the bug is in this call. */
                  if (i4_fc2 && getenv("H3_GEMM_I4G") && !getenv("H3_I4G_NOFC2")) {
                      wubumm_vk_buf_t w4f = *i4_fc2, s4f = *scg_fc2;
                      const uint32_t ng2 = (uint32_t)(FD / h3_i4g_group());
                      if (bl & 1) {
                          w4f.offset += (uint32_t)((size_t)FD * (size_t)H / 2u);
                          s4f.offset += (uint32_t)((size_t)H * ng2 * sizeof(float));
                      }
                      r_fc2 = wubumm_vk_gemm_cmat_i4g(vk, gpu_o, ff16, &w4f, &s4f,
                                          rows_c, H, FD, 0u, h3_i4g_group());
                  } else if (g_h3_lv2 || getenv("H3_FC2_I8RAW")) {
                      r_fc2 = wubumm_vk_gemm_cmat_i8raw(vk, gpu_o, ff16, i8_fc2, sc_fc2,
                                          rows_c, H, FD, 0u);
                  } else {
                      wubumm_vk_buf_t f2_par = *f2_16; f2_par.offset += (uint32_t)F2_BY(bl);
                      r_fc2 = wubumm_vk_gemm_coopmat_v6(vk, gpu_o, ff16, &f2_par,
                                                        rows_c, H, FD);
                  }
                  if (r_fc2 != 0) {
                      fprintf(stderr, "FFN fc2 GEMM failed rc=%d (lv2=%d)\n", r_fc2, g_h3_lv2);
                      return -42;
                  } }
                if (getenv("H3_GEMM_T"))
                    fprintf(stderr, "GT bl=%d fc2=%.1fms\n", bl, (h3_now_s() - t2f0) * 1000.0);
            } else {
            { uint32_t p[] = {real_c, (uint32_t)H, (uint32_t)FD, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_ff, bf2, gpu_o};
              wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, (H + 63) / 64, (real_c + 63) / 64, 1); }
            }
            } /* FFN token chunk loop */
            gpu_o = gpu_o_p; gpu_gate = gpu_gate_p; gpu_up = gpu_up_p;  /* residual/debug read the outer aliases */

            if (getenv("H3_SYNC_STAGES")) wubumm_vk_queue_wait(vk);
            double ff3 = h3_now_s();
            /* Debug: after FFN down and gate */
            if (do_debug) {
                float *dbg = malloc(x_bytes);
                wubumm_vk_buf_download(vk, gpu_o, dbg, x_bytes);
                { FILE *fd = fopen("build/c_ffn_down.bin", "wb");
                  fwrite(dbg, 1, x_bytes, fd); fclose(fd); }
                float dmin=1e30f, dmax=-1e30f;
                for (int i = 0; i < NUM_PATCHES * H; i++) { if (dbg[i]<dmin) dmin=dbg[i]; if (dbg[i]>dmax) dmax=dbg[i]; }
                fprintf(stderr, "    After FFN down: full range=[%.4f, %.4f]\n", dmin, dmax);
                if (gpu_g_mlp) wubumm_vk_buf_download(vk, gpu_g_mlp, dbg, x_bytes);
                dmin=1e30f; dmax=-1e30f;
                for (int i = 0; i < 100; i++) { if (dbg[i]<dmin) dmin=dbg[i]; if (dbg[i]>dmax) dmax=dbg[i]; }
                fprintf(stderr, "    Gate MLP: first 100 vals range=[%.4f, %.4f]\n", dmin, dmax);
                free(dbg);
            }

            /* 10. Gated residual */
            /* multiply is commutative, so the table takes the b slot and o the a slot */
            { wubumm_vk_buf_t ms_g_mlp = h3_mod_slice(MOD_G_MLP, H);
              h3_mod_rows_op(vk, 1, gpu_o, &ms_g_mlp, gpu_temp, total_tokens, H, text_len, MOD_MID); }
            /* H3_XDL=1: dump the stage-10 multiply's inputs and output so the gate's INDEXING can be
             * settled by arithmetic instead of inference. The gated residual is x = res + gate*o, and
             * the measured effective gate is ~1 for text rows and ~2e-3 for video rows in one dispatch,
             * which is only possible if the shader reads the gate with a per-token stride. Comparing
             * temp[i] against gate[i%H]*o[i] versus gate[i]*o[i] distinguishes those two directly. */
            if (getenv("H3_XDL") && bl_logical == start_bl) {
                size_t _n = (size_t)total_tokens * (size_t)H;
                float *_g = malloc((size_t)H * sizeof(float));
                float *_o = malloc(_n * sizeof(float));
                float *_t = malloc(_n * sizeof(float));
                if (gpu_g_mlp) wubumm_vk_buf_download(vk, gpu_g_mlp, _g, (size_t)H * sizeof(float));
                wubumm_vk_buf_download(vk, gpu_o, _o, _n * sizeof(float));
                wubumm_vk_buf_download(vk, gpu_temp, _t, _n * sizeof(float));
                { FILE *f1 = fopen("build/xdl_g.bin", "wb"); fwrite(_g, 1, (size_t)H * sizeof(float), f1); fclose(f1);
                  FILE *f2 = fopen("build/xdl_o.bin", "wb"); fwrite(_o, 1, _n * sizeof(float), f2); fclose(f2);
                  FILE *f3 = fopen("build/xdl_t.bin", "wb"); fwrite(_t, 1, _n * sizeof(float), f3); fclose(f3); }
                free(_g); free(_o); free(_t);
            }
            { uint32_t p[] = {(uint32_t)(total_tokens * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_res, gpu_temp, gpu_x};
              wubumm_vk_dispatch(vk, SHADER_ELEMWISE_ADD, bufs, 3, p, 4, (total_tokens*H+255)/256, 1, 1); }
            XSTAT("after-ffn");

            /* Debug: after mlp residual */
            if (do_debug) {
                float *dbg = malloc(x_bytes);
                wubumm_vk_buf_download(vk, gpu_x, dbg, x_bytes);
                float dmin=1e30f, dmax=-1e30f;
                for (int i = 0; i < 100; i++) { if (dbg[i]<dmin) dmin=dbg[i]; if (dbg[i]>dmax) dmax=dbg[i]; }
                fprintf(stderr, "    After mlp residual: first 100 vals range=[%.4f, %.4f]\n", dmin, dmax);
                free(dbg);
            }

            if (getenv("H3_SYNC_STAGES")) wubumm_vk_queue_wait(vk);
            wubumm_vk_record_flush(vk);   /* one submit, one fence for the whole block */
            double t_compute_done = h3_now_s();
            g_t_prev_done = t_compute_done;
            if (getenv("H3_TIMING")) {
            {
                extern double wubumm_vk_dp_desc(void), wubumm_vk_dp_wait(void);
                extern double wubumm_vk_dp_rec(void), wubumm_vk_dp_sub(void), wubumm_vk_dp_clean(void);
                fprintf(stderr, "    TIMING block %d load+upload=%.2fms compute=%.2fms dispatches=%d\n",
                        bl + 1, (t_upload_done - t_load0) * 1000.0,
                        (t_compute_done - t_compute0) * 1000.0,
                        wubumm_vk_dispatch_count());
                fprintf(stderr, "      BCAST block %d %.1f ms\n", bl + 1, g_bcast_ms);
                g_bcast_ms = 0.0;
                fprintf(stderr, "      UPLOAD block %d %.1f MB\n", bl + 1, h3vk2_ub_bytes(ub) / 1048576.0);
                h3vk2_ub_reset_bytes(ub);
                fprintf(stderr, "      DP block %d desc=%.1f rec=%.1f submit=%.1f wait=%.1f clean=%.1f ms\n",
                        bl + 1, wubumm_vk_dp_desc(), wubumm_vk_dp_rec(),
                        wubumm_vk_dp_sub(), wubumm_vk_dp_wait(), wubumm_vk_dp_clean());
            }
            /* f16 safety probe: the residual stream is the one tensor that cannot go f16
             * naively. MiniMax-H3's residual peaks near 5e5 on the real model against an
             * fp16 limit of 65504, so measure OUR peak before converting anything.
             * Downloads ~20 MB at sampled blocks only. */
            if (probe_resid && (bl_logical % 13 == 0)) {
                size_t nres = (size_t)total_tokens * H;
                float *rt = (float *)malloc(nres * sizeof(float));
                if (rt) {
                    wubumm_vk_buf_download(vk, gpu_x, rt, nres * sizeof(float));
                    float mx = 0.f; size_t nf = 0; int firstbad = -1;
                    for (size_t q = 0; q < nres; q++) {
                        if (!isfinite(rt[q])) { nf++; if (firstbad < 0) firstbad = (int)q; }
                        else { float av = fabsf(rt[q]); if (av > mx) mx = av; }
                    }
                    fprintf(stderr, "RESID block %d maxabs=%.1f nonfinite=%zu%s%d  (fp16 max 65504, %s)\n",
                            bl_logical, mx, nf, nf ? " first=" : "", nf ? firstbad : 0,
                            mx > 65504.f ? "WOULD OVERFLOW f16" : "fits f16");
                    free(rt);
                }
            }
                fprintf(stderr, "      DPBLOCK %d desc=%.2f rec=%.2f sub=%.2f wait=%.2f clean=%.2f ms\n",
                        bl + 1, wubumm_vk_dp_desc(), wubumm_vk_dp_rec(), wubumm_vk_dp_sub(),
                        wubumm_vk_dp_wait(), wubumm_vk_dp_clean());
                wubumm_vk_dp_reset();
                if (getenv("H3_STAGE_TIMING")) {
                    fprintf(stderr, "    PREQKV adaln=%.2fms copy=%.2fms norm=%.2fms mod=%.2fms\n",
                            (p_ada-t_compute0)*1000.0, (p_copy-p_ada)*1000.0,
                            (p_norm-p_copy)*1000.0, (p_mod-p_norm)*1000.0);
                    fprintf(stderr, "    FFNSPLIT gateup=%.2fms swiglu=%.2fms down=%.2fms resid=%.2fms\n",
                            (ff1-ff0)*1000.0, (ff2-ff1)*1000.0, (ff3-ff2)*1000.0,
                            (t_compute_done-ff3)*1000.0);
                    fprintf(stderr, "    STAGE qkv=%.2fms attn=%.2fms outproj=%.2fms ffn=%.2fms\n",
                            (t_att0 - t_qkv0) * 1000.0,
                            (t_out0 - t_att0) * 1000.0,
                            (t_ffn0 - t_out0) * 1000.0,
                            (t_compute_done - t_ffn0) * 1000.0);
                }
            }
            h3vk2_blockw_free(&bw);


            /* OPT-IN for the same reason as do_debug: this downloads the full latent from the GPU and
             * therefore drains the queue, three times per run. H3_DEBUG=1 to enable. */
            if (getenv("H3_DEBUG") && (bl_logical == start_bl || bl == 0 || bl == 1 || bl == 49)) {
                float *dbg = malloc(x_bytes);
                wubumm_vk_buf_download(vk, gpu_x, dbg, x_bytes);
                float dmin = 1e30f, dmax = -1e30f;
                for (int i = 0; i < NUM_PATCHES * H; i++) {
                    if (dbg[i] < dmin) dmin = dbg[i];
                    if (dbg[i] > dmax) dmax = dbg[i];
                }
                fprintf(stderr, "    After block %d: range=[%.4f, %.4f]\n", bl+1, dmin, dmax);
                // Check for NaN/Inf
                int nan_cnt = 0;
                for (int i = 0; i < NUM_PATCHES * H; i++) {
                    if (isnan(dbg[i]) || isinf(dbg[i])) nan_cnt++;
                }
                if (nan_cnt > 0) {
                    fprintf(stderr, "    BLOCK %d NaN/Inf: %d / %d\n", bl+1, nan_cnt, NUM_PATCHES*H);
                }
                // Save block 0 output for comparison
                if (do_debug) {
                    FILE *f = fopen("build/c_block0_output.bin", "wb");
                    fwrite(dbg, 1, x_bytes, f);
                    fclose(f);
                    if (audio_rows > 0) {
                        FILE *fv = fopen("build/c_block0_video.bin", "wb");
                        fwrite(dbg + (size_t)video_start * H, sizeof(float), NUM_PATCHES * H, fv);
                        fclose(fv);
                    }
                    fprintf(stderr, "    Saved c_block0_output.bin\n");
                }
                free(dbg);
            }

            /* Periodic GPU sync — DISABLED (causes readback NaN on Turing) */
            // if (bl % 10 == 9)
            //     wubumm_vk_wait(vk);

            /* Per-block RMS normalization: REMOVED (2026-11-24).
             * The reference DiT has no such step — the residual stream must be
             * allowed to grow (a verified block-0 output has std ~89). Forcing
             * every block's output to RMS 2.0 destroyed the learned magnitudes
             * and left each token dominated by its own patch embedding, which
             * is the mosaic. Do not re-add without matching the reference. */
            /* (dispatch of shader 43 with rms_weight=2.0 and the buffer swap
             *  that accompanied it are intentionally gone.) */
            /* Periodic GPU sync — DISABLED (causes readback NaN on Turing) */
            // if (bl % 10 == 9)
            //     wubumm_vk_wait(vk);
            g_t_tail = h3_now_s();
            } /* end inner block loop */
            /* Checkpoint: read back gpu_x after each pass, upload back for next pass.
             *
             * This is a NO-OP ROUND TRIP: gpu_x -> gpu_copy -> gpu_rb -> host -> gpu_x, the same
             * bytes coming back to the buffer they started in, with two full device waits around
             * it. gpu_x lives in VRAM across passes, so nothing needs to leave the device.
             *
             * Measured cost: it is the unexplained ~535 ms stall at every pass boundary (passes are
             * 10 blocks), and the 2336 ms one before pass 1. With 5 passes that is 8 boundaries per
             * 2-step run = ~4.3 s, 10% of the run.
             *
             * Default OFF; H3_PASS_CHECKPOINT=1 restores it for debugging. Gated on evidence: the
             * output is bit-identical without it. */
            const char *pck_env = getenv("H3_PASS_CHECKPOINT");
            const int pass_ckpt = (pck_env && pck_env[0] && !(pck_env[0] == '0' && pck_env[1] == '\0'));
            if (pass_ckpt && pass < n_passes - 1) {
                fprintf(stderr, "  Checkpoint: reading back gpu_x after block %d...\n", bl_end);
                float *cpu_checkpoint = malloc(x_bytes);
                {
                    wubumm_vk_buf_t *gpu_copy = wubumm_vk_buf_create(vk, x_bytes, 0);
                    wubumm_vk_buf_t *gpu_rb = wubumm_vk_buf_create(vk, x_bytes, 1);
                    uint32_t cp_p[] = {(uint32_t)(total_tokens * H)};
                    wubumm_vk_buf_t *cp_bufs[] = {gpu_x, gpu_copy};
                    wubumm_vk_dispatch(vk, wubumm_vk_shader_readback(), cp_bufs, 2, cp_p, 1, (total_tokens*H+255)/256, 1, 1);
                    wubumm_vk_wait(vk);
                    uint32_t rb_p[] = {(uint32_t)(total_tokens * H)};
                    wubumm_vk_buf_t *rb_bufs[] = {gpu_copy, gpu_rb};
                    wubumm_vk_dispatch(vk, wubumm_vk_shader_readback(), rb_bufs, 2, rb_p, 1, (total_tokens*H+255)/256, 1, 1);
                    wubumm_vk_buf_download(vk, gpu_rb, cpu_checkpoint, x_bytes);
                    wubumm_vk_buf_destroy(vk, gpu_copy);
                    wubumm_vk_buf_destroy(vk, gpu_rb);
                }
                /* Upload checkpoint back to gpu_x for pass 2 */
                wubumm_vk_buf_upload(vk, gpu_x, cpu_checkpoint, x_bytes);
                fprintf(stderr, "  Checkpoint: uploaded %zu bytes back to gpu_x\n", x_bytes);
                free(cpu_checkpoint);
            }
        } /* end pass loop */

        /* The loop-to-block-loop arithmetic says the block loop alone cannot explain the loop
         * total: 30.3 s = 2 x (50 blocks x 217 ms + X) => X ~= 4.3 s PER STEP outside it. This
         * region is the only candidate, so time it. */
        double t_eu0 = h3_now_s();
        /* ===== Euler step: update latent (GPU-based final layer) ===== */
        /* Compute velocity on GPU: RMSNorm(hidden) @ weight^T + bias */
        /* Then read back only velocity (NUM_PATCHES*VIDEO_CH = 75,264 elements) */
        float *velocity = malloc((size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
        {
            /* Debug: check gpu_x before final layer shader.
             *
             * This ran UNCONDITIONALLY, every step, regardless of H3_NO_DEBUG: two 18.5 MB VRAM
             * buffers created and destroyed, two copy dispatches, a full vk_wait and an 18.5 MB
             * download, just to fprintf a min/max. Same class of defect as the pass checkpoint -
             * debug work left in the hot path. Gated behind H3_DEBUG_RANGE=1. */
            if (getenv("H3_DEBUG_RANGE")) {
                float *dbg = malloc(x_bytes);
                wubumm_vk_buf_t *gpu_copy_dbg = wubumm_vk_buf_create(vk, x_bytes, 0);
                wubumm_vk_buf_t *gpu_rb_dbg = wubumm_vk_buf_create(vk, x_bytes, 1);
                uint32_t db_p[] = {(uint32_t)(total_tokens * H)};
                wubumm_vk_buf_t *db_cp_bufs[] = {gpu_x, gpu_copy_dbg};
                wubumm_vk_dispatch(vk, wubumm_vk_shader_readback(), db_cp_bufs, 2, db_p, 1, (total_tokens*H+255)/256, 1, 1);
                wubumm_vk_wait(vk);
                wubumm_vk_buf_t *db_rb_bufs[] = {gpu_copy_dbg, gpu_rb_dbg};
                wubumm_vk_dispatch(vk, wubumm_vk_shader_readback(), db_rb_bufs, 2, db_p, 1, (total_tokens*H+255)/256, 1, 1);
                wubumm_vk_buf_download(vk, gpu_rb_dbg, dbg, x_bytes);
                float dmin=1e30f, dmax=-1e30f;
                for (int i = text_len * H; i < total_tokens * H; i++) {
                    if (dbg[i] < dmin) dmin = dbg[i];
                    if (dbg[i] > dmax) dmax = dbg[i];
                }
                fprintf(stderr, "    gpu_x video tokens: range=[%.4f, %.4f]\n", dmin, dmax);
                wubumm_vk_buf_destroy(vk, gpu_copy_dbg);
                wubumm_vk_buf_destroy(vk, gpu_rb_dbg);
                free(dbg);
            }
            /* FINAL LAYER (reference FinalLayer.forward):
             *   h = rmsnorm(x, final_layer.norm.weight, eps=1e-5)
             *   h = h * (1 + scale) + shift        [shift/scale = adaln_proj at t]
             *   v = video_out @ h + bias
             * The old shader-46 path computed only rmsnorm-without-weight then
             * video_out: it dropped the learned norm weight AND the whole AdaLN
             * modulation, whose shift contributes a constant global velocity.
             * The correct math runs in the CPU final-layer block below, which
             * already has to read gpu_x back for the audio head.
             */
        }
        /* H3_XFINAL=1: dump the residual stream after the LAST block and before the final norm.
         * Block 48's output never otherwise exists as a [tokens,H] tensor - the pipeline goes straight into
         * rmsnorm -> AdaLN -> video_out and writes the packed latent - so this is the only point where the
         * last block can be compared against a block-level reference (L265). */
        if (getenv("H3_XFINAL")) {
            size_t _nf = (size_t)total_tokens * (size_t)H;
            float *_xf = malloc(_nf * sizeof(float));
            wubumm_vk_buf_download(vk, gpu_x, _xf, _nf * sizeof(float));
            { FILE *ff = fopen("build/x_final.bin", "wb"); fwrite(_xf, 1, _nf * sizeof(float), ff); fclose(ff); }
            fprintf(stderr, "XFINAL: dumped post-block residual -> build/x_final.bin (%zu floats)\n", _nf);
            free(_xf);
        }
        /* CPU spec-exact audio head: RMSNorm -> AdaLN(audio row) -> audio_out[32] */
        tstamp("audio head entry (last block done)");
        if (fl_norm_w && fl_adaln_w && fl_adaln_b && audio_out_w && audio_out_b) {
            float *fm = (float*)calloc((size_t)2 * H, sizeof(float));
            /* 2*H x TE double MACs (22M). Each j is an independent output with a private acc and the
             * same ascending-t accumulation, so this is bit-identical - just no longer one core. */
            { int _j;
            #pragma omp parallel for schedule(static)
            for (_j = 0; _j < 2 * H; _j++) {
                double acc = fl_adaln_b[_j];
                for (int t = 0; t < TE; t++) acc += (double)emb[t] * fl_adaln_w[(size_t)_j * TE + t];
                fm[_j] = (float)acc;
            } }
            /* The audio rows run on their own timestep, so the final layer must modulate them with
             * the AUDIO row of the curve, not the video one. Reference: FinalLayer.forward does
             * shift, scale = self.adaln_proj(t_emb) on a *per-segment* t_emb, and
             * rows_to_mod_index(audio_rows_t, tag) // 3 selects the row for t_a. Using the video
             * row instead is invisible at the first step (t_v = 0.0062 vs t_a = 0.0240, neighbouring
             * curve rows) and only shows up from the second step on -- measured audio latent cos
             * 0.9809 after one step but 0.7840 after two, while video degraded only 0.9955 -> 0.9754. */
            float *fm_a = NULL;
            if (audio_rows > 0 && getenv("H3_FINAL_AUDIO_ROW")) {
                fm_a = (float*)calloc((size_t)2 * H, sizeof(float));
                { int _j2;
                #pragma omp parallel for schedule(static)
                for (_j2 = 0; _j2 < 2 * H; _j2++) {
                    double acc = fl_adaln_b[_j2];
                    for (int t = 0; t < TE; t++) acc += (double)emb_a[t] * fl_adaln_w[(size_t)_j2 * TE + t];
                    fm_a[_j2] = (float)acc;
                } }
                fprintf(stderr, "    FINAL-AUDIO: using audio timestep row (fm_a[H-1]=%.5f vm=%.5f)\n",
                        fm_a[H - 1], fm[H - 1]);
            }
            float *ahn = (float*)malloc(H * sizeof(float));
            float *audio = (float*)malloc((size_t)(audio_rows > 0 ? audio_rows : NUM_PATCHES) * AUDIO_CH * sizeof(float));
            /* Final layer operates on gpu_x (H per token), NOT patches_cpu (96 per patch). */
            float *audio_x = (float*)malloc(x_bytes);
            /* Reliable readback: storage -> storage -> host-visible (shader 42) - two dispatches kept
             * because that is a documented workaround for an unreliable readback on Turing.
             *
             * What changed: the two scratch buffers were created and destroyed EVERY block - a 245 MB
             * device allocation (one of the allocations that was FAILING and silently falling back to
             * host memory) plus a 245 MB host allocation, twice per 2-step run. Both sizes already
             * exist as live scratch, so reuse them instead of churning 490 MB per block. */
            /* DEFAULT: copy the buffer straight down. Measured 472.6 ms -> 6.2 ms on the audio
             * readback with the latent hash UNCHANGED (1af822a216f4e817), so the two-dispatch
             * "Turing workaround" was costing ~465 ms per step for no correctness benefit here.
             * H3_LEGACY_RB=1 restores the old two-dispatch + two-wait dance. */
            if (!getenv("H3_LEGACY_RB")) {
                wubumm_vk_buf_download(vk, gpu_x, audio_x, x_bytes);
            } else {
                wubumm_vk_buf_t *ac = gpu_temp;
                wubumm_vk_buf_t *ar = gpu_x_staging;
                if (ac && ar) {
                    uint32_t ap[] = {(uint32_t)(total_tokens * H)};
                    wubumm_vk_buf_t *ab0[] = {gpu_x, ac};
                    wubumm_vk_dispatch(vk, wubumm_vk_shader_readback(), ab0, 2, ap, 1, (total_tokens*H+255)/256, 1, 1);
                    wubumm_vk_wait(vk);
                    wubumm_vk_buf_t *ab1[] = {ac, ar};
                    wubumm_vk_dispatch(vk, wubumm_vk_shader_readback(), ab1, 2, ap, 1, (total_tokens*H+255)/256, 1, 1);
                    wubumm_vk_wait(vk);
                    wubumm_vk_buf_download(vk, ar, audio_x, x_bytes);
                }
            }
            tstamp("audio readback done");
            const float *audio_xv = audio_x + (size_t)audio_start * H;

            /* ---- VIDEO HEAD: identical reference FinalLayer math to the audio head ---- */
            { FILE *f1=fopen("build/c_fm.bin","wb"); if(f1){ fwrite(fm,sizeof(float),2*H,f1); fclose(f1);}
              FILE *f2=fopen("build/c_flnw.bin","wb"); if(f2){ fwrite(fl_norm_w,sizeof(float),H,f2); fclose(f2);} }
            tstamp("pre final-layer GEMM");
            if (velocity) {
                const float *vx = audio_x + (size_t)video_start * H;
                /* DWD feature dump (env-gated, no-op otherwise): post-dwd_norm_out video
                 * tokens for the SolH3DWDHead. Spec (LakonLab MiniMaxH3DWDAdaLayerNormOut):
                 * RMSNorm WITHOUT weight, modulated by [scale;shift] =
                 * dwd_norm_out.linear(silu(emb)) -- scale-first chunk, inverse of the pruned
                 * norm_out order above. Written every step; last step's file is the input. */
                static float *dwd_lin_w = NULL, *dwd_lin_b = NULL;
                static int dwd_lin_loaded = 0;
                float *dwd_feat = NULL, *fm_dwd = NULL;
                const char *dwd_out = getenv("H3_DWD_FEATURES_OUT");
                if (dwd_out && !dwd_lin_loaded) {
                    dwd_lin_loaded = 1;
                    const char *adp = getenv("H3_DWD_ADAPTER");
                    if (adp) {
                        wubumm_st_t *ast = wubumm_st_open(adp);
                        if (ast) {
                            static const char *wnames[] = { "dwd_norm_out.linear.weight", "transformer.dwd_norm_out.linear.weight", "model.dwd_norm_out.linear.weight", NULL };
                            static const char *bnames[] = { "dwd_norm_out.linear.bias", "transformer.dwd_norm_out.linear.bias", "model.dwd_norm_out.linear.bias", NULL };
                            int64_t wc = 0;
                            for (int i = 0; wnames[i] && !dwd_lin_w; i++) dwd_lin_w = wubumm_st_get_f32(ast, wnames[i], &wc);
                            if (dwd_lin_w && wc != (int64_t)2 * H * TE) { free(dwd_lin_w); dwd_lin_w = NULL; fprintf(stderr, "DWD: linear weight count %lld != 2H*TE %d\n", (long long)wc, 2 * H * TE); }
                            for (int i = 0; bnames[i] && !dwd_lin_b; i++) { int64_t bc = 0; dwd_lin_b = wubumm_st_get_f32(ast, bnames[i], &bc); if (dwd_lin_b && bc != (int64_t)2 * H) { free(dwd_lin_b); dwd_lin_b = NULL; } }
                            wubumm_st_close(ast);
                        }
                    }
                    fprintf(stderr, "DWD: norm linear %s from %s\n", dwd_lin_w ? "loaded" : "MISSING", adp ? adp : "(H3_DWD_ADAPTER unset)");
                }
                if (dwd_out && dwd_lin_w && dwd_lin_b) {
                    fm_dwd = (float*)malloc((size_t)2 * H * sizeof(float));
                    float semb[TE];
                    for (int t2 = 0; t2 < TE; t2++) { float e2 = emb[t2]; semb[t2] = e2 / (1.0f + expf(-e2)); }
                    for (int j2 = 0; j2 < 2 * H; j2++) {
                        double acc = dwd_lin_b[j2];
                        for (int t2 = 0; t2 < TE; t2++) acc += (double)semb[t2] * dwd_lin_w[(size_t)j2 * TE + t2];
                        fm_dwd[j2] = (float)acc;
                    }
                    dwd_feat = (float*)malloc((size_t)NUM_PATCHES * H * sizeof(float));
                    if (!dwd_feat) { free(fm_dwd); fm_dwd = NULL; }
                }
                int q;
                #pragma omp parallel for schedule(static)
                for (q = 0; q < NUM_PATCHES; q++) {
                    const float *xi = vx + (size_t)q * H;
                    float *vhn = (float*)malloc(H * sizeof(float));
                    double ss = 0; for (int i = 0; i < H; i++) ss += (double)xi[i] * xi[i];
                    float inv = (float)(1.0 / sqrt(ss / (double)H + 1e-5));
                    for (int i = 0; i < H; i++)
                        vhn[i] = xi[i] * inv * fl_norm_w[i] * (1.0f + fm[H + i]) + fm[i];
                    if (dwd_feat) { float *fr = dwd_feat + (size_t)q * H; for (int i = 0; i < H; i++) fr[i] = xi[i] * inv * (1.0f + fm_dwd[i]) + fm_dwd[H + i]; }
                    for (int j = 0; j < VIDEO_CH; j++) {
                        double acc = final_layer_bias[j];
                        for (int i = 0; i < H; i++) acc += (double)final_layer_weight[(size_t)j * H + i] * vhn[i];
                        velocity[(size_t)q * VIDEO_CH + j] = (float)acc;
                    }
                    if (q == NUM_PATCHES - 1) { FILE *f3=fopen("build/c_vhn_last.bin","wb"); if(f3){ fwrite(vhn,sizeof(float),H,f3); fclose(f3);} }
                    if (q == NUM_PATCHES - 1) { FILE *f4=fopen("build/c_xi_last.bin","wb"); if(f4){ fwrite(xi,sizeof(float),H,f4); fclose(f4);} }
                    free(vhn);
                }
                if (dwd_feat) {
                    FILE *fdf = fopen(dwd_out, "wb");
                    if (fdf) { fwrite(dwd_feat, sizeof(float), (size_t)NUM_PATCHES * H, fdf); fclose(fdf); fprintf(stderr, "DWD: features dumped -> %s (step %d)\n", dwd_out, step); }
                    else fprintf(stderr, "DWD: FATAL cannot open %s for feature dump\n", dwd_out);
                    free(dwd_feat);
                }
                free(fm_dwd);
                tstamp("final-layer GEMM (CPU, OMP)");
                { double vr = 0, vm = 0; size_t nv = (size_t)NUM_PATCHES * VIDEO_CH;
                  for (size_t i = 0; i < nv; i++) { vr += (double)velocity[i] * velocity[i]; vm += velocity[i]; }
                  { FILE *fv = fopen("build/c_velocity.bin", "wb");
                    if (fv) { fwrite(velocity, sizeof(float), nv, fv); fclose(fv); } }
                  /* This used to print "(reference expects ~1.0 / ~0)" without comparing anything.
                   * That reads like a check and is not one - the same instrument failure that hid
                   * real defects for days (L215). At sigma=1 a flow-matching velocity is
                   * noise-minus-data, so with unit-variance noise and a latent rms near 2 the
                   * expected rms here is ~2.2, NOT 1.0; the band below is a factor-of-two window
                   * around that, wide enough not to be brittle and narrow enough to catch a scale
                   * error or a blown-up trajectory. */
                  { int _nonfinite = 0;
                    for (size_t _i = 0; _i < nv; _i++)
                        if (!isfinite((double)velocity[_i])) _nonfinite++;
                    { const double _vrm = sqrt(vr / (double)nv), _vmn = vm / (double)nv;
                      const int _ok = (_vrm >= 1.2 && _vrm <= 4.0 && _nonfinite == 0
                                       && fabs(_vmn) < 0.5);
                      fprintf(stderr, "    VELOCITY_CHECK rms=%.5f mean=%.5f nonfinite=%d "
                                      "band=[1.20,4.00] %s\n", _vrm, _vmn, _nonfinite,
                              _ok ? "PASS" : "FAIL");
                      if (!_ok && getenv("H3_STRICT_NUM")) {
                          fprintf(stderr, "FATAL: velocity out of band (H3_STRICT_NUM set).\n");
                          exit(3);
                      }
                    }
                  }
                  if (0) fprintf(stderr, "    Velocity: rms=%.5f mean=%.5f (reference expects ~1.0 / ~0)\n",
                          sqrt(vr / (double)nv), vm / (double)nv); }
            }
            int a_count = audio_rows > 0 ? audio_rows : NUM_PATCHES;
            for (int q = 0; q < a_count; q++) {
                const float *xi = audio_xv + (size_t)q * H;
                double ss = 0; for (int i = 0; i < H; i++) ss += (double)xi[i]*xi[i];
                float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
            const float *fma = fm_a ? fm_a : fm;
                for (int i = 0; i < H; i++) ahn[i] = xi[i] * inv * fl_norm_w[i] * (1.0f + fma[H+i]) + fma[i];
                for (int j = 0; j < AUDIO_CH; j++) {
                    double acc = audio_out_b[j];
                    for (int i = 0; i < H; i++) acc += (double)audio_out_w[(size_t)j*H+i] * ahn[i];
                    audio[(size_t)q*AUDIO_CH+j] = (float)acc;
                }
                if (q == a_count - 1) {
                    /* Audio head interop: dump the head's input token and its velocity so the
                     * head math can be checked 1:1 exactly like the video head was. */
                    FILE *fxi = fopen("build/c_audio_xi_last.bin", "wb");
                    if (fxi) { fwrite(xi, sizeof(float), H, fxi); fclose(fxi); }
                    FILE *fav = fopen("build/c_audio_vel_last.bin", "wb");
                    if (fav) { fwrite(&audio[(size_t)q*AUDIO_CH], sizeof(float), AUDIO_CH, fav); fclose(fav); }
                    FILE *fall = fopen("build/c_audio_xi_all.bin", "wb");
                    if (fall) { fwrite(audio_xv, sizeof(float), (size_t)a_count*H, fall); fclose(fall); }
                    FILE *fva = fopen("build/c_audio_vel_all.bin", "wb");
                    if (fva) { fwrite(audio, sizeof(float), (size_t)a_count*AUDIO_CH, fva); fclose(fva); }
                }
            }
            /* Dump the VIDEO rows (the final layer only consumes these); dumping from
             * audio_xv truncated the window and made 1:1 comparisons read the
             * wrong tokens. */
            { FILE *fx = fopen("build/vulkan_final_x.bin", "wb");
              fwrite(audio_x + (size_t)video_start * H, sizeof(float), (size_t)NUM_PATCHES*H, fx); fclose(fx); }
            { FILE *fe = fopen("build/vulkan_final_emb.bin", "wb");
              fwrite(emb, sizeof(float), TE, fe); fclose(fe); }
            if (audio_rows > 0 && audio_latents) {
                /* Audio carries its own shift=3 schedule. HF's reference builds it as a
                 * second FlowEulerODEScheduler(shift=3.0, max_raw_t, final_step_size_scale),
                 * i.e. the same raw_t as video, warped with shift 3 instead of 12:
                 *     raw_t   = unwarp_12(sigma_v)
                 *     sigma_a = warp_3(raw_t) = 3*sigma_v / (12 - 9*sigma_v)
                 * Deriving it from the *actual* sigmas keeps every schedule mode (simple,
                 * lowbias, pi) consistent -- the old code recomputed a sigma-space grid
                 * and silently disagreed with the video schedule under H3_SCHED=pi. */
                /* Dual-shift mapping, generalised: unwarp the video sigma at the video shift, re-warp
                 * at the audio shift. sigma_a = sa*s / (sv - (sv-sa)*s), which reduces to the previous
                 * 3s/(12-9s) at sv=12, sa=3. */
                float sv_d = h3_shift_video(), sav_d = h3_shift_audio();
                float sa  = sav_d * sigma      / (sv_d - (sv_d - sav_d) * sigma);
                float san = sav_d * sigma_next / (sv_d - (sv_d - sav_d) * sigma_next);
                /* MiniMaxH3.__call__ returns raw audio velocity: advance it
                 * directly from sigma_audio to sigma_audio_next. Applying
                 * d(sigma_audio)/d(sigma_video) here double-converts the
                 * velocity (mlx-h3 docs/porting.md, pitfall 7). */
                /* A/B: the audio rows may be stepped with the VIDEO sigma like every other
                 * token (the audio shift then only affects the adaLN timestep), instead of
                 * with its own warped sigma. Evidence for testing it: with the audio sigma
                 * the latent keeps its temporal structure for one step and loses it as steps
                 * accumulate (autocorr 0.68 -> 0.16 -> 0.06 at 1/2/4 steps). */
                float a_step = (sa - san);
                if (getenv("H3_AUDIO_SAMESTEP")) a_step = sigma_next - sigma;
                if (getenv("H3_AUDIO_FLIP")) a_step = -a_step;
                for (size_t i = 0; i < (size_t)audio_rows * AUDIO_CH; i++)
                    audio_latents[i] += audio[i] * a_step;
            }
            FILE *fa = fopen("build/h3_dit_audio_latent.bin", "wb");
            if (fa) { int hd[2] = {audio_rows > 0 ? audio_rows : NUM_PATCHES, AUDIO_CH};
                      const float *dump = audio_rows > 0 ? audio_latents : audio;
                      fwrite(hd,sizeof(int),2,fa); fwrite(dump,sizeof(float),(size_t)hd[0]*AUDIO_CH,fa); fclose(fa); }
            free(audio); free(ahn); free(fm); free(fm_a); free(audio_x);
        }
        if (getenv("H3_X0_TRACE")) {
            /* Is the model's implied clean latent converging? For flow matching
             * x0 = x - sigma*v. Report its rms and the ratio of its energy in the lowest
             * 1/8 of the temporal frequency band to total, so a run that merely rescales
             * the noise is distinguishable from one that is actually denoising. */
            double ss = 0.0;
            for (int i = 0; i < NUM_PATCHES * VIDEO_CH; i++) {
                const double x0 = (double)patches_cpu[i] - (double)velocity[i] * (double)sigma;
                ss += x0 * x0;
            }
            const double rms0 = sqrt(ss / (double)(NUM_PATCHES * VIDEO_CH));
            double vss = 0.0;
            for (int i = 0; i < NUM_PATCHES * VIDEO_CH; i++)
                vss += (double)velocity[i] * (double)velocity[i];
            fprintf(stderr, "X0TRACE step %d sigma %.5f  x0_rms %.4f  v_rms %.4f\n",
                    step, sigma, rms0,
                    sqrt(vss / (double)(NUM_PATCHES * VIDEO_CH)));
        }
        float step_size = sigma - sigma_next;
        if (use_res && step > 0 && step + 1 < t_count) {
            /* RES second-order multistep; Euler for first and last updates. */
            float t = -logf(sigma), tn = -logf(sigma_next), tp = -logf(sigmas[step-1]);
            float h = tn - t, c2 = (tp - t) / h;
            float phi1 = expm1f(-h) / (-h);
            float phi2 = (phi1 - 1.0f) / (-h);
            float b1 = phi1 - phi2 / c2, b2 = phi2 / c2;
            fprintf(stderr, "    RES2: h=%.4f b1=%.4f b2=%.4f\n", h, b1, b2);
            float decay = expf(-h);
            /* x(sigma) = (1-sigma) x0 + sigma n  =>  v = n - x0  =>  x0 = x - sigma*v.
             * This used '+', which made the RES predictor's implied clean latent
             * (1-2 sigma) x0 + 2 sigma n instead of x0 -- garbage for any sigma, and the
             * multistep coefficients then acted on it. RES is off by default (H3_RES), so
             * no take was produced with it, but it would have been silently wrong. */
            for (int i = 0; i < NUM_PATCHES * VIDEO_CH; i++) {
                denoised[i] = patches_cpu[i] - velocity[i] * sigma;
                patches_cpu[i] = decay * patches_cpu[i] + h * (b1 * denoised[i] + b2 * old_denoised[i]);
            }
            memcpy(old_denoised, denoised, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
        } else {
            for (int i = 0; i < NUM_PATCHES * VIDEO_CH; i++) {
                if (use_res) denoised[i] = patches_cpu[i] - velocity[i] * sigma;
                patches_cpu[i] += velocity[i] * step_size;
            }
            if (use_res) memcpy(old_denoised, denoised, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
        }
        free(velocity);

        /* FL2VA frame lock: re-inject the cond latent into the target keyframe rows after
           every step. Comfy relies on the pinned timestep alone (many small steps); with
           2-step pi the sigma jumps are too large for that -- the rows drift (measured:
           frame0 rms 1.0 -> 3.2, cos vs cond 0.76). Re-injection makes frame 0 exact by
           construction (decode = VAE roundtrip of the cond image). H3_COND_REINJECT=0 opts out. */
        if (cond_latent && cond_patches_host && !(getenv("H3_COND_REINJECT") && strcmp(getenv("H3_COND_REINJECT"), "0") == 0)) {
            const int pf = (LATENT_H / 2) * (LATENT_W / 2);
            memcpy(patches_cpu + (size_t)cond_frame * pf * VIDEO_CH,
                   cond_patches_host, (size_t)pf * VIDEO_CH * sizeof(float));
            if (cond_latent2)
                memcpy(patches_cpu + (size_t)cond_frame2 * pf * VIDEO_CH,
                       cond_patches_host + (size_t)pf * VIDEO_CH, (size_t)pf * VIDEO_CH * sizeof(float));
        }

        /* Debug: check Euler output */
        {
            float xmax = 0;
            for (int i = 0; i < NUM_PATCHES * VIDEO_CH; i++)
                if (fabsf(patches_cpu[i]) > xmax) xmax = fabsf(patches_cpu[i]);
            fprintf(stderr, "    Euler: step_size=%.4f, max_abs=%.4f\n", step_size, xmax);
        }

        fprintf(stderr, "  Step %d done (step_size=%.4f)\n", step+1, step_size);
        if (getenv("H3_TIMING"))
            fprintf(stderr, "    EULER step %d total=%.1f ms\n",
                    step+1, (h3_now_s() - t_eu0) * 1000.0);
        /* LBH phase split: emit the mid-sampling state and stop (phase 2 resumes at
         * H3_DIT_START_STEP after a spatial latent resize). */
        { const char *ex = getenv("H3_DIT_EXIT_AFTER_STEP");
          if (ex && atoi(ex) == step + 1) {
            const char *pref = getenv("H3_DIT_STATE_OUT");
            if (!pref) { fprintf(stderr, "FATAL: H3_DIT_EXIT_AFTER_STEP without H3_DIT_STATE_OUT\n"); return 1; }
            char path[512];
            snprintf(path, sizeof path, "%spatches.f32", pref);
            FILE *fw = fopen(path, "wb");
            if (!fw) { fprintf(stderr, "FATAL: cannot write state %s\n", path); return 1; }
            int hd[4] = {LATENT_T, LATENT_H / 2, LATENT_W / 2, VIDEO_CH};
            fwrite(hd, sizeof(int), 4, fw);
            fwrite(patches_cpu, sizeof(float), (size_t)NUM_PATCHES * VIDEO_CH, fw);
            fclose(fw);
            if (audio_latents && audio_rows > 0) {
                snprintf(path, sizeof path, "%saudio.f32", pref);
                fw = fopen(path, "wb");
                if (!fw) { fprintf(stderr, "FATAL: cannot write state %s\n", path); return 1; }
                int ah[2] = {audio_rows, AUDIO_CH};
                fwrite(ah, sizeof(int), 2, fw);
                fwrite(audio_latents, sizeof(float), (size_t)audio_rows * AUDIO_CH, fw);
                fclose(fw);
            }
            fprintf(stderr, "LBH: state written after step %d (prefix %s); exiting for phase 2\n", step + 1, pref);
            return 0;
          } }
    } /* end outer step loop */
    tstamp("loop exit");
    h3_phase("diffusion loop");
    /* The final Euler update also writes frame 0; restore the anchor so the delivered frame 0 is
     * the conditioning frame, not a step of noise on top of it. */
    if (anchor) memcpy(patches_cpu, anchor, (size_t)anchor_n * VIDEO_CH * sizeof(float));
    free(denoised); free(old_denoised);
    free(patch_b);

    /* ===== Save final output ===== */
    /* patches_cpu contains the final denormalized latents updated by Euler steps */
    /* Unpatchify: [784, 96] -> [3136, 24] */
    int seq = LATENT_T * LATENT_H * LATENT_W;  /* 3136 */
    float *vae_input = malloc((size_t)seq * LATENT_C * sizeof(float));    phase_mark("blocks");


    pidx = 0;
    for (int t = 0; t < LATENT_T; t++)
        for (int h = 0; h < LATENT_H; h += 2)
            for (int w = 0; w < LATENT_W; w += 2) {
                for (int dh = 0; dh < 2; dh++)
                    for (int dw = 0; dw < 2; dw++) {
                        int spatial_idx = (h + dh) * LATENT_W + (w + dw);
                        int full_token = t * (LATENT_H * LATENT_W) + spatial_idx;
                        for (int c = 0; c < LATENT_C; c++)
                            vae_input[full_token * LATENT_C + c] = patches_cpu[pidx * VIDEO_CH + c * 4 + dh * 2 + dw];
                    }
                pidx++;
            }

    /* Denormalize: latent * LATENTS_STD + LATENTS_MEAN */
    float latents_mean[24] = {0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075, -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975, -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923, -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543, -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279, -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264};
    float latents_std[24] = {1.2223774194717407, 1.2767263650894165, 1.68317747116088865, 1.7549455165863037, 1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987, 0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647, 0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877, 2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145265, 3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811525};
    
    for (int i = 0; i < seq * LATENT_C; i++) {
        int c = i % LATENT_C;
        vae_input[i] = vae_input[i] * latents_std[c] + latents_mean[c];
    }

    /* Save output in VAE format: [3136, 24] */
    const char *out_file = (argc > 3) ? argv[3] : "build/h3_dit_output_vae_format.bin";
    FILE *f = fopen(out_file, "wb");
    if (!f) {
        /* A take that cannot write its latent must fail HERE, loudly -- the old
         * silent `if (f)` discarded 83 s of DiT compute when an MSYS path did
         * not resolve for the native exe, exiting 0 with no output. */
        fprintf(stderr, "FATAL: cannot open latent output '%s' for writing (path resolution?)\n", out_file);
        return 1;
    }
    {
        int od[] = {seq, LATENT_C};
        fwrite(od, sizeof(int), 2, f);
        fwrite(vae_input, sizeof(float), (size_t)seq * LATENT_C, f);
        fclose(f);
        printf("Saved: %s\n", out_file);        phase_mark("vae+save");

    }

    /* Cleanup */
    free(vae_input); free(patches_cpu); free(sigmas);
    free(final_layer_weight); free(final_layer_bias); free(fl_norm_w); free(fl_adaln_w); free(fl_adaln_b); free(audio_out_w); free(audio_out_b); free(audio_latents);
    free(adaln_table); free(text_emb_backup);
    free(dit_rope_cos_sin);
    /* NOTE: rope_inv_freq is stack-allocated, do NOT free it */
    /* Teardown measured 7.03 s of a 44.37 s run (16%) - more than the whole text conditioning
     * used to cost, and it is pure shutdown. Stamp the three parts so the cost is attributed
     * instead of guessed: the ~19.6 GB munmap, the GPU drain, or the buffer/device destruction. */
    /* STALE NUMBERS CORRECTED: this was written in the fp32 era and said "40 GB ... 6.77 s (measured,
     * 44.65 s run)". Current measurements: ONE 19.55 GB view (H3_MAP_TRACE=1), 1.45 s to tear down,
     * on a ~9 s run. The ratio still holds - see the H3_FAST_EXIT note.
     *
     * Munmapping the 19.55 GB checkpoint costs 1.45 s. Skipping it with
     * H3_FAST_EXIT=1 drops the REPORTED total to 37.78 s, but paired wall-clock timing shows the
     * real run is unchanged: 44796 ms with the unmap, 44846 ms without, because the kernel does
     * the same page-table teardown at process exit.
     *
     * So this is a MEASUREMENT aid only - it keeps one-shot phase timings from being dominated by
     * shutdown - and NOT a speedup. Do not quote 37.8 s as a run time. The only way to stop paying
     * it per run is to keep the process (and the mapping) alive, which is what an inference server
     * does: setup and this teardown are then paid once, and the per-request cost is the loop. */
    const char *fe = getenv("H3_FAST_EXIT");
    const int fast_exit = (fe && fe[0] && !(fe[0] == '0' && fe[1] == '\0')) ? 1 : 0;
    if (!fast_exit)
        wubumm_st_close(st);
    else
        fprintf(stderr, "H3_FAST_EXIT: leaving the 40 GB mapping to process exit\n");
    /* MEASURED 19.55 GB, ONE view (H3_MAP_TRACE=1). The label said "40 GB" and implied a double
     * mapping or arena padding; neither exists. Keep the number honest so the teardown cost is not
     * mis-attributed to a bug that was never there. */
    h3_phase("  st closed (19.55 GB munmap)");
    wubumm_vk_wait(vk);
    h3_phase("  vk drained");
    wubumm_vk2_destroy(vk);
    h3_phase("teardown done");
    h3_phase_dump();
    return 0;
}
