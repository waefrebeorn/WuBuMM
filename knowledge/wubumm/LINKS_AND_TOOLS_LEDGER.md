# WuBuMM — links, tools and techniques ledger

Every link the boss sends gets recorded here with: what it is, what WuBuMM actually needs from it, and its
status. "Technique" entries are things to port into C11; "tool" entries are things to install or clone.

Status vocabulary: **ACQUIRED** (code/data in hand) · **SPEC'D** (technique written down, not implemented) ·
**WIRED** (implemented and gated in WuBuMM) · **REJECTED** (measured and not worth it, with the number).

---

## A. Video-generation / H3 ecosystem

### RefPacks — H3 reference packs (ComfyUI extension)
`https://x.com/mapte_fireball/status/2127225957685891268`
Bundles character + voice + costume into one file, **reuses VAE encodings**, auto-formats H3 prompts, feeds
reference images into the text encoder.
**WuBuMM needs:** the VAE-encoding reuse pattern. Our take pipeline re-encodes the same reference every take,
which is pure waste; an encode cache keyed by (reference, geometry) removes it. Also the prompt formatter: our
prompts are hand-built and the format is a moving target.
**Status:** SPEC'D. Cache key + invalidation design is the next step on the take orchestrator.

### BlendCap — video to 3D mocap (Blender addon)
`https://x.com/botan_cr/status/2126789207419236664`
Turns ordinary video into full-body/finger/expression 3D animation, multi-camera and multi-person, fully
offline, retargets onto rigs. No capture hardware.
**WuBuMM needs:** character motion for music videos without shooting mocap. It is Blender-side, so it is a
pipeline tool rather than an engine target: our C11 side consumes the resulting animation curves.
**Status:** ACQUIRABLE (addon). Not started; it is a creative-pipeline dependency, not a WuBuMM blocker.

### Short-drama pipelines (three GitHub projects)
`https://x.com/huahuazo/status/2126990805374206170`
1. **Moyin Creator** — `https://github.com/MemeCalculate/moyin-creator` — desktop app, script->final cut, batch
   output, multi-shot, character consistency, tight with Seedance 2.0.
2. **oowaoo AI Film Studio** — novel->video industrial pipeline: characters, scenes, plot, storyboard, voices
   decomposed automatically.
3. **huobao-drama** — one line -> a whole short drama: rewrite, images, voice, compositing, subtitles.
**WuBuMM needs:** they are the *decomposition* reference for our take orchestrator (character sheet -> scene ->
shot -> voice -> subtitle). Nothing to vendor: they are Python/ComfyUI stacks, we implement the same stages in
C11. Useful as a checklist of stages we have not automated yet (subtitle timing is one).
**Status:** SPEC'D (stage checklist extracted below).

    character sheet -> scene list -> shot list -> per-shot prompt -> latent -> frames -> voice -> subtitles -> cut

### Masked per-character LoRA at forward time (ComfyUI custom node)
`https://x.com/aiaicreate/status/2126995457423384682`
Applies several character LoRAs **only inside specified bounding boxes**: multiplies each LoRA's influence by a
box-derived mask **during the forward pass**, without touching model weights, working identically in
**bf16 / fp8 / int8**. Auto-detects MOSS-Image (JSON layout) vs Krea 2 (positional-text) prompt formats; one box
definition drives both prompt placement and LoRA masking so they cannot drift; boxes rescale with resolution.
**WuBuMM needs:** this is the single most portable technique in the batch. Our engine already does
`W += scale * delta` style application and already has int8 paths, so a spatial mask on the LoRA delta is a small
kernel: `delta *= mask[token]`. For multi-character MV frames it means one model, per-character identity, no
model swap and no weight mutation.
**Status:** SPEC'D — high priority. Kernel shape: for each token in the patch grid, look up a box id, scale the
per-box LoRA delta. Costs one extra multiply in the LoRA applicator, nothing in storage.
**DWD-adapter fold investigation CLOSED (2026-12-08)**: the "rainbow fringe" was intrinsic π-model
output at 256p (identical in base/i4/f32/folded frames incl. gtr32_f53 — my early "clean" reads
were wrong). Real faults found+fixed: (1) adapter fc1 [up;gate] vs base [gate;up] (cos −0.001→0.9993
swapped, tela swap=true agrees); (2) canonical-name loads against adapter store (resolved pi3_key);
(3) blocks 46-49 full weights corruptor pre-swap-fix. Fold paths now: host F16C+OpenMP ikj (203s
@256p, bit-identical to scalar) and GPU Vulkan delta via h3_lora_add_cm (127s @256p; per-tensor vs
float64 numpy cos 0.999999979 — MORE accurate than host; E2E latent cos 0.900 vs host = ULP
amplification through 100 block-steps, same class as f32-vs-i4 rel 5e-2; frame quality equivalent).
Widen-compatible owned-f16 fold copies (lora_owned_mask) keep the coopmat path at 720p (f32 path
thrashed ~90s/block). pi-H3 1.5 DWD adapter = drop-in (identical 456-tensor inventory/metadata,
retrained values; downloaded, E2E A/B pending).
**Folded i4 pack cache = DRAFT tier (2026-12-08)**: fold-once→quantize→i4 packs on disk
(H3_PI3_PACK_DIR + H3_I4_CACHE_STAMP; pi3_quant_i8 per-row sym int8 → h3_i4g_pack_upload writes
[scales][codes]). Hit run @256p: 67s (vs 203s host fold) and bit-identical hit-vs-miss, BUT i4
quant of folded weights visibly degrades (face smear @256p f53; latent cos vs hostfold 0.844).
Script: packs opt-in via H3_PI3_PACK=1 (QC drafts); production DWD = GPU f16 fold. Two latent
bugs fixed en route: i4_fc* TLS never bound on prefetch worker (shared sh_i4_* + bind), and
pack_upload existed only in the INT8-dequant branch (duplicated into F16 branch).
**DWD-adapter fold investigation (2026-12-08, open)**: end-to-end folded DiT latent is rainbow-fringed
(structure coherent) at every constant scale; decoders agree (DWD vs FCN cos 0.958) so fault is DiT-side.
Matrix (256p, vision): base unfolded COHERENT; overrides-only (scale0/ONLY=zzz) corrupt pre-swap-fix;
+1.0 our-grid fringed; −1.0 our-grid fringed-less (best); −2.0 melt; −1.0 LL-grid melt; +1.0 LL-grid
fringed (DWD milder). Exonerated by direct tensor compare: adaln overrides (cos 1.0 = identical to base),
final layer (all cos ~1.0), to_out/fc2-full layouts. Confirmed: adapter fc1 is [up;gate] vs base [gate;up]
(cos −0.001 → 0.9993 swapped; tela lora_policy.cpp swap=true agrees). Module-only folds (fc1/out/fc2 each
+1.0) ALL fringe equally → global semantics, not one layout. DX policy decoded (ComfyUI-piFlow dx.py):
sampler-side x0-interpolation; at h=0/N=1 exactly equivalent to Euler on grid points [σ=1.0, 0.8571].
Remaining suspects: blocks 46-49 full fc2 (cos 0.988, rel-delta ~15%), fold sign/scale interplay, audio-row
schedule under DX. Next: overrides-only rerun post-swap-fix isolates LoRA-delta vs full-weight corruption.
**MOSS-Image distillation LoRAs** (X @mapte_fireball 2129904965967892877, 2026-12-07): new distilled
LoRAs cut MOSS-Image 50 steps -> 2 steps (SFT, ~1/19 GPU time) / 4 steps (Base, ~1/17); CFG=1 drops
evaluations 100 -> 2-4 while keeping fine texture. Adjacent-model reference (still image, not our H3
stack); corroborates the few-step-LoRA direction (pi-Flow/AnyFlow pattern: CFG=1 + distilled schedule).
Not adopted (different model family); watch for an H3/MOSS-video equivalent.
**Deep-research (2026-12-08):** tela ref_branch.cu alpha = metadata lora_alpha else rank (scale 1.0) else
per-tensor `.alpha` — confirms H3_PI3_SCALE=1.0 for Lakonik adapters (metadata has no lora_alpha).
**ncnn PR#7308 deep-read (2026-12-08)**: Convolution3D Vulkan branch selection (mirrors Conv2D):
padding -> 1x1x1 -> Winograd F(2,3)^3 s1d1 (cin>=16,cout>=16) -> in-shader im2col GEMM (local-mem tiling)
-> direct (2x2x2 tile/invocation); coopmat paths for 1x1x1/GEMM/Winograd; fp32/fp16/bf16 auto. Perf on
RTX4060L: 1x1x1 cm 4.6-6.5us, direct/gemm 7.5-34us, winograd222 14-21us. For our FCN VAE convs:
in-shader im2col GEMM = encoder-proven path (generalize to decoder); Winograd F(2,3)^3 = draft-tier only
(transform rounding breaks ONE-TO-ONE). Many boundary-lane masking fixes in PR (odd dims, pack4 tails) —
our conv3d shader spatMode2 zero-pad covers encoder TAE case; decoder uses replicate pad1.

### Kandinsky ImageSR 2.0 (lightweight) — the 2K stage
`https://x.com/mapte_fireball/status/2127174973479583928`
Image upscaler, **4.5B -> 2.7B**: pruned AND distilled rather than merely quantized, so it reports 44% less
weight VRAM, 16% faster processing, and BETTER detail at 2x and 4x than the heavier version. ComfyUI node
published.
**WuBuMM needs:** this is the planned output-resolution stage. The architecture the boss specified:
    H3 base canvas at 768p  ->  Kandinsky ImageSR 2.0 (2x/4x)  ->  1080p / 1440p / 2K deliverable
Generating at 768p keeps the expensive sampler cheap and spends the resolution budget in a single feed-forward
upscaler instead of in the diffusion loop (where cost scales with pixels, not with output size).
**Status:** SPEC'D — pipeline shape agreed, model not yet acquired. Integration requirement: our C11 side must
consume/produce frames in the layout the upscaler expects (planar float, NCHW) and it must handle the 2x and 4x
tiling boundaries so 2K frames do not show seams — the same overlap/cross-fade discipline already proven for
the VAE tiles applies here, at whatever tile size the SR model wants.

Pipeline note for the take orchestrator: the upscale stage is per-FRAME and independent, so it parallelises
across frames trivially — this is where a CPU-side frame queue plus several GPU upscale dispatches can run
concurrently with the next take's sampler.

### H3 RefMod timeline node — scene-level lock for long videos
`https://x.com/mapte_fireball/status/2126996580062683156`
Attacks the "character's face drifts over a long AI video" problem: builds a timeline of up to **12 scenes**,
each with its own cast and dialogue, combines ordinary reference images with **RefMod**, and lets you **lock the
scenes that worked and regenerate only the ones that did not**.
**WuBuMM needs:** this is the take orchestrator's scene layer, and the locking semantics are the important part.
Our pipeline currently regenerates a whole take; per-scene locking turns iteration cost from O(whole video) into
O(failed scene). Concretely the orchestrator wants:
    scene list (<=12) -> per-scene cast + dialogue -> per-scene RefMod + reference images
    -> render -> review -> lock good scenes -> re-render only unlocked ones -> concat
The concat step must respect the same overlap/cross-fade discipline as the VAE tiles when scene boundaries are
not cuts but continuations, otherwise locked and regenerated scenes will visibly pop.
**Status:** SPEC'D — highest value of the H3 links for the music-video goal, because it changes iteration cost
rather than per-frame quality.

### "Same Seed, Different Picture?" — seed-faithful few-step flow sampling
`https://x.com/_akhaliq/status/2127283731304259771` -> `https://huggingface.co/papers/2611.30728`
Studies why the same seed yields different pictures in few-step flow sampling and proposes deciding early at low
resolution to make the result seed-faithful.
**WuBuMM needs:** our H3 take pipeline is exactly a few-step flow sampler, and we have an unexplained rendering
change from roughly frame 12 onward (flat, hard-outlined cel-shaded look) that the VAE has been cleared of --
the decoder reproduces the reference bit-for-bit, and the reference shows the same hatching from the same latent.
That points upstream at conditioning/sampler. This paper is the right prior: if early low-resolution decisions
are not seed-faithful, a take can drift mid-clip for reasons that look like a model bug.
**Status:** SPEC'D — read before further sampler work; testable directly (same seed, same prompt, two runs, does
frame 12 differ? then does a low-res-first schedule fix it?).

### Variable Clock LoRA — "each latent covers N seconds", native slow motion
`https://x.com/Machinedelusion/status/2127245483479576692` -> `https://huggingface.co/MATLOWAI/MiniMax-H3-Variable-Clock`
A LoRA that tells H3 how much real time each latent frame represents, so slow-motion stretches are generated
directly rather than retimed in post. The authors describe the results as mixed.
**WuBuMM needs:** two things, one practical and one diagnostic.
1. Practical: music videos want slow passages rendered at a slower apparent rate without frame duplication. If
   the clock is a conditioning input, our C11 pipeline has to carry it through prompt/conditioning and the
   temporal plan -- and our tiler must respect it, because a chunk boundary that ignores the per-latent clock
   would splice two different time bases together.
2. Diagnostic: it establishes that per-latent time is a *conditioning* variable in H3, not a constant. That is
   relevant to the unexplained change from ~frame 12: if temporal semantics are conditioned rather than fixed,
   an incorrect or missing clock signal can change content mid-clip while every kernel stays bit-exact.
**Status:** SPEC'D. Do not adopt until the slow-motion need is real for a given take, and treat "mixed results"
as the authors' own verdict; the diagnostic point is usable immediately.

---

## B. Attention / kernel engineering (researched, with numbers)

### Sol-H3-VAE — noncausal 24-layer decoder (Efficient-Large-Model)
Apache-2.0 code (`code/sol_h3_vae/model.py`), weights MiniMax-H3 license
(`sol_h3_vae.safetensors` 6.47 GB, 1.62B params). Distilled from the released 36-layer
decoder: whole-clip windowed attention (16x16-token spatial windows, 5-latent temporal
windows, odd-layer shifts, per-block global tokens), NO tiling/overlap recompute.
PSNR 45.4 dB vs released on held-out latents. 720p 5 s clip: 12.5 s -> 5.0 s on RTX 5090
eager. KEEP_24 = [0..17,19,20,21,31,32,35], time_norm=5 window-local rope ids.
**Status:** SPEC'D, port queued after DiT upload profile (our decoder block kernels
reusable; driver becomes a window loop instead of tile/clip plan; expect ~2-3x decode
on RTX 2080S, 40 s -> ~15 s, windowed so it fits 8 GB).

### TAEH3 decoder — draft/preview decode (madebyollin/taehv, MIT)
Weights already in hand (`decoder.*` in `taeh3.safetensors`): 64-channel conv +
MemBlock + TGrow decoder, ~1.8 ms/frame class. **Status:** SPEC'D, port queued
(reuse TAE encoder conv2/stack kernels; TGrow = inverse tpool-stack). Use: per-step
previews + fast QC; final renders stay on released/Sol decoder.

### ZenAttention — 4-bit attention + 4-bit KV, training-free
Referenced in the prior session. 628 TOPS on a 5090, 1.45x over SageAttention2++, KV cache cut 3x.
**WuBuMM needs:** with attention as GEMM (see below) the KV tensors are the traffic; 4-bit KV is the next
multiplier. **Status:** SPEC'D, blocked behind the attention-as-GEMM wiring being verified.

### FlashAttention IO analysis + FA4
`https://huggingface.co/blog/atharv6f/flash-attention-io-analysis`, `arXiv 2603.05451`
Flash wins when attention is memory-bound: it cuts S/P traffic by ~M/d^2, and at d=64 naive attention spends
60-80% of wall-clock on that traffic.
**WuBuMM decision (measured):** at N=1797, d=64 in **fp32**, intensity is 30.9 FLOP/byte against a machine
balance of 22 — we are **compute-bound**, and the GEMM bench confirms 1151-1610 GFLOPS. So materialised
attention-as-GEMM is correct now; flash becomes mandatory when fp16 tensor cores move the balance to 180
FLOP/byte. **Status:** REJECTED for fp32 (with numbers), queued for the fp16 phase.

### CODA — Transformer blocks as GEMM-epilogue programs (`arXiv 2605.19269`)
Nearly all non-attention work in a transformer block can be re-expressed as GEMM + composable epilogue
primitives; the epilogue runs on the tile the GEMM already produced, so intermediates never round-trip memory.
Includes a "GEMM with residual, partial RMSNorm and weight scaling" kernel.
**WuBuMM needs:** exactly the block plan in the VAE handoff §6 — residual/scale/bias and swiglu belong in
epilogues. **Status:** SPEC'D.

### Fusing normalisation into GEMM (PyTorch blog, FlashNorm `arXiv 2407.09577`)
Epilogue fusion of norms is preferred; prologue (pre-norm) fusion should generally be avoided, with a
"Lazy Pre-Norm" trick that defers the norm until after the k-loop. Kernel launch is ~10-15 us, an intermediate
allocation ~5 us, plus one HBM round-trip per unfused step.
**WuBuMM caveat (important):** `arXiv 2506.06095` reports GEMM+LayerNorm fusion giving up to 16.5-39.1x at
hidden 512 but **significant slowdowns at hidden 1024 in most cases**. We are at hidden **2048**. So epilogue
fusion of bias/residual/activation is the safe win; norm fusion must be measured on our shapes, not assumed.
**Status:** SPEC'D with the caveat recorded.

### Vulkan/GEMM measurements of our own (the numbers everything above is judged against)
```
f32 tiled GEMM   M=1797 N=2048 K=2048   5.080 ms   2967.6 GFLOPS
f16 tiled GEMM   same shape             2.950 ms   5110.3 GFLOPS   1.72x
attention-as-GEMM QK (K=64) + AV (K=1797): 32 heads = 19.7 ms (f32) / 20.2 ms (f16)
bespoke attention kernel:                  208 ms  (as a phase, one flush)
```

### stable-diffusion.cpp issue #2310
Documents MiniMax-H3's 16 px block grid when VAE tiles exceed 256 px, caused by decoder RoPE being normalised to
the tile. Confirms tiling is part of the model definition. **Status:** WIRED (our tiling matches ComfyUI).

### h3-ncnn-vulkan (`nihui/h3-ncnn-vulkan`, `src/vae_tiles.cpp`)
Reference implementation of the tile split/merge: stride `tile - overlap`, slack distributed across tiles, and
a linear cross-fade in the leading overlap region. **Status:** WIRED — replicated in `tools/h3_stitch_tiles.py`.

---

## C. Standing rules that came out of these links

* Measure at the level you ship: the GPU-qkv path was faster per block and **slower for the clip**; 6-way tile
  concurrency **silently produced 8 of 14 tiles** while printing success.
* A tile that dies must fail the run: `tools/h3_vae_tiled_decode.sh` now counts the plan's tags and exits 1 with
  the missing list instead of echoing "ALL TILES DONE".
* Two values per register is free throughput when the k-loop is long and neutral when it is short — pick the
  kernel by shape, not by fashion.

---

## D. Links received 2026-12-06 (burn-inspector pair + Phantom derivatives map)

### `yzrkbys/burn-inspector` (X @yzr_koba 2128773395173298262, quoted @craftcapitallab 2129403624807866471)
Local tool removing AI "burn-in": horizontal chroma banding/色滲み + block noise, YCbCr edge-preserving
bilateral (radius 32, stride 4, range σ luma 5.0/chroma 8.5, 3x3-range edge protect, triangular dither,
1-3 passes) + flat-tile metrics (chromaStd, stripeScore). MIT. Cloned `reference/burn-inspector`;
oracle-tested on `take720/fix_000.ppm` via its own `compute-core.mjs` (node, CPU): chromaStd
1.577->0.833, stripeScore 0.673->0.259 in 8.2 s — but vision check shows the 16px token **grid and
posterize persist** (edge-protect preserves steps in textured areas; clipped values stay clipped).
**Status:** NOT a fix for our grid — upstream DiT/VAE scale work stands. Optional SlopCannon finishing
stage (C11 port) only after upstream is fixed; do not claim the grid solved by this.

### Phantom derivatives map (X @Phantom_202601 2129306682593534342 -> make-profit.net genai-lab-153)
HF counts 12/5: 234 LoRA / 290 finetune / 107 quantized, base weights unchanged since Aug.
Untagged engines column is the fast-growing part: tela (C++20/CUDA — reference only, we are Vulkan),
**measured** (X @fanju_ai 2129747767807643981, RTX 5090, 5 s 768p: ComfyUI 318.4 s / 51.6 GiB
-> tela 86.7 s same-ref-res / 23-24 GiB -> 40.2 s hot-cache tier; 16 GB cap 42.8 s, 12 GB cap
60 s via streaming swap. Quality notes: DnA cache alone drops details (red wristband), pruning
without the dedicated LoRA drops actions (open-mouth punch) -> native prune + dedicated LoRA
required, matching our CodecOPSD pairing. tela v0.4.21 Windows build lacks H.264 pruning,
use its native pruning),
**Sol-H3-VAE BUILT + VERIFIED** (this repo, tools/h3_sol_dec.c, commit eee5be8): noncausal
24-layer ViT decoder in Vulkan, frames cos 0.99984 vs torch oracle @64² / 0.99999 @256²-crop.
720p = 80 s (FCN tiled = 40 s, stays default). Sol's patch-scale texture on pi-DiT latents is
the model's own output (oracle identical), not a port bug. Geometry derived from ckpt shapes.
**DiT i4 pack cache env bug** (commit d34fbd8): H3_I4_CACHE is a directory; scripts set =1
(nonexistent relative dir) so every take re-packed 50 blocks + ate cold mmap faults (665 s
weights phase @720p). Cache packs (6.1 GB, build/i4cache) existed all along. Fixed script
default + i4c_dir() legacy guard: PHASE weights 24 s -> 0.2 s/block, latent bit-identical.
**Long-form H3 measured** (X @sep_is_heim 2129865923691741380, RTX 4070 12GB): 30 s video,
ComfyUI-Kijai 933 s vs tela 508 s incl. loads; quality on par, NO seam steps at joins, audio
natural, little drift (tela composition drifts profile->frontal early). GAPS for us:
(1) single-segment 5 s only -> segment chaining w/ FL2VA last-frame lock + seam QC;
(2) audio-duration scaling over long form unverified (H3_AUDIO_ROWS runtime-derived);
(3) per-clip time: our 720p take now ~83 s DiT + ~40 s VAE + encode (cache-dependent).
**ParForce / Particle Forcing** (X @machinedelusion 2129782198496834003, 2026-12-07): physics-aware H3 generation (SJTU/CMU). Teacher = FL2VA + Fun-Controlnet-Union-2.0 + ParForce adapter, conditioned on first frame + prompt + projected particle video + surface-depth video (MuJoCo cloth/pouring/rigid plans via Qwen3.5-122B agent, CPU renderer). Student = distilled 4-step adapter, first-frame+prompt only. Weights out (HF BRADY99/ParForce). Runtime smoke-tested on Ascend 910B×4, not CUDA. GAPS: (1) student = another H3 LoRA (fold path applies) but 4-step schedule ≠ pi 2-step grid and pi base ≠ FL2VA base; (2) teacher Union controlnet ≠ our G1 cond/ref segments (approx only); (3) MuJoCo condition generation is external host pipeline. Ledgered, not adopted.
**LBH learned latent upscaler** (HF LBH-123-AI/Minimax_h3_latent_Upscaler, Apache-2.0): neural 24ch-latent spatial upscaler (1.0–4.0×, 80k paired samples). 2D v1: 182M params, ~364MB fp16, Conv2d 640ch 12+12 blocks + temporal conv + sharpness tier; latent MSE −84.7% vs trilinear, decoded PSNR 30.47 vs 23.54. Validates our LBH split workflow (low-res gen -> latent upscale -> refine). GAP: our resize is naive bilinear (ghosting-prone); learned net is a Vulkan port candidate (~46 TFLOP at 720p T37 ≈ seconds on coopmat) deferred pending bilinear-LBH vision verdict.
**LBH bilinear verdict (2026-12-07, measured)**: NOT VIABLE on the pi 2-step distillate. v1 (resize mid-state) melts — measured spectrum destruction (rms 0.92→0.66, neighbour corr 0.05→0.69). v2 (resize clean x0 → renoise σ=0.8653 → resume step2): statistics match true mid-state and structure stays coherent, but the single giant distilled step re-hallucinates content (guitar→piano @480p test; native@480 baseline adjudicated posterization as native π behaviour, drift is LBH-specific). σ=0.45 renoise is worse (comb garbage — t-label mismatch). Machinery itself is bit-exact (identity gate md5 9c5556e3). Paths forward: learned-upscaler Vulkan port (182M conv net) or base-model multi-step refinement; bilinear LBH parked (H3_LBH opt-in only).
**tela zero-VAE DWD head** (X @superfang119 2129959115766014172, 2026-12-07): tela replaces the 2.95GB full Video VAE decoder with a 613MB DWD zero-VAE decode head. Measured (same seed, 4-step weights): 768p/124f decode 7.76s→0.25s (31.5×); 1080p/124f 14.24s→0.32s resident (44×), 15.07s→0.22s streaming on 12GB (69.5×), full take 127.6s→98.4s. Quality vs full VAE: portrait PSNR 33.22dB/SSIM 0.937 (HF retention 54%), street 27.90dB/0.892 (HF 83.8%). Production flow: zero-VAE blind-pick frames fast, rerun same seed+same 4-step weights through full VAE for master. Pitfalls: (1) never draft 2-step→final 4-step (SSIM 0.23–0.42, different person/camera — separate distillations); (2) zero-VAE window VRAM: 768p124f ≈5.8GiB, 1080p ≈8.7GiB; below that tela v0.4.21 auto-sliding-window path is NOT wired to the zero-VAE head → HTTP 500. GAP FOR US: our FCN VAE decode measured 502s @720p T37 — ~35× off tela's full-VAE 1080p decode before counting hardware. Two tracks: (a) port/adopt DWD zero-VAE head for draft/QC (check in-tree DWD assets from render_take.sh era), (b) speed up FCN tiled decode (tile recompute overlap dominates: Part A is compute-bound; Part C is the overlap; Part B is dramatically underutilized).
**153-article index tiers** (X @superfang119 2130162683853083033, 2026-12-08): 8GB tier = tela + DWD
zero-VAE @768p 47.1s (pool 7.21 GiB), true 1080p --lora full VAE 119.5s; 12GB tier DWD 1080p
98.4s single-window. Draft-then-master with same weights is the established production pattern.
**PrefixStream long-form** (X @pixelaigc 2129963818218557735; github knoic/ComfyUI-MiniMaxH3-PrefixStream, MIT): prefix KV-caching + streaming continuation suite for H3 — 39-frame continuation preferred, Native Masked AV continuation (separate AV masks/context boundaries, protected audio handover), snap-to-run-grid phase alignment, tapered pared-encode context noise, clip bin. Builds on H3-Motion-Context (keyframe anchoring, snap grids, 5/3 AV time scale) + Herrgotts Infinite Continuation. GAP FOR US: our chaining is still single-segment; adopt their continuation contract (prefix KV reuse across segments + phase-aligned temporal origins + audio handover rules) when building segment chaining — reference implementation to diff against, not code to copy wholesale (Comfy/Python).
**DWD UltraFrame** (X @rs_alonewolf 2129962135891394704, 2026-12-07): H3 DWD variant claims −10GB peak VRAM (no VAE), 3-step up to 2K, speckle noise −96–100%, 5090 5s@1080p 45.6s / 2K 68.1s, ComfyUI workflow public. Second DWD datapoint (cf. tela head above); same LakonLab lineage likely. GAP: still need the actual head weights + config (patch sizes/inner_dim) — tela pi-H3 1.5 adapter (544 tensors, ~5.1s head) is the concrete artifact to fetch first.
**pi-H3 1.5 workflow read** (X @VFXDESK 2130076778085732786 + vfx-desk.com/articles/bili-bv1uukkzsej1): Bilibili AI绘画KK workflow — pi-H3 1.5 2-step adapter (pi_h3_1_5_* files), euler, max_raw_t=1.0, final_step_scale=0.5 (matches our LL-grid test), DWD Decode node, 768x1376 15s, Spark Attention (SM120) speed/topk0.20. 1.5 vs 1.0: less input-image drift + less flicker, but more prompt-sensitive (short prompts can degrade; official-format detailed prompts recommended). INT8 adapter variant is ComfyUI-only. "14.8x" claim unverifiable from video. Our adapter (pi_h3_2step_dwd) predates 1.5 naming — check HF Lakonik/pi-H3 tree for a 1.5 DWD successor.
**Deep-read (2026-12-08, Phantom genai-lab-163)**: Relic-Studios/DWD-UltraFrame, 2.55 GiB, AGPL-3.0,
524 tensors. Distilled from official Ref2VA (pruned int8_convrot/bf16 base 19.5 GiB) — NOT pi-H3's
T2V lineage; multi-ref (1-9) consistent where pi-H3 breaks. Steps = 2+1 (2 low-res + 1 hi-res refine)
or 3+1. Blocks 46-49 INT8 ConvRot, 0-45 BF16 LoRA, pixel head FP16 rebuilt: speckle 96-100% down vs
pi-H3 (head trained on real 4K footage, NO PatchGAN/FFT synthetic-sharpness losses — those raised
speckle 5-6x in their ablation). 5090: 5s@1080p 45.6s, 2K 68.1s, 15s@1088x1920 157.9s. tela author
confirms their own zero-VAE pi-H3 DWD: 3090 4-step 33.1s. Extension workflow carries stage-1 latent
in 17-frame units (latent carry, no VAE roundtrip — matches our chaining design). AGPL-3.0: reference
only unless license accepted. Our Lakonik-adapter fringe is latent-side (fold), not head-side.
**CodecOPSD measured** (X @hiwise_aigc 2129932629839622295; repo HikariDawn/CodecOPSD-H3-Ref2VA): end-to-end numbers — heavy multi-ref 230k→24k tokens after prune, 1013s→121s (8.4×), near-lossless; stacks with pi-H3 (INT8 + 4-step pi + CodecOPSD ≈31s for 5s@480p on 5090). ComfyUI-supported (2-node swap). Official floor 12GB VRAM + 32GB RAM. Validates our prune+fold path direction (ours: host x264 luma prune + LoRA fold, quality-neutral on pi base — learned scorer is the upgrade).
**CodecOPSD on 8 GB (X @hiwise_aigc 2129974866900320510, 2026-12-07)**: RTX 5060 8 GB + 32 GB RAM,
zero OOM, peak 7.6 GB — ComfyUI + H3 int8 + Qwen3-VL-32B nvfp4 + CodecOPSD LoRA +
MiniMaxChunkFeedForward(4) + sol-attn. 2-step ~75 s draft (close-up faces cyan-grey cast);
6-step flex6 2m40s final (stable quality, push-in noise gone). Pitfall: 243-frame single-pass
ref-video hangs (26 min at step 0/6, uninterruptible); two chained 5 s segments via last-frame
relay = 10.3 s near-seamless. Confirms: 8 GB feasibility with offload (user directive), draft/final
step tiers, and last-frame-relay chaining (our G2/G3 design) over single-pass long takes.
**CodecOPSD ref-video relay (X @hiwise_aigc 2130127728183771266, 2026-12-08)**: 15 s delivery on
RTX 5060 8 GB (~15 min serial): character anchors (1:1 headshot + 9:16 locked-face makeup photo),
action replication as 3x5s relay (extra_flex6, 480x864, 124f, drop_rate=66, chunks=4, peak 7.6G),
anti-drift relay (frame 120 + headshot + makeup photo fed to next segment — our keystone re-anchor
design verbatim), RealESRGAN_x2 final upscale to 960x1728. Validates chained-segment production.
**Geiru Context Suite** (X @lufei1997hb 2129878511452369288): long-video chaining node — 50 segments ≈5m20s tested by author, reduced quality decay/color drift, overlapping-window continuous generation, per-segment redo without regenerating neighbors, no retraining. Another ContextWindows-class reference for our chaining design (overlap windows + seam QC).
**ComfyUI-H3-Edit** (X @javawock7618 2129956721703760018; github javawock7618/ComfyUI-H3-Edit, v0.1.6): masked H3 editing — SAM3.1 mask manual editing, generation composited OVER excluded regions (edit stays on top, not hidden beneath). Reference for our masked-edit/inpaint gap (G1 cond segments + mask plumbing exist; SAM-driven mask authoring is host-side tooling).
**H3 multi-person swap workflow** (X @VFXDESK 2130029554366619894): 4 ref images + source video, SAM3 per-person masks (×4), inverted color masks carry original expressions through — group-scene character replacement in ComfyUI. Masked-edit workflow reference (cf. H3-Edit above).
**MiniMax-H3-Tiny** (X @dextune 2130195683030245761; github fuyi25/MiniMax-H3-Tiny): structured prune 33B→17B/14B — recipe = AdaLN rank 8 + 8 of 50 blocks removed, NO training (17B usable immediately); few-step ckpts default 6 steps (4+ supported). ComfyUI single-file ckpts exist (17B Ref2VA/FL2VA + FewStep). GAP FOR US: block-drop is already supported by our block map (drop 8 blocks from pi weights = accuracy experiment, −16% DiT compute); Tiny's own few-step distills are for its 50-step trajectory (4-6 steps ≠ our pi 2-step) — not a drop-in speed win, but the prune recipe on our distilled weights is worth one VELOCITY/vision A/B.
**480p REGRESSION (2026-12-08, parked)**: current binary segfaults in block0 at LATENT 37x30x54 (rc=139 all variants incl. no-H3_TIMING); 256p+720p verified bit-identical. Suspect partial-band swizzle tiles_m=122 — bisect before next 480p use.
**Vidu S3** (X @ViduAI_official 2129940341440786600): open-source real-time interaction/editing model (S3-Avatar lip-sync/identity, S3-Editing live outfit/character/background swaps; github shengshu-ai/Vidu-S3, HF GensPI/Vidu-S3). Different model family — not engine-compatible; adjacent reference for real-time editing/avatar direction only.
**Avatar/Editing-Mini quantized** (X @SlipperyGem 2129995158867628191, quoted context): BF16 +
quantized Avatar-Mini / Editing-Mini models in a size range useful for local vidgen — the
consumer-hardware tier of the Vidu S3 family above. Adjacent only (different weights/arch).
**SYSTMS-Pose** (X @thesystms 2129994680498790745, 2026-12-07): Sapiens2 landmarks -> full facial
rig + 3D head motion, drive any face with music/keyposes/procedural FX inside ComfyUI; pose pass
feeds Wan 2.2 VACE / LTX 2.5 / Minimax H3. Relevant if we build pose-conditioned refs for H3
(Ref2VA video ref channel accepts pose passes); our chain currently does image/keyframe refs only.
**BiRefNet v2 ComfyUI repack** (X @aiaicreate 2130090173199442405, 2026-12-08): background
removal/matting models as single bf16 safetensors (DIS5K general, lite-DIS5K ~2x faster,
COD/HRSOD camouflaged/high-res subject cutout) for ComfyUI/models/background_removal/. Host-side
tooling candidate for ref-image matting / masked-edit mask authoring (cf. H3-Edit SAM masks).
**LoRA-free character lock** (X @aiaicreate 2130090503626797302, 2026-12-08): trending method to
fix a character without LoRA — setting image + pose mannequin (Krea 2 + MiniMax H3 combo).
Ref-image character locking (our G1 ref2va path) vs trained LoRA: same tradeoff space.
**News roundup** (X @purzbeats 2129988863326105603, 2026-12-07): HappyWan 45s@1080p in ComfyUI;
SANA-Video 2.5 15s with synced sound; pi-H3 1.5 2-4 step I2V (same thread as vfxdesk read);
H3 Turbo LoRA + Sulphur-3; Comfy Agent in ComfyUI Desktop. Adjacent trackers only.
**Spark-H3 sparse attention (arXiv 2611.24256)**: training-free block-sparse attention for H3 — Spark-Reblock (recursive attention-preference grouping) + Spark-Reweight (global-mean-query anchored weighted KV + logit bias for compressed blocks). 10% exact density: 2.49× DiT speedup, 24.81dB PSNR vs dense (20-step 345f 1344×768); 20%: 2.26×, 26.76dB. NOT bit-identical (draft-tier lever only under ONE-TO-ONE doctrine; candidate for draft@720p mode). tela dense attn: occupancy-targeted min_ctas (2 CTA/SM), block_rows=warps×16, multi-stage pipelines, L2 Evict::first streaming policies (Vulkan analogue = our v10s swizzle).
**DnA (arXiv 2612.06310)**: source/target asymmetry — source (reference) tokens more redundant across steps+frames; role-aware feature caching + temporal token reduction, up to 10× FLOPs at preserved fidelity (editing). For our 2-step pi: ref-row KV caching saves step-2 ref compute (draft-tier accuracy tradeoff).
**Conv optimization refs**: ncnn PR#7308 (Vulkan Convolution3D: direct/1×1×1/in-shader im2col GEMM/Winograd F(2,3)³ + coopmat paths) and ggml direct conv (implicit GEMM, on-chip tile build, no im2col materialization: 2× vs im2col+GEMM on RTX 2060, +40% on Turing large). Our VAE conv3d upgrade path = implicit-GEMM coopmat conv (est. 1.5-2.5× on conv share).
**Sana / Sol-Engine** (X @xieenze_jr 2129899759754457514; github NVlabs/Sana): Enze Xie (NVIDIA) — Sana efficient VideoGen (linear attention) code+checkpoints public; Sol-Engine is the origin of the Sol-H3-VAE we ported. Adjacent-model reference; checkpoint availability useful if we revisit Sana-family models.
**Attn BC32 negative result (2026-12-07, measured)**: flash_attn_cm2 with BC=32/PADP=40 (32,896B shared) is 2.5× SLOWER at 720p step1 (33s/block vs 12s) — 32.9KB shared drops occupancy from 2 WG/SM (cm2: 21KB) to 1 WG/SM, swamping the halved barrier count. Registered env-only (H3_ATTN_CM_NAME=flash_attn_cm2b32_shader); do not default. BR16/BC32 (~25KB) is the occupancy-safe variant if attention tuning resumes.
**DEEP RESEARCH tela (2026-12-07)**: sfumato-ai/tela README (110KB) read. Binary ships sm_86+ only, but SOURCE is available (BUSL→Apache) — clone to D:/WuBu/tela_ref and mine/port kernels for sm_75 (dense attn/int8 GEMM/flash/conv/norm subset is Turing-feasible; nvfp4/fp4_120a paths are Blackwell-only). 80 kernel files: attn/{dense,chunked,reuse(DnA),spark/*}, linear/{int8,int4,w4a8,nvfp4}, conv, flash, norm, lora/{fold,branch}. Key mechanisms: (1) MultiDiffusion windowing `--window-frames 141` on the 5k+2 latent grid, flat VRAM any duration, three merge modes: `average` (parallel joint, seam 3.08), `pin` (sequential lock previous tail frames, `||` story beats), `warmup:4:5` (warm-up + joint polish, seam 1.52, −50%). (2) Spark sparse attention: shared-memory-derived ceiling 197,632 rows → single-pass ≤651f/27.1s before dense fallback. (3) DnA (Divide and Accelerate, arXiv 2612.06310): cache reference-token KV across steps (`--ref-cache dna`, auto when ref ≥35% of seq) — directly relevant to our multi-ref cost. (4) TeaCache audio-safe step skipping (thresh 0.30, skips 8-9/25 steps). (5) Hugepage streaming to 6GB GPUs; warm Qwen3-VL KV prefix cache in server mode. (6) Pre-calibrated INT4 (HSVDQuant+GPTQ-Hadamard) 11.8GB + NVFP4.
**DEEP RESEARCH pi-H3/DWD (2026-12-07)**: Lakonik/pi-H3 HF — pi_h3_2step_dwd_adapter (3,806,541,560 B) + pi_h3_4step + 1.5 variants. Adapter = LoRA (503MB, 544 tensors w/ overrides) + DWD head in one safetensors. dwd_head_config: pixel_patch [4,32,32], first_frame_pixel_patch [1,32,32], first_frame_period 5, linear_head=false → SolH3DWDHead pixel refiner (varlen attn). Head consumes DiT final hidden states (norm_out shared). Color finalize: RGBColorEncoder affine mean(−0.03,−0.088,−0.188) std(0.458,0.448,0.45). pi-H3 1.5 schedule differs (max_raw_t=1.0, final_step_size_scale=0.5) — use 1.0 adapter + our pi schedule. Integration: fold adapter LoRA (have machinery) + dump final-norm video tokens at last step + in-tree h3vk2_dwd decode. Adapter downloaded to D:/models/h3_refs/dwd/.
**SolH3DWDHead spec (LakonLab sol_h3.py, read 2026-12-07)**: last 8 Sol blocks (abs idx 16-23) + register_tokens + norm_out + proj_out/first_frame_proj_out, initialized from pretrained Sol VAE; feature_expand Linear(5376→2048·2·2) trained. Input features = dwd_norm_out(hidden): RMSNorm NO weight × (1+scale)+shift, [scale;shift]=dwd_norm_out.linear(silu(temb)) — SEPARATE linear (input dim = adaln_rank 8), scale-first chunk order (inverse of pruned norm_out's shift-first). Only at LAST step; video rows after cond rows. Output per 5-latent chunk: first frame via first_frame_proj_out (2 frames), rest via proj_out (5 frames each) → Sol-native RGB → RGBColorEncoder affine. OUR IMPL: extend tools/h3_sol_dec.c (verified Sol blocks) with feature_expand input + layer offset 16 + split proj; DiT dumps dwd-normed features in CPU final block (gated env, last step only).
**DEEP RESEARCH PrefixStream (2026-12-07)**: knoic/ComfyUI-MiniMaxH3-PrefixStream (MIT). Mechanism: copy prev segment clean AV latent tail (grid 5/22/39/56…f; default 39f = 12 latent-T / 65 audio ticks @40Hz ≈1.625s) into next segment head + separate video/audio noise masks (Native Masked AV); remove keyframe conds inside protected prefix; trim overlap in pixel+audio space post-decode; stitch with adaptive brightness match + cosine crossfade (no-gain overlap). Audio alt mode: Native Audio Guide (history audio as conditioning, regenerate). OUR equivalent: FL2VA-style cond rows frozen across steps (G1 plumbing exists) + post-decode trim/stitch in script.
**DEEP RESEARCH matlowai long-video (2026-12-07)**: github matlowai/h3-long-video-research (measured, 5090s, CC-BY). (1) Carry the SAMPLER LATENT between segments, never decode+re-encode the tail: re-encode chain causes colour creep (sat 1.42→1.10 in 3 segs; latent carry 1.58→1.16 over 8 segs/35.6s) and is slower (~40s vs ~28-31s/seg @832×480). (2) Plain latent carry holds ~40s then mosaic texture; re-encode fails ~25s. (3) Re-anchor keystone+capstone to clip 1 every 3rd clip ("Long K3") holds 2 min: detail 1.07, Lab drift 1.1, ArcFace 0.75-0.85, zero extra cost; Late Lock doesn't help; full Geiru bundle darkens hair −19L*. (4) Audio drone comes from AUDIO carry (6-9/24 segs harmonic drone) — fresh audio on re-anchor clips → 0/24. (5) Picture refs are targets: key picture on action cut → morph+freeze by 1.5-2.5s (4/4); fix the picture before the prompt. OUR DESIGN: latent-carry via existing H3_DIT_STATE_OUT/resume + keystone re-anchor every 3rd segment + fresh audio at re-anchors. Geiru suite = roycho87/geiru_context_suite (GPL-3.0): Keystone/Late Lock/Context Noise/Hybrid Windows; drift 6.4→2.9 measured.
**CodecOPSD usage** (X @eternityspring 2129884345217290562): speedup is largest with reference VIDEO; image-only refs ≈ no effect. Author workflow: pi-H3 2-step @480p for fast prompt validation ("极速版") → pika 6-step @720p for finals ("标准版"). Validates draft@480p→final@720p split (our LBH/native two-tier equivalent).
**GEMM v13 verdict CORRECTED (2026-12-07)**: pad-to-256 engaging coopmat v13 IS bit-identical at our shapes (@256p md5 9c5556e3, @480p md5 651fe17b, cos 1.0) and −14% total DiT time @480p (241s→208s), matching the author's bench. The earlier "negative result" (cos 0.79) was TAP-CONFOUNDED: render_take_gpu.sh had overwritten build/text_embeds_raw.bin with the flagship prompt tap, so post-flagship md5/cos gates compared different prompts. LESSON: pin/restore the tap file before any DiT md5 gate; script runs overwrite it. v10s (L2-swizzled v10) registered opt-in H3_CMAT_V10S (needs H3_NO_CMAT_V13=1+H3_NO_CMAT_V11=1 to reach).

**Audio layering comparison** (X @noorwithwifi 2129642756511572039): same H3 footage, native
H3 audio = flat/even, limited depth; Seed Audio 1.5 (closed external) regenerates dialogue/
emotion/ambience/SFX/music from video ref with split stems + timestamp control. GAP for us:
our take chain is video-only — DiT writes audio latents (build/h3_dit_audio_latent.bin,
H3_AUDIO_ROWS derived) but nothing decodes/muxes them. Closeable part = H3 audio VAE decode
+ MP4 mux; Seed-style stem separation is external/post, noted not adopted.
**Audio-duration scaling VERIFIED in code (2026-12-08)**: AUDIO_LATENTS = round(pixel_frames*40/24)
from the compile-time lattice (40 Hz audio latents; T32/107f -> 178/ch ✓ matches decode;
T37/124f -> 207/ch flagship). Runtime rows split channel-major halves; env override loud. G17
duration-scaling sub-gap closed; decode+mux shipped (flagship stereo ✓, decoder cos 0.99999998).
**Native duration + long-form** (MiniMax docs + Comfy H3-native tutorial, fetched 2026-12-07):
H3 single-pass spec = 4–15s @24fps, 32kHz stereo (trained length ~362 frames). Our takes used
T=7 latent = 22 frames ≈ 0.92s — wrong duration. Beyond 15s the reference method is ComfyUI
MiniMaxH3ContextWindows: overlapping 362/39-frame windows sampled per step, per-band prompts.
GAPS: (1) single-pass 5s (T=37→124f) cost at 720p unmeasured (attention quadratic);
(2) >15s needs ContextWindows-style latent windowing or FL2VA segment chaining;
(3) per-band prompt scripting. tela 30s=508s on 4070 implies chaining/windowing, not 30s single-pass.
nihui/h3-ncnn-vulkan (already WIRED above), SparkStreamer-H3 (Alibaba, 4-step+sparse+FP8),
OrbitQuant-W4A8, MiniMini-H3. **MiniMini size VERIFIED on HF:** `OrientLuna/MiniMini-H3-FL2VA` single
safetensors 9,971,432,872 B = 9.29 GiB exactly as claimed; 4090 speed/residency numbers unverified
(not our rig); license `other` (custom LICENSE in repo - read before any use).
**Status:** SPEC'D (W4A8/SVDQuant loader candidate; our W8A8 path already ships).

### Ahab daily digest (X @ahab_developer 2129412808962117911, 2026-12-06, 20 items)
Aggregator (rung 1) - primaries noted, none cloned yet. Relevant: (1) NikoDemon80/ComfyUI-H3-Motion-Context
v0.9.0 continuation with mask-preserve default + missing-latent error, 48fps via output interpolation
(our temporal lattice uses output-side assembly; read when continuation work starts); (2) silveroxides
pi-H3 2/4-step pruning adapters (HF); (8) MiniMini-H3 Ref2VA ~8.8 GiB / 4090 peak ~11.5 GiB via OrbitX2V
loader - corroborates MiniMini numbers above from a second source; (6) Alissonerdx Qwen4 vision adapter
for H3 (lighter encoder idea). Rest is ecosystem news (Runway/Blender/OTIO/fal).
**Status:** READ (cloned reference/h3-motion-context, GPL - reference only). Mechanism: latent-tail slicing for bit-exact continuation (no pixel roundtrip), backward audio window ending at the join, masked-hold default (v0.9), live layout checks vs ComfyUI with loud refusal. Ours has no chaining yet; port the seam-probe metric idea when long-take work starts.

### AgentSparko (X 2129273505774551079) + Kamimoto/sep_is_heim (X 2129452828515246373)
- AgentSparko: "video compressors that make videos 1000X smaller" - primary RETRIEVED 2026-12-06:
  Wenhao Chai blog "Vision Generators Are Super Compressors" (wenhaochai.com/blogs/ddcm-video.html),
  Turbo-DDCM (arXiv 2511.06424) on MiniMax H3: seed-shared codebook (K=16384, M=256 picks/step,
  20 steps = 40,926 bits = 5,116 bytes/clip) + caption as free side info. Measured vs x264/x265/AV1
  lowest rates on 4 Blender clips (LPIPS parity at 88-99% fewer bits; AV1 keeps PSNR edge).
  Decode cost is the catch: 20 full H3 forwards (H100: 10-20 s @672x384, 5.3-8 min @1344x768);
  on our 2080S that is archive-only. **Status:** LOGGED - archive niche, not adopted (decode cost).
- Kamimoto re Kijai PR Comfy-Org/ComfyUI#17993: Context Windows node gains sequential generation for
  long H3 takes (carries previous segment video+audio forward, fixes boundary composition shift/doubling,
  officially verified 3-minute continuous generation, no extra model, merged to master).
  Relevant to us: our decoder is single-pass global-attention; reference decode windows attention per
  temporal clip. For T>7 takes our attention context differs from reference chunking by construction.
  **Status:** SPEC'D - read PR #17993 before any long-take work; do not claim long-take parity today.
  Field validation (superfang119, X 2129603814600929554, 9-group same-seed A/B at 480p + 1344x768):
  30s 768p take - old (seq=0): 328s, subject teleports back to origin at 19s ("ghost wall"); new
  sequential windows (4+2 steps, carry_frames=5 video / full audio overlap): 340s fully continuous,
  overlap-region sharpness retention 81.5% -> 96.1% at ~equal compute, tail color-overflow stable
  12.0-12.9%. Best schedules: 6-step pika6 (4+2) and Turbo8 (5+3); Turbo4 (3+1) for fast drafts
  (86.6% retention, 16s 768p in 127s). I2VA first-frame lock anchors exposure/skin across windows
  (highlight drift halved). split_conds_to_windows chains multi-act prompts; camera flips hard-cut
  at window boundaries. Siblings merged same day: #17989 long-reference slicing, #17971 accumulator
  VRAM saving, #18248 legacy workflow compat. Our VAE decode already chunk-matches (5+2 latents);
  DiT-side context windows are the missing half for T>157 frames.
- eternityspring (X 2129544355312709885): CodecOPSD (Adobe Research + UVA) for MiniMax-H3
  multi-reference generation - automatically prunes ~70% of reference tokens, avg 1.87x speedup,
  up to 8.4x for 3-video references, near-identical quality. HF: HikariDawn/CodecOPSD-H3-Ref2VA.
  Checkpoint ALREADY on disk: D:/models/h3_refs/codecopsd/codecopsd_minimax_h3_ref2va.safetensors.
  **Status:** LOGGED/SPEC'D - relevant when ref2va/multi-ref work starts (current chain is t2v).
  pixelaigc (X 2129509561300369426) adds the training/inference repo:
  https://github.com/Kiteretsu77/CodecOPSD ("H3 local 4x faster LoRA" - read the repo before
  wiring: pruning is a learned scorer, needs its weights + the token-selection contract).
- tazmannner (X 2129487045831578105): "H3 + Motion Dials: Tuning Individual Layers of a Scene" -
  background and subject rendered as separate H3 clips with per-layer motion settings, then composited.
  **Status:** LOGGED - workflow reference for scene layering (WuBuTV), not engine code.
- doodi_dev (X 2129459573404868709): ComfyUI Motion Previs Studio
  (github.com/navarisun1982/comfyui-motion-previs-studio, MIT) - 3D previs stage (200+ assets,
  20+ motions, 14-135mm lens framing, 60fps preview, video->3D motion extraction) whose
  "Render in ComfyUI" hands shape/color/**depth**/**pose** passes to H3.
  **WuBuMM needs:** the pass-conditioning contract (depth/pose as extra condition tokens is the
  same plumbing as G1 ref2va -- one mask/token path serves refs AND control passes). The 3D
  staging itself is an external creative tool (orchestrator-side), not engine code.
  **Status:** LOGGED/SPEC'D - revisit with G1; read the repo's pass formats before designing.
- forever7943 (X 2129620181190365368) + zxcHolmes/minimax-h3-studio doc
  `fast-episodic-i2v-workflow.md`: production episodic pipeline on **first-frame I2V only**
  (pi-H3 1.5 2-step DWD sparse, 768p, 5-15 s clips, batches <= 300 s, 1:4 speed ratio claimed),
  pre-video gate with 3x3 contact-sheet QC of every first_frame.png, mandatory RelayVSR 2x
  upscale per clip, unified Qwen3-ASR subs after assembly. Ming Image 0.2 for turnarounds +
  first-frame i2i composition.
  **WuBuMM needs:** (a) FL2VA/first-frame conditioning is the production path -- prioritise it
  in G1 (cond segment + denoise mask) over multi-ref; (b) contact-sheet QC = the batch-QC shape
  for G10/G11 (one grid per 9 clips, not per-frame inspection); (c) RelayVSR joins Kandinsky
  as a G9 upscaler candidate (compare when G9 starts).
  **Status:** LOGGED/SPEC'D - workflow reference for the orchestrator (G10); FL2VA in G1.
- PRODUCTION TEXT PATH (found while fixing takes): Comfy minimax.py uses Qwen3-VL-32B truncated to
  50 layers, unnormalized final hidden state (5120 wide), raw prompt (no chat template, no special
  tokens for t2va). The on-disk checkpoint `D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/
  Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors` + `build/qwen3vl32.manifest.json`
  (INT8-split, embed [151936,5120]) match our textenc loader/derive_dims exactly. Direct-32B path
  (QWEN_TAP=50, skip ClipProj) is available; current shipping chain is 4B tap24 -> ClipProj -> 5120.
  VERDICT (same day): cos(ClipProj cond, 32B-direct cond) = -0.0028 -- the ClipProj bridge output is
  orthogonal to production conditioning; takes now use the 32B-direct chain into the Vulkan DiT
  (text_embeds_raw.bin). CPU engine convicted separately: split weights are convrot-rotated
  (plain cos 0.062 vs fp16, undo cos 0.99996+, tools/check_split_basis.c) and its conditioning path
  never rotates activations.
- CuteGuy (X 2129335008376615327): AnyFlow 2.0 distributional trajectory regression - 4-step BF16 LoRAs
  for FLUX.1 Dev / FLUX.3 Klein / Wan2.1 T2V 14B / MiniMax H3 T2VA + Ref2VA 33B (HF folders per base +
  inference configs, GitHub training code, 16xGB200 runs). Alternative 4-step distillation line to
  pi-H3; sampler config lives in the AnyFlow model classes, not stock Comfy nodes.
  **Status:** SPEC'D candidate for 4-step comparison; primaries (HF/GitHub t.co links) not yet resolved.
- R@aiaicreate (X 2129445438617190400): H3 Motion Context v0.9 buzz post (48fps interp, per-clip LoRA
  retention, 1080p on 10GB GPU claim; URL in replies). Same primary as Ahab item 1 above; aggregator
  account (self-described unverified). **Status:** LOGGED - corroboration only, no new primary.

---

## E. Grid root cause (2026-12-06, source-diffed against ComfyUI + ncnn)

Our single-pass GLOBAL VAE decode grids/posterizes even on a known-good latent (Comfy encode->decode
roundtrip: global = grid, tiled = clean). Production semantics are TILED: spatial 256px tiles
(16 latent, overlap 64px/4 latent, slack in vae_ratio units), per-tile rope ids normalized by tile
extents, temporal clips 5+2 latents with frame blend/drop (Comfy decode_temporal/tiled_decode and
nihui/h3-ncnn-vulkan decode_video agree exactly). Windowed-rope on global attention is WORSE (tested).
C11 decoder now defaults to tiled (H3_VAE_GLOBAL=1 = legacy): cos 0.999419 vs Comfy tiled fp16 oracle,
55 s for 720p 36-block decode. Also fixed en route: rope coord [64] table UB at W=78 (self-consistent
here, md5-identical), sigmas[64]/scores[64]/scores[256] capacity hardcodes. Burn-inspector bilateral
metrics improve on the gridded frames but do not fix the grid (upstream semantics were the bug).

---

## F. GAP REGISTER (2026-12-06, full-ledger audit — everything we cannot do yet)

Current shipping chain: 32B-direct textenc -> pi2step DiT (compile-time geometry 7x44x78) -> tiled VAE.
T2V only. Every gap below is a capability/feature of the sent links that the engine lacks. Fix order is
foundation-first; each item lands gated (md5/cosine vs reference) and Vulkan-only.

- **G18 Runtime geometry in DiT** (foundation): LATENT_T/H/W are compile-time defines (build_vk.sh args,
  per-geometry rebuild 66 s). Other engines are runtime-generic. Blocks cheap testing of G1/G2 at multiple
  sizes. Rope tables already malloc-sized; audit every LATENT_* use.
- **G4 VAE encode** (foundation): our VAE is decode-only. Ref2VA, FL2VA first-frame lock and Motion-Context
  continuation all need image/video -> latent. Encoder weights exist in the fp16 video-VAE checkpoint.
- **G20 Textenc residency**: per-encode 26 GB stream (110 s warm). --serve loop: weights host-resident after
  first load, per-prompt layer-stream from RAM (page cache). Raw-byte upload landed (no CPU pack).
- **G2 Long-take context windows** (PR #17993): >157 frames needs sequential windows (4+2 steps,
  carry_frames=5 video / full audio overlap, 81.5%->96.1% sharpness retention). VAE side already
  chunk-matches (5+2 latents); DiT side missing.
  **BUILD SPEC (2026-12-08)**: sequential latent-carry chaining (matlowai-measured superior to
  re-encode: sat drift 1.58->1.16 over 8 segs/~28-31s per seg @480p vs re-encode colour creep +
  ~40s). Machinery exists: H3_DIT_STATE_OUT/H3_DIT_RESUME_STATE (bit-exact identity gate) carries
  the CLEAN x0 latent between segments; each segment = T=37 (124f) at target res, resumed at
  step 0 with tail latents locked (PrefixStream: prev clean tail 12 latent-T/65 audio ticks as
  frozen prefix rows, own noise masks per modality). Keystone re-anchor every 3rd segment
  (clip-1 keyframe+capstone refs, fresh audio at re-anchors — audio carry causes harmonic drone
  6-9/24 segs). Seam QC: boundary-frame Lab/cos metric at joins (loud fail). Orchestrator:
  tools/h3_chain.sh driving render_take_gpu.sh per segment with H3_DIT_RESUME_STATE chaining.
  Note hiwise 8GB data point: two chained 5s segments beat one 243f pass (hangs) — chaining is
  REQUIRED over ~15s, not optional.
- **G3 Motion-Context chaining**: latent-tail slicing continuation (bit-exact, no pixel roundtrip),
  backward audio window, masked-hold. Reference cloned (GPL, read-only). Shares G2 plumbing.
- **G1 Ref2VA/I2VA/FL2VA conditioning**: reference image/video condition tokens in DiT pack; first-frame
  lock anchors exposure/skin (drift halved). CodecOPSD pruning ckpt on disk (70% ref-token prune, 1.87x).
- **G17 Audio decode + mux**: DiT generates audio rows (74) but nothing decodes/muxes them. Audio VAE
  weights referenced in Wan2GP minimax_h3 components.
- **G5/G7/G8 LoRA applicator** (shared machinery): AnyFlow 4-step LoRAs (T2VA + Ref2VA 33B stereo);
  masked per-character LoRA (spatial mask at forward, bf16/fp8/int8-safe); Variable Clock LoRA
  (per-latent seconds conditioning). Today pi2step is a merged checkpoint; no runtime LoRA path exists.
- **G6 MiniMini-H3 option**: 9.29 GiB DiT (size verified on HF). Hive-streamed it fits 8 GB (see
  size re-audit). LICENSE READ 2026-12-08: file is the MiniMax H3 Community License Agreement —
  same terms as base H3 (territory-restricted grant: worldwide excl. EU/UK/Korea/USA; derivatives
  allowed in-territory; >$20M/yr revenue needs separate written authorization). No new restriction
  beyond base H3; territory applicability is a user-side determination. Not adopted yet.
- **G11 Burn-inspector finishing**: bilateral chroma fix as a Vulkan kernel + stripe/chroma metrics as a
  take-script QC gate. Upstream-staleness check first (grid fixed upstream; this is now finishing only).
- **G13 CODA epilogue fusion**: residual/bias/swiglu into GEMM epilogues (speed; VAE FFN is the hot spot).
- **G12 ZenAttention 4-bit KV**: 4-bit attention + KV cache (speed at long T; pairs with G2).
- **G19 DiT residency/server**: load once per geometry, loop takes (kills cold-start 333 s class entirely).
- **G10 Orchestrator**: RefMod scene-lock iteration (render -> lock good scenes -> re-render unlocked ->
  concat), RefPacks encode cache keyed (reference, geometry), prompt formatter. Script-level, no engine change.
- **G9 Kandinsky ImageSR 2.0**: 768p -> 2K stage (pruned+distilled 2.7B). Whole-model Vulkan port; last.
- **G16 Turbo-DDCM decode**: 20-step codebook sampler (archive niche, 5,116 B/clip). Decoder harness only.
- **G15 SparkStreamer / OrbitQuant**: fast-engine/quant references; loader candidates if checkpoints appear.
- **G14 Seed-faithfulness**: paper read; our chain is run-to-run deterministic (proven). The frame-12 drift
  symptom predates the conditioning fix — retest before any sampler work.

**SIZE-DISMISSAL RE-AUDIT (2026-12-08, user directive)**: everything below was parked as "too large for
8 GB" — wrong under hive streaming (only the current block resident; weights stream block-by-block from
RAM, activations tiled/windowed, register-blocked coopmat GEMMs). Re-scored feasible on this rig:
- **Kandinsky ImageSR 2.0** (G9): 2.7B @fp16 = 5.4 GB streamed per-layer-chunk + tiled activations fits;
  whole-model Vulkan port unblocked (was "last").
- **MiniMini-H3** (G6): 9.29 GiB file; hive-streamed blocks ~0.8 GB resident at a time — fits; still
  needs LICENSE read (custom `other`) before any use.
- **LBH learned upscaler**: 182M params (~0.4 GB fp16) + conv activations tiled — fits trivially;
  Vulkan port candidate re-opened (bilinear LBH parked on quality, learned net is the viable form).
- **DWD head @720p**: adapter blocks ~1.1 GB fp16 total; Sol window buffers sized by window (1280 rows),
  full-seq feature buffers 24024x2048 f32 = 197 MB each — fits; 720p timing still to measure end-to-end.
- **4-step pika finals @720p / long-form chaining**: blockers were time/VRAM-residency, not feasibility;
  hive streaming + v10s GEMM + DWD decode put full-length 720p in reach (user demo claim 2026-12-08).
- **tela kernels**: "sm_86+ only" dismissal void — source is ours to port (user, 2026-12-07); CUTLASS
  configs port as tiling constants to Vulkan coopmat (already mined: int8 tile 128x256x64/swizzle8).

Status of the two conditioning-era bugs found by this audit's predecessor work: gemm_i8_tiled tile-transpose
(cos 0.007 -> 0.998) and gpu_attn_out undersize — WIRED/fixed 2026-12-06 (commit e465bb7).

- **720p kernel verdicts (VKPROF step0-exit, RTX 2080S, 2026-12-08)**: baseline v16 GEMM 332.9s +
  cm2 attn 190.4s per step. FALSIFIED (all bit-identical @256p): v19 spike_gemm6 port GEMM 606s
  (spike harness 20.3T @32256 shape does NOT transfer in-engine — constant-fill/warm-L2 artifact;
  their own doc §8f warns probe≠deliverable); v20 = v16+PAD skew 368.4s (+11%); cm4 double-buffer attn
  255.5s (occupancy loss); cm5 reg-prefetch attn 193.8s (wash); cm6 exact-skip@100 attn 204.8s (skip~0).
  WINNERS: full-chunk FFN (H3_FFN_CHUNK=pad_rows) GEMM 294.3s (-11.6%); pf-copy loads + lazy upload
  fences (bit-identical @256p). ATTN exact-skip margin 30 (cm6) built, unmeasured at time of writing.
- **720p state divergence**: post-pf/lazy/chunk-binary step0 state (34756e01) differs from pre-pf p0
  baseline (6d9cf12a) at VELOCITY rms 1.4123 vs 1.4120 (params sane, cos-class ~1). Discriminator
  H3_WLOAD_PF=1+H3_UPLOAD_PIPE=0 launched 2026-12-08 — see session. Until resolved, 720p exactness
  claims rest on @256p md5 gates only.
- **720p chunk resolution (2026-12-08, measured)**: chunk512/1024 corruption @256p was exact-fit
  staging allocations (x16 convert output itself wrong under NO_RECORD); alloc slack (+2048 rows
  x16/ff16, +256 gate/up/ff) makes ALL chunk sizes bit-identical @256p (9c5556e3). @720p DEFAULT
  (single chunk) state bc4eb3dc reproduced x4 configs — production-safe. @720p chunk8192 still
  diverges deterministically (ca00a7dc, reproduced x3 incl NO_RECORD — batch/TLS/pf/lazy all
  exonerated); chunk2048 @720p device-loses at fc2. Do NOT use chunked FFN at 720p until the
  alloc-layout-sensitive overrun is found. VRAM census @720p: device-local demand >8GB at init;
  gate_p/up_p/ff16 fall back to host (PCIe GEMM traffic ~3x) — the engine-vs-bench GEMM gap
  (294s vs ~105s implied) is buffer residency + interleave, NOT clocks (1995MHz sustained) and
  NOT batch barriers (NO_RECORD same pace). Tight-loop kernel rates: fc1 300ms, qkv 452ms
  (v16 == v19) = 16.5 TFLOPS both.
- **Attn kernel trials @720p (VKPROF step0, all falsified vs cm2 190.4s)**: cm1 BR64 213.0s (loose
  numerics), cm4 double-buffer 255.5s (occupancy), cm5 reg-prefetch 193.8s (wash), cm6 exact-skip
  @100 204.8s (skip~0), cm6@30 204.2s AND INEXACT (state 58250afa != bc4eb3dc): skip predicate is
  per-lane (own-row m) while PV is subgroup-cooperative — mixed skip reads stale P into PV.
  Correct form needs subgroupMin(m) uniformity; expected gain small (skip fire rate low). Line closed.
