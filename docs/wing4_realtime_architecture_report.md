# Wing 4 Research Report — Realtime Architecture & Agent Harness Patterns

Date: 2026-08-23 · Scope: streaming/chunked media generation, runtime hot-swap, latency budgeting, realtime voice/music, agentic generate→evaluate→refine loops over media. Target rig: RTX 2080 Super 8GB + Ryzen 3600. Mapped onto WuBuMM's C11 module architecture (`wubu_kernel_register()`-style dispatch, opaque structs, per-stage parity gates).

---

## 1. Streaming / chunked video generation

### StreamDiffusion (v1) and StreamDiffusionV2
- **StreamDiffusion** (arXiv:2312.12491): image-level streaming pipeline. Key tricks: **stream batching** (pipelining U-Net stages across denoise steps), **Stochastic Similarity Filter** (skip denoising frames that barely changed), CPU-GPU queue overlap. Measured **91.07 FPS on RTX 4090** for img2img at 512×512 with 1-step distillation; ~40 FPS class on smaller cards. Source: https://arxiv.org/abs/2312.12491
- **StreamDiffusionV2** (arXiv:2511.07399, Nov 2025): extends to *video* diffusion as a streaming system. Measured on 4×H100: TTFF ≈ **0.5 s**, throughput up to **58.28 FPS (14B model) / 64.52 FPS (1.3B)** across heterogeneous GPUs and flexible step counts. Motivation section documents why fixed-size chunks fail SLOs (81-frame chunk → 5.31 s theoretical TTFF even on H100). Sources: https://streamdiffusionv2.github.io/ , https://arxiv.org/html/2511.07399v1

### StreamDiT
- Streaming text-to-video DiT (flow matching + adaLN), multi-step distillation. Claimed/measured in paper: **16 FPS @ 512p real-time on a single GPU** (paper says H100-class; the awesome-realtime-video-generation leaderboard lists it as "<400 ms TTFF, 16 FPS on RTX 4090" — treat the 4090 number as **claimed-unverified**, the H100/paper number as paper-reported). Sources: https://arxiv.org/abs/2507.03745 , https://cumulo-autumn.github.io/StreamDiT/

### Curated leaderboard (community numbers, mostly claimed-unverified)
https://github.com/yepicaiaaron/awesome-realtime-video-generation — table lists LiveTalk (<100 ms TTFF, 30+ FPS, 4090), StreamDiT (<400 ms, 16 FPS, 4090), StreamDiffusionV2 (<500 ms, 20+ FPS, 4090). Community-maintained; hardware attribution inconsistent (some entries say 4090 where papers used H100). Use as a map of what exists, not ground truth.

### Other named systems
- **CausVid** (MIT/Adobe, arXiv:2412.07772): causal DiT + KV caching, continuous indefinite streaming; dev.to secondary source reports **~9.4 FPS sustained** (secondary, unverified against paper).
- **LTX-Video / LTX-2** (Lightricks): fast-than-real-time claims ("30 FPS @1216×704 on H100" per dev.to summary — claimed-unverified); LTX-2 marketed "4K on consumer GPUs" (Oct 2025) — **marketing claim, unverified**. https://bonega.ai/en/blog/ltx-video-open-source-revolution , https://dev.to/viborc/real-time-open-source-ai-video-generation-is-here-and-heres-what-you-can-build-with-it-41d5
- **Scope** (Daydream, open source): production app running multiple realtime pipelines (StreamDiffusion V2, LongLive, Krea Realtime); a community member ran it live for 2.5 h. https://github.com/daydreamlive/scope
- **Matrix-Game 2.0**: open-source real-time streaming interactive world model (arXiv:2508.13009).

**Core architectural patterns extracted:** (a) small sliding-window chunks with history conditioning instead of one big chunk; (b) TTFF vs throughput as separate SLOs; (c) similarity filters to skip redundant work; (d) pipeline parallelism across stages/steps; (e) distillation to 1–4 steps is what makes consumer-GPU realtime plausible.

## 2. Hot-swapping model components at runtime

- **vLLM LoRA serving**: base weights resident once; adapters swapped via REST API at runtime without restart (v0.6.2+); `max_loras` / `max_cpu_loras` = GPU-resident vs CPU-staged adapter pools; warm-up adapters before traffic to avoid first-hit jank. https://docs.vllm.ai/en/latest/features/lora/ , https://www.spheron.network/blog/lora-multi-adapter-serving-gpu-cloud/
- **Anyscale multi-LoRA recipe**: two-tier staging (CPU pool > GPU pool), `max_num_adapters_per_replica`, explicit warm-up step. https://docs.anyscale.com/llm/serving/multi-lora
- **MOLA (MLX)**: load base model once; each 50–200 MB adapter hot-swappable, no merge/reload; swap applied per-forward-pass. https://github.com/ml-explore/mlx-lm/discussions/1056
- **Superlinked engine**: LRU eviction policy over adapters (`max_loras_per_model`). https://superlinked.com/docs/engine/lora

**Pattern:** adapters are small side-tensors applied at known injection points; the hot-swap mechanism is really (1) an async loader that stages weights into pinned host memory, (2) a device upload that swaps pointers between forward calls, (3) an eviction policy, (4) a warm-up call so the first inference after swap doesn't blow the latency budget.

## 3. Latency budgeting patterns for audio (<50 ms conversion paths)

From w-okada / VCClient ecosystem (closest analogue to WuBuRVC):
- End-to-end latency = `buf + res`: input buffer (chunk) duration + model processing time. Tutorial states this explicitly: https://github.com/w-okada/voice-changer/blob/master/tutorials/tutorial_rvc_en_latest.md
- Chunk size directly trades quality ↔ latency; common community settings: chunk 128–512 samples (~8–32 ms at 16 kHz hop), "extra" crossfade tail 4096–8192 samples.
- Crossfade stitching: 80–100 ms crossfade for fastest voice, 150 ms for quality (Vonovox/AI Hub docs). https://docs.aihub.gg/realtime-voice-changer/local/vonovox/
- Practical wisdom from issues: GPU headroom matters more than peak speed — stutter comes from contention; users dedicate a whole GPU or split tasks across GPUs. https://github.com/w-okada/voice-changer/issues/1206
- Known failure mode: response time creep/jitter over time (GC, memory growth, driver buffering) — discussion #1275. https://github.com/w-okada/voice-changer/discussions/1275
- Moshi reference point (not <50ms but the canonical streaming-audio budget): theoretical latency **160 ms** = 80 ms Mimi frame + 80 ms acoustic delay; practical ~200 ms on L4. Shows how frame size + algorithmic lookahead set the floor. https://github.com/kyutai-labs/moshi , https://arxiv.org/abs/2410.00037

**Budget decomposition to copy:** capture-buffer + hop/frame size + compute + crossfade/output-buffer + OS/driver jitter reserve, each measured separately.

## 4. Real-time voice/music systems

- **Moshi/Mimi** (Kyutai): full-duplex multi-stream speech LM; RQ audio codec at 12.5 Hz frames, 1.1 kbps, streaming with 80 ms frame latency; Depth Transformer handles intra-frame codebook deps, Temporal Transformer handles time. Rust (moshi-server) + PyTorch implementations; runs on consumer GPUs. Sources above + release blog https://kyutai.org/blog/2024-09-18-moshi-release/
- **w-okada voice-changer**: de-facto OSS realtime RVC changer; server/client split, MMVCServerSockets protocol, chunk/crossfade knobs as above.
- **WuBuRVC (our own)** already occupies this slot — these are the external reference points for its latency accounting.

## 5. Agentic creative harnesses (generate → evaluate → refine)

- **AWS Prescriptive Guidance — evaluator/reflect-refine loop patterns**: canonical generator→evaluator→feedback-control-loop framing. https://docs.aws.amazon.com/prescriptive-guidance/latest/agentic-ai-patterns/evaluator-reflect-refine-loop-patterns.html
- **OpenAI Self-Evolving Agents cookbook**: layered graders — deterministic Python checks first (cheap, stabilizing), then semantic similarity, then LLM-as-judge failsafe with pass thresholds; loop re-prompts/fine-tunes on failures. Directly transplantable to media: deterministic metrics (PSNR/LPIPS, clap-score, cosine parity) before VLM judges. https://developers.openai.com/cookbook/examples/partners/self_evolving_agents/autonomous_agent_retraining
- **SIDiffAgent** (arXiv:2602.02051): training-free self-improving diffusion agent using Qwen-VL to critique and refine its own generations — a concrete instance of VLM-judged frame editing. https://arxiv.org/html/2602.02051v1
- **Reflexion / SELF-REFINE lineage** (via awesome-agent-papers): bounded iteration caps, verifier training, experience distillation. https://github.com/luo-junyu/awesome-agent-papers
- Pattern consensus: critique must be grounded in *concrete rubrics*, loops need hard iteration caps, and cheap graders run first.

## 6. Adoptable patterns for WuBuMM (mapping to C11 architecture)

| # | External pattern | WuBuMM/C11 mapping |
|---|---|---|
| 1 | Sliding-window chunked generation w/ history condensation (StreamDiffusionV2, CausVid) | Add a `wubu_stream_ctx_t` opaque struct holding rolling latent history; video kernels take `(ctx, new_chunk)` not stateless buffers. Register stream-capable kernels under a distinct kernel class so parity gates can compare them against batch-mode references. |
| 2 | Separate TTFF and throughput SLOs | Instrument every registered kernel with two counters (`first_output_ns`, `sustained_period_ns`); the dispatch registry becomes the natural place to enforce per-stage budgets — reject/warn when a kernel exceeds its declared stage budget. |
| 3 | Runtime LoRA hot-swap (vLLM REST swap, MOLA no-reload, Anyscale warm-up + CPU/GPU staging pools) | Extend `wubu_kernel_register()` with an **adapter slot API**: opaque `wubu_adapter_t` staged in pinned host RAM, atomic pointer swap into kernel params between calls, explicit `warmup(kernel, adapter)` entry, LRU eviction. Swap only at chunk boundaries. |
| 4 | Backend dispatch registry (already ours) + similarity-filter skipping | Add optional `should_skip(frame_delta)` hook in kernel vtable (StreamDiffusion's stochastic similarity filter generalized); default NULL = always process. |
| 5 | Latency budget decomposition (w-okada `buf+res`) | Formalize in WuBuRVC: per-stage measured budget table (capture / hop / HuBERT / flow / vocoder / crossfade / driver jitter), logged by the existing verification harness. Treat budget regressions like parity regressions — gate on them. |
| 6 | Frame-size sets latency floor (Moshi 80+80 ms) | Document each module's intrinsic frame/hop and lookahead in its registration descriptor so composition can compute end-to-end floor before running. |
| 7 | Layered graders: deterministic → metric → judge (OpenAI cookbook, SIDiffAgent) | Per-stage parity gates stay as tier 1 (cosine vs PyTorch ref); add tier 2 media metrics (clap/LPIPS) and optional tier 3 VLM judge only offline — never inside realtime path. A/B gates = same input through old/new kernel, diff score thresholded. |
| 8 | Bounded reflection loops w/ rubric grounding | For any agent-driven refinement over WuBuMM output: hard iteration cap, rubric stored alongside results, critique trail persisted (matches our session-librarian habits). |
| 9 | GPU headroom / contention discipline (w-okada issue wisdom) | On the 2080 Super 8GB: serialize audio + video kernels via the dispatcher rather than concurrent streams; consider pinning WuBuRVC to CPU-only mode when video generation owns the GPU (we have the AVX2 CPU engines). |

### Reality check for our rig
Every verified realtime-video number above comes from 4090/H100-class hardware (24–80 GB). Nothing measured supports full diffusion video generation realtime on an 8 GB 2080 Super. Achievable on our rig per evidence: (a) realtime *audio* (proven, WuBuRVC), (b) low-resolution 1–4 step distilled image/streaming preview (StreamDiffusion-v1-style, likely sub-realtime but interactive), (c) all the *architecture* — chunking, hot-swap, budgets, gates — built now so bigger GPUs drop in later. Any project claiming realtime video on ≤8GB cards should be treated as unverified until we reproduce it.

## 7. Source index
- StreamDiffusion: arxiv.org/abs/2312.12491 · StreamDiffusionV2: arxiv.org/abs/2511.07399, streamdiffusionv2.github.io · StreamDiT: arxiv.org/abs/2507.03745, cumulo-autumn.github.io/StreamDiT · Leaderboard: github.com/yepicaiaaron/awesome-realtime-video-generation · Scope: github.com/daydreamlive/scope · Matrix-Game 2.0: arxiv.org/abs/2508.13009 · CausVid: arxiv.org/abs/2412.07772 (FPS via dev.to secondary)
- vLLM LoRA: docs.vllm.ai/en/latest/features/lora/ · Anyscale: docs.anyscale.com/llm/serving/multi-lora · MOLA: github.com/ml-explore/mlx-lm/discussions/1056 · Superlinked: superlinked.com/docs/engine/lora · Spheron: spheron.network/blog/lora-multi-adapter-serving-gpu-cloud
- w-okada: tutorial_rvc_en_latest.md, issues/1206, discussions/1275 · Vonovox: docs.aihub.gg/realtime-voice-changer/local/vonovox
- Moshi: arxiv.org/abs/2410.00037, github.com/kyutai-labs/moshi, kyutai.org/blog/2024-09-18-moshi-release/, kyutai.org/blog/2026-04-30-moshi-rag/
- Agents: AWS evaluator-reflect-refine patterns · OpenAI self-evolving agents cookbook · SIDiffAgent arxiv.org/html/2602.02051v1 · github.com/luo-junyu/awesome-agent-papers
