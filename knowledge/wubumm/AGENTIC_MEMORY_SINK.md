# Agentic memory sink — what NVIDIA's Agentic LongLive means for WuBuMM

Source: *Agentic LongLive: Asynchronous Agentic Memory for Long Video Generation*, arXiv **2611.34907**
(25 Nov 2026, NVIDIA / MIT / CUHK), code `NVlabs/LongLive/Agentic-LongLive`. Read for the streaming
design, not to adopt the code.

## What it actually does

Real-time AR generators keep memory only as KV cache: an attention sink holding the first frames plus a
short window of recent ones. Everything older is forgotten, and what *is* kept is the model's own
output — so a wrong face gets copied forward.

The fix is an **LLM memory agent on separate GPUs** that:

- reads only the prompts revealed so far and **never the generated video** (open loop),
- keeps a text state plus evolving images per person / object / place,
- composes a **global image G** and a **per-shot image M**,
- has an **auxiliary GPU prefill them into the generator's attention sink** before the next shot starts,
- writes **entity cards** into prompts that name those entities,
- commits memory version 0 immediately (even if it fails its own check) so checks never cause lag, then
  redraws opportunistically and swaps only if the new version passes and scores no lower,
- carries a **memory lag k** — if shot *i*'s memory is not ready, it reuses the newest committed one.

Constituent models: planner Qwen3-8B + GRPO LoRA (RL) with EAGLE-3 decoding; checker + scene router
Qwen3.6-35B-A3B FP8; memory images FLUX.2-klein-4B at 4 steps. The only call on the critical path once a
prompt arrives is **scene routing** (keep place / recall earlier place / new place).

Reported: persistent-state accuracy **+26.3**, protagonist identity **+44.9**, revisited-place
consistency **+40.4** over LongLive-2.0, for **~1 % extra generation time on H100**. 34.3 FPS on one
8×B200 node in BF16. Benchmark: LongStory-Online, 25 stories / 857 shots / ~150 min, revealed one shot
at a time.

## The four constraints it names, and why they matter to us

| | Constraint | Consequence |
| --- | --- | --- |
| C1 | the future prompt is unknown | memory for shot *i* must be prepared before prompt *i* exists |
| C2 | no length limit | GPU memory must stay constant → fixed attention window |
| C3 | hard deadline | the stream never waits; plan/draw/prefill must all be hidden |
| C4 | no rollback | played shots cannot be repaired |

## What transfers to WuBuMM

**1. The memory sink is a KV-cache schema, not a model change.** A memory image is VAE-encoded, projected
by the *frozen* DiT, and its K/V are written into dedicated cache slots ahead of the streaming window.
WuBuMM already owns the H3 paged KV cache, so this is an allocator/scheduling feature rather than a
retrain — a pinned "sink" region plus a prefill pass that writes it.

**2. C2 is already our design.** Our 8 GB box cannot hold 60 GB of KV; the fixed attention window plus
paged resident blocks is exactly the constant-memory discipline this paper assumes. The paper's
hardware (6×H100, or 8×B200 for real time) is the thing we are *replacing*, not copying.

**3. Entity cards are prompt engineering, and they are measurable.** Worth remembering: cards for
*every* injected member cost **22.4 framing points**, while cards only for entities the prompt names
cost **none** (−0.7, not significant). So: card what the prompt names, nothing else.

**4. Our real edge is closed loop.** The paper is explicitly open loop — its own authors ask "if the
agent never sees the video, how would it notice the generator has already drifted?" Their code ships a
`read_generated_video` ablation, i.e. it is not the default. We generate the latent ourselves, so
computing a drift signal from frames costs us no extra decode and no extra VRAM: we read the latent we
already produced before it is discarded. That closes the loop NVIDIA leaves open, and it is a direct
consequence of owning the whole stack instead of bolting an agent onto someone else's server.

**5. The H3 caveat is a hard constraint on our async design.** The paper states that on MiniMax-H3 the
**memory K/V depend on the prompt** and therefore *cannot be prefilled before the prompt arrives*.
LongLive-2.0 gets free async prefill; H3 does not. Any WuBuMM streaming scheduler must budget a
prompt-conditional prefill inside the shot deadline rather than assuming the memory is free.

**6. A known failure mode to guard against:** with the whole G injected, the generator gets pulled back
to the previous place on scene changes — H3 is the *most* affected because it attends to memory in every
chunk. The paper's fix is a **foreground-G mask** (BiRefNet) so only the subjects carry over. Expect to
need the same when we inject G into H3.

## Concrete WuBuMM plan (not yet started)

1. **KV sink region** — extend the paged cache with `N_sink` pinned slots per stream, never evicted.
2. **Prefill path** — VAE-encode memory image → latent → H3 forward on those tokens only → write K/V.
   For H3 this must run *after* the prompt is known (see 5).
3. **Scheduler** — commit-and-swap with a lag counter, exactly as described: newest fully prefilled
   version wins at a shot boundary; never mix two versions mid-shot.
4. **Closed-loop drift** — cheap per-shot score from the latent we already have; flag on threshold and
   feed the *next* shot's memory choice. This is the piece NVIDIA does not do.
5. **Foreground mask** — gate global-scene injection per shot, else scene changes regress.

Nothing here is gated yet. The parity programme stays the priority: the sink is meaningless until the
32-block stack and the VAE decode are bit-exact.
