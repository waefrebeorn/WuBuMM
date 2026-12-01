# Research log: what the timeline is saying about H3 and its competitors

Kept short on purpose: these are pointers with a verdict, not summaries.

## VMEdit (Tencent, arXiv 2611.40463, 30 Nov 2026) -- H3 is the base model

Instruction-based **video motion editing**: text says "replace the three knee raises with three
kicks", the video is re-rendered with identity, clothing and background preserved. Zero-shot, no
paired real-video supervision, no cascade.

Why it matters to us: their base model is **H3-Ref2V**, and one baseline is
`UMO + H3-Ref2V*` (their motion-guided finetune of H3). So the H3 family we are porting has a
reference-to-video variant whose conditioning is exactly the ref-image/ref-audio token segments our
packer already names (`seg_name()`: 3 ref_img, 4 ref_audio) but the engine does not implement.

Read for: how they inject the reference video (token segment? latent concat? channel mask?) and what
"proxy-to-real transfer" changes in the objective. That is a **second engine feature** behind the
audio branch -- not urgent, but it is the difference between "H3 makes clips" and "H3 edits your
clip", which is what people are actually publishing with.

Verdict: 🟡 roadmap item. Revisit after the DiT block path is verified against a reference forward.

## MAGI-2 (preview, Nov 2026) -- watch, nothing to port

First-person city-glide demo, praised for camera behaviour and physics; the timeline's own summary
notes the usual worries (VRAM for local runs, weights not released). Compared directly against
MiniMax H3 in the replies.

Verdict: 🔴 no weights, no code, no contract to port. Logged so we do not rediscover it later.
Re-check when weights ship; the interesting question will be whether it uses a fundamentally
different temporal mechanism or the same DiT + flow-matching recipe with a bigger model.
