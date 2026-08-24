# H3 Lily-Pad Sweep 2 — AudioRefine + GGUF ecosystem (2026-08-24)

## NEW: Adudeguyman/ComfyUI-H3-AudioRefine (49 stars, MIT)
Freeze video latents, keep refining AUDIO in low-step turbo H3 generations:
- Problem it solves: turbo LoRA (4-step) degrades audio more than video
- Technique: continue audio denoising passes with video latent FROZEN
- ⚠️ Caveat from README: attention backend must handle cross-length q/kv
  (audio queries vs full-sequence keys) — relevant to our C11 attention kernel
→ DIRECTLY applicable to our engine: same trick works for any joint AV model.
Our C11 sampler could implement "audio-refine" as a post-pass.

## GGUF quantization ecosystem EXPLODED for H3 (awesome-minimax-h3-integration table)
Key fits for our 8GB rig:
- **MarxistLeninist/MiniMax-H3-FL2VA-Pruned-IQ1_S: 3.78 GiB — smallest DiT published** (pruned+IQ1)
- unsloth pruned Q2_K: 6.26 GiB; UD-Q2_K_XL: 7.51 GiB; pruned Q3_K_M: 8.16 GiB
- FL2VA and REF2VA variants both exist; unsloth + leejet + molbal + Abiray + realrebelai + vantagewithai all publishing

## Music-video end-to-end pipeline exists
Music3 (Comfy-Org repack) → song; H3 Turbo 4-step → music video w/ synced audio.
YouTube workflow demonstrates the full chain — our engines target exactly this.

## Community notes
- Turbo usage: strength 0.75, er_sde sampler, 6–10 steps for full-body shots
- RTX 3060 12GB: 2:19-min video @0.8MP takes ~5h (turbo) — our realtime targets need the C11 path
- Reddit roundups confirm rapid daily uploads (Longvideos pack etc.)

## Queue additions
6. Port AudioRefine trick to C11 sampler (freeze-video/refine-audio pass)
7. Evaluate pruned-IQ1_S DiT (3.78GB) vs our flowmodel port memory budget
8. GKD v3 relaunched with loop-2 fixes (beta=0.5 JSD, temp 1.2, lmbda 0.75,
   grad-checkpointing OFF per TRL #4560 slowdown, teacher 4-bit via init kwargs)
