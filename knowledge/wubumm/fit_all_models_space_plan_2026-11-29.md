# Fit-everything plan: lightest usable variant of every model we run (2026-11-29)

Goal: run the whole media stack — H3 video, Music3, the text encoder, the VAEs, TTS — in the
least space, without giving up the things we actually need. Every size below is a real file size
read from the Hub API or from this machine today, not an estimate.

## What we have now, measured on this box

| model | file | size | where |
|---|---|---|---|
| H3 DiT, f16 (pi-2step merged) | `minimax_h3_pi2step_f16.safetensors` | **40.25 GB** | `C:/AI_NVMe/models/h3` |
| H3 DiT, int8 (pi-2step merged) | `minimax_h3_pi2step_i8.safetensors` | **20.99 GB** | `C:/AI_NVMe/models/h3` |
| H3 DiT, pruned int8 convrot (FL2VA) | `MiniMax-H3-FL2VA-pruned_rank8_int8_convrot` | 21.06 GB | `D:/code/Wan2GP/ckpts` |
| H3 DiT, f16 FL2VA (reference) | `MiniMax-H3-FL2VA-fp16.safetensors` | 40.31 GB | `D:/code/Wan2GP/ckpts` |
| H3 video VAE | `minimax_h3_video_vae_fp16` | 5.21 GB | C: + D: |
| H3 video VAE, int8 | `minimax_h3_video_vae_int8_convrot` | 2.81 GB | `C:/AI_NVMe/pi3/models/vae` |
| H3 video VAE, fp8mix | `minimax_h3_video_vae_fp8mix` | 2.79 GB | `D:/code/Wan2GP/ckpts` |
| H3 audio VAE | `minimax_h3_audio_vae_fp32` | 0.61 GB | C: + D: |
| H3 text encoder | `qwen3vl_32b_minimax_h3_nvfp4_awq` | 15.69 GB | `C:/AI_NVMe/pi3/models/text_encoders` |
| H3 adapters | pi 2/4-step int8 convrot | 2.19 GB each | C: |
| upscaler | `minimax_h3_latent_upscaler_3d_bf16` | 0.69 GB | D: |
| **Music3 weights** | expected at `D:/1aivoice/WuBuMM/models/MiniMax-Music3/**` | **not present** | the path in our code is `D:/1aivoice/...` and **`D:/1aivoice` does not exist**; `E:/engines/MiniMax-Music3` is an 80 MB code repo, `E:/1aivoice` is empty |

C: holds 66 GB of H3 alone against **29 GB free**. That is the space problem in one sentence.

## The lightest published variant of each family

### H3 DiT (Turing-compatible only — no NVFP4 path on the 2080S)

| variant | size | source repo | note |
|---|---|---|---|
| pruned GGUF **Q4_K_M** | **11.56 GB** | Abiray/MiniMax-H3-Pruned-GGUF | smallest practical; GGUF loader needed (we have `src/wubumm_gguf.c`) |
| pruned GGUF Q5_K_M | 14.07 GB | same | |
| pruned GGUF Q6_K | 16.73 GB | same | |
| pruned GGUF Q8_0 | 21.58 GB | same | |
| pruned int8 convrot (safetensors) | 21.06 GB | DeepBeepMeep/MiniMax-H3 | **native to our engine today** |
| **already on disk: pi2step int8** | **20.99 GB** | local | half of f16, same architecture, no new loader |
| HyperFlow-Flash-14B int8 | 15.27 GB | DeepBeepMeep/MiniMax-H3 | a 14B distillation — different model, needs validation |
| NVFP4 QAD | 13.79 GB | DeepBeepMeep | **Blackwell only — not our card** |

### H3 text encoder (Qwen3-VL-32B)

| variant | size |
|---|---|
| GGUF **Q2_K** | **8.49 GB** |
| GGUF Q2_K_M (unsloth naming) | 13.10 GB |
| GGUF Q4_K_M | 14.58 GB (DeepBeepMeep) / 18.22 GB (unsloth) |
| nvfp4_awq (ours) | 15.69 GB |
| int8 quanto | 26.72 GB |
| layer50 bf16 | 51.51 GB |

### H3 VAEs

| decoder | size | note |
|---|---|---|
| **LightVAE Lite int8** | **1.18 GB** | 12-layer decoder, keeps original encoder, ~2.97x decode claim |
| Sol VAE int8 | 2.00 GB | reported faster *and* sharper than LightVAE (WanGP #2625) |
| video VAE int8 convrot | 2.81 GB | ours today for the ComfyUI path |
| video VAE fp8mix | 2.79 GB | |
| video VAE fp16 | 5.21 GB | fp32-equivalent oracle |
| X2 detail upscaler | 2.83 GB | optional |

### Music3 (Comfy-Org packaging, public)

| piece | fp32/bf16 | int8 convrot | GGUF |
|---|---|---|---|
| DiT | 9.83 / 4.91 GB | **2.50 GB** | transformer Q4_K 1.39 GB |
| text encoder | 18.47 / pruned 16.71 GB | **9.20 GB** (pruned) | language_model Q4_K 6.28 GB |
| DAV / RVQ | 0.22 GB | — | 0.71–1.29 GB |
| **stack total** | ~28 GB | **~11.9 GB** | ~8.4 GB |

### Everything else

Kokoro-82M TTS is 0.33 GB (already the small end of the family); Qwen3.5-2B GGUF Q5_K_M 1.44 GB.

## The plan, in the order that actually frees space

1. **Switch the H3 DiT to the int8 checkpoint we already own.** 40.25 → 20.99 GB: frees **19.3 GB on
   C:** and should cut per-step streaming roughly in half. Gate: the T=7 golden latent hash and a
   take at T=37 must still decode; int8 is a genuine arithmetic change, so the gate is cos/latent
   parity against the f16 run, not byte-identity.
2. **If int8 passes, delete the f16 40 GB** (keep D:'s FL2VA-fp16 reference until the film is done).
   C: goes from 29 GB free to ~48 GB free.
3. **VAE: LightVAE Lite int8 (1.18 GB)** in place of the 5.21 GB fp16 decoder for routine takes,
   keeping fp16 as the oracle. Gate: PSNR/frame vs the fp16 decode on one take (their own claim is
   >56 dB vs fp32 on small checks).
4. **Text encoder: Q2_K GGUF (8.49 GB)** only if the C11 TE can consume GGUF and the conditioning
   still matches the reference at cos >= 0.9999. Otherwise keep nvfp4_awq 15.69 GB — it is already
   the second-smallest and it is verified.
5. **Music3: re-acquire the Comfy-Org int8 set (~11.9 GB) to E:/models/music3** and **fix the stale
   paths** — every Music3 path in `tools/` points at `D:/1aivoice/...`, which no longer exists.
   That is a real defect: the engine cannot load Music3 today.
6. **Cold storage policy:** only the *hot* set stays on C: (H3 DiT int8 21 GB + TE 15.7 GB + VAE
   1.2 GB + adapters 4.4 GB ≈ 42 GB). Everything else — GGUF duplicates, fp16 oracles, the 106 GB
   reference pack, Music3 — lives on D:/E: where there is 638 GB and 348 GB free.

**Resulting footprint if all six land:** hot C: ~42 GB (fits in 29 GB free only after step 2 frees
19 GB), D:/E: reference + cold sets. Total *live* stack drops from ~150 GB to roughly **50 GB**,
and the two things that cost us time — 40 GB of weights streamed per step and a 5.2 GB decoder —
both shrink.

## Sources

- H3 pruned GGUF sizes: https://huggingface.co/Abiray/MiniMax-H3-Pruned-GGUF
- H3 full-size GGUF: https://huggingface.co/unsloth/MiniMax-H3-GGUF
- DeepBeepMeep H3 repack (int8/pruned/NVFP4/LightVAE/Sol VAE): https://huggingface.co/DeepBeepMeep/MiniMax-H3
- Music3 Comfy packaging: https://huggingface.co/Comfy-Org/MiniMax-Music-3
- Music3 GGUF: https://huggingface.co/Serveurperso/MiniMax-Music3-GGUF , https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF
- Qwen3-VL-32B H3 GGUF: https://huggingface.co/nif0/Qwen3-VL-32B-Instruct-MiniMax-H3-GGUF
- LightVAE packaging: https://huggingface.co/DeepBeepMeep/MiniMax-H3/blob/main/minimax_h3/LightVAE-README.md
- Speed context: `knowledge/wubumm/h3_lightest_fastest_research_2026-11-29.md`
