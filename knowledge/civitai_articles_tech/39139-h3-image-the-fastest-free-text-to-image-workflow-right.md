# H3-Image: The Fastest Free Text-to-Image Workflow Right Now

_query: workflow_

MiniMax-H3-Image is the #1 open-weights image model on the AA Editing leaderboard (Elo 1,138) — 16 MP output in 6 steps, with edits from up to 16 reference images. The free lite workflow is on Civitai: https://civitai.com/models/3055687 — this guide shows how to run it and get good results. The full pack (4 workflows + prompt library + guides) is on Whop: https://whop.com/imagelab/h3-image-workflows-minimax-h3-pruna-p-h3-16-mp-multi-reference-edit-comfy

What H3-Image isMiniMax-H3-Image is a 33.1B dense DiT image model. Three numbers matter: 16 MP maximum output (4096×4096), 6-step sampling, and up to 16 reference images per edit. Pruna's P-H3-Image is the compressed version — the same quality at 8 MP in 8 steps, from 21 GB VRAM. Both run natively in ComfyUI 0.45.0+ with no custom nodes.

Why 6 steps and 16 MP matter6 steps means seconds per image instead of dozens of steps — you iterate fast: prompt, queue, judge, adjust. CFG is 1, so there is no guidance tuning to fight. 16 MP (4096×4096) is print-size output straight from the sampler — no upscaler round-trip for posters, covers and product shots. The lite defaults to 2048×2048 (4 MP); set the conditioning + latent to 4096×4096 for the full 16 MP.

How to run the free lite1. Install ComfyUI 0.45.0+ (H3 native support landed 10 Nov 2026).

2. Download the int8 set from Comfy-Org/MiniMax-H3-Image on Hugging Face — three files, ~49 GB total:

- minimax_h3_image_pruned_int8_convrot.safetensors (21 GB) → models/diffusion_models/

- qwen3vl_32b_minimax_h3_int8_convrot.safetensors (27.1 GB) → models/text_encoders/

- minimax_h3_image_vae_fp16.safetensors (1.17 GB) → models/vae/

3. Drag the lite JSON onto the canvas, check every loader shows the right file, edit the prompt, queue.

24 GB+ VRAM recommended. On a 16 GB card, use the P-H3 w4a8 set at 4 MP and let ComfyUI offload.

Practical tips- Write full, specific prompts. H3 renders full captions far better than short requests. Use the formula: [Medium] + [Subject + concrete details] + [Setting] + [Lighting] + [Camera] + [Style]. Example: "Full-color outdoor photograph, a young Moroccan woman in her twenties with brown skin and long dark hair, wearing a cream linen dress, standing in a riad courtyard, frame-center, golden hour sunlight through orange trees, 85mm portrait lens, shallow depth of field, photorealistic".

- With the P-H3 upsampler ON, do the opposite: write a short request ("a street food stall in Marrakech at night") and let it expand.

- There are no negative prompts — say what IS present ("bright daylight", not "not dark").

- Skip hype words ("amazing", "stunning", "ultra detailed") — they make P-H3 worse. Keep prompts concrete and structured, under ~350 words.

- Text in images: short quoted strings only ("FESTIVAL ATLAS 2027"). Long passages drop letters.

- Stay at or above 2048×2048 — below the 4 MP floor, output goes soft.

- Out of memory? Drop to 2048×2048, switch to the w4a8 P-H3 set, or turn the upsampler off.

- One thing per edit. Change a single element per run and keep the same seed for variations — long multi-change prompts drift identity.

Resolutions (P-H3, 8 MP)| Ratio | Size |

|---|---|

| 1:1 | 2912×2912 |

| 4:3 | 3360×2496 |

| 3:2 | 3552×2368 |

| 16:9 | 3872×2176 |

| 3:4 | 2496×3360 |

| 2:3 | 2368×3552 |

| 9:16 | 2176×3872 |

Edits work best at 4–8 MP.

Multi-reference editingThe full pack's edit workflow takes two images — image_1 is the photo to edit, image_2 the reference — and you address them as &lt;Picture 1&gt; and &lt;Picture 2&gt; in the prompt: "Edit &lt;Picture 1&gt;: restyle it with the colors and mood of &lt;Picture 2&gt;. Keep the composition and the main subject unchanged." Up to 16 references per edit.

What's in the full pack4 workflows — T2I 16 MP, multi-reference edit, P-H3 8 MP with the Qwen3.5-9B prompt upsampler, and a 2-step FastDraft (pDMD LoRA) for drafts — plus 10 copy-paste prompt formulas, edit recipes, and full guides in English and Arabic.

Licence noteMiniMax H3 Community License: the weights exclude the US, EU, UK and South Korea without a separate licence from MiniMax, products built on it must show "Powered by MiniMax H3", and revenue over $20M/year needs written permission. Read the model card before commercial use.

Honest noteThese workflows were built from the official ComfyUI docs and model cards and structure-checked — not GPU-tested in our sandbox (no GPU). If a node loads red, update ComfyUI to 0.45.0+ and re-add the node from the canvas.

Links- Free lite on Civitai: https://civitai.com/models/3055687

- ImageLab store: https://whop.com/imagelab

- Free starter on Whop (lite + cheat sheet): https://whop.com/imagelab/free-starter-h3-image-workflows

- Full pack on Whop: https://whop.com/imagelab/h3-image-workflows-minimax-h3-pruna-p-h3-16-mp-multi-reference-edit-comfy

- Official docs: https://docs.comfy.org/tutorials/image/minimax/minimax-h3-image

Follow for a new free workflow every day.
