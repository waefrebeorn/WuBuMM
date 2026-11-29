# 5 Free Audio Workflows That Actually Sound Good

_query: workflow_

ComfyUI does the whole soundtrack now — songs with vocals, directed voice acting, narration, sound effects — without leaving the canvas. This week I published five free lite audio workflows on Civitai, one for each job. Every one is a single working workflow: drag the JSON onto the canvas and queue. The full packs (4 workflows + libraries + guides each) are on Whop: https://whop.com/audiolab-0d48/

1. Plenio Music 1.5 — Full songs, lyrics firstPlenio turns ComfyUI into a song studio: a local LLM writes lyrics from your brief, YuE2-3B performs the song, and a mastering chain cleans, EQs and loudness-matches it before the release export writes tagged FLAC/MP3/WAV plus lyrics and sheet music. The free lite is one YuE2 ambient song with your own title, style and lyrics. Local and free to run after the download (YuE2 from 8 GB VRAM). One licence note: YuE2 weights are CC BY-NC 4.0, so YuE2 songs are non-commercial — the full pack's MiniMax Music 3 engine is the commercial-safe route.

Who it's for: creators and indie musicians making original songs.

Free lite: https://civitai.com/models/3056916

2. ACE-Step 1.5 — Fastest local text-to-songACE-Step 1.5 generates full songs with vocals from a text prompt + lyrics — locally. Up to 10 minutes per song, and a full song renders in under 10 seconds on an RTX 3090. The 2B model runs under 4 GB VRAM, so small GPUs are fine. The free lite is a single 60-second acoustic-folk song. Apache-2.0, free for commercial use. Tip: start with 30–60 seconds to validate a style, then extend the duration with the seed fixed.

Who it's for: anyone with a small GPU who wants songs fast.

Free lite: https://civitai.com/models/3056911

3. Fish Audio Drama 3 — Directed voice actingDrama 3 is Fish Audio's 35B MoE TTS built for directed performance: stage directions in brackets, inline cues, multi-speaker dialogue (up to 16 speakers locally) and voice cloning. The free lite is a cloud directed performance with one preset voice — no GPU, no 38 GB download, about $0.20 for a 1,000-word script. The local route runs from 8 GB VRAM. Don't clone the voice of an identifiable person without their consent.

Who it's for: audio dramas, audiobooks and multi-voice narration.

Free lite: https://civitai.com/models/3056905

4. ByteDance Seed Audio 1.0 — One node for everythingSeed Audio 1.0 is ByteDance's universal audio model: speech, music, sound effects, ambience and multi-speaker dialogue from a single node, with voice cloning from up to 3 reference clips and up to 2 minutes per run. No GPU, no downloads — the node is built into ComfyUI and bills ~$0.2145/min, so a 2-minute run costs about $0.43. The free lite is a text-to-speech narration preset.

Who it's for: narration and voice work without a GPU.

Free lite: https://civitai.com/models/3056900

5. Pika Audio — SFX and soundtracks for penniesPika's audio nodes are the cheapest in ComfyUI: replace a video's audio with a synchronized soundtrack, generate SFX from text, or make a full song from a prompt + lyrics — all cloud, no GPU, no downloads. SFX costs $0.000286/s (a 5-second effect is about $0.0014), soundtracks $0.00715/s (a 30-second video ≈ $0.21), music $0.0003575/s (a 3-minute song ≈ $0.06). The free lite is a single rain SFX, 5 seconds.

Who it's for: video editors who need sound now.

Free lite: https://civitai.com/models/3056913

Which one should you grab?| Workflow | Best for | Runs on | Cost to run |

|---|---|---|---|

| Plenio Music 1.5 | Full songs + lyrics + mastering | Local GPU (8 GB+) | Free after download |

| ACE-Step 1.5 | Fast text-to-song | Local GPU (4 GB+) | Free after download |

| Drama 3 | Directed TTS, up to 16 speakers | Cloud or local GPU (8 GB+) | ~$0.20 per 1,000-word script (cloud) |

| Seed Audio 1.0 | Narration, dialogue, universal audio | Cloud, no GPU | ~$0.21/min |

| Pika Audio | SFX + video soundtracks | Cloud, no GPU | From ~$0.0014 per effect |

How to run themEach lite is one JSON. Drag it onto the ComfyUI canvas, install the extension or download the model listed in the README on its Civitai page, and queue. Local workflows need a GPU; cloud ones need a Comfy account and bill per use at the rates above. All five were built from the official docs and node sources and structure-checked.

Want the full versions?Each pack on Whop has 4 workflows instead of 1, plus prompt/script libraries and full guides in English and Arabic:

- AudioLab store: https://whop.com/audiolab-0d48/

- Plenio Music 1.5: https://whop.com/audiolab-0d48/plenio-music-1-5-song-studio-workflows-for-comfyui

- ACE-Step 1.5: https://whop.com/audiolab-0d48/ace-step-1-5-local-text-to-song-workflows-for-comfyui

- Fish Audio Drama 3: https://whop.com/audiolab-0d48/fish-audio-drama-3-directed-multi-speaker-tts-for-comfyui

- ByteDance Seed Audio 1.0: https://whop.com/audiolab-0d48/bytedance-seed-audio-1-0-universal-audio-workflows-for-comfyui

- Pika Audio: https://whop.com/audiolab-0d48/pika-audio-soundtrack-sfx-music-workflows-for-comfyui

Follow for a new free workflow every day.
