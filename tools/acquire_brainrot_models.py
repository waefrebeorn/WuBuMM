"""acquire_brainrot_models.py — the models the short-form vertical pipeline actually needs.

Picks come from ComfyUI's own blog + docs (not affiliate listicles):

* **WAN 2.2 TI2V-5B** — docs.comfy.org official native workflow. 5B is the one that fits 8 GB
  VRAM; Apache-2.0, commercial use allowed.
* **WAN 2.2 Animate 14B int8-convrot** — character-driven motion from a reference still, which is
  how you keep a character consistent across a series. int8-convrot is the quant our own engine
  already speaks.
* **LTX-2.5 22B distilled, comfy-int8-convrot** — blog.comfy.org day-0 release. Native **portrait**,
  24/25/48/50 fps, and **synchronised audio+video**, i.e. voice and picture in one model. The
  distilled+int8 variant is the only one that has a chance on consumer hardware.
* **Gemma4-12B text encoder** — LTX-2.5's own encoder; keeps long prompt clauses instead of
  dropping them, which matters for multi-beat scripts.
* **Whisper large-v3-turbo** — not a generator. It is how captions get **real word timings**
  instead of a uniform distribution across the script.
* **F5-TTS v1 Base** — reference-audio voice cloning; the narrator layer.

Run after the main acquisition finishes (bandwidth is the bottleneck, not disk):
  D:/code/Wan2GP/.venv_win/Scripts/python.exe tools/acquire_brainrot_models.py
"""
import os
import time

from huggingface_hub import hf_hub_download

ROOT = r"D:/engines/ComfyUI/models"
WAN = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
LTX = "Lightricks/LTX-2.5"

MANIFEST = [
    # --- captions: real alignment, small, highest value per byte ---
    ("openai/whisper-large-v3-turbo", "model.safetensors", "audio_encoders/whisper-large-v3-turbo"),
    # --- voice: reference cloning ---
    ("SWivid/F5-TTS", "F5TTS_v1_Base/model_1250000.safetensors", "tts"),
    # --- picture: 5B, fits 8 GB, official workflow ---
    (WAN, "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors", "diffusion_models"),
    (WAN, "split_files/vae/wan2.2_vae.safetensors", "vae"),
    (WAN, "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders"),
    # --- character consistency across a series ---
    (WAN, "split_files/diffusion_models/wan2.2_animate_14B_int8_convrot.safetensors", "diffusion_models"),
    (WAN, "split_files/audio_encoders/wav2vec2_large_english_fp16.safetensors", "audio_encoders"),
    # --- LTX-2.5: portrait + synchronised audio/video in one model ---
    (LTX, "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "diffusion_models"),
    (LTX, "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", "text_encoders"),
    (LTX, "loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors", "loras"),
    (LTX, "model_patches/ltx-2.5-duration-head-bf16.safetensors", "model_patches"),
]


def main():
    ok = fail = 0
    total = 0
    t0 = time.time()
    for repo, fname, sub in MANIFEST:
        dest = os.path.join(ROOT, sub)
        os.makedirs(dest, exist_ok=True)
        s = time.time()
        try:
            p = hf_hub_download(repo_id=repo, filename=fname, local_dir=dest)
            sz = os.path.getsize(p)
            total += sz
            ok += 1
            print(f"OK   {sz/2**30:7.2f} GiB  {sub}/{os.path.basename(fname)}  ({time.time()-s:.0f}s)", flush=True)
        except Exception as e:
            fail += 1
            print(f"FAIL {repo} :: {fname} :: {str(e)[:120]}", flush=True)
    print(f"\ndone: {ok} ok, {fail} failed, {total/2**30:.1f} GiB in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
