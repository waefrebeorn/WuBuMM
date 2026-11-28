"""acquire_comfy_models.py — pull the ComfyUI workflow model set into ComfyUI/models.

Driven by docs/comfyui/TOP_WORKFLOWS_2026.md + MODEL_INVENTORY.md: this is the
"gather models as needed" half of the slerm. Sequential, resumable (hf_hub_download
skips files already present), logs every outcome, and never aborts the whole run on
one failure.

Usage: python acquire_comfy_models.py [--only <substr>]
"""
import os
import sys
import time

from huggingface_hub import hf_hub_download

ROOT = r"D:/engines/ComfyUI/models"

# (repo_id, filename_in_repo, destination subdir)
MANIFEST = [
    # --- image foundations (workflows 1-4, 6, 9) ---
    ("Comfy-Org/stable-diffusion-v1-5-archive", "v1-5-pruned-emaonly-fp16.safetensors", "checkpoints"),
    ("stabilityai/stable-diffusion-xl-base-1.0", "sd_xl_base_1.0.safetensors", "checkpoints"),
    # --- control (workflow 5) ---
    ("comfyanonymous/ControlNet-v1-1_fp16_safetensors", "control_v11p_sd15_canny_fp16.safetensors", "controlnet"),
    ("comfyanonymous/ControlNet-v1-1_fp16_safetensors", "control_v11f1p_sd15_depth_fp16.safetensors", "controlnet"),
    ("comfyanonymous/ControlNet-v1-1_fp16_safetensors", "control_v11p_sd15_openpose_fp16.safetensors", "controlnet"),
    ("comfyanonymous/ControlNet-v1-1_fp16_safetensors", "control_v11p_sd15_scribble_fp16.safetensors", "controlnet"),
    # --- identity / reference (workflows 7, 8) ---
    ("h94/IP-Adapter", "models/ip-adapter_sd15.safetensors", "ipadapter"),
    ("h94/IP-Adapter", "models/image_encoder/model.safetensors", "clip_vision"),
    ("openai/clip-vit-large-patch14", "model.safetensors", "clip_vision/clip-vit-large-patch14"),
    ("InstantX/InstantID", "ip-adapter.bin", "instantid"),
    ("InstantX/InstantID", "ControlNetModel/diffusion_pytorch_model.safetensors", "instantid"),
    # --- temporal (workflow 17) ---
    ("guoyww/animatediff", "mm_sd_v15_v2.ckpt", "animatediff_models"),
    # --- flux stack (workflow 1 high quality) ---
    ("city96/FLUX.1-dev-gguf", "flux1-dev-Q4_K_S.gguf", "unet"),
    ("comfyanonymous/flux_text_encoders", "t5xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders"),
    ("comfyanonymous/flux_text_encoders", "clip_l.safetensors", "text_encoders"),
    # --- upscale (workflow 12) ---
    ("ai-forever/Real-ESRGAN", "RealESRGAN_x4.pth", "upscale_models"),
    # --- video (workflow 21) ---
    ("Lightricks/LTX-Video", "ltx-video-2b-v0.9.5.safetensors", "checkpoints"),
    # --- audio (workflows 22, 23) ---
    ("stabilityai/stable-audio-open-1.0", "model.safetensors", "checkpoints"),
    ("hkchengrex/MMAudio", "weights/mmaudio_small_44k.pth", "mmaudio"),
    # --- 3d (workflows 24, 25) ---
    ("stabilityai/TripoSR", "model.ckpt", "checkpoints"),
    ("tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo/model.fp16.safetensors", "hunyuan3d"),
    ("tencent/Hunyuan3D-2mini", "hunyuan3d-vae-v2-mini-turbo/model.fp16.safetensors", "hunyuan3d"),
]


def main():
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    ok = skip = fail = 0
    total_bytes = 0
    t_run = time.time()
    for repo, fname, sub in MANIFEST:
        if only and only.lower() not in (repo + fname).lower():
            continue
        dest = os.path.join(ROOT, sub)
        os.makedirs(dest, exist_ok=True)
        t0 = time.time()
        try:
            p = hf_hub_download(repo_id=repo, filename=fname, local_dir=dest)
            sz = os.path.getsize(p)
            total_bytes += sz
            ok += 1
            print(f"OK   {sz/2**30:6.2f} GiB  {sub}/{os.path.basename(fname)}  ({time.time()-t0:.0f}s)", flush=True)
        except Exception as e:
            msg = str(e)[:110].replace("\n", " ")
            if "already" in msg.lower() or "exists" in msg.lower():
                skip += 1
            else:
                fail += 1
                print(f"FAIL {repo} :: {fname} :: {msg}", flush=True)
    print(f"\ndone: {ok} ok, {skip} skipped, {fail} failed, "
          f"{total_bytes/2**30:.1f} GiB fetched in {(time.time()-t_run)/60:.1f} min", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
