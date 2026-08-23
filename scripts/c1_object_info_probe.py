"""C1 benchmark via object_info-driven API graph construction (v2)."""
import json, time, shutil, urllib.request
from pathlib import Path

HOST = "http://127.0.0.1:8188"
OUT_DIR = Path("D:/WuBuMM_build/h3_bench"); OUT_DIR.mkdir(parents=True, exist_ok=True)

TE = "qwen3vl_32b_minimax_h3-Q2_K_M.gguf"
DIT = "minimax_h3_fl2va_pruned_fp8_Q4_0.gguf"
VAE_V = "minimax_h3_video_vae_fp16.safetensors"
BASE_LORA = "minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors"
LX2V_LORA = "lightx2v\\minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"

CAPTION = ("Shot 1 (0-5s): A calm lake at dawn, slow camera push across still water, "
           "morning mist rising, birds calling softly. "
           "overall_soundscape: gentle water lapping, distant birdsong. "
           "non_diegetic_music: soft ambient piano, warm and contemplative.")

NODES = ["UnetLoaderGGUF", "CLIPLoaderGGUF", "VAELoader",
         "MiniMaxH3TurboLoRA", "MiniMaxH3ImageToVideo", "MiniMaxH3TurboSampler",
         "RandomNoise", "BasicGuider", "BasicScheduler", "SamplerCustomAdvanced",
         "ResolutionSelector", "PrimitiveFloat", "ComfyMathExpression",
         "CreateVideo", "SaveVideo", "VAEDecode", "VAEDecodeAudio"]

def get_info(name):
    try:
        return json.load(urllib.request.urlopen(f"{HOST}/object_info/{n}"))[name]["input"]
    except Exception as e:
        return None

info = {}
for n in NODES:
    i = get_info(n)
    info[n] = i
    if i is None:
        print("MISSING:", n)

for n, i in info.items():
    if i:
        print(n, "-> required:", list(i.get("required", {}).keys()),
              "| optional:", list(i.get("optional", {}).keys()))
