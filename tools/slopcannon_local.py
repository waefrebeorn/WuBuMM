#!/usr/bin/env python3
"""slopcannon_local.py — the SlopCannon take loop, driven by the local H3 engine.

This is the local replacement for the cloud generator: one song, a reference pack,
a scene table timed to the song's own words, and every take fired on this box
through the pi-H3 ComfyUI 0.45 core (2-step DWD, int8 convrot).

The engine contract that matters here (from the H3 generation contract):
  * image refs are NOT decoration. `first_frame` is encoded by the video VAE and
    anchored at frame 0, AND the same image is passed to the Qwen3-VL text
    encoder as a reference for identity. One image = anchor + identity carrier.
  * ONE RNG, one seed, one graph. Same seed + same prompt + same ref replays.
  * the DiT generates video and audio together; the song is still the master and
    the generated audio is dropped at assembly.

Usage:
  python tools/slopcannon_local.py fire  --scene S01 --ref refs/S01.png --prompt-file vehicles/S01.txt
  python tools/slopcannon_local.py smoke
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

BASE = os.environ.get("PI3_BASE", "http://127.0.0.1:8189")
CORE = os.environ.get("PI3_CORE", "C:/AI_NVMe/pi3/ComfyUI_core")
INPUT_DIR = os.path.join(CORE, "input")
PI3_OUT = os.path.join(os.path.dirname(CORE), "output")

ADAPTER = os.environ.get("PI3_ADAPTER", "pi_h3_2step_dwd_adapter_int8_convrot.safetensors")
UNET = os.environ.get("PI3_UNET", "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
TE = os.environ.get("PI3_TE", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
VAE_V = os.environ.get("PI3_VAE_V", "minimax_h3_video_vae_int8_convrot.safetensors")
VAE_A = os.environ.get("PI3_VAE_A", "minimax_h3_audio_vae_fp32.safetensors")


def node(class_type, inputs):
    return {"class_type": class_type, "inputs": inputs}


def build_graph(prompt, width, height, length, seed, prefix, first_frame=None, steps=2, merged=False):
    g = {
        "1": node("UNETLoader", {"unet_name": UNET, "weight_dtype": "default"}),
        "19": node("MiniMaxH3SigmaShift", {"model": ["20", 0], "shift_video": 12.0, "shift_audio": 3.0}),
        "8": node("pi-Flow Scheduler", {"model": ["19", 0], "steps": steps, "min_raw_t": 0.0,
                                        "max_raw_t": 0.93, "final_step_size_scale": 0.6}),
        "3": node("CLIPLoader", {"clip_name": TE, "type": "minimax", "device": "default"}),
        "4": node("VAELoader", {"vae_name": VAE_V}),
        "5": node("VAELoader", {"vae_name": VAE_A}),
        "6": node("MiniMaxH3ImageToVideo", {"clip": ["3", 0], "vae": ["4", 0], "prompt": prompt,
                                            "width": width, "height": height, "length": length}),
        "9": node("BasicGuider", {"model": ["19", 0], "conditioning": ["6", 0]}),
        "10": node("RandomNoise", {"noise_seed": seed}),
        "7": node("KSamplerSelect", {"sampler_name": "euler"}),
        "11": node("SamplerCustomAdvanced", {"noise": ["10", 0], "guider": ["9", 0], "sampler": ["7", 0],
                                             "sigmas": ["8", 0], "latent_image": ["6", 1]}),
        "12": node("DWD Decode", {"samples": ["11", 0]}),
        "13": node("VAEDecodeAudio", {"samples": ["11", 0], "vae": ["5", 0]}),
        "14": node("CreateVideo", {"images": ["12", 0], "fps": 24.0, "audio": ["13", 0]}),
        "15": node("SaveVideo", {"video": ["14", 0], "filename_prefix": prefix, "format": "auto"}),
    }
    sol = {"tau": 1.0, "start_percent": 0.0, "end_percent": 1.0,
           "min_tokens": 0, "int8_qk": False,
           "sink_conditioning": "exact_kv_and_rows",
           "morton": False, "morton_curve": "2d_frame", "int8_pv": False,
           "verbose": False, "use_tma": False, "dense_blocks": "0-1"}
    if merged:
        # the checkpoint already carries the DWD adapter: loading it again would double-apply it
        g["20"] = node("SolAttnPatch", {"model": ["1", 0], **sol})
    else:
        g["17"] = node("LoraLoaderModelOnly", {"model": ["1", 0], "lora_name": ADAPTER, "strength_model": 1.0})
        g["2"] = node("Load LakonLab Adapter", {"model": ["17", 0], "adapter_name": ADAPTER,
                                                "adapter_strength": 1.0})
        g["20"] = node("SolAttnPatch", {"model": ["2", 0], **sol})

    if first_frame:
        g["6"]["inputs"]["first_frame"] = ["21", 0]
        g["21"] = node("LoadImage", {"image": first_frame})
    return g


def queue(graph):
    cid = str(uuid.uuid4())
    body = json.dumps({"prompt": graph, "client_id": cid}).encode()
    req = urllib.request.Request(BASE + "/api/prompt", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=120))
    except urllib.error.HTTPError as e:
        print("QUEUE_HTTP_ERROR", e.code, e.read().decode()[:6000])
        raise SystemExit(2)


def wait(prompt_id, timeout=3600):
    t0 = time.time()
    last = 0
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{BASE}/api/history/{prompt_id}", timeout=30) as r:
                hist = json.load(r)
        except Exception:
            hist = {}
        entry = hist.get(prompt_id)
        if entry:
            st = entry.get("status", {})
            if st.get("status_str") == "success":
                return entry, time.time() - t0
            if st.get("status_str") == "error":
                print("EXEC_ERROR", json.dumps(st)[:4000])
                raise SystemExit(3)
        el = int(time.time() - t0)
        if el // 30 != last:
            last = el // 30
            print(f"  ... {el}s", flush=True)
        time.sleep(2)
    raise SystemExit("TIMEOUT")


def fetch(entry, dest):
    outs = entry.get("outputs", {})
    for _, v in outs.items():
        for f in v.get("images", []) + v.get("animated", []) or []:
            if isinstance(f, dict) and f.get("filename"):
                src = os.path.join(PI3_OUT, f.get("subfolder", ""), f["filename"])
                if os.path.exists(src):
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    shutil.copy2(src, dest)
                    return dest
    return None


def stage_ref(path):
    """Copy a ref still into ComfyUI's input dir (LoadImage reads only from there)."""
    os.makedirs(INPUT_DIR, exist_ok=True)
    name = "slop_" + os.path.basename(path).replace(" ", "_")
    shutil.copy2(path, os.path.join(INPUT_DIR, name))
    return name


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration,size:stream=codec_type,width,height,nb_frames",
                        "-of", "json", path], capture_output=True, text=True)
    return r.stdout.strip()


def fire(ref, prompt, out, width=480, height=864, length=124, seed=42, steps=2, merged=None):
    if merged is None:
        merged = os.environ.get("PI3_MERGED", "0") == "1"
    first = stage_ref(ref) if ref else None
    prefix = "slop_" + os.path.splitext(os.path.basename(out))[0]
    g = build_graph(prompt, width, height, length, seed, prefix, first, steps, merged)
    t0 = time.time()
    r = queue(g)
    pid = r.get("prompt_id")
    print(f"QUEUED {pid}  {width}x{height} len={length} steps={steps} ref={first}")
    entry, waited = wait(pid)
    got = fetch(entry, out)
    wall = time.time() - t0
    if not got:
        print("NO_OUTPUT", json.dumps(entry.get("outputs", {}))[:2000])
        raise SystemExit(4)
    print(f"DONE {out}  wall={wall:.1f}s")
    print(probe(out))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fire", "smoke"])
    ap.add_argument("--ref")
    ap.add_argument("--prompt-file")
    ap.add_argument("--out")
    ap.add_argument("--w", type=int, default=480)
    ap.add_argument("--h", type=int, default=864)
    ap.add_argument("--len", type=int, default=124)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=2)
    a = ap.parse_args()

    if a.mode == "smoke":
        return 0 if fire(None, "A red fox trotting through a snowy pine forest, snow crunching, "
                               "handheld camera, natural light.", "C:/AI_NVMe/pi3/output/smoke39.mp4",
                         448, 256, 39, 42, 2) else 1

    prompt = open(a.prompt_file, encoding="utf-8").read().strip()
    fire(a.ref, prompt, a.out, a.w, a.h, a.len, a.seed, a.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
