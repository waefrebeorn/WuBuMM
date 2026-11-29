#!/usr/bin/env python3
"""h3_te_server.py -- get correct H3 text conditioning from the ComfyUI server.

Our own encoder (`tools/h3_encode_text.py`) disagrees with ComfyUI's conditioning at cosine 0.0009,
which is what made the engine ignore prompts for an entire session, so the reference text stack is
the front-end. `tools/h3_te_comfy.py` tried to load the 32B encoder in-process and segfaults on this
machine (no page file, 40 GB nvfp4 mmap), while the ComfyUI *server* loads it fine with
`--disable-mmap`. So drive the server: submit the conditioning-only graph, take the dumped tensor,
write the engine's files.

    python tools/h3_te_server.py "prompt text"
    python tools/h3_te_server.py --ensure   # just make sure the server is up

Cold start is ~4 min (32B encoder load); each further prompt is ~10 s.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np
import torch

COMFY_DIR = "C:/AI_NVMe/pi3/ComfyUI_core"
PYTHON = "C:/AI_NVMe/pi3/venv/Scripts/python.exe"
PORT = 8189
OUT_PT = os.path.join(COMFY_DIR, "custom_nodes", "output", "te_cond.pt")
BUILD = "C:/Users/eman5/WuBuMM/build"


def up(timeout=3):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/system_stats", timeout=timeout)
        return True
    except Exception:
        return False


def ensure_server(wait=600):
    if up():
        return None
    log = open(os.path.join(BUILD, "te_server.log"), "wb")
    p = subprocess.Popen([PYTHON, "main.py", "--port", str(PORT), "--lowvram", "--disable-mmap"],
                         cwd=COMFY_DIR, stdout=log, stderr=subprocess.STDOUT,
                         env={**os.environ, "PYTHONPATH": ""})
    t0 = time.time()
    while time.time() - t0 < wait:
        if up():
            return p
        time.sleep(3)
    raise RuntimeError("ComfyUI did not come up")


def encode(prompt):
    graph = {
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                                                     "type": "minimax", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
        "6": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["3", 0], "vae": ["4", 0],
                                                                "prompt": prompt, "width": 448,
                                                                "height": 256, "length": 22}},
        "17": {"class_type": "WubummSaveCond", "inputs": {"conditioning": ["6", 0], "filename_prefix": "te"}},
    }
    body = json.dumps({"prompt": graph, "client_id": "wubumm-te"}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/prompt", data=body,
                                 headers={"Content-Type": "application/json"})
    pid = json.loads(urllib.request.urlopen(req, timeout=60).read())["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < 900:
        h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/history", timeout=30).read())
        st = h.get(pid, {}).get("status", {})
        if st.get("status_str") == "error":
            for m in st.get("messages", []):
                if m[0] == "execution_error":
                    raise RuntimeError(m[1].get("exception_message", "error")[:400])
        if st.get("completed"):
            break
        time.sleep(2)
    blob = torch.load(OUT_PT, map_location="cpu", weights_only=False)
    key = next(k for k in blob if torch.is_tensor(blob[k]) and blob[k].numel() > 10000)
    t = blob[key].float()
    if t.dim() == 3:
        t = t[0]
    arr = np.ascontiguousarray(t.numpy().astype(np.float32))
    arr.tofile(os.path.join(BUILD, "text_embeds_raw.bin"))
    with open(os.path.join(BUILD, "text_embeds_raw_meta.txt"), "w") as f:
        f.write("shape=%dx%d\n" % (arr.shape[0], arr.shape[1]))
        f.write("prompt=%s\n" % prompt.replace("\n", " "))
    print("tokens %d dim %d rms %.4f -> build/text_embeds_raw.bin" % (
        arr.shape[0], arr.shape[1], float(np.sqrt((arr ** 2).mean()))))
    return arr


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    if sys.argv[1] == "--ensure":
        ensure_server()
        print("server up")
        return 0
    ensure_server()
    encode(" ".join(sys.argv[1:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
