"""slerm_manifest.py — build the machine-readable slerm manifest from verified probe data.

The prose list in docs/slerm/SLERM_LIST.md is for humans; the acquisition step needs tuples it can
act on. Sizes and filenames are pulled from build/slerm_probe.json (produced by tools/slerm_probe.py
against the live Hub) rather than retyped, so the manifest cannot drift from what is actually there.

Writes docs/slerm/data/slerm_manifest.json and prints a per-tier download budget.
"""
import json
import os

ROOT = r"C:/Users/eman5/WuBuMM"
PROBE = os.path.join(ROOT, "build", "slerm_probe.json")
OUT = os.path.join(ROOT, "docs", "slerm", "data", "slerm_manifest.json")

# role -> (tier, dest_subdir, commercial_ok, why)
# Every entry names the repo and a filename *substring*; the real path/size is looked up in the probe.
PLAN = [
    # tier 1 — unblocks the end-to-end test
    ("TTS + word timings",        1, "checkpoints",       True,  "hexgrad/Kokoro-82M", "kokoro-v1_0.pth",
     "82M, faster than realtime on CPU, Apache-2.0; gives captions without an ASR pass"),
    ("TTS timestamps (ONNX int8)", 1, "checkpoints",      True,  "onnx-community/Kokoro-82M-v1.0-ONNX-timestamped", "onnx/model_q4.onnx",
     "pred_dur per token -> phoneme->word mapping for ASS karaoke"),
    ("per-frame upscale x4",      1, "upscale_models",    True,  "ai-forever/Real-ESRGAN", "RealESRGAN_x4.pth",
     "RRDBNet, most C11-portable upscaler; pair with deflicker"),
    ("matte / background",        1, "segmentation",      True,  "ZhengPeng7/BiRefNet", "model.safetensors",
     "MIT alpha matte for cut-outs and blur-behind-subject"),
    # tier 2 — quality upgrades
    ("video (cheap, MIT)",        2, "diffusion_models",  True,  "kandinskylab/Kandinsky-5.0-T2V-Lite-sft-5s", "kandinsky5lite_t2v_sft_5s.safetensors",
     "MIT, 2B, ~8 GB class — the permissive licence escape hatch"),
    ("video (quality/VREAM)",     2, "diffusion_models",  True,  "Comfy-Org/Wan-2.2", "wan2.2_ti2v_5B_fp16.safetensors",
     "Apache-2.0, documented to fit 8 GB with offloading"),
    ("video VAE (Wan)",           2, "vae",               True,  "Comfy-Org/Wan-2.2", "wan2.2_vae.safetensors", "required by the Wan path"),
    ("text encoder (Wan)",        2, "text_encoders",     True,  "Comfy-Org/Wan-2.2", "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "required by the Wan path"),
    ("stills + baked text",       2, "diffusion_models",  True,  "Comfy-Org/MOSS-Image", "moss_image_sft_int8_convrot.safetensors",
     "Apache-2.0, best evidenced typography + bbox layout prompts"),
    ("SFX / stings",              2, "checkpoints",       True,  "stabilityai/stable-audio-3-small-sfx", "model.safetensors",
     "433M, CPU-capable, 44.1 kHz"),
    ("video upscale x4",          2, "diffusion_models",  True,  "Comfy-Org/RelayVSR", "relayvsr_x4_int8_convrot.safetensors",
     "Apache-2.0, video-native; int8 4.8 GB"),
    ("video upscale VAE",         2, "vae",               True,  "Comfy-Org/RelayVSR", "relayvsr_flash_vae_x4_fp32.safetensors", "RelayVSR companion VAE"),
]


def main():
    probe = {r["repo_id"]: r for r in json.load(open(PROBE, encoding="utf-8"))}
    rows, budget = [], {}
    for role, tier, dest, commercial, repo, needle, why in PLAN:
        pr = probe.get(repo)
        if not pr or pr.get("status") != "OK":
            rows.append({"role": role, "tier": tier, "repo_id": repo, "status": "UNAVAILABLE",
                         "why": why})
            continue
        match = next((m for m in pr.get("matches", []) if needle.lower() in m["path"].lower()), None)
        if not match:
            rows.append({"role": role, "tier": tier, "repo_id": repo, "status": "FILE_NOT_FOUND",
                         "wanted": needle, "why": why})
            continue
        rows.append({
            "role": role, "tier": tier, "repo_id": repo, "filename": match["path"],
            "size_gb": match["gb"], "dest": dest,
            "licence": pr.get("licence"), "gated": pr.get("gated", False),
            "commercial_ok": commercial,
            "status": "VERIFIED",
            "why": why,
        })
        budget[tier] = budget.get(tier, 0.0) + match["gb"]

    doc = {
        "generated_from": "build/slerm_probe.json (live Hugging Face probe)",
        "doc": "docs/slerm/SLERM_LIST.md",
        "tiers": {str(k): round(v, 3) for k, v in sorted(budget.items())},
        "total_gb": round(sum(budget.values()), 3),
        "items": rows,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(doc, open(OUT, "w", encoding="utf-8"), indent=1)

    for r in rows:
        if r["status"] == "VERIFIED":
            print(f"T{r['tier']}  {r['size_gb']:8.3f} GB  {r['role']:26s} {r['repo_id']}")
            print(f"              -> {r['filename']}   lic={r['licence']} gated={r['gated']}")
        else:
            print(f"T{r['tier']}  !! {r['status']:14s} {r['role']:26s} {r['repo_id']}")
    print(f"\nbudget: " + ", ".join(f"tier{k}={v:.2f} GB" for k, v in sorted(budget.items())))
    print(f"total: {sum(budget.values()):.2f} GB -> {OUT}")


if __name__ == "__main__":
    main()
