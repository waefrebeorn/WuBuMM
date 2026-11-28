"""scan_assets.py — what H3 / text-encoder assets this box already holds, and where FLUX.3 lives.

Two questions the gap analysis raised:
  1. the FLUX.3 Klein templates name files under a repo id that does not resolve
     (`Comfy-Org/flux-3-image-klein-comfy` -> RepositoryNotFoundError), so find the real id;
  2. the H3 templates name files we may already own under another spelling, so list what is on disk
     by size before downloading 47 GB of duplicates.
"""
import os
import sys

ROOT = r"C:/Users/eman5/WuBuMM"
ENV = os.path.expanduser(r"~/AppData/Local/hermes/profiles/wubudesk/.env")
ROOTS = [r"D:/code/Wan2GP/ckpts", r"D:/engines/ComfyUI/models", os.path.join(ROOT, "models")]
KEYS = ("minimax", "h3", "qwen3vl", "fasth3", "qwen3.5")
EXTS = (".safetensors", ".gguf", ".pth", ".ckpt", ".bin")


def token():
    if not os.path.exists(ENV):
        return None
    for line in open(ENV, encoding="utf-8", errors="replace"):
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def main():
    hits = []
    for root in ROOTS:
        if not os.path.isdir(root):
            continue
        for dp, _d, fs in os.walk(root):
            if ".cache" in dp.replace("\\", "/").split("/"):
                continue
            for f in fs:
                fl = f.lower()
                if fl.endswith(EXTS) and any(k in fl for k in KEYS):
                    p = os.path.join(dp, f)
                    try:
                        hits.append((os.path.getsize(p) / 2**30, p))
                    except OSError:
                        pass
    print(f"=== local H3 / text-encoder assets ({len(hits)} files) ===")
    for s, p in sorted(hits, reverse=True)[:20]:
        print(f"  {s:7.2f} GB  {p[-84:]}")

    from huggingface_hub import HfApi
    api = HfApi(token=token())
    print("\n=== flux3 klein repos on the Hub ===")
    try:
        for m in api.list_models(search="flux3 klein", sort="downloads", direction=-1, limit=10):
            print(f"  {m.modelId:58s} dl={m.downloads}")
    except Exception as e:
        print("  search failed:", type(e).__name__, str(e)[:100])

    print("\n=== flux3 repos under Comfy-Org ===")
    try:
        for m in api.list_models(author="Comfy-Org", search="flux", sort="downloads",
                                 direction=-1, limit=10):
            print(f"  {m.modelId:58s} dl={m.downloads}")
    except Exception as e:
        print("  author search failed:", type(e).__name__, str(e)[:100])
    return 0


if __name__ == "__main__":
    sys.exit(main())
