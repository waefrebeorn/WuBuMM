"""slerm_acquire.py — the correct way to acquire the slerm list, using the vaulted credentials.

Two problems this solves, both real:

1. The `hf` CLI reports "Not logged in" because it only reads HF_TOKEN from the process environment
   or ~/.cache/huggingface/token. Our tokens live in the Hermes profile .env
   (C:/Users/eman5/AppData/Local/hermes/profiles/wubudesk/.env) as HF_TOKEN / HF_READ_TOKEN /
   HF_WRITE_TOKEN. So every call in this tool passes the token explicitly to huggingface_hub and the
   value is never printed, logged, or placed on a command line where it would land in shell history.

2. Gated repos (LTX-2.5, FLUX.3 Klein, Krea 2, SD3.5, Stable Audio 3 ...) answer 401/403 until the
   account has ACCEPTED the licence on the model page. Downloading blindly then looks like a network
   bug. `check` distinguishes "gated, needs acceptance" from "not gated" from "no such repo", so the
   fix is one click instead of an afternoon.

Usage
  python tools/slerm_acquire.py whoami                 # which account the token belongs to
  python tools/slerm_acquire.py check                  # gated-access matrix for the slerm list
  python tools/slerm_acquire.py get tier1 [--dry-run]  # download a tier
  python tools/slerm_acquire.py get all   [--dry-run]
  python tools/slerm_acquire.py get <repo_id> --file <name>

Never echo the token: nothing here prints it, and the file it reads is the Hermes profile env, not
the repo.
"""
import argparse
import json
import os
import sys

ROOT = r"C:/Users/eman5/WuBuMM"
ENV = os.path.expanduser(r"~/AppData/Local/hermes/profiles/wubudesk/.env")
MANIFEST = os.path.join(ROOT, "docs", "slerm", "data", "slerm_manifest.json")
DEST_ROOT = r"D:/engines/ComfyUI/models"

# token preference: read is enough to download; write is only needed to accept licences via API
TOKEN_KEYS = ("HF_TOKEN", "HF_READ_TOKEN", "HF_WRITE_TOKEN")


def load_token():
    """Read the token from the profile .env. Returns (token, key_name). Never prints the value."""
    if not os.path.exists(ENV):
        return None, None
    found = {}
    with open(ENV, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k in TOKEN_KEYS:
                found[k] = v.strip().strip('"').strip("'")
    for k in TOKEN_KEYS:
        if found.get(k):
            return found[k], k
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["whoami", "check", "get"])
    ap.add_argument("target", nargs="?", default=None)
    ap.add_argument("--file", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--manifest", default=MANIFEST, help="manifest JSON to read")
    a = ap.parse_args()

    token, key = load_token()
    if not token:
        print("no HF token found in the profile .env (looked for " + ", ".join(TOKEN_KEYS) + ")")
        return 2
    print(f"token: {key} (len {len(token)}, value not shown)")

    from huggingface_hub import HfApi

    api = HfApi(token=token)

    if a.cmd == "whoami":
        try:
            who = api.whoami()
            print(f"account: {who.get('name')}  type={who.get('type')}  "
                  f"email={who.get('email', '(hidden)')}")
            orgs = [o.get("name") for o in who.get("orgs", [])]
            if orgs:
                print("orgs:", ", ".join(orgs))
            return 0
        except Exception as e:
            print(f"whoami FAILED: {type(e).__name__}: {str(e)[:200]}")
            return 1

    if a.cmd == "check":
        man = json.load(open(MANIFEST, encoding="utf-8"))
        repos = sorted({i["repo_id"] for i in man["items"] if i.get("status") == "VERIFIED"})
        # plus the gated ones we know about but did not put in the shipping manifest
        extra = ["Lightricks/LTX-2.5", "black-forest-labs/flux-3-image-klein",
                 "krea/Krea-2-Turbo", "stabilityai/stable-diffusion-3.5-large",
                 "briaai/Fibo-2.0-dev", "Qwen/Qwen-Image-2.1"]
        print(f"\n{'repo':52s} {'gated':6s} access")
        for r in repos + [e for e in extra if e not in repos]:
            try:
                info = api.repo_info(r)
                gated = bool(getattr(info, "gated", False))
                verdict = "-"
                if gated:
                    # the only reliable test is trying to fetch metadata of a real file
                    try:
                        files = api.list_repo_files(r)
                        small = next((f for f in files if f.endswith((".json", ".txt", ".md"))), None)
                        if small:
                            from huggingface_hub import hf_hub_download
                            hf_hub_download(r, small, token=token, cache_dir=os.path.join(
                                ROOT, "build", "gatedprobe"))
                            verdict = "OK (licence accepted)"
                        else:
                            verdict = "could not probe"
                    except Exception as e:
                        msg = str(e)
                        if "403" in msg or "gated" in msg.lower() or "access" in msg.lower():
                            verdict = "NEEDS LICENCE ACCEPTANCE -> https://huggingface.co/" + r
                        else:
                            verdict = f"ERROR {type(e).__name__}"
                else:
                    verdict = "OK (public)"
                print(f"{r:52s} {str(gated):6s} {verdict}")
            except Exception as e:
                print(f"{r:52s} {'?':6s} repo_info failed: {type(e).__name__}")
        return 0

    # ---- get ----
    man = json.load(open(a.manifest, encoding="utf-8"))
    items = man["items"]
    if a.target and a.target.startswith(("tier", "all")):
        if a.target == "all":
            want = [i for i in items if i.get("status") == "VERIFIED"]
        else:
            t = int(a.target.replace("tier", ""))
            want = [i for i in items if i.get("status") == "VERIFIED" and i.get("tier") == t]
    else:
        want = [i for i in items if i.get("repo_id") == a.target
                and (a.file is None or i.get("filename") == a.file)]
    if not want:
        print("nothing matched")
        return 1

    from huggingface_hub import hf_hub_download
    plan = 0.0
    for i in want:
        plan += float(i.get("size_gb") or 0)
    print(f"\n{len(want)} file(s), {plan:.2f} GB -> {DEST_ROOT}")
    if a.dry_run:
        for i in want:
            print(f"  {i['size_gb']:8.3f} GB  {i['repo_id']} :: {i['filename']}"
                  f"  -> {i.get('dest')}/")
        return 0

    ok = fail = 0
    for i in want:
        repo, fname = i["repo_id"], i["filename"]
        # the earlier bug: joining the repo-relative path under dest produced
        # diffusion_models/split_files/diffusion_models/... Flatten to the basename, and strip any
        # known repo-side prefix (split_files/<kind>/).
        base = os.path.basename(fname)
        dest = os.path.join(DEST_ROOT, i.get("dest") or "")
        os.makedirs(dest, exist_ok=True)
        try:
            p = hf_hub_download(repo_id=repo, filename=fname, local_dir=dest, token=token)
            # if hf nested the path, move it up to dest/<basename>
            if os.path.dirname(os.path.abspath(p)) != os.path.abspath(dest):
                target = os.path.join(dest, base)
                if not os.path.exists(target):
                    os.replace(p, target)
                p = target
            gb = os.path.getsize(p) / 2**30
            want_gb = float(i.get("size_gb") or 0)
            flag = "OK  " if abs(gb - want_gb) < 0.05 or want_gb == 0 else "SIZE?"
            print(f"{flag} {gb:8.3f} GB (want {want_gb:7.3f})  {os.path.basename(p)}")
            ok += 1
        except Exception as e:
            msg = str(e)
            if "403" in msg or "gated" in msg.lower():
                print(f"GATED {repo} :: {fname}\n      accept at https://huggingface.co/{repo}")
            else:
                print(f"FAIL  {repo} :: {fname}\n      {type(e).__name__}: {msg[:160]}")
            fail += 1
    print(f"\ndone: {ok} ok, {fail} failed")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
