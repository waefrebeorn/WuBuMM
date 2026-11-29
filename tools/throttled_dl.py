#!/usr/bin/env python3
"""throttled_dl.py - bandwidth-capped, resumable, verified downloads.

WHY THIS EXISTS
---------------
Full-speed model pulls saturated the house uplink hard enough that the box got
rebooted mid-transfer. Every transfer we run now goes through a hard cap
(default 25 MiB/s) so the household keeps its bandwidth, and every transfer is
resumable so a kill costs seconds, not hours.

USAGE
-----
  # Hugging Face shorthand: repo[/subfolder]/file
  python tools/throttled_dl.py WhiteYC/PixelMatte/PRX-7B/model.safetensors \
      --out D:/models/pixelmatte/PRX-7B/model.safetensors

  # Plain URL (GitHub release, CDN, anything)
  python tools/throttled_dl.py https://example.com/x.pth --out D:/models/x.pth

  # Batch from a manifest (sequential - one stream, never parallel)
  python tools/throttled_dl.py --manifest tools/acquire_pending.json

  # Prove the cap
  python tools/throttled_dl.py --probe

Behaviour
- HEAD first: gets Content-Length and X-Linked-Size (HF LFS size).
- Resume with `curl -C -`; a `--restart` wipes a bad partial first.
- Verifies final size against the advertised size (byte-exact, not "looks fine").
- Records sha256 when the server advertises one (X-Linked-Etag for LFS).
- Writes `<out>.json` sidecar with url/size/sha256/rate so later steps can check
  what they have without re-downloading (see docs/MODEL_INVENTORY.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_RATE = "26214400"  # 25 MiB/s, hard cap
UA = "wubumm-throttled-dl/1.0 (+local pipeline)"


# ---------------------------------------------------------------- url handling
def to_url(target: str) -> str:
    """`repo/sub/file` -> HF resolve URL; anything with a scheme passes through."""
    if re.match(r"^https?://", target):
        return target
    parts = target.split("/")
    if len(parts) < 3:
        raise SystemExit(
            f"not a URL and not repo/sub/file: {target!r}\n"
            "  e.g. WhiteYC/PixelMatte/PRX-7B/model.safetensors"
        )
    repo = "/".join(parts[:2])
    path = "/".join(parts[2:])
    return f"https://huggingface.co/{repo}/resolve/main/{path}"


def auth_headers() -> dict[str, str]:
    h = {"User-Agent": UA}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def head(url: str) -> tuple[int | None, dict[str, str]]:
    """Return (advertised_size, headers). Follows redirects (HF -> CDN)."""
    req = urllib.request.Request(url, method="HEAD", headers=auth_headers())
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            hs = {k.lower(): v for k, v in r.headers.items()}
            size = hs.get("x-linked-size") or hs.get("content-length")
            return (int(size) if size and size.isdigit() else None), hs
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            raise SystemExit(f"HTTP {e.code} for {url}\n  (gated repo? missing path? token needed?)")
        raise


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TiB"


# ------------------------------------------------------------------- transfer
def partial_size(p: Path) -> int:
    return p.stat().st_size if p.exists() else 0


def download(target: str, out: Path, rate: str, expect: int | None = None,
             restart: bool = False, quiet: bool = False) -> dict:
    url = to_url(target)
    out.parent.mkdir(parents=True, exist_ok=True)
    if restart and out.exists():
        out.unlink()

    size, hs = head(url)
    if expect is None:
        expect = size
    tag = hs.get("x-linked-etag", "").strip('"')
    want_sha = tag if re.fullmatch(r"[0-9a-f]{64}", tag or "") else None

    have = partial_size(out)
    if expect is not None and have == expect:
        if not quiet:
            print(f"[skip] {out.name} already complete ({human(have)})")
        return {"target": target, "out": str(out), "bytes": have, "skipped": True,
                "sha256": want_sha}
    if expect is not None and have > expect:
        print(f"[warn] local {out.name} is LARGER than remote ({human(have)} > {human(expect)}) "
              f"- restarting")
        out.unlink()
        have = 0

    print(f"[get ] {out.name}: {human(expect) if expect else 'size unknown'}"
          f"{f', resuming at {human(have)}' if have else ''} @ {int(rate)/1048576:.0f} MiB/s cap")

    cmd = [
        "curl", "-L", "--fail", "--retry", "5", "--retry-delay", "3",
        "--limit-rate", rate,          # <-- the house-bandwidth cap
        "-C", "-",                     # <-- resume
        "-A", UA,
        "--connect-timeout", "30",
        "--progress-bar",
        "-o", str(out),
        url,
    ]
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        cmd[1:1] = ["-H", f"Authorization: Bearer {tok}"]

    t0 = time.time()
    # curl -C - refuses to resume into a file the server says is already complete;
    # treat that specific case as success.
    proc = subprocess.run(cmd, stderr=subprocess.PIPE, text=True)
    dt = max(time.time() - t0, 1e-6)
    moved = partial_size(out) - have
    rate_mib = moved / dt / 1048576

    if proc.returncode != 0:
        err = (proc.stderr or "").strip().splitlines()
        tail = "\n  ".join(err[-4:]) if err else f"curl exit {proc.returncode}"
        if "416" in (proc.stderr or ""):
            pass  # range not satisfiable == already whole, verified below
        else:
            raise SystemExit(f"[fail] {out.name}\n  {tail}")

    got = partial_size(out)
    if expect is not None and got != expect:
        raise SystemExit(f"[fail] {out.name}: size {got} != advertised {expect} "
                         f"(short by {expect - got} bytes) - rerun to resume")

    sha = None
    if want_sha:
        h = hashlib.sha256()
        with out.open("rb") as fh:
            for chunk in iter(lambda: fh.read(8 << 20), b""):
                h.update(chunk)
        sha = h.hexdigest()
        ok = sha == want_sha
        print(f"[sha ] {'match' if ok else 'MISMATCH'} {sha[:16]}...")
        if not ok:
            raise SystemExit(f"[fail] sha256 mismatch for {out.name}: {sha} != {want_sha}")

    print(f"[done] {out.name}: {human(got)} in {dt:.1f}s = {rate_mib:.2f} MiB/s "
          f"(cap {int(rate)/1048576:.0f})")
    rec = {
        "target": target, "url": url, "out": str(out), "bytes": got,
        "advertised": expect, "sha256": sha, "seconds": round(dt, 2),
        "rate_mib_s": round(rate_mib, 2),
        "cap_bytes_s": int(rate), "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    Path(str(out) + ".json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def extract_zip(zip_path: Path, dest: Path) -> list[str]:
    import zipfile
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        z.extractall(dest)
    return names


# -------------------------------------------------------------------- batches
def run_manifest(path: Path, rate: str, quiet: bool) -> int:
    items = json.loads(path.read_text(encoding="utf-8"))
    results, failed = [], []
    for i, it in enumerate(items, 1):
        print(f"\n--- [{i}/{len(items)}] {it.get('name', it['target'])}")
        try:
            r = download(it["target"], Path(it["out"]), rate,
                         expect=it.get("bytes"), quiet=quiet)
            if it.get("extract_to"):
                names = extract_zip(Path(it["out"]), Path(it["extract_to"]))
                print(f"[unzip] {len(names)} entries -> {it['extract_to']}")
                r["extracted"] = names
            results.append(r)
        except SystemExit as e:
            print(str(e))
            failed.append(it["target"])
    print(f"\n=== {len(results)} ok, {len(failed)} failed")
    for t in failed:
        print("  FAILED:", t)
    return 0 if not failed else 1


def probe(rate: str) -> int:
    """Download 64 MiB of a real HF file and measure - proves the cap is live."""
    url = "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l.zip"
    size, _ = head(url)
    print(f"probe target: {human(size) if size else '?'} from {url}")
    out = Path(os.environ.get("TMPDIR", ".")) / "_throttle_probe.bin"
    if out.exists():
        out.unlink()
    t0 = time.time()
    # cap a 64 MiB range so the probe is quick and repeatable
    subprocess.run(["curl", "-L", "--fail", "--limit-rate", rate, "-r", "0-67108863",
                    "-A", UA, "-s", "-o", str(out), url], check=True)
    dt = max(time.time() - t0, 1e-6)
    got = out.stat().st_size
    print(f"probe: {human(got)} in {dt:.2f}s = {got/dt/1048576:.2f} MiB/s "
          f"(cap {int(rate)/1048576:.0f} MiB/s)")
    out.unlink(missing_ok=True)
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="bandwidth-capped resumable downloads")
    ap.add_argument("target", nargs="?", help="URL or HF repo/sub/file")
    ap.add_argument("--out", help="destination file path")
    ap.add_argument("--rate", default=os.environ.get("WUBU_DL_RATE", DEFAULT_RATE),
                    help=f"curl --limit-rate value (default {DEFAULT_RATE} = 25 MiB/s)")
    ap.add_argument("--bytes", type=int, default=None, help="expected total size")
    ap.add_argument("--restart", action="store_true", help="delete partial first")
    ap.add_argument("--manifest", help="JSON list of {target,out,bytes,extract_to,name}")
    ap.add_argument("--probe", action="store_true", help="measure the cap")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    if a.probe:
        return probe(a.rate)
    if a.manifest:
        return run_manifest(Path(a.manifest), a.rate, a.quiet)
    if not a.target or not a.out:
        ap.error("need a target and --out (or --manifest / --probe)")
    download(a.target, Path(a.out), a.rate, expect=a.bytes, restart=a.restart, quiet=a.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
