#!/usr/bin/env python3
"""sloptv_harvest.py — pull the Slop TV uploads catalogue (tv.slop.cc) with creators.

tv.slop.cc is the public uploads domain: every community film, its creator handle, duration,
views/likes, poster and preview. The site is a SPA but exposes a plain JSON browse API:

  GET /api/browse/discover            -> {videos:[...], next:<cursor>}
  GET /api/browse/fresh               -> same shape, newest first
  GET /api/browse/discover?cursor=... -> next page
  GET /api/live/now                   -> what is on the 24/7 channel right now

Optional (--pages N): fetch each /v/<id> page and lift its caption/description text, which is
where "made with SlopCannon" and the credit line live.

Text only: no media is downloaded.

Usage:
  python tools/sloptv_harvest.py --out docs/wubutv/creators/2026-11-29 --max-pages 20
  python tools/sloptv_harvest.py --out ... --max-pages 5 --captions 40
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://tv.slop.cc"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/141.0 Safari/537.36")


def get_json(url: str, tries: int = 3):
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"user-agent": UA, "accept": "application/json"})
            with urllib.request.urlopen(req, timeout=35) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except Exception as e:                       # noqa: BLE001
            last = e
            time.sleep(1.2)
    raise RuntimeError(f"{url}: {last}")


def get_text(url: str, tries: int = 2) -> str:
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"user-agent": UA})
            with urllib.request.urlopen(req, timeout=35) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:                       # noqa: BLE001
            last = e
            time.sleep(1.0)
    raise RuntimeError(f"{url}: {last}")


def browse(feed: str, max_pages: int, seen: dict) -> int:
    cursor, pages, added = None, 0, 0
    while pages < max_pages:
        q = f"/api/browse/{feed}"
        if cursor:
            q += "?cursor=" + urllib.parse.quote(cursor)
        try:
            d = get_json(BASE + q)
        except Exception as e:                       # noqa: BLE001
            print(f"[warn] {feed} page {pages}: {e}", file=sys.stderr)
            break
        vids = d.get("videos") or []
        if not vids:
            break
        for v in vids:
            vid = v.get("id")
            if not vid:
                continue
            if vid not in seen:
                seen[vid] = v
                added += 1
        pages += 1
        cursor = d.get("next")
        print(f"[{feed}] page {pages}: +{len(vids)} (total {len(seen)})", file=sys.stderr)
        if not cursor:
            break
        time.sleep(0.4)
    return added


CAPTION_PATTERNS = [
    r'"caption":"(.*?)"',
    r'"description":"(.*?)"',
    r'"credit[s]?":"(.*?)"',
]


def page_caption(vid: str) -> dict:
    """Lift caption/description text off a video page (best effort, regex on the SSR payload)."""
    try:
        h = get_text(f"{BASE}/v/{vid}")
    except Exception:                                # noqa: BLE001
        return {}
    out = {}
    for pat in CAPTION_PATTERNS:
        m = re.search(pat, h)
        if m:
            try:
                out["caption"] = json.loads('"' + m.group(1) + '"')
            except Exception:                        # noqa: BLE001
                out["caption"] = html.unescape(m.group(1))
            break
    for m in re.finditer(r"@([A-Za-z0-9_]{2,20})", h):
        out.setdefault("handles", [])
        if m.group(1) not in out["handles"]:
            out["handles"].append(m.group(1))
    out["handles"] = (out.get("handles") or [])[:12]
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-pages", type=int, default=20)
    ap.add_argument("--captions", type=int, default=0, help="fetch /v/<id> pages for the first N videos")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seen: dict[str, dict] = {}

    browse("discover", a.max_pages, seen)
    browse("fresh", max(2, a.max_pages // 2), seen)

    now = None
    try:
        now = get_json(BASE + "/api/live/now")
    except Exception as e:                            # noqa: BLE001
        print(f"[warn] live/now: {e}", file=sys.stderr)

    if a.captions:
        for i, (vid, v) in enumerate(list(seen.items())[:a.captions], 1):
            extra = page_caption(vid)
            if extra:
                v.update(extra)
            if i % 10 == 0:
                print(f"[captions] {i}/{min(a.captions, len(seen))}", file=sys.stderr)
            time.sleep(0.3)

    videos = list(seen.values())
    (out / "sloptv_videos.json").write_text(json.dumps(videos, indent=2, ensure_ascii=False), encoding="utf-8")
    if now:
        (out / "sloptv_live_now.json").write_text(json.dumps(now, indent=2, ensure_ascii=False), encoding="utf-8")

    roster: dict[str, list[dict]] = {}
    for v in videos:
        h = ((v.get("creator") or {}).get("handle") or "?").lstrip("@")
        roster.setdefault(h, []).append({"title": v.get("title"), "id": v.get("id"),
                                         "dur": v.get("dur"), "views": v.get("views"),
                                         "days": v.get("days"), "tier": v.get("tier")})
    (out / "sloptv_creators.json").write_text(json.dumps(roster, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# Slop TV catalogue (tv.slop.cc) — harvested", "",
             f"videos: **{len(videos)}** · creators: **{len(roster)}**", ""]
    for h, rows in sorted(roster.items(), key=lambda kv: (-len(kv[1]), kv[0].lower())):
        total_days = [r["days"] for r in rows if isinstance(r.get("days"), (int, float))]
        lines.append(f"## @{h} — {len(rows)} upload(s)"
                     + (f", newest {min(total_days)}d ago" if total_days else ""))
        for r in rows[:8]:
            lines.append(f"- {r['title']} ({r['dur']})")
        lines.append("")
    (out / "SLOPTV_ROSTER.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"wrote {out/'sloptv_videos.json'} ({len(videos)} videos), "
          f"{out/'sloptv_creators.json'} ({len(roster)} creators), {out/'SLOPTV_ROSTER.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
