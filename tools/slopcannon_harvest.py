#!/usr/bin/env python3
"""slopcannon_harvest.py — pull the SlopCannonTV catalogue and its credited creators.

Every SlopCannonTV upload credits its maker in the description ("film by @handle",
occasionally "made by" / "by @handle"), and the SLOPTV compilations credit dozens of films
at once. That credit line is the roster: it is public, attributable, and needs no account.

What this does (text only, no video downloads):
  1. reads the channel's videos + shorts tabs and the SLOPTV search page to collect video ids
  2. fetches each watch page and parses title / publish date / length / description
  3. extracts the credited creator handle(s) and the film title from each description
  4. writes JSON + a markdown roster

Usage:
  python tools/slopcannon_harvest.py --out research/slopcannon-creators/2026-11-29
  python tools/slopcannon_harvest.py --limit 40 --include-shorts

Knobs: --limit (watch pages to fetch), --delay (seconds between requests), --include-shorts.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

CHANNEL = "UC3khsdIQXknK-FDWdOI_mAg"     # SlopCannonTV
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/141.0 Safari/537.36")
HANDLE_RE = re.compile(r"(?:film|made|edited|video)\s+by\s+@([A-Za-z0-9_]{2,20})", re.I)
ANY_HANDLE_RE = re.compile(r"@([A-Za-z0-9_]{2,20})")


def get(url: str, tries: int = 3) -> str:
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"user-agent": UA, "accept-language": "en-US,en"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:                      # noqa: BLE001 — report, don't die
            last = e
            time.sleep(1.5)
    raise RuntimeError(f"{url}: {last}")


def yt_initial(page: str) -> dict | None:
    m = re.search(r"var ytInitialData = (\{.*?\});</script>", page, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


def collect_ids(page: str) -> list[tuple[str, str]]:
    """(videoId, title) pairs, in page order, deduped."""
    d = yt_initial(page) or {}
    out, seen = [], set()

    def walk(o):
        if isinstance(o, dict):
            vid = o.get("videoId")
            if isinstance(vid, str) and re.fullmatch(r"[\w-]{11}", vid) and vid not in seen:
                title = ""
                t = o.get("title")
                if isinstance(t, dict):
                    runs = t.get("runs") or []
                    if runs and isinstance(runs[0], dict):
                        title = runs[0].get("text", "")
                    elif isinstance(t.get("simpleText"), str):
                        title = t["simpleText"]
                if not title:
                    for k in ("headline", "title"):
                        h = o.get(k)
                        if isinstance(h, dict) and isinstance(h.get("simpleText"), str):
                            title = h["simpleText"]
                            break
                seen.add(vid)
                out.append((vid, title))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(d)
    return out


def video_meta(vid: str) -> dict:
    page = get(f"https://www.youtube.com/watch?v={vid}&hl=en")
    meta = {"id": vid, "url": f"https://www.youtube.com/watch?v={vid}"}
    t = re.search(r"<meta name=\"title\" content=\"(.*?)\"", page)
    meta["title"] = html.unescape(t.group(1)) if t else ""
    d = re.search(r"\"shortDescription\":\"(.*?)\",\"isCrawlable\"", page, re.S)
    desc = ""
    if d:
        desc = d.group(1)
        try:
            desc = desc.encode().decode("unicode_escape")
        except Exception:                            # noqa: BLE001
            pass
        desc = html.unescape(desc)
    meta["description"] = desc
    for key, pat in (("published", r"\"publishDate\":\"([\d-]+)\""),
                     ("length_s", r"\"lengthSeconds\":\"(\d+)\""),
                     ("views", r"\"viewCount\":\"(\d+)\"")):
        m = re.search(pat, page)
        meta[key] = m.group(1) if m else None
    handles = [h for h in dict.fromkeys(HANDLE_RE.findall(desc))]
    if not handles:
        # compilations list films as "@handle — title"; take every handle mentioned
        handles = [h for h in dict.fromkeys(ANY_HANDLE_RE.findall(desc))
                   if h.lower() not in ("slopcannontv", "slopcannon", "slop", "bonegpt")]
    meta["creators"] = handles[:40]
    meta["is_compilation"] = bool(re.search(r"SLOPTV", meta["title"], re.I))
    return meta


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=30, help="watch pages to fetch")
    ap.add_argument("--delay", type=float, default=0.6)
    ap.add_argument("--include-shorts", action="store_true", default=True)
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    ids: list[tuple[str, str]] = []
    sources = [f"https://www.youtube.com/channel/{CHANNEL}/videos?hl=en"]
    if a.include_shorts:
        sources.append(f"https://www.youtube.com/channel/{CHANNEL}/shorts?hl=en")
    sources.append("https://www.youtube.com/@slopcannontv/search?query=SLOPTV&hl=en")
    for src in sources:
        try:
            page = get(src)
        except Exception as e:                        # noqa: BLE001
            print(f"[warn] {src}: {e}", file=sys.stderr)
            continue
        got = collect_ids(page)
        print(f"[ids] {src} -> {len(got)}", file=sys.stderr)
        for vid, title in got:
            if vid not in {v for v, _ in ids}:
                ids.append((vid, title))

    print(f"[ids] total {len(ids)}", file=sys.stderr)
    metas = []
    for i, (vid, title) in enumerate(ids[:a.limit], 1):
        try:
            m = video_meta(vid)
        except Exception as e:                        # noqa: BLE001
            print(f"[warn] {vid}: {e}", file=sys.stderr)
            continue
        m["listed_title"] = title
        metas.append(m)
        print(f"[{i}/{min(a.limit, len(ids))}] {vid} {m['title'][:60]!r} creators={m['creators']}",
              file=sys.stderr)
        time.sleep(a.delay)

    (out / "videos.json").write_text(json.dumps(metas, indent=2, ensure_ascii=False), encoding="utf-8")

    roster: dict[str, list[dict]] = {}
    for m in metas:
        for h in m["creators"]:
            roster.setdefault(h, []).append({"title": m["title"], "id": m["id"],
                                             "published": m.get("published"),
                                             "compilation": m["is_compilation"]})
    (out / "creators.json").write_text(json.dumps(roster, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# SlopCannonTV roster (harvested)", "",
             f"videos parsed: **{len(metas)}** · credited handles: **{len(roster)}**", ""]
    for h, rows in sorted(roster.items(), key=lambda kv: (-len(kv[1]), kv[0].lower())):
        lines.append(f"## @{h} — {len(rows)} credit(s)")
        for r in rows[:6]:
            lines.append(f"- {r['title']}")
        lines.append("")
    (out / "ROSTER.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"wrote {out/'videos.json'}, {out/'creators.json'}, {out/'ROSTER.md'}")
    print(f"videos={len(metas)} creators={len(roster)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
