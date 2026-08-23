"""Parse h3-center known-characters INDEX.md -> structured JSON for the engine.

Output: knowledge/h3_known_characters.json
{
  "source": ..., "generated": ...,
  "good":   [{name, actor, franchise, clips:[...]}...],
  "bad":    [...], "onthefence": [...]
}
"""
import json, re, sys
from pathlib import Path

SRC = Path("C:/Users/eman5/WuBuMM/knowledge/h3-center-ds/h3-center/known-characters/INDEX.md")
DST = Path("C:/Users/eman5/WuBuMM/knowledge/h3_known_characters.json")

text = SRC.read_text(encoding="utf-8")

def parse_folder(header_re: str):
    # find section
    m = re.search(header_re, text)
    if not m:
        return []
    start = m.end()
    nxt = re.search(r"\n## Folder:", text[start:])
    body = text[start:start + nxt.start()] if nxt else text[start:]
    rows = []
    for line in body.splitlines():
        line = line.strip()
        if not line.startswith("| **"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 4:
            continue
        name_m = re.match(r"\*\*(.+?)\*\*", cells[0])
        if not name_m:
            continue
        name = name_m.group(1).strip()
        actor = cells[1].replace("**", "").strip()
        franchise = cells[2].replace("**", "").strip()
        clips = re.findall(r"`([^`]+\.mp4)`", cells[3])
        rows.append({"name": name, "actor": actor,
                     "franchise": franchise, "clips": clips})
    return rows

data = {
    "source": "https://huggingface.co/datasets/malcolmrey/various/tree/main/h3-center/known-characters",
    "license_note": "community-curated usability index; character names/franchises belong to their owners",
    "generated": "2026-08-22",
}
data["good"] = parse_folder(r"## Folder: `good`[^\n]*")
data["bad"] = parse_folder(r"## Folder: `bad`[^\n]*")
data["onthefence"] = parse_folder(r"## Folder: `onthefence`[^\n]*")

total = sum(len(v) for k in ("good", "bad", "onthefence") for v in [data[k]])
clips = sum(len(c["clips"]) for k in ("good", "bad", "onthefence") for c in data[k])
DST.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote {DST}")
print(f"characters: good={len(data['good'])} bad={len(data['bad'])} onthefence={len(data['onthefence'])} total={total}")
print(f"clips total: {clips}")
# sanity samples
for k in ("good", "bad", "onthefence"):
    if data[k]:
        print(k, "example:", json.dumps(data[k][0], ensure_ascii=False)[:140])
