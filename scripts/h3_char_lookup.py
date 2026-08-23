"""Lookup H3 known characters from knowledge/h3_known_characters.json.

Usage:
  python h3_char_lookup.py search batman
  python h3_char_lookup.py get "Bruce Wayne / Batman"
  python h3_char_lookup.py stats
  python h3_char_lookup.py random-good [N]

Engine consumers: wubu_h3_run.py caption builder, cohost video gen,
and any workflow that wants to pick characters H3 renders reliably.
"""
import json, random, sys
from pathlib import Path

DB = Path("C:/Users/eman5/WuBuMM/knowledge/h3_known_characters.json")
_data = None

def load():
    global _data
    if _data is None:
        _data = json.loads(DB.read_text(encoding="utf-8"))
    return _data

def search(q):
    q = q.lower()
    out = []
    for status in ("good", "onthefence", "bad"):
        for c in load()[status]:
            if q in c["name"].lower() or q in c["actor"].lower() or q in c["franchise"].lower():
                out.append({**c, "status": status})
    return out

def get(name):
    for status in ("good", "onthefence", "bad"):
        for c in load()[status]:
            if c["name"].lower() == name.lower():
                return {**c, "status": status}
    return None

def stats():
    d = load()
    return {k: len(d[k]) for k in ("good", "bad", "onthefence")}

def random_good(n=1):
    return random.sample(load()["good"], min(n, len(load()["good"])))

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "stats"
    if cmd == "search":
        for r in search(sys.argv[2]):
            print(f"[{r['status']:10s}] {r['name']}  |  {r['actor']}  |  {r['franchise']}")
    elif cmd == "get":
        r = get(sys.argv[2])
        print(json.dumps(r, indent=1, ensure_ascii=False) if r else "NOT FOUND")
    elif cmd == "random-good":
        for r in random_good(int(sys.argv[2]) if len(sys.argv) > 2 else 1):
            print(f"[good] {r['name']} | {r['actor']} | {r['franchise']}")
    else:
        print(json.dumps(stats(), indent=1))
