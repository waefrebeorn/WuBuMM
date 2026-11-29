#!/usr/bin/env python
"""Harvest Civitai's public knowledge: articles (guides/workflows) + model files with trigger words.

Verified behaviour (2026-11-29):
  - GET /articles            -> list, no body
  - GET /articles/{id}       -> FULL body, works unauthenticated   <-- the guides
  - GET /models              -> modelVersions[].downloadUrl, trainedWords, files[].sizeKB, baseModel
  - GET /images              -> 'meta' is null without an API key (prompts/resources need auth)

So: harvest articles freely; record model files with real sizes and download URLs; mark image-meta and
actual downloads as requiring CIVITAI_TOKEN.
"""
import json, os, re, time, urllib.parse, urllib.request

ROOT = r"C:/Users/eman5/WuBuMM"
ART_DIR = os.path.join(ROOT, "knowledge", "civitai_articles")
BASE = "https://civitai.com/api/v1"
UA = {"User-Agent": "WuBuMM-harvest/1.0"}


def get(path, **params):
    u = BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
    for attempt in range(3):
        try:
            return json.loads(urllib.request.urlopen(
                urllib.request.Request(u, headers=UA), timeout=30).read().decode())
        except Exception as e:
            if attempt == 2:
                return {"__error": str(e)[:70]}
            time.sleep(1.5)


def strip_html(h):
    h = re.sub(r"<br\s*/?>", "\n", h or "")
    h = re.sub(r"</p>", "\n\n", h)
    h = re.sub(r"<[^>]+>", "", h)
    return re.sub(r"\n{3,}", "\n\n", h).strip()


os.makedirs(ART_DIR, exist_ok=True)
index, seen = [], set()
for page in (1, 2):
    d = get("/articles", limit=50, page=page)
    if "__error" in d:
        print("articles page %d failed: %s" % (page, d["__error"]))
        break
    for a in d.get("items", []):
        aid = a.get("id")
        if not aid or aid in seen:
            continue
        seen.add(aid)
        full = get("/articles/%s" % aid)
        body = strip_html(full.get("content") or "")
        if len(body) < 200:
            continue
        slug = re.sub(r"[^a-z0-9]+", "-", (a.get("title") or str(aid)).lower())[:60].strip("-")
        path = os.path.join(ART_DIR, "%s-%s.md" % (aid, slug))
        open(path, "w", encoding="utf-8").write("# %s\n\n%s\n" % (a.get("title"), body))
        index.append({"id": aid, "title": a.get("title"), "chars": len(body),
                      "url": "https://civitai.com/articles/%s" % aid, "file": os.path.basename(path)})
        time.sleep(0.2)
    time.sleep(0.4)

json.dump(index, open(os.path.join(ROOT, "docs", "CIVITAI_ARTICLES.json"), "w", encoding="utf-8"), indent=1)
print("articles harvested: %d, %d total chars" % (len(index), sum(i["chars"] for i in index)))
for i in sorted(index, key=lambda x: -x["chars"])[:8]:
    print("  %6d chars  %s" % (i["chars"], (i["title"] or "")[:66]))
