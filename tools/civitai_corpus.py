#!/usr/bin/env python
"""Fix the article harvest (topic-filtered, guides only) and build the prompt-recipe corpus.

Flaw being corrected: /articles with no query returns everything, including fiction. Query per
technique term and dedupe, so the corpus is actually the "how to use" material.

Second half collects real generation recipes: /images?withMeta=true -> prompt, sampler, steps, cfg,
seed and the exact civitaiResources[] (checkpoint + LoRAs with weights).
"""
import json, os, re, time, urllib.parse, urllib.request

ROOT = r"C:/Users/eman5/WuBuMM"
ART = os.path.join(ROOT, "knowledge", "civitai_articles_tech")
REC = os.path.join(ROOT, "docs", "CIVITAI_RECIPES.json")
ENV = os.path.expanduser("~/AppData/Local/hermes/profiles/wubudesk/.env")
key = [l.split("=", 1)[1].strip() for l in open(ENV, encoding="utf-8") if l.startswith("CIVITAI_TOKEN=")][0]
H = {"Authorization": "Bearer " + key, "User-Agent": "WuBuMM/1.0"}
BASE = "https://civitai.com/api/v1"

TERMS = ["workflow", "LoRA training", "character consistency", "MiniMax H3", "Wan 2.2",
         "Qwen Image Edit", "ComfyUI", "prompt guide", "ControlNet", "inpainting"]


def get(path, **params):
    u = BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
    for i in range(3):
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=30).read().decode())
        except Exception as e:
            if i == 2:
                return {"__error": str(e)[:60]}
            time.sleep(1.5)


def strip_html(h):
    h = re.sub(r"<br\s*/?>", "\n", h or "")
    h = re.sub(r"</p>", "\n\n", h)
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"<[^>]+>", "", h)).strip()


os.makedirs(ART, exist_ok=True)
seen, idx = set(), []
for term in TERMS:
    d = get("/articles", limit=20, query=term)
    if "__error" in d:
        print("ERR", term, d["__error"]); continue
    n = 0
    for a in d.get("items", []):
        aid = a.get("id")
        if not aid or aid in seen:
            continue
        full = get("/articles/%s" % aid)
        body = strip_html(full.get("content") or "")
        if len(body) < 800:
            continue
        seen.add(aid)
        slug = re.sub(r"[^a-z0-9]+", "-", (a.get("title") or str(aid)).lower())[:55].strip("-")
        open(os.path.join(ART, "%s-%s.md" % (aid, slug)), "w", encoding="utf-8").write(
            "# %s\n\n_query: %s_\n\n%s\n" % (a.get("title"), term, body))
        idx.append({"id": aid, "title": a.get("title"), "term": term, "chars": len(body),
                    "url": "https://civitai.com/articles/%s" % aid})
        n += 1
        time.sleep(0.15)
    print("%-22s kept %d" % (term, n))
    time.sleep(0.3)

json.dump(idx, open(os.path.join(ROOT, "docs", "CIVITAI_ARTICLES_TECH.json"), "w", encoding="utf-8"), indent=1)
print("TECH ARTICLES: %d, %d chars" % (len(idx), sum(i["chars"] for i in idx)))

# --- recipe corpus ---
recipes, cursor = [], None
for page in range(4):
    params = {"withMeta": "true", "limit": 100, "sort": "Most Reactions", "period": "AllTime"}
    if cursor:
        params["cursor"] = cursor
    d = get("/images", **params)
    if "__error" in d:
        print("recipe page err", d["__error"]); break
    for it in d.get("items", []):
        m = it.get("meta") or {}
        if not m or not m.get("prompt"):
            continue
        recipes.append({
            "image_id": it.get("id"), "base_model": it.get("baseModel"),
            "w": it.get("width"), "h": it.get("height"),
            "sampler": m.get("sampler"), "steps": m.get("steps"), "cfg": m.get("cfgScale"),
            "seed": m.get("seed"), "prompt": m.get("prompt"),
            "negative": m.get("negativePrompt"),
            "resources": [{"type": r.get("type"), "weight": r.get("weight"),
                           "model_version_id": r.get("modelVersionId")}
                          for r in (m.get("civitaiResources") or [])],
        })
    cursor = (d.get("metadata") or {}).get("nextCursor")
    print("recipe page %d -> %d recipes, next=%s" % (page + 1, len(recipes), bool(cursor)))
    if not cursor:
        break
    time.sleep(0.4)

json.dump(recipes, open(REC, "w", encoding="utf-8"), indent=1)
print("RECIPES: %d saved to docs/CIVITAI_RECIPES.json" % len(recipes))
samp = [r for r in recipes if r["resources"]][:2]
for r in samp:
    print("  %s | %s | steps=%s cfg=%s | %d resources | %s" % (
        r["image_id"], r["base_model"], r["steps"], r["cfg"], len(r["resources"]), r["prompt"][:50]))
