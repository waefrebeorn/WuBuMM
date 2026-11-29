#!/usr/bin/env python
"""Pop-culture subject catalog: real assets on Civitai, ranked by downloads.

Queries the public Civitai API per category and records what actually exists, with download counts,
base model, and URL. Output is JSON + a markdown summary. Nothing is listed from memory; a query that
returns nothing is recorded as empty so we can see the gaps (political figures are expected to be sparse
because Civitai restricts real-person likeness content).
"""
import json, os, time, urllib.parse, urllib.request

OUT_DIR = r"C:/Users/eman5/WuBuMM/docs"
CATS = {
    "cartoon": ["Mickey Mouse", "SpongeBob", "Simpsons", "Rick and Morty", "South Park",
                "Family Guy", "Adventure Time", "Tom and Jerry", "Scooby Doo", "Looney Tunes"],
    "anime": ["Naruto", "Goku Dragon Ball", "Luffy One Piece", "Sailor Moon", "Ghibli", "Pokemon"],
    "videogame": ["Mario", "Sonic", "Zelda", "Fortnite", "Minecraft", "Five Nights at Freddy",
                  "Grand Theft Auto", "Resident Evil", "Overwatch", "League of Legends"],
    "film_tv": ["Star Wars", "Batman", "Marvel Avengers", "Harry Potter", "Shrek", "Lord of the Rings",
                "Pirates of the Caribbean", "Stranger Things", "Breaking Bad", "Game of Thrones"],
    "internet_brainrot": ["brainrot", "meme", "Skibidi", "Trollface", "Pepe", "Doggo", "Italian brainrot"],
    "political": ["Donald Trump", "Joe Biden", "Barack Obama", "Vladimir Putin", "political figure"],
    "places_sets": ["backrooms", "liminal space", "Springfield", "Gotham", "Hogwarts", "cyberpunk city",
                    "post apocalyptic", "abandoned mall"],
    "real_figures": ["Elon Musk", "celebrity", "Kanye West", "Taylor Swift", "Cristiano Ronaldo"],
}
BASE = "https://civitai.com/api/v1/models"


def q(query, limit=8):
    u = BASE + "?" + urllib.parse.urlencode({
        "query": query, "limit": limit, "sort": "Most Downloaded", "nsfw": "false"})
    req = urllib.request.Request(u, headers={"User-Agent": "WuBuMM-catalog/1.0"})
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=25).read().decode())
    except Exception as e:
        return None, str(e)[:60]
    out = []
    for m in d.get("items", []):
        vers = m.get("modelVersions") or [{}]
        v = vers[0]
        stats = m.get("stats") or {}
        out.append({
            "name": m.get("name"),
            "type": m.get("type"),
            "downloads": stats.get("downloadCount", 0),
            "base_model": v.get("baseModel"),
            "url": "https://civitai.com/models/%s" % m.get("id"),
            "trained_words": (v.get("trainedWords") or [])[:3],
        })
    return out, None


catalog, errors, empty = {}, [], []
for cat, queries in CATS.items():
    catalog[cat] = {}
    for term in queries:
        hits, err = q(term)
        if err:
            errors.append((cat, term, err))
            print("  ERR  %-22s %s" % (term[:22], err))
        elif not hits:
            empty.append((cat, term))
            print("  none %-22s" % term[:22])
        else:
            catalog[cat][term] = hits
            print("  %2d   %-22s top: %-38s %s dl" % (
                len(hits), term[:22], (hits[0]["name"] or "")[:38], hits[0]["downloads"]))
        time.sleep(0.35)

total = sum(len(v) for c in catalog.values() for v in c.values())
print("\n%d subjects with assets, %d empty, %d errors" % (total, len(empty), len(errors)))
json.dump({"catalog": catalog, "empty": empty, "errors": errors},
          open(os.path.join(OUT_DIR, "POPCULTURE_CATALOG.json"), "w", encoding="utf-8"), indent=1)
print("wrote docs/POPCULTURE_CATALOG.json")
