# Civitai API — verified map (2026-11-29)

Docs: `developer.civitai.com/llms.txt` (every page has a `.md` twin; `Accept: text/markdown` works on the page itself).
Base: `https://civitai.com/api/v1`. Auth: `Authorization: Bearer <key>` (also `?token=` on downloads).

**RETRACTION FIRST:** I previously concluded "image `meta` is dead in the API" from 0/20 results. That was
wrong — I omitted `withMeta=true`, which the docs specify. With it, the full sauce comes back. Probe
without reading the param list cost a false negative; the docs settled it in one line.

## Authentication — verified working

| call | result |
|---|---|
| `GET /me` | 200 — key valid |
| `GET /permissions/check` | 200 — scope check |
| `GET /me/limits` | 200 — rate/buzz limits |

Token lives in the profile `.env` as `CIVITAI_TOKEN`; never echoed, never on a command line.

## The sauce: `/images` with `withMeta=true`

```
GET /images?withMeta=true&sort=Most Reactions&limit=100
```

Verified payload per image: `meta.prompt`, `negativePrompt`, `sampler`, `steps`, `cfgScale`, `seed`,
`Size`, plus `meta.civitaiResources[]` = `{type, weight, modelVersionId}` for **every checkpoint and LoRA
used, with its weight**. `modelVersionIds[]` at top level is the deduped set.

Round-trip: `civitaiResources[].modelVersionId` → `GET /model-versions/{id}` → model name, `baseModel`,
`trainedWords`, files, `air`. That chain is a complete, reproducible recipe:

```
image 64399178 · Flux.1 D · 832x1216
  sampler=Undefined steps=30 cfg=2.5 seed=588815599
  prompt="A close-up of a face adorned with intricate black and blue patterns..."
  resources: checkpoint vid=691639 (FLUX) · lora vid=1527024 w=0.3 · lora vid=1526912 w=0.2
```

### Gotchas that cost time

- **`withMeta` defaults to `false`.** Without it `meta` is `null` — not an auth problem, not a dead endpoint.
- `meta` is only present when the **uploader supplied it**; uploaded (non-generated) art has none.
- **`page` is largely ignored**: honoured only for `imageId`, or `modelId` without `modelVersionId`. Walk results with `cursor` (`metadata.nextCursor`, opaque, prefix `feed:`), and keep filters identical or you get `400`.
- Page-based pagination is capped at `page * limit ≤ 1000`.
- `modelId` on a hugely popular checkpoint can exceed Cloudflare's 30 s — use `postId` or cursor walks.
- Green domain / restricted regions force SFW regardless of `nsfw`/`browsingLevel`.
- Images flagged as possibly depicting a minor are omitted entirely; `items` can come back empty.
- `browsingLevel` is the raw bitmask and overrides legacy `nsfw`.

## Endpoint map (what each is for us)

| endpoint | gives | use |
|---|---|---|
| `GET /images` + `withMeta` | full recipe graph | **prompt/workflow corpus** |
| `GET /models`, `/models/{id}` | model + versions + stats | catalog (390 subjects) |
| `GET /model-versions/{id}` | `trainedWords`, `files[]` w/ `sizeKB`, SHA256, `air` | trigger words, exact sizes |
| `GET /model-versions/mini/{id}` | light: air, downloadUrls, sha256 | fast pre-flight |
| `GET /model-versions/by-hash/{hash}` | identify a local file | dedupe/hash-check our library |
| `POST /model-versions/by-hash` | bulk **100** SHA256 | scan a models dir |
| `POST /model-versions/by-hash/ids` | **10,000** hashes → ids | bulk dedupe |
| `GET /articles`, `/articles/{id}` | **full guide text, no auth** | the how-to corpus |
| `GET /collections` | curated sets | curated asset packs |
| `GET /tags` | canonical tag ids | better queries than free text |
| `GET /verify` | image C2PA credentials | provenance check |
| `GET /api/download/models/{versionId}?token=` | file bytes | acquisition |
| `POST /v2/consumer/recipes/*` | generation (comfy, aceStepAudio, chatCompletion…) | **spends Buzz** — not needed; we render locally |

## Acquisition rules learned

- `requireAuth: true` on a version means the download URL needs the token; otherwise it is open.
- Files carry SHA256 — hash-verify each download instead of trusting size alone.
- `model.mode` = `Archived`/`TakenDown` when moderated; `files[]`/`downloadUrl` are dropped.
- Prefer `/mini/{id}` for planning, full `/model-versions/{id}` only for the ones we actually take.

## Consequence for WuBuMM

The prompt corpus is obtainable at scale: every image is a **complete, weighted recipe** including which
LoRAs at which weight produced which look — exactly the "sauce on how to use" that was being asked for.
Harvest shape: `withMeta=true` cursor walk → filter to target `modelVersionId`s (our characters) →
store `{prompt, negative, sampler, steps, cfg, seed, resources[]}` per image → these become our
reference-conditioning templates instead of invented prompts.
