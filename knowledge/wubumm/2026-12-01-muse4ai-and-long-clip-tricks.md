# Muse4AI: a hosted-service bridge, not a model -- but the long-clip trick is the transferable part

Source: @777iiikk, 1 Dec 2026, pointing at `github.com/andrew-babo/muse4ai` (791 stars).

## What it actually is

A **Windows desktop app + REST/MCP/OAuth bridge to Muse**, the hosted video service: TypeScript 91%,
Python 5.6%, 848 tests, signed installer, account pool with per-channel routing ("route jobs away from
accounts whose channel fails"). It does not contain a model, weights, or a sampler. It drives someone
else's API and chains the outputs.

So: nothing here to port, and no architecture to learn from. Do not put it on the engine roadmap.

## The one idea worth keeping

The Chinese promo text names the three claims plainly:

1. break Muse's 10 s per-clip limit by **continuing** a clip until 60 s,
2. **edit locally by typing** instead of re-rolling the whole clip,
3. expose it to agents (Claude/Cursor/n8n).

Claims 1 and 2 are the same pair we already have on the H3 roadmap from a stronger source: VMEdit
(arXiv 2611.40463) does local motion editing *on the model*, and H3-Ref2V is its base -- i.e. the
reference-video segments our packer already names (`seg_name()` kinds 3/4) and our engine does not
implement. For us the path is to implement ref segments, not to chain hosted calls.

If we ever want a 60 s take in the C11 engine, the cheapest correct route is latent-space sliding
continuation with overlap, which is a sampler feature (we already own the sampler) plus the ref-video
segments for consistency. Both are inside our codebase, unlike anything in Muse4AI.
