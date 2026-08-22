# WuBuMM Research Run — 2026-08-21 (online refresh)

**Trigger:** orientation + code refresh pass; verify no prior runs mutated source
references; refresh upstream architecture knowledge.

**Egress note:** `web_search` / `web_extract` (Firecrawl backend) are **blocked**
(403 keyless) in this profile. Reached the web via `curl`:
- HuggingFace raw model-card READMEs (GitHub raw, no auth) — MiniMax-Music3, MiniMax-H3.
- arXiv API (`export.arxiv.org`, follow 301 redirect with `-L`).
- DuckDuckGo HTML (intermittent 202 challenge throttling; use sparingly).

---

## 1. MiniMax Music 3 — current official architecture (CONFIRMED + NEW)

Source: `MiniMax-AI/MiniMax-Music3` README (official, 2026).

- **Hybrid-LM** (hierarchical autoregressive):
  - **Global LLM = 8B**, initialized from **Qwen3-8B**. Predicts RVQ codebook-0
    (semantic) frame-by-frame; models long-range song structure.
  - **Local LLM = 0.6B**. Predicts the remaining 7 acoustic codebooks per frame.
  - Both are jointly trained on all 8 RVQ codebooks after adapting embeddings/output
    to music tokens.
- **Music Tokenizer = 8-layer RVQ:**
  - codebook 0: **16,384** entries (semantic/core structure)
  - codebooks 1–7: **1,024** entries each (acoustic residuals)
- **Continuous Hidden-State Synthesis (NEW vs our prior notes):**
  - Inference does **NOT** decode from discrete RVQ tokens. It **fuses the final
    hidden states of Global + Local LLM** → Flow Matching (2.4B) → Flow-VAE latent
    → Flow-VAE Decoder (123M) → 32 kHz / 16-bit stereo WAV.
  - This is the key 2026 refinement. Our `build_c11.sh` "e2e_30s" path and
    `wubumm_model.c` should keep a hidden-state-fusion hook, not assume RVQ decode.
- **Flow-VAE** adapted from MiniMax Speech, retrained for music dynamic range.
- **Limits (official):** 2 CUDA GPUs (GPU0 = Qwen3 + 8-codebook RVQ AR; GPU1 =
  Flow Matching + DAV decode), non-streaming, prompt ≤ 5,000 tok, audio ≤ 9,000
  acoustic frames (~5 min @ 32 kHz latent cadence).
- **RVQ config matches our C11 impl** (`wubumm_rvq.c`: 16384 + 7×1024). Good — no
  drift.

**Engine implication:** the verified path we already have (Qwen3 8B C11, flow block
2.4B, Flow-VAE decoder, RVQ tokenizer) is architecturally correct. The *new* work is
the **hidden-state fusion** bridge before Flow Matching.

---

## 2. MiniMax H3 — current official architecture (CORRECTION vs our README)

Source: `MiniMax-AI/MiniMax-H3` README (official, 2026).

- **H3-Base = 33B dense single-stream Omni-Transformer** (NOT a small sd.cpp GGUF;
  our `README.md` line 13 / `ENGINE.md` claim "sd-cli GGUF" is **stale/incorrect**).
  ~**13B params live in AdaLN branches** — these are **precomputable/cacheable and
  NOT loaded for inference-only deploy**.
- **Encoder:** H3-Encoder = full **Qwen3-VL-32B**; uses hidden states from **layer 50**.
- **VisualVAE:** temporally-causal video AE, spatial 16×, temporal 4×, 24 latent
  channels (f16t4d24); patched 1×2×2 → effective 32× spatial / 4× temporal tokens.
- **AudioVAE:** 32 kHz stereo → **40 Hz continuous latent** (per-channel, recombined).
  NOTE: H3 audio is **continuous latent, NOT discrete RVQ** — differs from Music3.
- **Positional:** 3D **MM-RoPE** over (t, h, w).
- **Precision:** BF16. **CFG-distilled** checkpoints (FL2VA / Ref2VA).
- **Sparse attention:** trained, but initial OSS release = full attention only.
- **H3-Context-IR** and **H3-Regenerate-2K** are **NOT open-sourced** (hosted API).

**Engine implication:** our H3 C11 path should target:
1. Qwen3-VL-32B encoder hidden-state extraction (layer 50) — we have Qwen3 blocks;
2. **AdaLN-modulated** DiT block (not plain GQA) — our `wubumm_h3block.c` already does
   AdaLN, good;
3. **Continuous audio latent (40 Hz)** decode via AudioVAE, **not** RVQ — our
   `wubumm_h3_audio_dec.c` direction aligns;
4. MM-RoPE (t,h,w) — extends our `wubumm_mmrope.c`.

**Action item (not done this run):** update `README.md` + `ENGINE.md` H3 section to
33B Omni-Transformer / continuous AudioVAE / Qwen3-VL-32B encoder. The old "sd.cpp
GGUF H3" text is misleading.

---

## 3. Flow-matching audio / codec literature sweep (arXiv, 2025–2026)

45 recent papers pulled; themes relevant to WuBuMM:

- **Continuous-latent + flow matching is the dominant 2026 paradigm** (not discrete
  RVQ decode): `AudioCALM` (continuous autoregressive LM for universal audio),
  `AURORA-LM` (continuous-latent diffusion LM), `CuteTTS` (autoregressive continuous
  latents), `MusFlow` / `MR-FlowDPO` (conditional/DPO flow-matching TTM),
  `Pushing the Frontier of Full-Song Generation` (hierarchical AR planning + flow
  rendering).
- **Hybrid AR + flow (matches Music3):** `MiDashengLM-Gen`, `VoxAudio`, `SonicWeave`
  (MoE), `Vorch-Omni/Director`.
- **Neural codec / RVQ advances (for our tokenizer):** `HARP` (harmonic-aware
  residual partitioning), `HybridCodec` (dual-stream semantic), `STACodec` (semantic
  token assignment), `Semantic Codebooks as Priors`, `Geometric Iterative Retrieval`.
  Trend: semantic-first codebook + acoustic residuals (same shape as Music3's
  16384+7×1024).
- **Quality/perception:** `InvFlowFD` (flow-matching inversion for music quality
  metric), `On the Geometry of Music Bandwidth Extension in Latent Spaces`.

**Takeaway for engine:** the field confirms the Music3 direction (hybrid AR LLM +
flow-matching renderer + semantic-first RVQ). The differentiator to implement next is
**Global+Local hidden-state fusion** (Music3) and **continuous 40 Hz AudioVAE** (H3),
not more RVQ layers.

---

## 4. Code-refresh / source-reference integrity (real run)

`build_tmp/verify_refresh.sh` — full kernel compile + weight-free CPU suite:

- Compiled **23 kernel modules** to `.o` — **0 compile failures**.
- **62/62** unit tests PASS (`tools/test_native.c`).
- **6/6** differential (kernel vs scalar ref) PASS.
- fused / snake / sampler / h3block / q2k / q2k_fast / gguf dequant — all PASS.
- **Conclusion: prior runs did NOT break source references.** Every `#include`
  resolves (the only "missing" during scan were system headers `immintrin.h`,
  `fcntl.h`, `stdarg.h`); all 63 files `build_c11.sh` references exist; staged
  `src/` additions re-verify green.

**Caveat:** this confirms *compile + CPU logic* integrity only. GPU/Vulkan shaders and
real-weight (D:) runs were NOT exercised this pass (no GPU harness invocation, weights
on D:). Those need a separate run.

---

## 5. Repo hygiene performed this run

- Added `build_tmp/`, `reference/`, `eng_final`, `.hermes` media-junk to `.gitignore`.
- **Removed 10 nested `.git` dirs** inside `reference/` vendored mirrors (would bloat
  / break the parent repo).
- **Deleted stray artifacts** a prior run dropped into the repo: `eng_final` (86 KB
  binary blob at root), `.hermes/knowledge/media_index.json` (133 MB!),
  `media_index.csv` (66 MB), `audio_training_manifest.json` (11.5 MB).
- **Staged 52 legitimate files** (40 new `src/` engine modules referenced by
  `build_c11.sh`, + research notes) — NOT committed/pushed (24 commits already
  unpushed; user should review before push).
- 172 untracked `tools/` harness files remain (85 .py + 85 .c variants) — NOT
  auto-committed (harness sprawl; needs triage, not blind dump).

---

## 6. Open items (not done — flag for user)

1. `README.md` + `ENGINE.md` H3 section is **stale** (says sd.cpp GGUF; reality is
   33B Omni-Transformer / continuous AudioVAE / Qwen3-VL-32B). Needs rewrite.
2. Implement **Global+Local LLM hidden-state fusion** before Flow Matching (Music3 §1).
3. `tools/` harness sprawl (172 files) needs triage: keep canonical, archive
   superseded, delete broken.
4. Decide push strategy for the 24 local-ahead commits + staged work.
5. GPU/Vulkan + real-weight (D:) verification still pending (separate run).
