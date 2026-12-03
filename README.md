# WuBuMM

**Wubu Multi-Media** — the WuBuDesk native media engine. Runs MiniMax's
omni-modal generators on this rig (RTX 2080 SUPER sm_75, Ryzen 5 3600 AVX2,
64 GB, Vulkan) as fast as we can make them, reusing the C11 kernel work from
wubuwizard and the Vulkan compute accelerator from wuburvc.

> **Read `AGENTS.md` first, then `docs/ENGINE_LAYOUT.md`.** This project is
> **C11 + Vulkan**; the CUDA files at the repo root are an optional accelerator,
> not the engine. Timing runs require `H3_NO_DEBUG=1` or you are measuring the
> debugger.

Two models:

| Model | What it does | Runtime | Weights |
|-------|-------------|---------|---------|
| **MiniMax-Music3** | Text+lyrics → 32 kHz stereo song, up to 5 min | diffusers `ModularPipeline` (low-VRAM offload) **+ our C11 engine** | `D:\1aivoice\WuBuMM\models\MiniMax-Music3` |
| **MiniMax-H3** | Text/reference image → video + native stereo audio, 24 fps | **our C11 Vulkan engine** (`h3vk2_pi_tiled*.exe`) + C11 VAE | `C:\HOT\models\h3\minimax_h3_pi2step_i8.safetensors` |

> **~WuBu~ AGI** — one system, many repositories. This is the **WuBuDesk media engine**. The Body is [WuBuOS](https://github.com/waefrebeorn/WuBuOS), the Brain wubuwizard, the Compiler WuBuNOS.

## Repo layout

```
WuBuMM/
  src/                    # our C11 kernels + engine (see knowledge/ENGINE.md)
  tools/                  # test/bench/inspect harnesses + Music3/H3 launchers
  knowledge/              # ENGINE.md, HARDWARE_TRUTH_OPTIMIZATION, RESEARCH_MAP, ...
  research/               # research notes (synthesized into knowledge/)
  scripts/                # helper scripts
  logs/                   # run logs (gitignored)
  models/                 # weights on D: (gitignored)
  out/                    # generated artifacts (gitignored)
  build_c11.sh            # build + all test targets
```

## The C11 engine

We're building the Music3 path **natively in C11** (our own kernels, no
Python). Verified on real weights:

- **Full 8B Qwen3 language model** runs end-to-end (36 layers, real logits,
  autoregressive generation) — F32 and BF16 fast path.
- **Flow-matching transformer block** (the 2.4B denoiser) runs on real Music3
  weights — d=2048, **14.5 ms/step**.
- **~5x faster** via BF16 weights + OpenMP threading (hardware-truth tuned).

Read `knowledge/ENGINE.md` for the architecture, verification table, and
optimization story.

## Build + test (one command)

```bash
bash build_c11.sh all     # unit + differential + bench + real-weight checks
bash build_c11.sh test    # unit tests
bash build_c11.sh diff    # differential kernel tests (fast, high-accuracy)
bash build_c11.sh bench   # benchmark
bash build_c11.sh real    # real-weight tests
```

## Music3 (diffusers path)

```bash
.venv_wubumm/Scripts/python.exe tools/wubumm_music3.py \
  --lyrics "[Verse] Morning light filtering through the pine..."
```
> **CRITICAL:** `unset PYTHONPATH` before running the WuBuMM venv python —
> the Hermes shell leaks `PYTHONPATH` at the hermes-agent venv, silently
> importing the wrong packages. See `knowledge/` (wubudesk-operations skill).

## Principles

Split, don't monolith. Proper engineering over quick hacks. Fix the broken
code. Verify with a runtime artifact, never "it compiles." Debugging is only as
fast as the testing process — so the tests are fast, deterministic, and
high-accuracy.
