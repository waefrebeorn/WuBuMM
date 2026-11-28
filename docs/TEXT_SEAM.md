# The H3 text seam — what is verified and what is approximated

Status: **open**, and now precisely bounded. The refiner is verified; the encoder is not.

## The chain

```
prompt
  └─ Qwen3-VL-32B text encoder          <- 26.7 GB, NOT run in C11
       └─ build/text_embeds_raw.bin        float32 [76 x 5120]
            └─ wubumm_h3_text_refine        condition_proj -> 2 RefinerBlocks -> final_norm
                 └─ DiT conditioning         [76 x 5376]
```

## Verified: the refiner (in-engine)

`src/wubumm_h3_text.c` matches an independent numpy implementation written from
ComfyUI's `comfy/ldm/minimax/model.py` alone:

```
C11 refiner vs tools/h3_ref_refiner.py : cos 1.000000000
max abs diff 5.0e-05   rms 2.1358 / 2.1358   (76 tokens x 5376)
```

Two defects had to be fixed before that number meant anything:

1. **qkv layout was transposed.** The reference does
   `q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)` — three
   contiguous blocks. The C indexed `[head][q,k,v]`. Measured against the reference,
   the old reading scores **cos 0.842211235** and the corrected one **1.000000000**,
   so the bug was costing 16 % of the conditioning on every generation.
2. **The harness hardcoded `T = 100`** while the fixture holds 76 tokens, so rows
   76..99 of every dump were uninitialised memory. `T` is now derived from the file.

## Not verified: the encoder (upstream)

`build/text_embeds_raw.bin` is produced by `tools/encode_text_pk.py`, a **Plato's Key
approximation**, not by Qwen3-VL-32B:

```
y = (x - donor_mean) @ R * scale + target_mean     # donor: Qwen3.5-0.8B
```

The Ridge keys exist at several donor sizes
(`models/pk/qwen3.5/minimax_h3_32b_pk_ridge_qwen3.5_{0.8,2,4,9}b.safetensors`), so the
design intent is a cheap stand-in for a 26.7 GB model.

### The fidelity IS measured — inside the key metadata

The key file records its own held-out validation, over 126,134 samples from a 20,029-prompt
corpus (2,338,822 tokens):

```
val_cosine_mean = 0.911050      val_cosine_p10 = 0.844364
val_rel_l2      = 0.096811      val_r2        = 0.990125
val_mse         = 4.021803      target_layer  = 50_unnormalized
```

So conditioning arrives at **cos ≈ 0.911** (10th percentile 0.844). Against the
cos ≥ 0.999999 standard this repo uses for every other component, that is an order of
magnitude short: the encoder, not the refiner, is the limiting term in the text path.

### Donor size does NOT help as expected — and the current file uses the worst one

| donor | d_donor | val_mse |
|---|---|---|
| **0.8B (in use)** | 1024 | **4.021803** |
| 2B | 2048 | **3.406127** |
| 4B | 2560 | 4.000640 |
| 9B | 4096 | 3.865754 |

Non-monotonic, and the best key is the **2B** one, 15 % better on val_mse than the 0.8B key
that produced the current fixture. `lambda` is 10000 for all four, so the larger donors are
almost certainly over-regularised — lambda should be swept per donor. Only the 0.8B donor is
on disk (`D:/AI/hf_home/hub/models--unsloth--Qwen3.5-0.8B-GGUF`), so switching keys needs a
download.

### The fixtures are in different spaces (measured)

```
REAL 32B-era dump (100 tok): rms  1.0609   per-dim std  0.0171
PK output         (76 tok) : rms 13.3813   per-dim std 12.1016     ratio 12.62x
key target_mean            : std  4.7216   max 318.013
```

The key's target is **unnormalised layer 50**, whose `target_mean` has std 4.72 and values
up to 318, so the pk output's scale (~13) is the plausible one and the old 100-token fixture
was in a different (much smaller) space. The engine feeds whatever is in the file, so the
conditioning scale silently changed by 12.6× when the pk path replaced the old dump. That is
worth pinning explicitly: an assertion in the loader that the tensor's rms is in the expected
range would have caught it.

## Fixtures on disk (measured this session)

| file | tokens | sha256 (16) | provenance |
|---|---|---|---|
| `build/text_embeds_raw.bin` | 76 | `bd97fed2de3890d9` | Plato's Key (current) |
| `build/text_embeds_check.bin` | 76 | `bd97fed2de3890d9` | identical to current |
| `build/text_embeds_new.bin` | 76 | `bd97fed2de3890d9` | identical to current |
| `build/text_embeds_raw_backup.bin` | 100 | — | pre-pk era |
| `build/qwen3vl_text_embeds.bin` | 100 | `bbf1aa91889f2159` | appears to be the real encoder |

The three 76-token files being byte-identical means the current path is deterministic.
The 100-token fixtures are a **different prompt length**, so they cannot be diffed
against the 76-token output — and it is almost certainly why `test_text_refine.c`
hardcoded 100: the fixture changed under it.

## What a real gate needs

1. Run the real Qwen3-VL-32B encoder for the current prompt and save its `[T x 5120]`.
   8 GB VRAM cannot hold 32B; this needs CPU offload or a GGUF path, so it is a
   deliberate, heavy run rather than a quick check.

### The reference encoder is already on disk — the blockers are in the runners

```
D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors  26.7 GB
D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf                          14.6 GB
```

That is the truncated-at-layer-50 conversion, i.e. exactly the reference. Wan2GP's own
`load_h3_qwen_config` reports **hidden 5120, num_hidden_layers 50**, so the model's
`last_hidden_state` *is* layer 50 with no final norm to strip.

**Both existing runners destroy the per-token structure:**

| runner | what it does | why it cannot be the reference |
|---|---|---|
| `tools/encode_text_llama.py` | `llm.embed(prompt)` | llama.cpp **pools** the sequence to one vector |
| `tools/encode_prompt_v2.py` | `embedding.mean(dim=1)` | explicit **mean over tokens** |

The GGUF route cannot be repaired in place either: the `llama_cpp` build in Wan2GP's
`.venv_win` has **no `pooling_type` argument** on `Llama.embed`, so it can only return a
pooled vector. Getting per-token states from llama.cpp would need a package upgrade, and
that venv is the one used for generation.

`tools/h3_ref_textenc_torch.py` is the prepared gate: it loads the same layer-50 checkpoint
through Wan2GP's `MiniMaxH3TextEncoder`, tokenises with **`add_special_tokens=False`** (the
reference is not chat-templated), takes `last_hidden_state` **untouched** (no mean, no norm),
and writes the engine's `[T x 5120]` + meta format. It prints shape/rms so a wrong space is
visible immediately. Verified importable: module resolves, config reads 5120/50. The run
itself is ~26.7 GB resident on CPU — an offline job, not something to start during a stream.

2. Score `encode_text_pk.py`'s output against it: cos and per-token cosine. That single
   number is the encoder's fidelity, and it is the only honest way to say whether the
   approximation is good enough to condition on.
3. If it is not, prefer a smaller *real* encoder whose hidden size can be projected to
   5120 over a Ridge approximation — an approximation of the reference cannot be
   validated against the reference's semantics, only against its outputs.

Until (1) and (2) exist, treat conditioning quality as **unmeasured**, not as fine:
the refiner being exact says only that whatever text arrives is refined correctly.
