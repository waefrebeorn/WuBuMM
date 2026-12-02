# Reference conditioning from the llama.cpp CLI: two flags, and one of them is a trap

The engine never runs a text LLM. `h3tc_init` / `h3tc_cond_proj` / `h3tc_refine` consume a **precomputed
per-token embedding** loaded from `build/text_embeds_cond.bin` (falling back to `build/text_embeds_raw.bin`).
So the prompt is a *file*, and a character swap needs no C change - it needs a correct reference embedding.

`tools/h3_ref_textenc.py` produced that with the llama-cpp-python API. That wheel does not exist for this
platform (`pip install --only-binary :all: llama-cpp-python` -> "from versions: none"), and no llama.cpp
binaries were on the machine, so the reference is generated with a locally built `llama-embedding` instead.

## The contract, from the upstream README

    llama-embedding -m <gguf> --pooling none --embd-normalize -1 --log-disable -p "<prompt>"

Both flags are load-bearing:

- **`--pooling none`** - without it the sequence is pooled and the result is a single vector, which cannot
  represent H3 conditioning at all. `h3_ref_textenc.py` refuses this case explicitly (it errors if it gets a
  1-D result).
- **`--embd-normalize -1`** - the default is **2 (euclidean)**. Left at the default, every token state is
  divided by its own L2 norm, which destroys the scale. H3 conditioning is the **unnormalised** hidden state
  after layer 50, and the engine expects **rms ~13**. A normalized embedding has rms ~1 and is the wrong
  space even though the *direction* of each token is preserved - cosine similarity against it would still look
  reasonable, which is exactly how this trap survives review.

Output is space-separated floats on stdout; with `--log-disable` the stream is data only. Total floats /
5120 = token count, giving `[T, 5120]` float32 - the engine's format.

## Sanity check to run before any parity claim

Print token count, rms and range of the generated file. **If rms is near 1, the normalize flag was missed**
and the comparison is invalid regardless of what cosine says.

## Known shapes on disk

- `build/text_embeds_raw.bin` - 1,044,480 B = **51 tokens x 5120**
- `build/text_embeds_struct.bin` - 2,007,040 B = **98 tokens x 5120**

Both are `[T, 5120]`. They are different *prompts*, not different layouts - which is why an elementwise cosine
between them (0.9917) was meaningless: it compared token 0 of one prompt with token 0 of another.
