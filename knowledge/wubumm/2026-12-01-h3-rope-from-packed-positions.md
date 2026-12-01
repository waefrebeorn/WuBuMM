# H3 RoPE from the packed layout (not from the token index)

**Date:** 2026-12-01 · **Repo:** WuBuMM · `src/wubumm_h3_rope.c` + `tools/check_h3_rope_fixture.py`

## Reference (`comfy/ldm/minimax/model.py::MiniMaxH3Model.rope_freqs`)

```python
pos = position_ids.to(torch.float32)                  # float64 layout -> fp32 FIRST
per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)     # [S, 3, 16]
t_f, h_f, w_f = per_axis.unbind(dim=1)
half = torch.cat((t_f, h_f, w_f), dim=-1)             # [S, 48]
return torch.cat((half, half), dim=-1)                # [S, 96]
```

Layout: `[S][axis*16 + i]`, then duplicated so dims `d` and `d+48` carry the same cosine — which is
exactly the pairing the engine's `apply_rotary` uses. `inv_freq` is a **checkpoint buffer**
(`rope.inv_freq`, 16 fp32 values), not something to recompute.

## Two defects this module exists to remove

1. `src/wubumm_h3model.c::apply_rotary` takes `const int *pos_ids` and rotates with the **token
   index** on one axis only — every spatial row and the whole non-uniform temporal grid get the
   rotation of a 1-D sequence.
2. integer positions throw away the fractional clock: the packed layout's temporal coordinate is
   `text_len + 5/3 per pixel frame`, so positions like `603.6666...` become `603`.

## Measured (don't re-derive, don't chase bit-equality)

- glibc `cosf` and correctly-rounded `cos(double)->float` are **bit-identical** on this fixture.
- Against `reference/mlx-serve/src/fixtures/minimax_h3_dit.safetensors` (32 tokens, 4 freqs/axis):
  cos **362/384** bit-exact, sin **368/384**, max abs err **6.005e-08** = 1 fp32 ulp.
- Local torch f32 (`torch.cos`) is **366/384** on the same fixture, and `cos(f64)->f32` is 362/384 —
  i.e. the fixture's own producer disagrees with local libm by 1 ulp on ~5% of entries. **Bit-equality
  is not a reachable target here**; the asserted contract is `<= 1 fp32 ulp`.

## Where it is wired

`tools/h3_rope_dump` + gate stage "rope vs ComfyUI fixture" (`tools/h3_gate.sh` stage 7).
The engine does not consume it yet: `src/wubumm_h3.c::forward_transformer` still falls back to
`angle = p * 10000^(-2d/96)` (token index, one axis) when `inp_rot_cos.f32` is missing, and
`tools/build_spec_rope.py` still patches only the audio rows of a table written elsewhere. Replacing
those with `wubumm_h3_rope_freqs(pack.position_ids, ...)` is the next step, and until it lands the DiT
path cannot be called reference-faithful.

## Loaders + unit test (done this pass)

- `wubumm_h3_rope_load_positions(path, &pos, &seq)` — text `"<t> <h> <w>"` per row, `#` comments.
- `wubumm_h3_rope_load_inv_freq(path, inv, cap)` — raw fp32 checkpoint buffer (`rope.inv_freq`).
- `wubumm_h3_rope_default_inv_freq(inv, n)` — `10000^(-i/n)`, used ONLY when the buffer is absent.
- `tools/test_h3_rope.c` (gate stage 8) asserts the fractional clock is not truncated, the axis
  mapping, the duplicated halves, and the error paths.

## Engine wiring (done)

`src/wubumm_h3_rope_tables.c::wubumm_h3_rope_tables_from_dir(dir, tokens, cos96, sin96, require)`
returns **1** packed / **0** keep legacy / **-1** refuse. It is called from the production engine's
denoise path (`src/wubumm_h3_engine.c`, the `RoPE tables` block), which previously did
`angle = p * 10000^(-2d/96)` with `p` the token index:

- take ships `<weights_dir>/positions.txt` + `rope_inv_freq.f32`, row count == `total_tokens`
  -> packed basis, logged as `[H3] RoPE from the packed layout: N rows, 3 axes x 16 freqs`;
- otherwise the legacy loop runs and now prints `[H3] no packed positions in ... — using the legacy
  token-index RoPE`;
- `H3_ROPE_PACKED=1` -> the missing/mismatched case is a hard refusal, not a fallback.

Gate stages added: `rope unit` (loaders + angle law), `engine rope wiring`
(`tools/check_h3_engine_rope.py` runs the shipped exe's `--rope-check <dir> <tokens>` mode against a
wired take, a row-count mismatch and a bare take).

## Build recipe for the engine (was undocumented)

`build_h3_engine.sh` — `build_h3_engine.bat` is stale (compiles one file, cannot link). Correct link:

```
cc -std=c11 -O2 -mavx2 -mfma -o build/wubumm_h3_engine.exe    src/wubumm_h3_engine.c src/wubumm_h3block_q8.c src/wubumm_graph.c    src/wubumm_revolver.c src/gemv_int8_fast.c    src/wubumm_h3_rope.c src/wubumm_h3_rope_tables.c -lm
```

## Blocker found while trying to run it end to end

`build/h3_q8_weights/` is incomplete: loading fails at `block_0_nq_w.f32` (368 MB present, the file
absent), so no full engine run is possible until the Q8 export is regenerated. The wiring is
therefore proven by the unit + `--rope-check` artifacts, not by a render.
