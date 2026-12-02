# W3A8 / W5A8: the format ComfyUI v0.47.0 added, and our C11 codec

Date: 2026-12-02. Upstream: ComfyUI v0.47.0 -> PR #17938 ("Support w3/w5 quantisation") ->
comfy-kitchen 0.2.42, `backends/eager/w4a8_int8.py` (`_SUPPORTED_BITS = (3, 4, 5, 6)`).

## Why it matters here

H3's INT8 ConvRot checkpoint is 21 GB; the f16 one is 40 GB. The same layout at 3 bits is ~3.5x
smaller than INT8 — an H3 that streams in a third of the traffic, on an 8 GB card. The layout is the
one we already implement (ConvRot group 256, regular Hadamard, folded into activations), so the only
new work is the bit-plane codec and the two-level scale.

## Storage contract (verified against the source, not a README)

`qdata` is `int8 [N, K*bits/8]` of bit planes, row-major, per row:

- **3 bits** — first `K/4` bytes are a 2-bit plane of each code's low 2 bits (`byte c//4`, bits
  `2*(c%4)`); then `K/8` bytes are a 1-bit plane of the top bit (`byte c//8`, bit `c%8`).
  `code = low2 | (top1 << 2)`.
- **4 bits** — one `K/2`-byte nibble plane; **even column = LOW nibble**.
- **5 bits** — nibble plane, then a `K/8` 1-bit plane for bit 4.
- **6 bits** — nibble plane, then a `K/4` 2-bit plane for bits 4..5.

Levels: 3-bit codes index an **8-entry Lloyd-Max codebook**
(`-0.923975, -0.594572, -0.336347, -0.109145, 0.109145, 0.336347, 0.594572, 0.923975`), 4-bit codes a
16-entry one, 5/6-bit are **uniform with a mid-range zero point** (`code - 2^(bits-1)`).

Scales, both required: per **group of 16** along K, an **fp8 e4m3fn** scale `s_rel` expressed in INT8
units; per **channel (output row)**, an fp32 scale `s_channel`. Decode is

    q8 = clamp(round(level(code) * s_rel), -127, 127)      # INT8 grid, half-to-even rounding
    W  = q8 * s_channel                                    # per output row
    W  = ConvRot-unrotate(W, group 256)                     # W_rot @ H, H symmetric

`s_rel` must be >~ 1 per code or `round()` sends every code to zero — that is why the first parity
vector came back as `ref_norm = 0.0000` and why a real quantiser picks `s_rel` from the group step.
Rounding is **half-to-even** (`torch.round`), so the C side uses `rintf`, not `roundf`.

## Implementation

- `src/h3vk2_w35.{h,c}` — `h3w35_bits_from_cols`, `h3w35_unpack_codes`, `h3w35_fp8_e4m3`,
  `h3w35_int8_grid`, `h3w35_dequant` (+ `h3w35_selftest`, which re-packs each width and round-trips
  it). No engine dependencies; reuses `wubumm_convrot_rotate_rows`.
- `tools/gen_w35_parity.py` — writes reference vectors **from comfy-kitchen 0.2.42 itself**
  (`.ck042`, installed with `--no-deps --target`; its `__init__` imports the CUDA backend and fails
  on torch 2.6, so the two pure-Python modules are loaded by path with stub parents, and the rotation
  is comfy-kitchen's own `_build_hadamard` + `_rotate_weight`).
- `build_w35_parity.bat` -> `build/w35_parity.exe`.

## Gate

    W35 SELFTEST: PASS
    CONVROT selftest: orthogonality maxdev 0.000e+00, butterfly-vs-matrix 0.000e+00, roundtrip 0.000e+00
    W35 GATE bits=3  q8 EXACT (0/2048)  cos 1.000000000  relL2 2.026e-07  maxabs 1.043e-07  -> PASS
    W35 GATE bits=5  q8 EXACT (0/2048)  cos 1.000000000  relL2 2.134e-07  maxabs 9.537e-07  -> PASS
    W35 GATE bits=4  q8 EXACT (0/2048)  cos 1.000000000  relL2 2.231e-07  maxabs 8.196e-08  -> PASS
    W35 GATE bits=6  q8 EXACT (0/2048)  cos 1.000000000  relL2 1.820e-07  maxabs 7.153e-07  -> PASS
    W35 GATE: ALL PASS

The INT8 grid matches **exactly** (so bit planes, codebook, `s_rel`, half-to-even rounding and the
±127 clamp are all right); the only float difference is the 256-point Hadamard summation order,
`relL2 ~2e-7` = ~1 ulp of f32.

## Not done yet

- Wiring into `prepare_block_weights()`: a real w3/w5 H3 checkpoint must first be located or built
  (none on disk — only f16 40 GB and i8 21 GB). Detection will come from the checkpoint's
  `*.comfy_quant` marker + the row width (`h3w35_bits_from_cols`).
- Deciding whether to keep the INT8 grid at all: for a pure f32 engine the codebook multiply can go
  straight to float and skip the clamp, but then the gate would stop being bit-exact against
  comfy-kitchen. Keep the grid.
