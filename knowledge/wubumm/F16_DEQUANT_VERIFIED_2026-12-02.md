# The f16 dequant path is verified against the CPU oracle on real checkpoint weights

Command:

    python3 tools/extract_i8_parity.py <ckpt> blocks.0.attn.out_proj.weight 256 7168 build/_par_i8.bin build/_par_scale.f32
    ./build/convrot_gpu_parity.exe build/_par_i8.bin build/_par_scale.f32 256 7168

Tensor: `blocks.0.attn.out_proj.weight` dtype **I8**, shape **[5376, 7168]**, 38,535,168 B, with
`blocks.0.attn.out_proj.weight.weight_scale` **F32** shape [5376]. 256 rows x k=7168 extracted
(1,835,008 B of int8 + 1,024 B of scales).

## Result

    rot=0 vs q*scale       cos 1.000000000  relL2 0.000e+00  maxabs 0.000e+00   PASS
    rot=1 vs CPU ConvRot   cos 1.000000000  relL2 0.000e+00  maxabs 0.000e+00   PASS
    rotation changed the output: 141.939% of |w|  -> YES
    f16 rot=0 vs q*scale   cos 1.0000000  maxabs 8.686e-04  written 1835008/1835008  PASS

**CONVROT-GPU PARITY: ALL PASS**

## What each line proves

- **rot=0 exact to the bit**: the INT8 dequant is `q * scale` with no drift, so the f32 kernel is a true oracle.
- **rot=1 exact to the bit**: the ConvRot inverse butterfly (strides {64,16,4,1}, 0.5 per stage) matches the CPU
  implementation exactly - this is the transform that once differed.
- **141.939% of |w|**: rotation genuinely moves the values, so the previous line is not passing vacuously.
- **`written 1835008/1835008`**: **every row was written.** This is the assertion that catches the historical bug -
  the missing `row * k` term that stamped the same 256 floats into every row and gave cos 0.0376. All 1,835,008
  bytes are covered, so the row-stride fix holds on real data.
- **f16 maxabs 8.686e-04**: the only difference from the exact path is f16's own rounding, and it measures under
  9e-4 on this tensor. Well inside the `cos >= 0.999` gate (measured 1.0000000).

## Consequence

The 770 MB f16 weight store now has a passing parity gate on real weights, and the wrapper fix (`58193f5` -
`scale_row_offset` + `rot` arguments, three overrun checks) is exercised by a harness that builds clean and runs to
ALL PASS. The dtype half of the memory plan is done; what remains is pointing the seven engine dequant sites at
this path and binding the f16 GEMM for qkv/out.

Tooling added: `tools/extract_i8_parity.py` (manual safetensors header parse, because the `safetensors` package
rejects this checkpoint's `.weight_scale` offsets). It also guards the row-length trap that caught me here: passing
k=5376 for a [5376, 7168] tensor silently misaligns rows, because the first 256*5376 bytes are not 256 rows.
