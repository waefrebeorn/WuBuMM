"""export_checkpoint_f16.py — write an F16 checkpoint with the INT8 ConvRot weights
dequantised by the *verified* numpy path.

Why: the C engine's ConvRot un-rotation is subtly wrong (dequantised block-0 qkv
correlates only 0.785 with the reference dequant of the same int8+scales, and its
row norms move, so it is not a permutation or a scale). The numpy path in
merge_pi3_adapter reproduces comfy_kitchen exactly (cos 0.99954 against the
vendor oracle), so exporting F16 removes the C rotation from the critical path.

Every non-quantised tensor is copied through unchanged. Layout, names and shapes
are identical to the source, so the engine loads the result with the same code
path; only I8+weight_scale pairs become F16 `*.weight` tensors.

With an optional adapter it also folds the adapter's LoRA deltas in while the
weights are still float (one pass instead of merge-then-dequant):

Usage:
  python tools/export_checkpoint_f16.py <in.safetensors> <out.safetensors> [adapter.safetensors]
"""
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from merge_pi3_adapter import ST, dequant, GROUP, LORA_TARGETS, adapter_key  # noqa: E402

DT_BYTES = {'F32': 4, 'F16': 2, 'BF16': 2, 'I8': 1, 'U8': 1}


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    src = ST(sys.argv[1])
    out_path = sys.argv[2]
    ad = ST(sys.argv[3]) if len(sys.argv) > 3 else None
    if ad is not None:
        print('folding adapter %s' % sys.argv[3])

    # ---- plan: every I8 `*.weight` with a `*.weight_scale` sibling -> F16
    plan = []          # (name, dtype, shape, kind)
    quantised = {}
    for name in src.header:
        ti = src.header[name]
        if ti['dtype'] == 'I8' and name.endswith('.weight'):
            stem = name[:-len('.weight')]
            if (stem + '.weight_scale') in src.header:
                rows, cols = ti['shape']
                quantised[name] = (rows, cols)
                plan.append((name, 'F16', [rows, cols], 'quant'))
                continue
        plan.append((name, ti['dtype'], ti['shape'], 'copy'))

    header, off = {}, 0
    for name, dt, shape, kind in plan:
        nb = int(np.prod(shape)) * DT_BYTES[dt]
        header[name] = {'dtype': dt, 'shape': list(shape), 'data_offsets': [off, off + nb]}
        off += nb

    hdr = dict(header)
    if src.meta:
        hdr['__metadata__'] = src.meta
    hjson = json.dumps(hdr, separators=(',', ':')).encode()
    hjson += b' ' * ((8 - len(hjson) % 8) % 8)

    tmp = out_path + '.tmp'
    written = 0
    with open(tmp, 'wb') as f:
        f.write(struct.pack('<Q', len(hjson)))
        f.write(hjson)
        for i, (name, dt, shape, kind) in enumerate(plan):
            if kind == 'quant':
                rows, cols = quantised[name]
                w = dequant(src, name, rows, cols)        # verified path
                if ad is not None and name.startswith('blocks.'):
                    bi = int(name.split('.')[1])
                    kind2 = 'attn.out_proj' if '.attn.out_proj.' in name else ('mlp.fc1' if '.fc1.' in name else 'mlp.fc2')
                    plain, dwd = LORA_TARGETS[kind2]
                    sk = adapter_key(ad, [plain % bi, dwd % bi])
                    if sk:
                        a = ad.f32(sk + '.lora_A.weight'); b = ad.f32(sk + '.lora_B.weight')
                        if a.shape == (64, cols) and b.shape == (rows, 64):
                            w += b @ a
                elif ad is not None:
                    sk = adapter_key(ad, ['transformer_blocks.%d.attn.to_out.0' % 0])
                    _ = sk
                data = w.astype(np.float16).tobytes()
                if i % 40 == 0:
                    print('  [%d/%d] %-46s rms %.6f' % (i, len(plan), name, float(np.sqrt((w.astype(np.float64) ** 2).mean()))), flush=True)
                del w
            else:
                data = src.raw(name)
            f.write(data)
            written += len(data)
            if written % (4 << 30) < len(data):
                print('  ... %.1f / %.1f GB' % (written / 2**30, off / 2**30), flush=True)
    os.replace(tmp, out_path)
    print('wrote %s (%.2f GB, %d tensors, %d dequantised)' %
          (out_path, os.path.getsize(out_path) / 2**30, len(header), len(quantised)))
    src.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
