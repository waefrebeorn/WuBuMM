#!/usr/bin/env python3
"""pack_i4.py - rewrite an H3 I8 safetensors as W4 (int4) for wubumm_vk_gemm_cmat_i4raw.

Source layout (verified against C:/HOT/models/h3/minimax_h3_pi2step_i8.safetensors):
    200 tensors, dtype I8, shape [N, K]          <- weights, one per linear
    matching "<name>.weight_scale", F32 [N,1]    <- one scale per OUTPUT ROW (N)

Output layout (what shaders/gemm_coopmat_i4raw.comp reads):
    same tensor names; I8 [N,K] -> U8 [N, K/2]   <- nibbles, LOW nibble = even column
    "<name>.weight_scale" F32 [N,1]              <- per-row scale, recomputed for int4

Quantisation per row:  s4 = amax/7 ;  q4 = clamp(round(w/s4), -8, 7) ;  w' = q4*s4
Signed 4-bit two's complement; the shader sign-extends (`n - (n>=8 ? 16 : 0)`), so NO /16
scale mangling is applied here and none may be added later.

usage:
    python tools/pack_i4.py --src <in.safetensors> --dst <out.safetensors> [--only SUBSTR]
    python tools/pack_i4.py --verify <out.safetensors> --against <in.safetensors>
"""
import argparse, json, os, struct, sys
import numpy as np

def read_header(p):
    with open(p, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n

def read_tensor(f, data_start, hdr, name):
    e = hdr[name]
    a, b = e['data_offsets']
    f.seek(data_start + a)
    buf = f.read(b - a)
    dt = {'I8': np.int8, 'U8': np.uint8, 'F32': np.float32, 'F16': np.float16,
          'BF16': None}[e['dtype']]
    if dt is None:
        raw = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
        return raw.view(np.float32).reshape(e['shape'])
    return np.frombuffer(buf, dtype=dt).reshape(e['shape'])

def quant_rows(W, S, G=0):
    """W [N,K] int8 (raw int8 weights), S [N] f32 (per-row dequant scale)
    -> packed bytes [N,K/2] uint8, S4 [N,NG] float32 (NG = K/G, or 1 when G == 0).

    G == 0  -> one scale per output row (cos 0.976-0.987 on real H3 tensors)
    G == 64 -> one scale per 64 k-elements (cos 0.9934-0.9998); 12.5% scale overhead.
    Grouping is done on the DEQUANTISED weights, which is what the kernel reconstructs.
    """
    N, K = W.shape
    if K % 2:
        raise SystemExit(f"K must be even, got {K}")
    Wf = W.astype(np.float32) * S.reshape(N, 1).astype(np.float32)
    if G:
        if G % 32 or K % G:
            raise SystemExit(f"G={G} must divide K={K} and be a multiple of 32")
        NG = K // G
        Wg = Wf.reshape(N, NG, G)
        amax = np.abs(Wg).max(axis=2)                        # [N,NG]
        s4 = np.where(amax > 0, amax / 7.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(Wg / s4[:, :, None]), -8, 7).astype(np.int8).reshape(N, K)
        S4 = s4
    else:
        amax = np.abs(Wf).max(axis=1)
        s4 = np.where(amax > 0, amax / 7.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(Wf / s4.reshape(N, 1)), -8, 7).astype(np.int8)
        S4 = s4.reshape(N, 1)
    # LOW nibble = even column
    lo = (q[:, 0::2].astype(np.int16) & 0xF).astype(np.uint8)
    hi = (q[:, 1::2].astype(np.int16) & 0xF).astype(np.uint8)
    packed = lo | (hi << 4)
    return packed.astype(np.uint8), S4

def unpack_verify(packed, S4):
    """Exact inverse of the shader's read path -> float32 weights [N,K]."""
    N, KH = packed.shape
    K = KH * 2
    lo = (packed & 0xF).astype(np.int16)
    hi = ((packed >> 4) & 0xF).astype(np.int16)
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = np.where(hi >= 8, hi - 16, hi)
    q = np.empty((N, K), dtype=np.int16)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    s = S4.reshape(N, -1) if S4.ndim != 2 else S4
    NG = s.shape[1]
    return (q.astype(np.float32).reshape(N, NG, K // NG) * s[:, :, None]).reshape(N, K)

def do_pack(args):
    hdr, dstart = read_header(args.src)
    names = [k for k in hdr if k != '__metadata__']
    i8 = sorted(k for k in names if hdr[k]['dtype'] == 'I8')
    if args.only:
        i8 = [k for k in i8 if args.only in k]
    if not i8:
        raise SystemExit("no I8 tensors matched")

    out = {}
    meta = dict(hdr.get('__metadata__') or {})
    meta['wubumm_wbits'] = '4'
    meta['wubumm_group'] = str(args.group)
    meta['wubumm_pack'] = 'low-nibble-even-col,twos-complement'

    stats = []
    with open(args.src, 'rb') as f:
        # pass 1: pack the selected I8 tensors, copy everything else verbatim
        for name in names:
            e = hdr[name]
            if name in i8:
                W = read_tensor(f, dstart, hdr, name)
                sc_name = name + '_scale'
                if sc_name not in hdr:
                    cand = [c for c in names if c.startswith(name) and c.endswith('_scale')]
                    if not cand:
                        print(f"  SKIP {name}: no scale tensor"); continue
                    sc_name = cand[0]
                S = read_tensor(f, dstart, hdr, sc_name).reshape(-1)
                if S.shape[0] != W.shape[0]:
                    print(f"  SKIP {name}: scale {S.shape} vs rows {W.shape[0]}"); continue
                packed, s4 = quant_rows(W, S.astype(np.float32), args.group)
                rel = np.abs(unpack_verify(packed, s4) - (W.astype(np.float32) * S.reshape(-1,1))).max()
                stats.append((name, W.shape, rel))
                out[name] = {'dtype': 'U8', 'shape': list(packed.shape), 'buf': packed.tobytes()}
                out[sc_name] = {'dtype': 'F32', 'shape': list(s4.shape), 'buf': s4.tobytes()}
            elif name.endswith('_scale') and any(n + '_scale' == name for n in i8):
                continue                      # replaced together with its weight
            else:
                if name in out:
                    continue
                e2 = hdr[name]
                a, b = e2['data_offsets']
                f.seek(dstart + a)
                out[name] = {'dtype': e2['dtype'], 'shape': e2['shape'], 'buf': f.read(b - a)}
                if name in i8:
                    continue

    # write
    off = 0
    h = {'__metadata__': meta}
    order = list(out.keys())
    for name in order:
        b = len(out[name]['buf'])
        h[name] = {'dtype': out[name]['dtype'], 'shape': out[name]['shape'],
                   'data_offsets': [off, off + b]}
        off += b
    hb = json.dumps(h, separators=(',', ':')).encode()
    hb += b' ' * ((8 - len(hb) % 8) % 8)
    with open(args.dst, 'wb') as f:
        f.write(struct.pack('<Q', len(hb)))
        f.write(hb)
        for name in order:
            f.write(out[name]['buf'])

    src_sz = os.path.getsize(args.src) / 1e9
    dst_sz = os.path.getsize(args.dst) / 1e9
    print(f"packed {len(stats)} tensors -> {args.dst}")
    print(f"  {src_sz:.2f} GB -> {dst_sz:.2f} GB  ({100*dst_sz/src_sz:.1f}%)")
    worst = max(stats, key=lambda t: t[2]) if stats else None
    if worst:
        print(f"  worst requant error: {worst[2]:.6g} on {worst[0]} {worst[1]}")
    i8b = sum(hdr[k]['data_offsets'][1] - hdr[k]['data_offsets'][0] for k in i8)
    print(f"  weight bytes: {i8b/1e9:.2f} GB -> {i8b/2/1e9:.2f} GB")

def do_verify(args):
    oh, od = read_header(args.verify)
    sh, sd = read_header(args.against)
    names = [k for k in sh if k != '__metadata__' and sh[k]['dtype'] == 'I8']
    print(f"verifying {len(names)} tensors: {args.verify} vs {args.against}")
    worst = (None, 0.0, 0.0)
    with open(args.verify, 'rb') as fo, open(args.against, 'rb') as fs:
        for name in names:
            if name not in oh:
                print(f"  MISSING in packed: {name}"); continue
            packed = read_tensor(fo, od, oh, name)
            s4 = read_tensor(fo, od, oh, name + '_scale')
            s4 = s4.reshape(s4.shape[0], -1) if s4.ndim >= 1 else s4
            W = read_tensor(fs, sd, sh, name)
            S = read_tensor(fs, sd, sh, name + '_scale').reshape(-1)
            ref = W.astype(np.float32) * S.reshape(-1, 1)
            got = unpack_verify(packed, s4)
            d = np.abs(got - ref)
            rel = d.max() / max(1e-9, np.abs(ref).max())
            cos = float((got.ravel().astype(np.float64) @ ref.ravel().astype(np.float64)) /
                        (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-30))
            if rel > worst[1]:
                worst = (name, rel, cos)
            print(f"  {name:48s} rel={rel:.3e} cos={cos:.7f}")
    if worst[0]:
        print(f"WORST: {worst[0]} rel={worst[1]:.3e} cos={worst[2]:.7f}")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src'); ap.add_argument('--dst'); ap.add_argument('--only')
    ap.add_argument('--group', type=int, default=64, help='k-elements per scale group; 0 = per-row')
    ap.add_argument('--verify'); ap.add_argument('--against')
    a = ap.parse_args()
    if a.verify:
        do_verify(a)
    else:
        if not a.src or not a.dst:
            raise SystemExit("need --src and --dst")
        do_pack(a)
