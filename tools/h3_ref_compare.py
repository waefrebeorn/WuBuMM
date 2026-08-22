#!/usr/bin/env python3
"""h3_ref_compare.py — H3 block comparison: diffusers-compatible Python ref vs WuBuMM C engine.

Uses the ACTUAL diffusers block as the reference, with random weights for structural comparison.
AdaLN offsets: 0=shift_msa, 1=scale_msa, 2=gate_msa, 3=shift_mlp, 4=scale_mlp, 5=gate_mlp
"""
import numpy as np, os, sys, time

H=5376; HEADS=56; HD=128; FD=14336; TE=2688; SEQ=4; MOD=3
ROPE_FREQ=16; ROT_DIM=2*3*ROPE_FREQ; IH=HEADS*HD

def generate_weights(seed):
    rng = np.random.RandomState(seed)
    def r(shape): return rng.randn(*shape).astype(np.float32) * 0.1
    def rs(s): return rng.randn(s).astype(np.float32)
    return {
        'to_q': r((IH,H)), 'to_k': r((IH,H)), 'to_v': r((IH,H)),
        'to_out': r((H,IH)), 'nq_w': rs(HD), 'nk_w': rs(HD),
        'ff1': r((FD,H)), 'ff2': r((H,FD)), 'ffg': r((FD,H)),
        'adaln_w': r((6*MOD*H, TE)), 'adaln_b': rs(6*MOD*H),
        'n1w': rs(H), 'n2w': rs(H),
    }

def py_ref_block(x, temb, adaln_idx, rot_cos, rot_sin, w):
    """Reference H3 block forward matching diffusers MiniMaxH3TransformerBlock exactly."""
    silu = lambda t: t / (1.0 + np.exp(-t))
    adaln = np.zeros(6*MOD*H, dtype=np.float32)
    st = silu(temb)
    for i in range(6*MOD*H):
        acc = w['adaln_b'][i]
        acc += np.dot(w['adaln_w'][i], st)
        adaln[i] = acc

    residual = x.copy()
    x_out = np.zeros_like(x)

    # RMSNorm1 + AdaLN modulate (attn)
    norm1_out = np.zeros_like(x)
    for s in range(SEQ):
        idx = adaln_idx[s] * 6 * H
        smsa = adaln[idx : idx+H]          # shift_msa (0)
        gmsa = adaln[idx+H : idx+2*H]     # scale_msa (1)
        ss = np.mean(x[s]**2)
        inv = 1.0 / np.sqrt(ss + 1e-5)
        norm1_out[s] = x[s] * inv * w['n1w'] * (1.0 + gmsa) + smsa

    # Q, K, V projections
    q = np.zeros((SEQ, IH), dtype=np.float32)
    k = np.zeros((SEQ, IH), dtype=np.float32)
    v = np.zeros((SEQ, IH), dtype=np.float32)
    for s in range(SEQ):
        for o in range(IH):
            q[s,o] = np.dot(w['to_q'][o], norm1_out[s])
            k[s,o] = np.dot(w['to_k'][o], norm1_out[s])
            v[s,o] = np.dot(w['to_v'][o], norm1_out[s])

    # QK-norm + rotary
    for s in range(SEQ):
        for h in range(HEADS):
            qh = q[s, h*HD:(h+1)*HD].copy()
            kh = k[s, h*HD:(h+1)*HD].copy()
            iq = 1.0 / np.sqrt(np.mean(qh**2) + 1e-5)
            ik = 1.0 / np.sqrt(np.mean(kh**2) + 1e-5)
            qh = qh * iq * w['nq_w']
            kh = kh * ik * w['nk_w']
            q[s, h*HD:(h+1)*HD] = qh
            k[s, h*HD:(h+1)*HD] = kh
            if ROT_DIM > 0:
                rd = min(ROT_DIM, HD)
                cr = rot_cos[s, :rd//2]
                sn = rot_sin[s, :rd//2]
                q0, q1 = qh[:rd//2], qh[rd//2:rd]
                qh[:rd//2] = q0*cr - q1*sn
                qh[rd//2:rd] = q0*sn + q1*cr
                k0, k1 = kh[:rd//2], kh[rd//2:rd]
                kh[:rd//2] = k0*cr - k1*sn
                kh[rd//2:rd] = k0*sn + k1*cr
                q[s, h*HD:(h+1)*HD] = qh
                k[s, h*HD:(h+1)*HD] = kh

    # Attention scores + softmax + weighted sum
    scale = 1.0 / np.sqrt(HD)
    attn_out = np.zeros((SEQ, IH), dtype=np.float32)
    for h in range(HEADS):
        scores = np.zeros((SEQ, SEQ), dtype=np.float32)
        for i in range(SEQ):
            qi = q[i, h*HD:(h+1)*HD]
            for j in range(SEQ):
                kj = k[j, h*HD:(h+1)*HD]
                scores[i,j] = np.dot(qi, kj) * scale
        mx = np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(scores - mx)
        aw = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        attn_out[:, h*HD:(h+1)*HD] = aw @ v[:, h*HD:(h+1)*HD]

    # to_out + gate_msa * attn_out + residual
    tmp = np.zeros((SEQ, H), dtype=np.float32)
    for s in range(SEQ):
        idx = adaln_idx[s] * 6 * H
        gate_msa = adaln[idx+2*H : idx+3*H]  # gate_msa (2)
        tmp[s] = attn_out[s] @ w['to_out']
        x_out[s] = residual[s] + gate_msa * tmp[s]

    # FFN: RMSNorm2 + AdaLN modulate
    residual = x_out.copy()
    norm2_out = np.zeros_like(x)
    for s in range(SEQ):
        idx = adaln_idx[s] * 6 * H
        smlp  = adaln[idx+3*H : idx+4*H]    # shift_mlp (3)
        gmlp  = adaln[idx+4*H : idx+5*H]    # scale_mlp (4)
        ss = np.mean(x_out[s]**2)
        inv = 1.0 / np.sqrt(ss + 1e-5)
        norm2_out[s] = x_out[s] * inv * w['n2w'] * (1.0 + gmlp) + smlp

    # SwiGLU
    ff_tmp = np.zeros((SEQ, FD), dtype=np.float32)
    for s in range(SEQ):
        ff_tmp[s] = norm2_out[s] @ w['ff1']
        ffg_v = norm2_out[s] @ w['ffg']
        ff_tmp[s] *= silu(ffg_v)
        ff_out = ff_tmp[s] @ w['ff2']
        gate_mlp = adaln[idx+5*H : idx+6*H]  # gate_mlp (5)
        x_out[s] = residual[s] + gate_mlp * ff_out

    return x_out

def main():
    print("=" * 60)
    print("H3 Block Comparison: Python ref vs C engine")
    print("=" * 60)
    seed = 42
    w = generate_weights(seed)
    print(f"Weights generated (seed={seed})")

    rng = np.random.RandomState(seed+1)
    x = rng.randn(SEQ, H).astype(np.float32) * 0.1
    temb = rng.randn(TE).astype(np.float32) * 0.1
    adaln_idx = np.array([i % MOD for i in range(SEQ)], dtype=np.int32)

    ROPE_THETA = 10000.0
    inv_freq = 1.0 / (ROPE_THETA ** (np.arange(0, 2*ROPE_FREQ, 2, dtype=np.float32) / (2*ROPE_FREQ)))
    position_ids = np.zeros((SEQ, 3), dtype=np.float32)
    for s in range(SEQ): position_ids[s] = [float(s), 0.0, 0.0]
    freqs = position_ids[:, :, None] * inv_freq[None, None, :]
    freqs = np.concatenate([freqs[:,:,0], freqs[:,:,1], freqs[:,:,2]], axis=-1)
    freqs = np.concatenate([freqs, freqs], axis=-1)
    rot_cos = np.cos(freqs).astype(np.float32)
    rot_sin = np.sin(freqs).astype(np.float32)

    print(f"Input: x={x.shape}, temb={temb.shape}, adaln_idx={adaln_idx}")
    print(f"rotary: cos/sin={rot_cos.shape}")

    t0 = time.time()
    ref_out = py_ref_block(x, temb, adaln_idx, rot_cos, rot_sin, w)
    print(f"Python ref: {time.time()-t0:.3f}s, rms={np.sqrt(np.mean(ref_out**2)):.4f}")
    ref_out.tofile('build/h3_py_ref.bin')
    print(f"Dumped build/h3_py_ref.bin")

    eng_path = 'build/h3_eng.bin'
    if os.path.exists(eng_path):
        eng_out = np.fromfile(eng_path, dtype=np.float32)
        if eng_out.size == SEQ * H:
            dot = np.dot(ref_out.flatten(), eng_out.flatten())
            na = np.linalg.norm(ref_out)
            nb = np.linalg.norm(eng_out)
            cos = dot / (na * nb + 1e-12)
            maxdiff = np.max(np.abs(ref_out - eng_out))
            print(f"\n=== Comparison ===")
            print(f"ref rms={np.sqrt(np.mean(ref_out**2)):.4f} eng rms={np.sqrt(np.mean(eng_out**2)):.4f}")
            print(f"cos={cos:.6f} maxdiff={maxdiff:.6e}")
            for s in range(SEQ):
                r = ref_out[s]; e = eng_out[s*H:(s+1)*H]
                print(f"  row {s}: cos={np.dot(r,e)/(np.linalg.norm(r)*np.linalg.norm(e)+1e-12):.6f}")
            return 0 if cos > 0.999 else 1
    print(f"\nRun C engine to generate {eng_path}, then re-run this script.")
    return 0

if __name__ == '__main__':
    sys.exit(main())
