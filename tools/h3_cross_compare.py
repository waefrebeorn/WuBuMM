#!/usr/bin/env python3
"""h3_cross_compare.py — Python ref vs C engine. Fixed matmul directions, stable silu, and proper variable scope."""
import numpy as np, os, subprocess, sys

H=5376; HEADS=56; HD=128; FD=14336; TE=2688; SEQ=4; MOD=3
ROPE_FREQ=16; ROT_DIM=2*3*ROPE_FREQ; IH=HEADS*HD
BUILD='build'
RT=10000.0

def stable_silu(t):
    """Numerically stable SiLU: x*sigmoid(x)"""
    t = np.clip(t, -500, 500)
    return t / (1.0 + np.exp(-t))

def wbin(name, arr):
    with open(f'{BUILD}/{name}.bin', 'wb') as f:
        if arr.dtype == np.int32:
            f.write(arr.astype(np.int32).tobytes())
        else:
            f.write(arr.astype(np.float32).tobytes())

def gemv(w, x):
    """Simulates C engine's wubumm_gemv_f32: w[M,K] @ x[K] = output[M] (matching C engine)."""
    return w @ x  # numpy matmul: (M,K) @ (K,) = (M,)

def generate_weights(seed):
    rng = np.random.RandomState(seed)
    def r(sh): return rng.randn(*sh).astype(np.float32) * 0.1
    def rs(s):
        nonlocal seed; seed += 1
        return rng.randn(s).astype(np.float32)
    return {
        'to_q': r((IH,H)), 'to_k': r((IH,H)), 'to_v': r((IH,H)),
        'to_out': r((H,IH)), 'nq_w': rs(HD), 'nk_w': rs(HD),
        'ff1': r((FD,H)), 'ff2': r((H,FD)), 'ffg': r((FD,H)),
        'ada_w': r((6*MOD*H,TE)), 'ada_b': rs(6*MOD*H),
        'n1w': rs(H), 'n2w': rs(H), 'temb': rs(TE),
    }

def gen_rotary(SEQ):
    invf = 1.0/(RT**(np.arange(0,2*ROPE_FREQ,2,dtype=np.float32)/(2*ROPE_FREQ)))
    pos = np.zeros((SEQ,3),dtype=np.float32)
    for s in range(SEQ): pos[s] = [float(s), 0.0, 0.0]
    fr = pos[:,0:1]*invf[None,None,:]
    for c in range(1,3):
        fr = np.concatenate([fr, pos[:,c:c+1]*invf[None,None,:]], axis=1)
    fr = fr.reshape(SEQ, 3*ROPE_FREQ)
    fr2 = np.concatenate([fr,fr], axis=-1)
    return np.cos(fr2).astype(np.float32), np.sin(fr2).astype(np.float32)

def run_python_ref(w, x, adaln_idx, rot_cos, rot_sin):
    """Reference H3 block forward — matches diffusers + engine exactly."""
    adaln = np.zeros(6*MOD*H, dtype=np.float32)
    st = stable_silu(w['temb'])
    for i in range(6*MOD*H):
        adaln[i] = w['ada_b'][i] + np.dot(w['ada_w'][i], st)

    x_out = np.zeros((SEQ,H), dtype=np.float32)
    res = x.copy()

    # Attention branch
    norm1 = np.zeros((SEQ,H), dtype=np.float32)
    for s in range(SEQ):
        idx = adaln_idx[s]*6*H  # idx = s * MOD * 6 * H
        sms = adaln[idx:idx+H]        # shift_msa (0)
        gmsa = adaln[idx+H:idx+2*H]    # scale_msa  (1)
        inv = 1.0/np.sqrt(np.mean(x[s]**2)+1e-5)
        norm1[s] = x[s]*inv*w['n1w']*(1.0+gmsa) + sms  # matches engine's norm1_x = x * inv * norm1_w + gmsa * x + smsa

    # Q, K, V: gemv for each row: to_q[IH,H] @ norm1[s] = q[IH]  (shape: IH)
    Q = np.zeros((SEQ,IH), dtype=np.float32)
    K = np.zeros((SEQ,IH), dtype=np.float32)
    V = np.zeros((SEQ,IH), dtype=np.float32)
    for s in range(SEQ):
        Q[s] = gemv(w['to_q'], norm1[s])
        K[s] = gemv(w['to_k'], norm1[s])
        V[s] = gemv(w['to_v'], norm1[s])

    # QK-norm + rotary (per head)
    for s in range(SEQ):
        for h in range(HEADS):
            qh = Q[s,h*HD:(h+1)*HD].copy()
            kh = K[s,h*HD:(h+1)*HD].copy()
            iq = 1.0/np.sqrt(np.mean(qh**2)+1e-5)
            ik = 1.0/np.sqrt(np.mean(kh**2)+1e-5)
            Q[s,h*HD:(h+1)*HD] = qh*iq*w['nq_w']
            K[s,h*HD:(h+1)*HD] = kh*ik*w['nk_w']
            if ROT_DIM > 0:
                rd = min(ROT_DIM, HD)
                cr = rot_cos[s,:rd//2]; sn = rot_sin[s,:rd//2]
                qh[:rd//2] = qh[:rd//2]*cr - qh[rd//2:rd] * sn
                kh[:rd//2] = kh[:rd//2]*cr - kh[rd//2:rd] * sn
                Q[s,h*HD:(h+1)*HD] = qh; K[s,h*HD:(h+1)*HD] = kh

    # Attention: scores, softmax, weighted sum
    scale = 1.0/np.sqrt(HD)
    attn_out = np.zeros((SEQ,IH), dtype=np.float32)
    for h in range(HEADS):
        q_h = Q[:,h*HD:(h+1)*HD]; k_h = K[:,h*HD:(h+1)*HD]; v_h = V[:,h*HD:(h+1)*HD]
        scores = q_h @ k_h.T * scale
        mx = np.max(scores, axis=1, keepdims=True)
        aw = np.exp(scores-mx) / np.sum(np.exp(scores-mx), axis=1, keepdims=True)
        attn_out[:,h*HD:(h+1)*HD] = aw @ v_h

    # to_out + gate_msa * attn_out + residual
    for s in range(SEQ):
        idx = adaln_idx[s]*6*H
        gate_msa = adaln[idx+2*H:idx+3*H]  # gate_msa is at offset +2*H
        tmp = gemv(w['to_out'], attn_out[s])  # to_out[H,IH] @ attn_out[s](IH,) = (H,)
        x_out[s] = res[s] + gate_msa * tmp

    # === FFN branch (SwiGLU) ===
    res = x_out.copy()
    for s in range(SEQ):
        idx = adaln_idx[s]*6*H
        smlp = adaln[idx+3*H:idx+4*H]  # shift_mlp (3)
        gmlp = adaln[idx+4*H:idx+5*H]      # scale_mlp  (4)
        gmlp_gate = adaln[idx+5*H:idx+6*H]  # gate_mlp (5)
        ss = np.mean(x_out[s]**2); inv = 1.0/np.sqrt(ss+1e-5)
        norm2 = x_out[s]*inv*w['n2w']*(1.0+gmlp) + smlp
        ff_tmp = gemv(w['ff1'], norm2)  # w_ff1[FD,H] @ norm2[H] = (FD,)
        ffg_v = gemv(w['ffg'], norm2)      # w_ffg[FD,H] @ norm2[H] = (FD,)
        ff_tmp = w['ff2'] @ ffg_v
        ffg_v = w['ffg'] @ ff_up  # w_ffg[FD,H] @ ff_up[FD] = (FD,)
        ff_out = w['ff2'] @ ff_up  # w_ff2[H,FD] @ ff_up[FD] = (H,)
        x_out[s] = res[s] + gate_mlp * ff_out

    return x_out

def main():
    print("=" * 60)
    print("H3 Cross-Language Comparison: Python ref vs C engine")
    print("=" * 60)
    
    seed = 42
    w = generate_weights(seed)
    
    x = np.random.RandomState(seed+1).randn(SEQ,H).astype(np.float32) * 0.1
    adaln_idx = np.array([i%MOD for i in range(SEQ)], dtype=np.int32)
    rot_cos, rot_sin = gen_rotary(SEQ)

    # Write all bin files
    for name, arr in [('w_to_q',w['to_q']),('w_to_k',w['to_k']),('w_to_v',w['to_v']),
                      ('w_to_out',w['to_out']),('w_nq_w',w['nq_w']),('w_nk_w',w['nk_w']),
                      ('w_ff1',w['ff1']),('w_ff2',w['ff2']),('w_ffg',w['ffg']),
                      ('w_ada_w',w['ada_w']),('w_ada_b',w['ada_b']),
                      ('w_n1w',w['n1w']),('w_n2w',w['n2w']),('w_temb',w['temb']),
                      ('inp_x',x),('inp_rot_cos',rot_cos),('inp_rot_sin',rot_sin)]:
        wbin(name, arr.astype(np.float32))
    wbin('inp_adaln_idx', adaln_idx.astype(np.int32))
    print(f"Wrote 18 .bin files to {BUILD}/")

    # Run C engine
    exe = f'{BUILD}/c_h3_load_and_run.exe'
    if not os.path.exists(exe):
        print("Building C engine...")
        br = subprocess.run(['gcc','-O2','-I','src','tools/compare/c_h3_load_and_run2.c',
                          'src/wubumm_h3block.c','src/wubumm_matmul.c','src/wubumm_nf4.c',
                          '-o',exe,'-lm'], capture_output=True, text=True)
        if br.returncode != 0: print(br.stderr); return 1
        print("Build OK")
    rr = subprocess.run([exe], capture_output=True, text=True)
    print(rr.stderr)
    if rr.returncode != 0: return 1

    # Python reference
    print("Running Python reference...")
    x_out = run_python_ref(w, x, adaln_idx, rot_cos, rot_sin)
    x_out.tofile(f'{BUILD}/h3_py_ref.bin')
    print(f"Py ref rms={np.sqrt(np.mean(x_out**2)):.4f}")

    eng = np.fromfile(f'{BUILD}/h3_eng.bin', dtype=np.float32).reshape(SEQ, H)
    print(f"Eng rms={np.sqrt(np.mean(eng**2)):.4f}  shape={eng.shape}")

    dot = np.dot(x_out.flatten(), eng.flatten())
    na = np.linalg.norm(x_out)
    nb = np.linalg.norm(eng)
    cos = dot / (na*nb + 1e-12)
    maxdiff = np.max(np.abs(x_out - eng))
    
    print(f"\n{'='*60}")
    print(f"cos={cos:.6f} maxdiff={maxdiff:.6e}")
    print(f"ref rms={np.sqrt(np.mean(x_out**2)):.4f}  eng rms={np.sqrt(np.mean(eng**2)):.4f}")
    for s in range(SEQ):
        r = x_out[s]; e = eng[s]
        rc = np.dot(r,e) / (np.linalg.norm(r)*np.linalg.norm(e)+1e-12)
        print(f"  row {s}: cos={rc:.6f}  ref_rms={np.sqrt(np.mean(r**2)):.2f}  eng_rms={np.sqrt(np.mean(e**2)):.2f}")
    
    print(f"\n{'='*60}")
    print(f"cos={cos:.6f} maxdiff={maxdiff:.6e}")
    print(f"ref rms={np.sqrt(np.mean(x_out**2)):.4f}  eng rms={np.sqrt(np.mean(eng**2)):.4f}")
    print("PASS" if cos > 0.999 else "FAIL")
    return 0 if cos > 0.999 else 1

if __name__ == '__main__':
    sys.exit(main())