"""h3_encode_text.py — encode a prompt with H3's real Qwen3-VL text encoder.

The shipped H3 encoder (`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`) is a
Qwen3-VL-32B finetune truncated to 50 layers, with `model.norm.weight` ABSENT:
H3 consumes the **UNNORMALIZED** hidden state after layer 49 (vllm.cpp H3 spec,
`encoder.py` gates: truncation + unnormalized output + DeepStack).

Quant formats (verified by tools/h3_enc_probe2.py, all rms in the expected band):
  * linears: U8 [N, K/2] E2M1 nibbles + F8_E4M3 [N, K/16] + F32 per-tensor scale
  * embed_tokens: I8 [V, H] + F32 per-row scale

Usage:
  h3_encode_text.py "<prompt>" [out.bin] [--raw] [--max-tokens N]
Writes <out>.bin (f32 [T, 5120]) and <out>_meta.txt ("shape=Tx5120").
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np
import torch

CK = 'C:/AI_NVMe/pi3/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors'
TOK = 'reference/qwen3vl_tok/tokenizer.json'
H = 5120
NH, NKV, HD = 64, 8, 128
INTER = 25600
EPS = 1e-6
THETA = 5_000_000.0
FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)


class Reader:
    def __init__(self, path):
        self.f = open(path, 'rb')
        n = struct.unpack('<Q', self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.base = 8 + n
        self.hdr.pop('__metadata__', None)

    def raw(self, name):
        a, b = self.hdr[name]['data_offsets']
        self.f.seek(self.base + a)
        return self.f.read(b - a)

    def tensor(self, name, np_dtype=None):
        info = self.hdr[name]
        shp = tuple(info['shape']) if info['shape'] else ()
        dt = np_dtype or {'F32': np.float32, 'F16': np.float16, 'I8': np.int8,
                          'U8': np.uint8, 'BF16': np.uint16}[info['dtype']]
        return np.frombuffer(self.raw(name), dtype=dt).reshape(shp)

    def fp8(self, name):
        info = self.hdr[name]
        u = torch.frombuffer(bytearray(self.raw(name)), dtype=torch.uint8)
        return u.view(torch.float8_e4m3fn).float().reshape(tuple(info['shape']))

    def f32(self, name):
        """Any dtype -> float32 numpy, with the BF16/F16 conversions done right."""
        info = self.hdr[name]
        shp = tuple(info['shape']) if info['shape'] else ()
        dt = info['dtype']
        if dt == 'F32':
            return np.frombuffer(self.raw(name), dtype=np.float32).reshape(shp).copy()
        if dt == 'F16':
            return np.frombuffer(self.raw(name), dtype=np.float16).reshape(shp).astype(np.float32)
        if dt == 'BF16':
            u = np.frombuffer(self.raw(name), dtype=np.uint16).reshape(shp).astype(np.uint32)
            return (u << 16).view(np.float32).copy()
        raise SystemExit('f32(): unsupported dtype %s for %s' % (dt, name))


def _from_blocked(bm, num_rows, num_cols):
    """Reverse cuBLAS's swizzled tiled layout for NVFP4 block scales.

    Ported 1:1 from comfy_kitchen/float_utils.py:329. Scales on disk are laid out as
    (ceil(num_rows/128), ceil(num_cols/4)) tiles of 128x4, interleaved in groups of 32 -- applying them
    directly with repeat_interleave produces a matrix that is correct for the first tile and wrong
    afterwards. Verified: cos 1.000000000, 100 % element match against comfy's own q_proj weight.
    """
    nrb = -(-num_rows // 128)
    ncb = -(-num_cols // 4)
    bm = bm.reshape(-1, 32, 16)
    bm = bm.reshape(-1, 32, 4, 4).permute(0, 2, 1, 3)   # NOT transpose(0, 2): that swaps two axes only
    bm = bm.reshape(nrb, ncb, 4, 32, 4)
    bm = bm.reshape(nrb, ncb, 128, 4)
    # numpy's transpose(0, 2, 1, 3) is torch's **permute**, not torch's transpose(0, 2) which only
    # swaps two axes. Using transpose(0, 2) here left the scales scrambled and kept q_proj at 0.9118.
    bm = bm.permute(0, 2, 1, 3)
    return bm.reshape(nrb * 128, ncb * 4)[:num_rows, :num_cols]


def dequant_linear(r, base, dev, dtype):
    q = torch.frombuffer(bytearray(r.raw(base + '.weight')), dtype=torch.uint8)
    shp = r.hdr[base + '.weight']['shape']
    q = q.reshape(shp[0], shp[1])
    # MEASURED: the high nibble is the FIRST element of each pair, not the second. With lo-first the
    # q_proj output had cos 0.0287 against the reference; with hi-first it is 0.9196 on the same
    # input. Swapping changes every weight column in pairs, which is why the old order produced the
    # right magnitude and a zero cosine.
    lo = FP4[(q & 0x0F).long()]
    hi = FP4[(q >> 4).long()]
    n, k2 = q.shape
    k = k2 * 2
    w = torch.empty((n, k), dtype=torch.float32)
    w[:, 0::2] = hi
    w[:, 1::2] = lo
    sc = r.fp8(base + '.weight_scale')
    # MEASURED, and the last of the four dequant bugs: the block scales are NOT stored row-major. They
    # are in cuBLAS's swizzled tiled layout -- (ceil(N/128), ceil((K/16)/4)) tiles of 128x4 -- and must
    # be unswizzled by comfy_kitchen's from_blocked() before they can be applied with repeat_interleave.
    # Without the unswizzle the dequant is right for the first 64 columns of row 0 and wrong afterwards,
    # which is what kept cos pinned at 0.92 while every aggregate statistic looked correct. With it:
    # cos 1.000000000 against the reference and 100 % element match (max diff 1.19e-07).
    sc = _from_blocked(sc, n, k // 16)
    w *= sc.repeat_interleave(16, dim=1)[:, :k]
    if base + '.weight_scale_2' in r.hdr:
        w *= float(r.tensor(base + '.weight_scale_2').reshape(-1)[0])
    return w.to(dev, dtype)


def rmsnorm(x, w, eps=EPS):
    xf = x.float()
    n = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return n.to(x.dtype) * w


def rope_tables(T, dev, dtype):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float32, device=dev) / HD))
    pos = torch.arange(T, dtype=torch.float32, device=dev)
    ang = torch.outer(pos, inv)                      # [T, HD/2]
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1).to(dtype)
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1).to(dtype)
    return cos, sin


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def encode_batch(prompts, outs, dev, dtype, label=""):
    """Encode N prompts in ONE pass over the checkpoint.

    The cost of a prompt is not the transformer, it is streaming the 40 GB checkpoint through
    the reader once per prompt (~130 s measured). Inverting the loops -- weights fetched once
    per layer, applied to every prompt -- makes 12 prompts cost about what 1 costs. The
    per-prompt arithmetic is identical to the single-prompt path, so the outputs must be
    bit-identical; gate any change to this function against `main()`'s single-prompt output.

    Debug dumps (build/our_te_*.bin) are deliberately not written here: they are per-prompt
    artefacts of the differential hunt, and overwriting them from a batch would be a lie.
    """
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK)
    ids = [tk.encode(p).ids[:2048] for p in prompts]
    Ts = [len(i) for i in ids]
    print('%s prompt tokens: %s' % (label, Ts), flush=True)

    r = Reader(CK)
    emb_q = torch.from_numpy(r.tensor('model.embed_tokens.weight', np.int8).copy()).float()
    emb_s = torch.from_numpy(r.tensor('model.embed_tokens.weight_scale').copy()).float().reshape(-1, 1)
    hs, ropes = [], []
    for i, _ids in enumerate(ids):
        idx = torch.tensor(_ids, dtype=torch.long)
        hs.append((emb_q[idx] * emb_s[idx]).to(dev, dtype))
        ropes.append(rope_tables(Ts[i], dev, dtype))
    del emb_q, emb_s
    t0 = time.time()

    scale = HD ** -0.5
    for L in range(50):
        pre = 'model.layers.%d.' % L
        w_in = torch.from_numpy(r.f32(pre + 'input_layernorm.weight')).to(dev, dtype)
        w_pa = torch.from_numpy(r.f32(pre + 'post_attention_layernorm.weight')).to(dev, dtype)
        w_qn = torch.from_numpy(r.f32(pre + 'self_attn.q_norm.weight')).to(dev, dtype)
        w_kn = torch.from_numpy(r.f32(pre + 'self_attn.k_norm.weight')).to(dev, dtype)
        Wq = dequant_linear(r, pre + 'self_attn.q_proj', dev, dtype)
        Wk = dequant_linear(r, pre + 'self_attn.k_proj', dev, dtype)
        Wv = dequant_linear(r, pre + 'self_attn.v_proj', dev, dtype)
        Wo = dequant_linear(r, pre + 'self_attn.o_proj', dev, dtype)
        Wg = dequant_linear(r, pre + 'mlp.gate_proj', dev, dtype)
        Wu = dequant_linear(r, pre + 'mlp.up_proj', dev, dtype)
        Wd = dequant_linear(r, pre + 'mlp.down_proj', dev, dtype)
        pqs_o = torch.from_numpy(r.f32(pre + 'self_attn.o_proj.pre_quant_scale')).to(dev, dtype)
        pqs_d = torch.from_numpy(r.f32(pre + 'mlp.down_proj.pre_quant_scale')).to(dev, dtype)

        for i in range(len(hs)):
            h = hs[i]
            Tp = Ts[i]
            cos, sin = ropes[i]
            x = rmsnorm(h, w_in)
            q = (x @ Wq.T).view(Tp, NH, HD)
            k = (x @ Wk.T).view(Tp, NKV, HD)
            v = (x @ Wv.T).view(Tp, NKV, HD)
            qn = rmsnorm(q, w_qn)
            kn = rmsnorm(k, w_kn)
            q = qn * cos[:, None, :] + rotate_half(qn) * sin[:, None, :]
            k = kn * cos[:, None, :] + rotate_half(kn) * sin[:, None, :]
            k = k.repeat_interleave(NH // NKV, dim=1)
            vt = v.repeat_interleave(NH // NKV, dim=1)
            scores = torch.einsum('thd,shd->hts', q, k) * scale
            _cm = torch.triu(torch.ones(Tp, Tp, dtype=torch.bool, device=scores.device), 1)
            scores = scores.masked_fill(_cm[None], float('-inf'))
            att = torch.softmax(scores.float(), dim=-1).to(dtype)
            o = torch.einsum('hts,shd->thd', att, vt).reshape(Tp, NH * HD)
            h = h + ((o * pqs_o) @ Wo.T)
            x = rmsnorm(h, w_pa)
            h = h + (((torch.nn.functional.silu(x @ Wg.T)) * (x @ Wu.T)) * pqs_d) @ Wd.T
            hs[i] = h
        del Wq, Wk, Wv, Wo, Wg, Wu, Wd, w_in, w_pa, w_qn, w_kn
        if L < 3 or L % 10 == 9 or L == 49:
            print('layer %2d done  rms %s  (%.0fs)'
                  % (L, ' '.join('%.3f' % float(x.float().pow(2).mean().sqrt()) for x in hs),
                     time.time() - t0), flush=True)

    for i, out_path in enumerate(outs):
        out = hs[i].float().cpu().numpy()
        os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
        out.astype(np.float32).tofile(out_path)
        with open(out_path.replace('.bin', '_meta.txt'), 'w') as f:
            f.write('shape=%dx%d\ndtype=float32\n' % (out.shape[0], out.shape[1]))
        print('wrote %s  (rms %.4f, %d tokens)' % (out_path, float(np.sqrt((out ** 2).mean())), out.shape[0]))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('prompt', nargs='?', default=None)
    ap.add_argument('out', nargs='?', default='build/text_embeds_raw.bin')
    ap.add_argument('--raw', action='store_true', help='no chat template')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--batch', default=None,
                    help='JSON list of prompts: encode all of them in one checkpoint pass')
    ap.add_argument('--out-dir', default=None, help='with --batch: one <i>.bin per prompt')
    ap.add_argument('--prompt-file', default=None,
                    help='read the prompt from this UTF-8 file instead of argv -- a structured H3 '
                         'prompt is three fields separated by newlines, and cmd.exe in a system() '
                         'call breaks on those, so the file is the only safe transport')
    ap.add_argument('--out', dest='out_opt', default=None, help='output .bin (same as the 2nd positional)')
    args = ap.parse_args()
    if args.prompt_file:
        with open(args.prompt_file, encoding='utf-8') as pf:
            args.prompt = pf.read()
        if args.prompt.endswith('\n'):
            args.prompt = args.prompt[:-1]
        print('prompt read from %s (%d chars)' % (args.prompt_file, len(args.prompt)), flush=True)
    if args.out_opt:
        args.out = args.out_opt
    # MEASURED against ComfyUI's MiniMaxH3TEModel_: H3 applies NO chat template -- the prompt is
    # tokenized raw (10 tokens for "a lone guitarist on a rooftop at sunset, cinematic", matching the
    # stock Qwen tokenizer id for id, while the template wrapped 19 extra tokens around it). That
    # wrap, not the transformer, is why our conditioning was uncorrelated at cos 0.0009.
    args.raw = True

    dev = torch.device('cpu' if args.cpu else 'cuda')
    dtype = torch.bfloat16 if dev.type == 'cuda' else torch.float32

    if args.batch:
        import json as _json
        prompts = _json.load(open(args.batch, encoding='utf-8'))
        out_dir = args.out_dir or 'build/te_batch'
        outs = [os.path.join(out_dir, '%02d.bin' % i) for i in range(len(prompts))]
        return encode_batch(prompts, outs, dev, dtype, label='batch')
    if not args.prompt:
        ap.error('prompt is required unless --batch is given')

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK)
    if args.raw:
        text = args.prompt
    else:
        text = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                "<|im_start|>user\n" + args.prompt + "<|im_end|>\n<|im_start|>assistant\n")
    ids = tk.encode(text).ids
    print('prompt tokens: %d' % len(ids))
    if len(ids) > 2048:
        ids = ids[:2048]
    T = len(ids)
    t0 = time.time()

    r = Reader(CK)
    emb_q = torch.from_numpy(r.tensor('model.embed_tokens.weight', np.int8).copy()).float()
    emb_s = torch.from_numpy(r.tensor('model.embed_tokens.weight_scale').copy()).float().reshape(-1, 1)
    idx = torch.tensor(ids, dtype=torch.long)
    h = (emb_q[idx] * emb_s[idx]).to(dev, dtype)          # [T, H]
    del emb_q, emb_s
    print('embedding ready, rms %.4f (%.1fs)' % (float(h.float().pow(2).mean().sqrt()), time.time() - t0))

    cos, sin = rope_tables(T, dev, dtype)

    for L in range(50):
        pre = 'model.layers.%d.' % L
        w_in = torch.from_numpy(r.f32(pre + 'input_layernorm.weight')).to(dev, dtype)
        w_pa = torch.from_numpy(r.f32(pre + 'post_attention_layernorm.weight')).to(dev, dtype)
        w_qn = torch.from_numpy(r.f32(pre + 'self_attn.q_norm.weight')).to(dev, dtype)
        w_kn = torch.from_numpy(r.f32(pre + 'self_attn.k_norm.weight')).to(dev, dtype)
        Wq = dequant_linear(r, pre + 'self_attn.q_proj', dev, dtype)
        Wk = dequant_linear(r, pre + 'self_attn.k_proj', dev, dtype)
        Wv = dequant_linear(r, pre + 'self_attn.v_proj', dev, dtype)
        Wo = dequant_linear(r, pre + 'self_attn.o_proj', dev, dtype)
        Wg = dequant_linear(r, pre + 'mlp.gate_proj', dev, dtype)
        Wu = dequant_linear(r, pre + 'mlp.up_proj', dev, dtype)
        Wd = dequant_linear(r, pre + 'mlp.down_proj', dev, dtype)
        # AWQ "smooth quant" pre-scales: these are applied to the INPUT of o_proj and down_proj
        # before the matmul (100 tensors in the checkpoint = 2 per layer x 50). Without them the
        # attention and MLP terms come out 6x and 10x too small, which is exactly what we measured.
        pqs_o = torch.from_numpy(r.f32(pre + 'self_attn.o_proj.pre_quant_scale')).to(dev, dtype)
        pqs_d = torch.from_numpy(r.f32(pre + 'mlp.down_proj.pre_quant_scale')).to(dev, dtype)

        x = rmsnorm(h, w_in)
        if L == 0:
            print('  [L0] input_layernorm rms %.5f' % float(x.float().pow(2).mean().sqrt()), flush=True)
            import numpy as _n
            _n.asarray(x.float().detach().cpu().numpy(), dtype=_n.float32).tofile('build/our_te_ln.bin')
        q = (x @ Wq.T).view(T, NH, HD)
        k = (x @ Wk.T).view(T, NKV, HD)
        v = (x @ Wv.T).view(T, NKV, HD)
        qn = rmsnorm(q, w_qn)
        kn = rmsnorm(k, w_kn)
        if L == 0:
            import numpy as _np
            _np.asarray(q.float().detach().cpu().numpy(), dtype=_np.float32).tofile('build/our_te_q_proj.bin')
            _np.asarray(v.float().detach().cpu().numpy(), dtype=_np.float32).tofile('build/our_te_v_proj.bin')
            _np.asarray(qn.float().detach().cpu().numpy(), dtype=_np.float32).tofile('build/our_te_qn.bin')
            _np.asarray(kn.float().detach().cpu().numpy(), dtype=_np.float32).tofile('build/our_te_kn.bin')
            print('  [L0] q_norm rms %.5f  k_norm rms %.5f  v rms %.5f'
                  % (float(qn.float().pow(2).mean().sqrt()),
                     float(kn.float().pow(2).mean().sqrt()),
                     float(v.float().pow(2).mean().sqrt())), flush=True)
        q = qn * cos[:, None, :] + rotate_half(qn) * sin[:, None, :]
        k = kn * cos[:, None, :] + rotate_half(kn) * sin[:, None, :]
        k = k.repeat_interleave(NH // NKV, dim=1)
        vt = v.repeat_interleave(NH // NKV, dim=1)
        scores = torch.einsum('thd,shd->hts', q, k) * (HD ** -0.5)
        # The reference text encoder is CAUSAL. Computing this bidirectional gives block-0 attention at
        # cos 0.9666 against the reference's o_proj; adding the causal mask gives cos 0.999997573 with
        # rms 0.128652 vs 0.128671. Measured, not assumed.
        _cm = torch.triu(torch.ones(T, T, dtype=torch.bool, device=scores.device), 1)
        scores = scores.masked_fill(_cm[None], float('-inf'))
        att = torch.softmax(scores.float(), dim=-1).to(dtype)
        o = torch.einsum('hts,shd->thd', att, vt).reshape(T, NH * HD)
        _attn_term = (o * pqs_o) @ Wo.T
        if L == 0:
            import numpy as _n2
            _n2.asarray(_attn_term.float().detach().cpu().numpy(), dtype=_n2.float32).tofile('build/our_te_attn_term.bin')
            _n2.asarray(o.float().detach().cpu().numpy(), dtype=_n2.float32).tofile('build/our_te_attn_o.bin')
        if L == 0: print('  [L0] attn_term rms %.5f  (o rms %.5f)'
                         % (float(_attn_term.float().pow(2).mean().sqrt()),
                            float(o.float().pow(2).mean().sqrt())), flush=True)
        h = h + _attn_term

        x = rmsnorm(h, w_pa)
        if L == 0: print('  [L0] post_attention_layernorm rms %.5f  after_attn_residual rms %.5f'
                         % (float(x.float().pow(2).mean().sqrt()),
                            float(h.float().pow(2).mean().sqrt())), flush=True)
        _mlp_term = (((torch.nn.functional.silu(x @ Wg.T)) * (x @ Wu.T)) * pqs_d) @ Wd.T
        if L == 0: print('  [L0] mlp_term rms %.5f'
                         % float(_mlp_term.float().pow(2).mean().sqrt()), flush=True)
        h = h + _mlp_term

        if L < 8 or L % 10 == 9 or L == 49:
            print('layer %2d done  hidden rms %.4f  (%.0fs)' %
                  (L, float(h.float().pow(2).mean().sqrt()), time.time() - t0), flush=True)
        del Wq, Wk, Wv, Wo, Wg, Wu, Wd, w_in, w_pa, w_qn, w_kn

    out = h.float().cpu().numpy()
    print('output %s rms %.4f  mean %.4f  (UNNORMALIZED, no final norm)' %
          (out.shape, float(np.sqrt((out ** 2).mean())), float(out.mean())))
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    out.astype(np.float32).tofile(args.out)
    with open(args.out.replace('.bin', '_meta.txt'), 'w') as f:
        f.write('shape=%dx%d\n' % (out.shape[0], out.shape[1]))
        f.write('dtype=float32\n')
    print('wrote %s + meta' % args.out)


if __name__ == '__main__':
    main()
