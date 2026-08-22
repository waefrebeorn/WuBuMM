"""Stage-level reference for layers 0 and 1 at H=4096, real Music3 weights.
Dumps the SAME intermediates as forward()'s dbg_dump:
  ln1, attn, postattn, ln2, gate, down, out
for layer L (L in {0,1}). C harness sets g_dbg_layer=L and matches.
Run: python ref_stage.py 0   and   python ref_stage.py 1
"""
import sys, json, numpy as np, torch
from safetensors.torch import safe_open
P="D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model"
idx=json.load(open(P+"/model.safetensors.index.json"))
_cache={}
def L(name):
    sh=P+"/"+idx["weight_map"][name]
    h=_cache.get(sh)
    if h is None: h=safe_open(sh,"pt","cpu"); _cache[sh]=h
    return h.get_tensor(name).float().numpy()
H,QH,KVH,HD,FFN=4096,32,8,128,12288
ROPE=1_000_000.0
emb=L("model.embed_tokens.weight")
tok=151644
x=emb[tok].astype(np.float32).copy()

def rmsnorm(x,w,eps=1e-6):
    return (x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps))*w
def rope(v,pos):
    n=v.shape[0]; half=HD//2
    freqs=1.0/(ROPE**(np.arange(half,dtype=np.float32)*2.0/HD))
    ang=pos*freqs; c=np.cos(ang); s=np.sin(ang)
    o=np.empty_like(v); o[:,:half]=v[:,:half]*c-v[:,half:]*s; o[:,half:]=v[:,half:]*c+v[:,:half]*s
    return o
def silu(v): return v/(1+np.exp(-v))
def dump(stage,v):
    if v.ndim>1: v=v.reshape(-1)
    print(f"  [L{LAY}] {stage:9s} n={v.shape[0]} rms={float(np.sqrt(np.mean(v*v))):.5f} first3=[{v[0]:.5f},{v[1]:.5f},{v[2]:.5f}]")

LAY=int(sys.argv[1])
p=f"model.layers.{LAY}."
Wq=L(p+"self_attn.q_proj.weight"); Wk=L(p+"self_attn.k_proj.weight"); Wv=L(p+"self_attn.v_proj.weight")
Wo=L(p+"self_attn.o_proj.weight"); W1=L(p+"mlp.gate_proj.weight"); W3=L(p+"mlp.up_proj.weight")
W2=L(p+"mlp.down_proj.weight"); n1=L(p+"input_layernorm.weight"); n2=L(p+"post_attention_layernorm.weight")
qn=L(p+"self_attn.q_norm.weight"); kn=L(p+"self_attn.k_norm.weight")
g=QH//KVH
res=x.copy(); h=rmsnorm(x,n1)
dump("ln1",h)
q=(h@Wq.T).reshape(QH,HD); k=(h@Wk.T).reshape(KVH,HD); v=(h@Wv.T).reshape(KVH,HD)
q=rmsnorm(q,qn); k=rmsnorm(k,kn); q=rope(q,0); k=rope(k,0)
out=np.empty((QH,HD),dtype=np.float32)
for hh in range(QH):
    kvh=hh//g; sc=(k[kvh]@q[hh])/np.sqrt(HD); ww=np.exp(sc-sc.max()); ww/=ww.sum()
    out[hh]=ww@v[kvh]
attn=out.reshape(QH*HD)
dump("attn",attn)
x=res+attn; dump("postattn",x)
res=x.copy(); h=rmsnorm(x,n2); dump("ln2",h)
gate=h@W1.T; up=h@W3.T; gate=gate*silu(up)
dump("gate",gate)
x=res+gate@W2.T; dump("out",x)
