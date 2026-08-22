"""2-layer (L0->L1) reference at H=4096, real Music3 weights.
Runs block 0 then block 1 on the SAME embedding token, dumps final hidden.
Compare vs C c_llm_prefill_1tok.exe 2 2 (only layers 0,1)."""
import sys, json, numpy as np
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
emb=L("model.embed_tokens.weight"); tok=151644
x=emb[tok].astype(np.float32).copy()
def rms(x,w,eps=1e-6): return (x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps))*w
def rope(v,pos):
    n=v.shape[0]; half=HD//2
    freqs=1.0/(ROPE**(np.arange(half,dtype=np.float32)*2.0/HD))
    ang=pos*freqs; c=np.cos(ang); s=np.sin(ang)
    o=np.empty_like(v); o[:,:half]=v[:,:half]*c-v[:,half:]*s; o[:,half:]=v[:,half:]*c+v[:,:half]*s
    return o
g=QH//KVH
for LAY in (0,1):
    p=f"model.layers.{LAY}."
    Wq=L(p+"self_attn.q_proj.weight"); Wk=L(p+"self_attn.k_proj.weight")
    Wv=L(p+"self_attn.v_proj.weight"); Wo=L(p+"self_attn.o_proj.weight")
    W1=L(p+"mlp.gate_proj.weight"); W3=L(p+"mlp.up_proj.weight"); W2=L(p+"mlp.down_proj.weight")
    n1=L(p+"input_layernorm.weight"); n2=L(p+"post_attention_layernorm.weight")
    qn=L(p+"self_attn.q_norm.weight"); kn=L(p+"self_attn.k_norm.weight")
    Kc=np.zeros((KVH,HD),dtype=np.float32); Vc=np.zeros((KVH,HD),dtype=np.float32)
    res=x.copy()
    h=rms(x,n1)
    q=(h@Wq.T).reshape(QH,HD); k=(h@Wk.T).reshape(KVH,HD); v=(h@Wv.T).reshape(KVH,HD)
    q=rms(q,qn); k=rms(k,kn); q=rope(q,0); k=rope(k,0)
    Kc[:]=k; Vc[:]=v
    out=np.empty((QH,HD),dtype=np.float32)
    for hh in range(QH):
        kvh=hh//g; out[hh]=Vc[kvh]   # single pos => attn weight 1.0
    x=res+out.reshape(QH*HD)@Wo.T
    res=x.copy(); h=rms(x,n2); gate=h@W1.T; up=h@W3.T
    x=res+(gate*(up/(1+np.exp(-up))))@W2.T
x=x.astype(np.float32)
x.tofile("build/ref_2layer.bin")
print("ref_2layer norm",float(np.linalg.norm(x)),"hidden[0]",float(x[0]))
