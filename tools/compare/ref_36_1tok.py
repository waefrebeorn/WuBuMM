"""36-layer, 1-TOKEN reference at H=4096 with REAL Music3 weights.
Loads all 36 layers via safetensors (mmap, fast), runs token 0 through all
36 blocks, dumps hidden. C harness c_llm_prefill_1tok.c does the same.
Isolates multi-layer (1..35) accumulation vs the 1.0 single-block test."""
import json, numpy as np, torch
from safetensors.torch import safe_open
P="D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model"
idx=json.load(open(P+"/model.safetensors.index.json"))
_shard_cache={}
def L(name):
    shard=P+"/"+idx["weight_map"][name]
    h=_shard_cache.get(shard)
    if h is None:
        h=safe_open(shard,"pt","cpu"); _shard_cache[shard]=h
    return h.get_tensor(name).float().numpy()

H,QH,KVH,HD,FFN=4096,32,8,128,12288
ROPE=1_000_000.0
emb=L("model.embed_tokens.weight")
tok=151644
x=emb[tok].astype(np.float32).copy()

def rms(x,w,eps=1e-6):
    return (x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps))*w
def rope(v,pos):
    n=v.shape[0]; half=HD//2
    freqs=1.0/(ROPE**(np.arange(half,dtype=np.float32)*2.0/HD))
    ang=pos*freqs; c=np.cos(ang); s=np.sin(ang)
    o=np.empty_like(v); o[:,:half]=v[:,:half]*c-v[:,half:]*s; o[:,half:]=v[:,half:]*c+v[:,:half]*s
    return o
g=QH//KVH
# precompute all layers
LW=[]
for l in range(36):
    p=f"model.layers.{l}."
    LW.append(dict(
        Wq=L(p+"self_attn.q_proj.weight"),Wk=L(p+"self_attn.k_proj.weight"),
        Wv=L(p+"self_attn.v_proj.weight"),Wo=L(p+"self_attn.o_proj.weight"),
        W1=L(p+"mlp.gate_proj.weight"),W3=L(p+"mlp.up_proj.weight"),W2=L(p+"mlp.down_proj.weight"),
        n1=L(p+"input_layernorm.weight"),n2=L(p+"post_attention_layernorm.weight"),
        qn=L(p+"self_attn.q_norm.weight"),kn=L(p+"self_attn.k_norm.weight")))

Kc=np.zeros((36,KVH,HD),dtype=np.float32); Vc=np.zeros((36,KVH,HD),dtype=np.float32)
for l in range(36):
    w=LW[l]; res=x.copy()
    h=rms(x,w["n1"])
    q=(h@w["Wq"].T).reshape(QH,HD); k=(h@w["Wk"].T).reshape(KVH,HD); v=(h@w["Wv"].T).reshape(KVH,HD)
    q=rms(q,w["qn"]); k=rms(k,w["kn"]); q=rope(q,0); k=rope(k,0)
    Kc[l]=k; Vc[l]=v
    out=np.empty((QH,HD),dtype=np.float32)
    for hh in range(QH):
        kvh=hh//g; sc=(Kc[l,kvh]@q[hh])/np.sqrt(HD); ww=np.exp(sc-sc.max()); ww/=ww.sum()
        out[hh]=ww@Vc[l,kvh]
    x=res+out.reshape(QH*HD)@w["Wo"].T
    res=x.copy(); h=rms(x,w["n2"]); gate=h@w["W1"].T; up=h@w["W3"].T
    x=res+(gate*(up/(1+np.exp(-up))))@w["W2"].T
x=x.astype(np.float32)
x.tofile("build/ref_36_1tok.bin")
print("ref_36_1tok norm",float(np.linalg.norm(x)),"hidden[0]",float(x[0]))
