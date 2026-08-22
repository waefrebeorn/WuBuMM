"""ref_llm_36.py — PyTorch ground-truth for verify_llm_36.c.
Token 151644, 36 layers, NO final model.norm (matches C dump).
Dumps E:/WuBuMM/verify/ref.bin (4096 f32)."""
import json, numpy as np, torch
from safetensors.torch import safe_open
P="D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model"
idx=json.load(open(P+"/model.safetensors.index.json"))
_sc={}
def L(name):
    shard=P+"/"+idx["weight_map"][name]
    h=_sc.get(shard)
    if h is None:
        h=safe_open(shard,"pt","cpu"); _sc[shard]=h
    return h.get_tensor(name).float().numpy()
H,QH,KVH,HD,FFN=4096,32,8,128,12288
ROPE=1_000_000.0
emb=L("model.embed_tokens.weight"); tok=151644
x=emb[tok].astype(np.float32).copy()
def rms(x,w,eps=1e-6):
    return (x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps))*w
def rope(v,pos):
    n=v.shape[1]; half=n//2
    freqs=1.0/(ROPE**(np.arange(half,dtype=np.float32)*2.0/n))
    ang=pos*freqs; c=np.cos(ang); s=np.sin(ang)
    o=np.empty_like(v); o[:,:half]=v[:,:half]*c-v[:,half:]*s; o[:,half:]=v[:,half:]*c+v[:,:half]*s
    return o
g=QH//KVH
for l in range(36):
    p=f"model.layers.{l}."
    Wq=L(p+"self_attn.q_proj.weight");Wk=L(p+"self_attn.k_proj.weight");Wv=L(p+"self_attn.v_proj.weight")
    Wo=L(p+"self_attn.o_proj.weight");W1=L(p+"mlp.gate_proj.weight");W3=L(p+"mlp.up_proj.weight")
    W2=L(p+"mlp.down_proj.weight");n1=L(p+"input_layernorm.weight");n2=L(p+"post_attention_layernorm.weight")
    qn=L(p+"self_attn.q_norm.weight");kn=L(p+"self_attn.k_norm.weight")
    xi=rms(x,n1); q=Wq@xi; k=Wk@xi; v=Wv@xi
    q=q.reshape(QH,HD); k=k.reshape(KVH,HD); v=v.reshape(KVH,HD)
    q=rope(q,0); k=rope(k,0)
    q=rms(q,qn); k=rms(k,kn)
    # GQA decode pos=0 -> single-token self-attn
    ctx=np.repeat(k, g, axis=0)  # [QH,HD]
    scores=(q*ctx).sum(-1)/(HD**0.5); a=np.exp(scores-scores.max()); a/=a.sum()
    ctxv=np.repeat(v, g, axis=0)    # [QH,HD]
    attn=(a[:,None]*ctxv)            # [QH,HD] (no head-sum!)
    o=(Wo@attn.reshape(-1)).astype(np.float32)
    x=x+o
    x2=rms(x,n2); gate=W1@x2; up=W3@x2; act=gate*(1.0/(1.0+np.exp(-gate))); down=W2@(act*up); x=x+down
    import os
os.makedirs("E:/WuBuMM/verify", exist_ok=True)
x.astype(np.float32).tofile("E:/WuBuMM/verify/ref.bin")
print("wrote E:/WuBuMM/verify/ref.bin  norm=%.4f" % np.sqrt((x*x).mean()))
