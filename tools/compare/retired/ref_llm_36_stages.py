"""ref_llm_36_stages.py — PyTorch stage dumps for L0/L1, mirroring C dbg_dump.
Writes E:/WuBuMM/verify/ref_L{l}_pos0_{stage}.bin to compare vs build/dbg_L{l}_pos0_{stage}.bin.
Stage semantics (MUST match wubumm_qwen3_forward):
  ln1     = RMSNorm(x, n1)
  attn    = wo·attn_out   (pre residual-add)
  postattn= x_before_ln1 + attn   (residual add after attn)
  ln2     = RMSNorm(postattn, n2)
  gate    = gate_proj(ln2)  (pre-SiLU)
  out     = postattn + down_proj(silu(gate)*up_proj(ln2))
"""
import json, numpy as np, torch
from safetensors.torch import safe_open
P="D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model"
idx=json.load(open(P+"/model.safetensors.index.json"))
_sc={}
def L(name):
    shard=P+"/"+idx["weight_map"][name]
    h=_sc.get(shard)
    if h is None: h=safe_open(shard,"pt","cpu"); _sc[shard]=h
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
def dump(l,stage,v):
    v=np.ascontiguousarray(v,dtype=np.float32)
    v.tofile("E:/WuBuMM/verify/ref_L%d_pos0_%s.bin"%(l,stage))
g=QH//KVH
for l in range(2):
    p=f"model.layers.{l}."
    Wq=L(p+"self_attn.q_proj.weight");Wk=L(p+"self_attn.k_proj.weight");Wv=L(p+"self_attn.v_proj.weight")
    Wo=L(p+"self_attn.o_proj.weight");W1=L(p+"mlp.gate_proj.weight");W3=L(p+"mlp.up_proj.weight")
    W2=L(p+"mlp.down_proj.weight");n1=L(p+"input_layernorm.weight");n2=L(p+"post_attention_layernorm.weight")
    qn=L(p+"self_attn.q_norm.weight");kn=L(p+"self_attn.k_norm.weight")
    residual=x.copy()
    xi=rms(x,n1); dump(l,"ln1",xi)
    q=Wq@xi; k=Wk@xi; v=Wv@xi
    q=q.reshape(QH,HD); k=k.reshape(KVH,HD); v=v.reshape(KVH,HD)
    q=rope(q,0); k=rope(k,0); q=rms(q,qn); k=rms(k,kn)
    ctx=np.repeat(k, g, axis=0)
    scores=(q*ctx).sum(-1)/(HD**0.5); a=np.exp(scores-scores.max()); a/=a.sum()
    ctxv=np.repeat(v, g, axis=0)
    attn=(a[:,None]*ctxv)
    ao=(Wo@attn.reshape(-1)).astype(np.float32); dump(l,"attn",ao)
    xr=xr_=residual+ao; dump(l,"postattn",xr)
    x2=rms(xr,n2); dump(l,"ln2",x2)
    gate=W1@x2; dump(l,"gate",gate)
    up=W3@x2; act=gate*(1.0/(1.0+np.exp(-gate))); down=W2@(act*up); x=xr+down; dump(l,"out",x)
print("wrote ref_L0/L1_pos0_{ln1,attn,postattn,ln2,gate,out}.bin")
