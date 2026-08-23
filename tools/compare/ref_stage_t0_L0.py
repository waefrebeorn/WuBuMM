"""TRUE stage-by-stage reference for token 0, layer 0 (Music3 Qwen3-8B).
Dumps intermediates so we can localize where C's forward diverges.
Outputs to E:/WuBuMM/build/reference_outputs/stage_t0_L0/
"""
import os, json, numpy as np, torch
from safetensors.torch import safe_open
P=r"D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model"
OD=r"E:/WuBuMM/build/reference_outputs/stage_t0_L0"
os.makedirs(OD, exist_ok=True)
idx=json.load(open(P+"/model.safetensors.index.json"))
_cache={}
def L(name):
    sh=P+"/"+idx["weight_map"][name]
    h=_cache.get(sh)
    if h is None: h=safe_open(sh,"pt","cpu"); _cache[sh]=h
    return h.get_tensor(name).float().numpy()
H,QH,KVH,HD,FFN=4096,32,8,128,12288
ROPE=1_000_000.0
def rms(x,w,eps=1e-6): return (x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps))*w
def rope(v,pos):
    n=v.shape[0]; half=HD//2
    freqs=1.0/(ROPE**(np.arange(half,dtype=np.float32)*2.0/HD))
    ang=pos*freqs; c=np.cos(ang); s=np.sin(ang)
    o=np.empty_like(v); o[:,:half]=v[:,:half]*c-v[:,half:]*s; o[:,half:]=v[:,half:]*c+v[:,:half]*s
    return o
emb=L("model.embed_tokens.weight"); tok=int(np.fromfile(r"E:/WuBuMM/build/reference_outputs/01_tokens.bin",dtype=np.float32)[0])
x=emb[tok].astype(np.float32).copy()
def save(n,a): a.astype(np.float32).tofile(f"{OD}/{n}.bin"); print(f"  {n}: rms={np.sqrt(np.mean(a*a)):.5f} norm={np.linalg.norm(a):.3f}")
p="model.layers.0."
Wq=L(p+"self_attn.q_proj.weight"); Wk=L(p+"self_attn.k_proj.weight")
Wv=L(p+"self_attn.v_proj.weight"); Wo=L(p+"self_attn.o_proj.weight")
W1=L(p+"mlp.gate_proj.weight"); W3=L(p+"mlp.up_proj.weight"); W2=L(p+"mlp.down_proj.weight")
n1=L(p+"input_layernorm.weight"); n2=L(p+"post_attention_layernorm.weight")
qn=L(p+"self_attn.q_norm.weight"); kn=L(p+"self_attn.k_norm.weight")
save("embed",x)
res=x.copy()
h=rms(x,n1); save("ln1",h)
q=(h@Wq.T).reshape(QH,HD); k=(h@Wk.T).reshape(KVH,HD); v=(h@Wv.T).reshape(KVH,HD)
save("q_pre",q.reshape(-1)); save("k_pre",k.reshape(-1)); save("v_pre",v.reshape(-1))
q=rms(q,qn); k=rms(k,kn); save("q_qknorm",q.reshape(-1)); save("k_qknorm",k.reshape(-1))
q=rope(q,0); k=rope(k,0); save("q_rope",q.reshape(-1)); save("k_rope",k.reshape(-1))
g=QH//KVH
Kc=k.copy(); Vc=v.copy()
out=np.empty((QH,HD),dtype=np.float32)
for hh in range(QH):
    kvh=hh//g; out[hh]=Vc[kvh]
save("attn_out",out.reshape(-1))
attn=out.reshape(QH*HD)
x=res+attn@Wo.T; save("postattn",x)
res=x.copy(); h=rms(x,n2); save("ln2",h)
gate=h@W1.T; up=h@W3.T; save("gate",gate); save("up",up)
act=gate*(up/(1+np.exp(-up))); save("act",act)
down=act@W2.T; save("down",down)
x=res+down; save("out",x)
print("DONE t0 L0 stages")
