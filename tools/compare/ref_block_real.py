"""1-REAL-block reference at H=4096 with REAL Music3 layer-L weights.
Usage: python ref_block_real.py <layer>
Loads layer-L tensors via safetensors (cached shards), runs ONE Qwen3 block on
the REAL embedding of token 0, dumps hidden to build/ref_block_real_L<L>.bin.
C harness c_llm_block_real.exe <layer> loads the SAME weights via wubumm_st and
runs 1 block; cosine must be ~1.0. Tests each layer independently (isolates
cross-layer corruption vs per-layer engine bug)."""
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
LAY=int(sys.argv[1]) if len(sys.argv)>1 else 0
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
    kvh=hh//g
    out[hh]=Vc[kvh]   # single cached position => attention weight = 1.0
x=res+out.reshape(QH*HD)@Wo.T
res=x.copy(); h=rms(x,n2); gate=h@W1.T; up=h@W3.T
x=res+(gate*(up/(1+np.exp(-up))))@W2.T
x=x.astype(np.float32)
x.tofile(f"build/ref_block_real_L{LAY}.bin")
print(f"ref_block_real L{LAY} norm",float(np.linalg.norm(x)),"hidden[0]",float(x[0]))
