"""Extract REAL HF model layer-0 intermediates for token 0 (BF16, like real model).
Compares against C dbg_L0_*.bin to localize the bug definitively.
"""
import numpy as np, torch, os
from transformers import AutoTokenizer, Qwen3ForCausalLM
MODEL_DIR=r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OD=r"E:/WuBuMM/build/reference_outputs/real_stage_t0_L0"; os.makedirs(OD, exist_ok=True)
tok=AutoTokenizer.from_pretrained(f'{MODEL_DIR}/tokenizer')
prompt="Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate. Vocals: soft female lead. Arrangement: fingerpicked guitar."
lyrics="[verse]\nMorning light filtering through the pine\nEvery quiet street is yours and mine\n[chorus]\nSoftly the world begins to breathe"
text=f"<|im_start|><|caption_start|>{prompt}<|caption_end|><|lyrics_start|>{lyrics}<|lyrics_end|><|im_end|><|audio_start|>"
ids=tok(text,return_tensors="pt")["input_ids"][:,:1]
llm=Qwen3ForCausalLM.from_pretrained(f'{MODEL_DIR}/language_model',torch_dtype=torch.bfloat16,device_map='cpu')
llm.eval()
L0=llm.model.layers[0]
with torch.no_grad():
    emb=llm.model.embed_tokens(ids)
    ln1=L0.input_layernorm(emb)
    QH,KVH,HD=32,8,128
    qp=L0.self_attn.q_proj(ln1).reshape(1,1,QH,HD)
    kp=L0.self_attn.k_proj(ln1).reshape(1,1,KVH,HD)
    vp=L0.self_attn.v_proj(ln1).reshape(1,1,KVH,HD)
    q=L0.self_attn.q_norm(qp).reshape(1,1,QH*HD)
    k=L0.self_attn.k_norm(kp).reshape(1,1,KVH*HD)
    v=vp.reshape(1,1,KVH*HD)
    attn_w=L0.self_attn.o_proj(q)
    postattn=ln1+attn_w
    ln2=L0.post_attention_layernorm(postattn)
    gate=L0.mlp.gate_proj(ln2); up=L0.mlp.up_proj(ln2)
    act=gate*torch.nn.functional.silu(up)
    down=L0.mlp.down_proj(act)
    out=postattn+down
def save(n,t):
    a=t.detach().cpu().to(torch.float32).numpy().astype(np.float32).reshape(-1)
    a.tofile(f"{OD}/{n}.bin")
    print(f"  REAL {n}: rms={np.sqrt(np.mean(a*a)):.5f} norm={np.linalg.norm(a):.3f}")
# ln1 here is input_layernorm(emb). For attention we skip rope/softmax (1 pos => identity)
save("ln1",ln1); save("ln2",ln2); save("out",out)
def wn(n,m):
    w=m.weight.detach().cpu().to(torch.float32).numpy().astype(np.float32)
    print(f"  weight {n}: rms={np.sqrt(np.mean(w*w)):.5f}")
wn("input_layernorm",L0.input_layernorm); wn("post_attention_layernorm",L0.post_attention_layernorm)
print("DONE real stages")
