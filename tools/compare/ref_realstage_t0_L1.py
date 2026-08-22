"""Extract REAL HF model layer-0 and layer-1 intermediates for token 0.
Dumps stages to D:/WuBuMM_build/reference_outputs/realstage_t0/ for C comparison.
"""
import numpy as np, torch, os
from transformers import AutoTokenizer, Qwen3ForCausalLM

P = r'D:/1aivoice/WuBuMM/models/MiniMax-Music3'
OUT = r'D:/WuBuMM_build/reference_outputs/realstage_t0'
os.makedirs(OUT, exist_ok=True)

tok = AutoTokenizer.from_pretrained(f'{P}/tokenizer')
prompt = 'Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate. Vocals: soft female lead. Arrangement: fingerpicked guitar.'
lyrics = '[verse]\nMorning light filtering through the pine\nEvery quiet street is yours and mine\n[chorus]\nSoftly the world begins to breathe'
text = f'<|im_start|><|caption_start|>{prompt}<|caption_end|><|lyrics_start|>{lyrics}<|lyrics_end|><|im_end|><|audio_start|>'
ids = tok(text, return_tensors='pt')['input_ids'][:, :1]

llm = Qwen3ForCausalLM.from_pretrained(f'{P}/language_model', torch_dtype=torch.bfloat16, device_map='cpu')
llm.eval()
QH, KVH, HD = 32, 8, 128

with torch.no_grad():
    emb = llm.model.embed_tokens(ids)
    for li in [0, 1]:
        L = llm.model.layers[li]
        ln1 = L.input_layernorm(emb)
        qp = L.self_attn.q_proj(ln1).reshape(1, 1, QH, HD)
        kp = L.self_attn.k_proj(ln1).reshape(1, 1, KVH, HD)
        vp = L.self_attn.v_proj(ln1).reshape(1, 1, KVH, HD)
        q = L.self_attn.q_norm(qp).reshape(1, 1, QH * HD)
        k = L.self_attn.k_norm(kp).reshape(1, 1, KVH * HD)
        # single position: attention output == v (softmax over 1 pos = [1])
        attn = vp.reshape(1, 1, KVH, HD).to(torch.float32)
        # replicate v across Q heads (GQA): each Q head uses its KV head
        attn_out = torch.zeros(1, 1, QH, HD, dtype=torch.float32)
        for h in range(QH):
            kvh = h // (QH // KVH)
            attn_out[0, 0, h] = vp[0, 0, kvh].to(torch.float32)
        attn_out = attn_out.reshape(1, 1, QH * HD)
        o = L.self_attn.o_proj(attn_out.to(emb.dtype)).to(torch.float32)
        postattn = (emb.to(torch.float32) + o)[0, 0].numpy().astype(np.float32)
        ln2 = L.post_attention_layernorm(postattn.reshape(1, 1, -1).to(emb.dtype))[0, 0].to(torch.float32).numpy().astype(np.float32)
        gate = L.mlp.gate_proj(postattn.reshape(1, 1, -1).to(emb.dtype))[0, 0].to(torch.float32).numpy().astype(np.float32)
        up = L.mlp.up_proj(postattn.reshape(1, 1, -1).to(emb.dtype))[0, 0].to(torch.float32).numpy().astype(np.float32)
        down = L.mlp.down_proj((torch.nn.functional.silu(torch.tensor(gate)) * torch.tensor(up)).reshape(1, 1, -1).to(emb.dtype))[0, 0].to(torch.float32).numpy().astype(np.float32)
        out = (postattn + down).astype(np.float32)

        def save(name, arr):
            arr.astype(np.float32).tofile(os.path.join(OUT, f'L{li}_{name}.bin'))
            print(f'  L{li} {name}: rms={np.sqrt(np.mean(arr*arr)):.5f}')
        save('ln1', ln1[0, 0].to(torch.float32).numpy().astype(np.float32))
        save('attn', attn_out[0, 0].numpy().astype(np.float32))
        save('postattn', postattn)
        save('ln2', ln2)
        save('gate', gate)
        save('out', out)
print('done')
