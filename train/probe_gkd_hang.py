import os, time, threading
os.environ.setdefault('HF_HOME', 'E:/WuBuMM/build/hf_cache')
os.environ['TRL_EXPERIMENTAL_SILENCE'] = '1'
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from peft import LoraConfig
from trl.experimental.gkd import GKDConfig, GKDTrainer

tok = AutoTokenizer.from_pretrained('E:/WuBuMM/weights/Qwen3-0.6B')
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
ds = load_dataset('json', data_files='E:/WuBuMM/build/corpus/music3_gkd.jsonl', split='train').select(range(16))

cfg = GKDConfig(output_dir='E:/WuBuMM/weights/gkd-probe2',
    per_device_train_batch_size=1, gradient_accumulation_steps=4,
    learning_rate=2e-4, max_steps=1, logging_steps=1, save_strategy='no',
    bf16=False, fp16=True, gradient_checkpointing=False,
    optim='adamw_torch_fused', temperature=1.2, lmbda=0.75,
    max_new_tokens=32, beta=0.5,
    dataloader_num_workers=0,
    model_init_kwargs={'dtype': 'float16', 'attn_implementation': 'sdpa'},
    teacher_model_init_kwargs={'dtype': 'float16', 'attn_implementation': 'sdpa',
        'quantization_config': {'load_in_4bit': True,
                                 'bnb_4bit_compute_dtype': 'float16',
                                 'bnb_4bit_quant_type': 'nf4'}})

def watch():
    import subprocess
    for i in range(40):
        time.sleep(15)
        try:
            u = subprocess.check_output(['nvidia-smi',
                '--query-gpu=utilization.gpu,memory.used',
                '--format=csv,noheader']).decode().strip()
            print(f'[watch {i}] GPU {u}', flush=True)
        except Exception:
            pass

threading.Thread(target=watch, daemon=True).start()

trainer = GKDTrainer(model='E:/WuBuMM/weights/Qwen3-0.6B',
    teacher_model='E:/WuBuMM/weights/Qwen3-8B', args=cfg,
    train_dataset=ds, processing_class=tok,
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
        task_type='CAUSAL_LM'))
print('INIT DONE - calling train()', flush=True)
t0 = time.time()
trainer.train()
print(f'TRAIN OK in {time.time()-t0:.1f} s', flush=True)