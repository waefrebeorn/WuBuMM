#!/usr/bin/env python
"""
distill_qwen3.py — D1: Qwen3-8B (teacher) -> Qwen3-0.6B (student) distillation
KL logit distillation, FP16 + gradient-checkpointing, 8GB Turing (sm_75) target.
Uses local datasets (no HF download needed) and saves checkpoints.
"""
import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
import gc

# ========== CONFIG ==========
TEACHER_PATH = "E:/WuBuMM/weights/Qwen3-8B"
STUDENT_PATH = "E:/WuBuMM/weights/Qwen3-0.6B"
OUTPUT_DIR = "E:/WuBuMM/weights/Qwen3-0.6B-distilled"
LOG_FILE = "E:/WuBuMM/build/distill_full.log"
MAX_SEQ_LEN = 2048
BATCH_SIZE = 1  # 8GB constraint
GRAD_ACCUM = 4
LR = 5e-5
EPOCHS = 1
MAX_STEPS = 200  # Start with small run for verification
TEMPERATURE = 2.0
ALPHA_KL = 0.5
ALPHA_CE = 0.5
GRADIENT_CLIP = 1.0
SAVE_EVERY = 50
SEED = 42

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# ========== LOGGING ==========
def log(msg):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {msg}"
    print(line)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")

log("=== D1 FULL DISTILLATION START ===")
log(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
log(f"Teacher: {TEACHER_PATH}")
log(f"Student: {STUDENT_PATH}")
log(f"Output: {OUTPUT_DIR}")

# ========== SIMPLE LOCAL DATASET ==========
class TextDataset(Dataset):
    def __init__(self, tokenizer, max_len=2048):
        self.tokenizer = tokenizer
        self.max_len = max_len
        # Use a small built-in corpus - WikiText-like samples
        self.texts = [
            "The quick brown fox jumps over the lazy dog. " * 50,
            "In computer science, a transformer is a deep learning model that adopts the mechanism of self-attention. " * 30,
            "Quantum mechanics is a fundamental theory in physics that provides a description of the physical properties of nature at the scale of atoms and subatomic particles. " * 20,
            "Neural networks are a set of algorithms modeled loosely after the human brain that are designed to recognize patterns. " * 25,
            "Machine learning is the study of computer algorithms that improve automatically through experience and by the use of data. " * 25,
            "The attention mechanism allows the model to focus on relevant parts of the input sequence when producing each part of the output. " * 20,
            "Distillation is a training technique where a smaller student model learns to mimic the behavior of a larger teacher model. " * 20,
            "Gradient checkpointing is a technique to reduce memory usage by recomputing intermediate activations during backpropagation. " * 15,
        ] * 10  # Expand for more steps
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        enc = self.tokenizer(
            text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0)
        }

# ========== LOAD MODELS ==========
log("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(STUDENT_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

log("Loading teacher (8B) in FP16...")
teacher = AutoModelForCausalLM.from_pretrained(
    TEACHER_PATH,
    torch_dtype=torch.float16,
    trust_remote_code=True,
    low_cpu_mem_usage=True,
    device_map="cuda"
)
teacher.eval()
for param in teacher.parameters():
    param.requires_grad = False
log(f"Teacher loaded: {sum(p.numel() for p in teacher.parameters())/1e9:.2f}B params")

log("Loading student (0.6B) in FP16 with gradient checkpointing...")
student = AutoModelForCausalLM.from_pretrained(
    STUDENT_PATH,
    torch_dtype=torch.float16,
    trust_remote_code=True,
    low_cpu_mem_usage=True,
    device_map="cuda"
)
student.gradient_checkpointing_enable()
student.train()
log(f"Student loaded: {sum(p.numel() for p in student.parameters())/1e9:.2f}B params")

# ========== OPTIMIZER ==========
optimizer = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_STEPS)

# ========== DATA ==========
dataset = TextDataset(tokenizer, MAX_SEQ_LEN)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

# ========== DISTILLATION LOSS ==========
def distillation_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha_kl=0.5, alpha_ce=0.5):
    """
    KL divergence between student and teacher logits + CE loss on ground truth
    """
    # Shift for causal LM
    shift_logits_s = student_logits[..., :-1, :].contiguous()
    shift_logits_t = teacher_logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    
    # Mask for valid tokens (non-pad)
    mask = shift_labels != tokenizer.pad_token_id
    
    # KL divergence loss
    log_probs_s = F.log_softmax(shift_logits_s / temperature, dim=-1)
    probs_t = F.softmax(shift_logits_t / temperature, dim=-1)
    kl_loss = F.kl_div(log_probs_s, probs_t, reduction="none").sum(-1)
    kl_loss = (kl_loss * mask).sum() / mask.sum().clamp(min=1)
    
    # Cross-entropy loss (student vs ground truth)
    ce_loss = F.cross_entropy(
        shift_logits_s.view(-1, shift_logits_s.size(-1)),
        shift_labels.view(-1),
        ignore_index=tokenizer.pad_token_id,
        reduction="mean"
    )
    
    total_loss = alpha_kl * kl_loss * (temperature ** 2) + alpha_ce * ce_loss
    return total_loss, kl_loss.item(), ce_loss.item()

# ========== TRAINING LOOP ==========
log("Starting distillation training...")
global_step = 0
student.train()

for epoch in range(EPOCHS):
    for batch_idx, batch in enumerate(dataloader):
        if global_step >= MAX_STEPS:
            break
        
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        
        # Teacher forward (no grad)
        with torch.no_grad():
            teacher_out = teacher(input_ids=input_ids, attention_mask=attention_mask)
            teacher_logits = teacher_out.logits
        
        # Student forward
        student_out = student(input_ids=input_ids, attention_mask=attention_mask)
        student_logits = student_out.logits
        
        # Loss
        loss, kl_val, ce_val = distillation_loss(
            student_logits, teacher_logits, input_ids,
            temperature=TEMPERATURE, alpha_kl=ALPHA_KL, alpha_ce=ALPHA_CE
        )
        
        # Backward
        loss = loss / GRAD_ACCUM
        loss.backward()
        
        if (global_step + 1) % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(student.parameters(), GRADIENT_CLIP)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        
        # Logging
        if global_step % 10 == 0:
            log(f"Step {global_step}/{MAX_STEPS} | Loss: {loss.item()*GRAD_ACCUM:.4f} | KL: {kl_val:.4f} | CE: {ce_val:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")
            # GPU memory
            if torch.cuda.is_available():
                alloc = torch.cuda.memory_allocated() / 1e9
                reserv = torch.cuda.memory_reserved() / 1e9
                log(f"  GPU Mem: alloc={alloc:.2f}GB reserved={reserv:.2f}GB")
        
        # Save checkpoint
        if global_step % SAVE_EVERY == 0 and global_step > 0:
            ckpt_path = os.path.join(OUTPUT_DIR, f"checkpoint_step_{global_step}")
            os.makedirs(ckpt_path, exist_ok=True)
            student.save_pretrained(ckpt_path)
            tokenizer.save_pretrained(ckpt_path)
            log(f"Checkpoint saved: {ckpt_path}")
        
        global_step += 1
        
        # Clear cache periodically
        if global_step % 50 == 0:
            torch.cuda.empty_cache()
            gc.collect()

# Final save
final_path = os.path.join(OUTPUT_DIR, "final")
os.makedirs(final_path, exist_ok=True)
student.save_pretrained(final_path)
tokenizer.save_pretrained(final_path)
log(f"Final model saved: {final_path}")
log("=== D1 FULL DISTILLATION COMPLETE ===")