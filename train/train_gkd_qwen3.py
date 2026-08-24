#!/usr/bin/env python
"""
train_gkd_qwen3.py — PROPER D1 distillation via TRL GKDTrainer (the standard tool).

Strategic redirection (wubumm-engine skill): retire the 8B Global LLM; student
replaces it in the C11 engine once hidden-state cosine gate >= 0.95.

Uses TRL's GKDTrainer (Agarwal et al., arXiv:2306.13649) — maintained implementation:
on-policy rollouts + teacher top-k logits, lmbda mix, LoRA student, fp16 (Turing).
Real corpus: wikitext-2-raw-v1. Checkpoints: save_total_limit=2 (best + backup, LoRA only).
Gate after training: tools/check_cosine_gate.py
"""
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["HF_HOME"] = "E:/WuBuMM/build/hf_cache"
os.environ["TRL_EXPERIMENTAL_SILENCE"] = "1"

STUDENT = "E:/WuBuMM/weights/Qwen3-0.6B"
TEACHER = "E:/WuBuMM/weights/Qwen3-8B"
OUT     = "E:/WuBuMM/weights/Qwen3-0.6B-gkd"

from datasets import load_dataset
from transformers import AutoTokenizer

from trl import TrlParser
from trl.experimental.gkd import GKDConfig, GKDTrainer


def main():
    parser = TrlParser((GKDConfig,))
    (cfg,) = parser.parse_args_and_config()

    tok = AutoTokenizer.from_pretrained(STUDENT)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Generation-need corpus: Music3 structured captions + tagged lyrics
    # (built by train/build_music3_corpus.py from MusicCaps + Genius lyrics)
    CORPUS = "E:/WuBuMM/build/corpus/music3_gkd.jsonl"
    from datasets import load_dataset as _ld
    ds = _ld("json", data_files=CORPUS, split="train")
    print(f"[data] music3 corpus rows: {len(ds)}", flush=True)

    trainer = GKDTrainer(
        model=STUDENT,                      # path; trainer loads with model_init_kwargs
        teacher_model=TEACHER,              # str path; quantized via teacher_model_init_kwargs
        args=cfg,
        train_dataset=ds,
        processing_class=tok,
        peft_config=__import__("peft").LoraConfig(
            r=64, lora_alpha=16, lora_dropout=0.05,
            target_modules=["q_proj","k_proj","v_proj","o_proj",
                             "gate_proj","up_proj","down_proj"],
            task_type="CAUSAL_LM"),
    )
    trainer.train()
    trainer.save_model(os.path.join(OUT, "final"))
    print("[done]", os.path.join(OUT, "final"), flush=True)


if __name__ == "__main__":
    main()
