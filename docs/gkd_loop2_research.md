# GKD Loop-2 Research: WuBuMM D1 distillation (8B teacher → 0.6B LoRA student, 8GB RTX 2080S)

Sources: TRL docs + `experimental/gkd/gkd_config.py` @ main, GKD paper arXiv:2306.13649, TRL issues #4560/#2732/#2215, HF forum tensor-mismatch thread, ICLR 2025 "Improving LM Distillation through Hidden State Matching" (CKA).

## 1. Hyperparameter recommendations (ranked)

Current config: lmbda 0.5, temp 2.0, beta 0, fp16.

1. **beta 0 → 0.25–0.5 (JSD) — biggest expected gain.** Paper ablations: generalized JSD variants beat pure forward KL across tasks; forward-KL-only is the worst performer under temperature-sampling eval. beta≈0.1–0.25 ≈ forward-KL-like but bounded/stable; beta 0.5 is the TRL default and a safe first choice. With an 8B→0.6B capacity gap, mode-seeking (beta→1 / reverse KL) reduces caption diversity — avoid unless the student over-smooths.
2. **temperature 2.0 → ~1.0–1.5.** The paper's own training uses γ=1 for student sampling; high temp flattens teacher logits so much that the KD signal washes out (paper notes lowering temperature narrows diversity and differences between divergences). For structured captions (low-entropy domain), 1.0–1.5 is right; 2.0 is aggressive.
3. **lmbda: keep ≥0.5, consider raising toward 0.75–1.0 later in training.** Paper: quality "consistently improves as the proportion of on-policy data increases, provided at least 25% of data is on-policy". Caveat on 8GB: every on-policy batch costs a full autoregressive generation pass of the student — lmbda=1 roughly doubles step time vs supervised batches. A schedule (start 0.5, ramp to 1.0) matches DAgger intuition but isn't in TRL natively; do it via a callback mutating `trainer.args.lmbda`.
4. **seq_kd=False stays.** SeqKD = SFT on teacher generations; you already have ground-truth captions, so it adds nothing over your corpus except cost.
5. **loss_type:** ⚠️ current TRL (`trl.experimental.gkd.GKDConfig`) has **no `loss_type` field** — the divergence is fully controlled by `beta` through `generalized_jsd_loss(student_logits, teacher_logits, beta=...)`. If your installed version exposes `loss_type`, it's an older/patched variant; pin behavior via beta instead. Also verify vocab sizes match: `generalized_jsd_loss` requires identical (B,T,V); mismatched teacher/student vocabs crash with "size of tensor a must match b at dim 2" (TRL #2215). Same-family models → fine.
6. **lr**: LoRA student — 1e-4 constant (as in issue reproductions) or 2e-4 with cosine; keep gradient_checkpointing off if VRAM allows (see pitfalls).

Concrete diff:
```python
GKDConfig(
    ...,
    beta=0.5,            # was 0.0
    temperature=1.25,    # was 2.0
    lmbda=0.5,           # keep; optional ramp→1.0 via callback
    seq_kd=False,
    max_new_tokens=96,   # see §5
)
```

## 2. Known TRL GKD pitfalls (Windows / single-GPU / fp16)

- **#4560 (Nov 2025): 3× slowdown trl 0.21→0.25** when teacher+student land on different devices or with gradient_checkpointing on multi-visible-GPU setups; backward pass eats the time; cached teacher logits re-copied during student recomputation. On single GPU: set both models explicitly on `cuda:0`, `CUDA_VISIBLE_DEVICES=0` only, and avoid gradient checkpointing if it fits.
- **Vocab mismatch crash (#2215)**: teacher/student must share tokenizer+vocab; no alignment layer exists. GOLDTrainer is the cross-tokenizer alternative.
- **use_cache interplay**: with `gradient_checkpointing=True` the collator path forces `use_cache=False`; dimension-mismatch bugs have surfaced around padding/stacking logprobs (HF forum thread). Prefer bs=1 + grad accum over checkpointing on 8GB.
- **fp16 vs bf16**: Pascal/Turing (2080 Super) has no bf16 — fp16 is correct, but watch for inf/NaN in softmax at high temperature; keep `max_grad_norm=1.0`. Teacher should be loaded fp16 + `eval()` + frozen; TRL does disable dropout by default (`disable_dropout=True`).
- **Memory math on 8GB**: 8B teacher fp16 ≈ 16GB weights alone → **it cannot fit**. You must be running the teacher quantized (4-bit/bitsandbytes ≈ 5–6GB) or offloaded. If not already: load teacher with `load_in_4bit=True` via `teacher_model_init_kwargs`, keep student bf16/fp16 LoRA. If currently swapping/sharding, that's likely your dominant slowness.
- GKD moved to `trl.experimental.gkd` recently — import paths differ between versions; pin one version and don't mix.

## 3. CKA auxiliary loss integration

Pattern from Dasgupta et al., ICLR 2025 (hidden-state matching): total loss = L_GKD + α·L_H where `L_H = 1 − sqrt(CKA(H_S, H_T))`, computed per matched layer pair after the final LayerNorm. CKA works across different hidden dims (your case: 8B d≈4096+ vs 0.6B d≈1024), needs no projection head, and minibatch-CKA is stable at batch≥32 tokens×samples.

Implementation: subclass GKDTrainer, hook `output_hidden_states=True` on both forward passes:

```python
import torch
from trl.experimental.gkd import GKDTrainer

def linear_cka(hs, ht):           # hs:(N,dS) ht:(N,dT), N = B*T tokens
    hs = hs - hs.mean(0, keepdim=True)
    ht = ht - ht.mean(0, keepdim=True)
    ts = (hs.T @ ht)
    num = torch.norm(ts, p='fro')
    den = torch.norm(hs.T @ hs, p='fro') * torch.norm(ht.T @ ht, p='fro')
    return num / (den + 1e-8)

class GKDCkaTrainer(GKDTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = super().compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
        # teacher hidden states cached during its forward inside GKDTrainer are not exposed;
        # simplest reliable route: run a second no-grad teacher forward on the same input_ids
        with torch.no_grad():
            t_out = self.teacher_model(input_ids=inputs["input_ids"],
                                       attention_mask=inputs.get("attention_mask"),
                                       output_hidden_states=True)
        # pick aligned layer pairs (e.g., last layers): map student idx -> teacher idx by depth fraction
        s_layers = model.module.hidden_states if hasattr(model, 'module') else None
        ...
```

Practical notes:
- Getting hidden states cleanly requires overriding the internals GKD uses to compute student/teacher logits (in recent TRL the teacher forward lives in `compute_loss`'s helper path) — the pragmatic route is to copy `gkd_trainer.py` into your repo (~200 lines) and add `output_hidden_states=True` to both forwards, then add `loss += self.alpha * cka_term`. Less fragile than fighting private APIs.
- Match layers by depth fraction (student layer i/L_s ↔ teacher floor(i·L_t/L_s)); use last-quarter layers only — early-layer matching matters less for conditioning behavior.
- α small: 0.05–0.2 relative to the JSD term. Compute CKA over the response-token positions only (mask prompt).
- Cost: one extra teacher forward per step only if you can't reuse logits-pass states; reuse them if you patch, so overhead ≈ 0.
- Alternative cheaper aux if CKA proves noisy: MSE on L2-normalized hidden states (TinyBERT-style) — same plumbing, no batch-size sensitivity.

## 4. Eval protocol for a conditioning LLM (not perplexity)

For a Music3 captioner whose output conditions a downstream generator:
1. **Representation transfer (primary)**: freeze student, extract last-layer hidden states (or mean-pooled caption embeddings) on a held-out caption set; report (a) linear CKA against teacher representations, tracked per checkpoint — this is also your distillation-quality curve; (b) linear probe transfer: train a small probe (genre/tag/mood classifier) on teacher embeddings, evaluate on student embeddings — probe accuracy delta measures information preserved.
2. **FAD proxy via conditioning vectors**: treat the student's caption embeddings as the "audio embedding space" proxy — compute Fréchet distance (mean+covariance) between teacher-caption embedding distribution and student-caption embedding distribution on the same prompts (Frechet Gaussian distance on CLAP/Music3-conditioning vectors). Cheaper than true FAD (which needs generated audio) but correlates with distribution shift in what the generator will consume. If you can afford generating audio for a 200-prompt subset, real FAD (PANNs/VGGish embeddings, `fadtk`) is the gold standard.
3. **Downstream smoke test**: generate audio with teacher-captions vs student-captions for N identical seeds/prompts, compare FAD between the two audio sets + human/CLAP-score preference.
4. **Keep JSD/KL on eval split as a sanity metric**, but decisions should key off CKA + Frechet-distance curves, not perplexity.

## 5. Speed tuning on 8GB

- **max_new_tokens dominates step time when lmbda>0**: generation is token-by-token; step time scales roughly linearly with generated length until EOS. Structured captions rarely need 128 tokens → set `max_new_tokens=64–96` (measure actual caption token-length p95 on your corpus first). Expected near-linear speedup on on-policy steps.
- **Generation batch sizing**: GKD generates per-batch; increase `per_device_train_batch_size` for generation throughput then use grad accumulation to hit effective batch. On 8GB with a 4-bit teacher resident, try bs=4–8 short-sequence with `gradient_accumulation_steps` to compensate. KV cache during generation needs headroom — keep `max_prompt_length` tight too.
- **torch.compile**: GKDTrainer inherits TrainingArguments → `torch_compile=True` works, but compile + LoRA + dynamic shapes (variable seq len per batch) causes frequent recompiles; pad to fixed buckets (`group_by_length=True` helps) or skip. Expected gain modest (10–20% fwd/bwd); generation loop is not compiled anyway. Lower priority than max_new_tokens.
- **Avoid gradient checkpointing** if it fits (per #4560 it interacts badly); prefer shorter sequences.
- **Pin CUDA_VISIBLE_DEVICES=0** single device; never let accelerate shard teacher/student across devices.
- Precomputing teacher top-k logits offline (teacher runs once over corpus) eliminates the teacher entirely at train time — viable because your corpus rows are fixed; loses only on-policy teacher feedback... actually on-policy student outputs differ each step, so precompute only works for lmbda=0. Worth a lmbda=0 fast baseline run regardless.

## Priority ranking for loop 3
1. beta 0 → 0.5, temperature → 1.25 (config-only, free)
2. Verify teacher memory strategy (4-bit) — likely the real bottleneck
3. max_new_tokens → 64–96
4. Repo-copy gkd_trainer + CKA aux loss (α=0.1)
5. CKA + Frechet-distance eval harness on holdout
6. Optional: lmbda ramp callback; torch.compile last
