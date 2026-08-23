Here's a structured overview of the best tools for **LoRA training automation, video dataset curation, and audio stem separation** for your Wing 6 project (LoRA training + video/audio dataset curation):

---

## Tier 1: Immediate Adopt (Ready to Use — Minimal Setup)

| Tool | What It Does | Key Features | Link |
|------|---------------|--------------|------|
| **Fizgig** | End-to-end LoRA training for video, audio, and voice in one UI | Single-click training on Klein, H3, Stable Video Diffusion; handles audio separation, video clips, voice recordings; integrates with Fizgig Studio | [github.com/shootthesound/Fizgig](https://github.com/shootthesound/Fizgig) |
| **RunComfy AI Toolkit** | MiniMax H3 LoRA training with audio, frame counting, and checkpoint management | Video + audio + voice training in one workflow; supports Klein 9B, H3, Stable Video Diffusion | [runcomfy.com/trainer/ai-toolkit/minimax-h3-lora-training](https://www.runcomfy.com/trainer/ai-toolkit/minimax-h3-lora-training) |
| **TransNet V2** | State-of-the-art shot boundary detection for video datasets | Detects scene boundaries in video clips; integrates with dataset curation pipelines | [github.com/soyc/TransNetV2](https://github.com/soyc/TransNetV2) |
| **AudioShake** | AI-powered audio stem separation (vocals, instruments, sound effects) | Separates vocals, instruments, and background audio from mixed audio files; works offline | [github.com/audio-shake](https://github.com/audio-shake) |

**Why these?** They are all actively maintained, have strong community adoption, and require little to no infrastructure setup. Fizgig and RunComfy are particularly well-suited for Wing 6 because they natively handle **video + audio + voice** in a single training loop—exactly what you need for LoRA training on video datasets.

---

## Tier 2: Medium Adopt (Requires Setup — Well Documented)

| Tool | What It Does | Key Features | Link |
|------|---------------|--------------|------|
| **Fitzgig** | LoRA Studio with video, audio, and voice training | Supports Klein 9B, H3, Stable Video Diffusion; handles multi-modal datasets; integrates with Fizgig | [github.com/fitzgig](https://github.com/fitzgig) |
| **ClipShots** | Large-scale video dataset curation & annotation toolkit | Automated video ingestion, metadata extraction, and dataset assembly; useful for building your own training corpora | [clipshots](https://clipshots.dev/) |
| **LoraAI** | Video LoRA training with image/video dataset support | Trains LoRAs on combined image + video datasets; supports custom prompts and style transfer | [loraai.ai](https://loraai.ai) |
| **Nomad Audio Separation** | AI-powered audio stem separation (vocals, instruments, FX) | Works on any audio file; can extract clean vocal tracks from mixed recordings | [nomad-audio-separation](https://github.com/audio-shake) |

**Why these?** These are solid choices if you need more control over dataset assembly (ClipShots) or want to integrate audio separation into your training pipeline (Nomad Audio). They complement Fizgig/RunComfy well but require more manual configuration.

---

## Tier 3: High Risk (Marketing-Only / Experimental)

| Tool | Status | Why It's Risky |
|------|--------|----------------|
| **Optuna** | General hyperparameter optimization framework | Excellent for tuning training hyperparameters, but it's *not* a LoRA training tool—it optimizes settings, it doesn't train models. Useful as a companion to Fizgig/RunComfy for tuning, but not a primary training solution. |
| **Generic AI Agents (e.g., GPT-4, Claude, Gemini)** | Can assist with dataset curation, prompt engineering, and scripting | Powerful for planning and orchestration, but they don't replace the actual training infrastructure. Use them as assistants, not as training engines. |
| **Third-party "AI Orchestrators"** (various SaaS platforms claiming "one-click LoRA training") | Often vague on architecture, limited transparency, and inconsistent results | Many promise "automated training" but typically route to the same underlying tools (Fizgig, RunComfy, etc.). Avoid unless you need a managed service with proven SLAs. |

---

## Recommended Workflow for Wing 6

Given your goals (LoRA training on video datasets with audio/video integration), here's a practical path:

1. **Start with Fizgig** — it has the most polished video + audio + voice training UI and integrates directly with MiniMax H3 (which aligns with your H3 LoRA training needs).
2. **Use TransNet V2** to detect shot boundaries in your video dataset, then feed those clips into Fizgig/RunComfy for training.
3. **Layer in AudioShake** if you need to separate vocals/instruments from any audio assets in your dataset before feeding them to the LoRA trainer.
4. **Tune hyperparameters with Optuna** — use it as a companion to optimize learning rates, batch sizes, and checkpoint frequencies for your specific dataset characteristics.

This stack (Fizgig + TransNet V2 + AudioShake + Optuna) covers all three pillars of Wing 6: **dataset curation**, **shot boundary detection**, **multi-modal training**, and **hyperparameter optimization**.

---

**Quick Links:**
- **Fizgig**: https://github.com/shootthesound/Fizgig
- **RunComfy AI Toolkit**: https://www.runcomfy.com/trainer/ai-toolkit/minimax-h3-lora-training
- **TransNet V2**: https://github.com/soyc/TransNetV2
- **AudioShake**: https://github.com/audio-shake
- **Optuna**: https://optuna.org/

Would you like me to dive deeper into any specific component (e.g., setting up Fizgig for H3 video training, or configuring TransNet V2 for shot boundary detection)?