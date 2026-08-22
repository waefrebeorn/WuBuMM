# WuBuDesk Complete System Index
## Generated: 2026-08-14

---

## 📊 MEDIA INVENTORY (443,063 files | 1,134 GB)

### By Category:
| Category | Count | Size |
|----------|-------|------|
| Images | 312,806 | ~600 GB |
| Audio | 91,575 | ~200 GB |
| Models | 26,025 | ~300 GB |
| Video | 12,657 | ~34 GB |

### Audio Pools for RVQ Training (193 GB):
| Pool | Files | Size | Description |
|------|-------|------|-------------|
| Cleveland Album | 1,488 | 34.1 GB | Full album stems + masters |
| Game Audio | 32,214 | 8.2 GB | L4D2, HL2, Fallout, etc. |
| Drum Kits | 21,497 | 6.0 GB | 10,000+ drum kits |
| Sound Effects | 15,841 | 3.9 GB | Various SFX |
| RVC/meetthegrahams | 9,826 | 5.4 GB | Voice training data |
| Other Music | 7,285 | 118.7 GB | Casiopea, Daft Punk, etc. |
| MIDI Music | 2,519 | 5.8 GB | Ultimate MIDI Library |
| Donda Stems | 728 | 7.3 GB | DONDA 2 Official Stems |
| Voice Converted | 177 | 4.5 GB | SF2 instrument conversions |

### Key Directories:
```
C:/Users/eman5/Documents/         927 WAVs (album stems, projects)
C:/Users/eman5/WuBuMedia/out/      Album masters, RVC outputs
D:/1aivoice/                       WuBuMM models, RVC models, training data
D:/Music/                          Casiopea, Daft Punk, DONDA 2 stems, MIDI
D:/Archive/OldAI/OldAIDrive/       meetthegrahams, RVC3, old audio
E:/SteamLibrary/steamapps/common/  Game audio (L4D2, HL2, Fallout, etc.)
E:/intel ssd/                      More music, MIDI, drum kits
```

---

## 🎵 MiniMax Music3 Architecture

### On-Disk (33 GB at D:\1aivoice\WuBuMM\models\MiniMax-Music3\):
| Component | File | Size | Params | Role (GROUND TRUTH 2026-08-16) |
|-----------|------|------|--------|-------------------------------|
| DAV tokenizer | dav.pth | 492 MB | 123M | Audio TOKENIZER (Path A): encoder+decoder+flow. NOT the inference vocoder. |
| Flow-VAE encoder companion | flowmatching_vae.pth | 9.8 GB | - | Flow-VAE weights (paired with transformer). (NOTE: 9.8GB is NOT the transformer; transformer/ is the 2.4B denoiser.) |
| Global+Local LLM | language_model/ | 16 GB | 8B | Qwen3-8B, hidden=4096, 36 layers, 32 q / 8 kv heads, head_dim=128, ffn=12288, rope_theta=1e6, vocab=200000, bf16. |
| Flow-Matching Transformer | transformer/ | 9.06 GB | 2.4B | MiniMaxMusic3Transformer1DModel: in_ch=128, cond=2048, d=2048, layers=36, heads=32, head_dim=64, ff=8192, rotary=32, fourier=256. |
| RVQ Depth Decoder | rvq_depth_decoder/ | 2.46 GB | 646M | hidden=4096, inter=6144, heads=16, layers=4, codebooks=8, vocab=1024, max_pos=16. (7 acoustic heads + layer-0 token = 8.) |
| Vocoder (= Flow-VAE decoder) | vocoder/ | 207 MB | 123M | MiniMaxMusic3Vocoder: latent_ch=128, in=1024, hidden=1536, sr=44100, up={8,8,4,2}. THIS is the inference audio decoder. |
| Condition Encoder | condition_encoder/ | 90 MB | - | cond_hid=4096, out=2048, in_hop=960@24k, out_hop=512@44.1k, layers=8. |

### Pipeline:
```
Lyrics → Condition Encoder ─┐
                            ├──→ Hybrid-LLM ──→ Hidden fusion ──→ Flow Matching ──→ Flow-VAE Dec ──→ 32kHz stereo
Description ───────────────┘
```

### RVQ Architecture (8 layers):
- Layer 0: 16,384 codes (semantic, handled by LLM)
- Layers 1-7: 1,024 codes each (acoustic, handled by Depth Decoder)
- Codebook dim: 64 (matches Flow-VAE latent channels)
- Total codebook params: 23,552 × 64 = 1.5M (tiny!)

---

## 🎬 MiniMax H3 Video Model

33B dense single-stream Transformer. Omni-modal.
- H3-Encoder: Qwen3-VL-32B (layer 50 hidden states)
- H3-VisualVAE: f16t4d24 (16× spatial, 4× temporal, 24ch)
- H3-AudioVAE: 32kHz → 40Hz, L/R independent
- H3-Omni-Transformer: 33B dense, 3D MM-RoPE
- In-Context Regeneration: 768p → 2K (NOT open-sourced)
- Output: 4-15s, 24 FPS, 768p/2K, 32kHz stereo

---

## 🛠️ WuBuMM Build Status

### Completed:
- ✅ Flow-VAE encoder/decoder C11 (test_dav_full.exe)
- ✅ RVQ C11 runtime quantizer (wubumm_rvq_quantizer.exe)
- ✅ RVQ C11 depth decoder (wubumm_rvq_decoder.exe)
- ✅ Media scanner (443K files indexed)
- ✅ Audio training manifest (78K files, 193 GB)

### In Progress:
- 🔄 RVQ codebook training (real latents from 78K audio files)
- 🔄 C11 depth decoder implementation

### TODO:
- Port Vocoder (54M) to C11
- Port Flow Matching Transformer (2.4B) to C11
- Full pipeline integration test
- Audio round-trip: encode → quantize → dequantize → decode → listen

---

## 📚 Research References

### RVQ Training Best Practices (2024-2025):
1. **K-means initialization** on first batch (SoundStream/EnCodec/DAC)
2. **EMA codebook updates** (γ=0.99) with Laplace smoothing
3. **Random reinit of dead codes** (threshold < 2 EMA count)
4. **Codebook loss weight 10×, commitment 2.5×** (DisCodec)
5. **Perplexity monitoring** — healthy ≈ K
6. **ERVQ/CVQ-VAE** — online clustering + code balancing loss
7. **Multi-scale mel loss + feature matching + adversarial** for codec

### Key Papers:
- SoundStream (Google 2021) — RVQ for audio
- EnCodec (Meta 2022) — End-to-end neural audio codec
- DAC/Improved RVQGAN (Descript 2023) — High-fidelity audio compression
- ERVQ (Zheng 2024) — Enhanced RVQ with intra/inter-codebook optimization
- CVQ-VAE (Zheng ICCV 2023) — Online clustered codebook
- DisCodec (ETH Zurich) — Neural audio codec for latent music
- SNAC (2024) — Multi-scale neural audio codec
- MiniMax Music3 (2025) — 8B Global + 0.6B Local LLM, Flow-VAE, RVQ
- MiniMax H3 (2025) — 33B omni-modal video+audio generation

### Open-Source RVQ Implementations:
- vector-quantize-pytorch (lucidrains) — Best PyTorch RVQ library
- EnCodec (facebookresearch/encodec)
- DAC (descriptinc/descript-audio-codec)

---

## 🔧 Build Commands

```bash
# C11 RVQ Quantizer
gcc -Wall -Wextra -std=c11 -O2 -ffast-math -mavx2 -mfma -I src \
  src/wubumm_rvq_quantizer.c tools/rvq_quantizer_main.c \
  -o build/wubumm_rvq_quantizer.exe

# C11 RVQ Depth Decoder  
gcc -Wall -Wextra -std=c11 -O2 -ffast-math -mavx2 -mfma -I src \
  src/wubumm_rvq_decoder.c tools/rvq_decoder_main.c \
  -o build/wubumm_rvq_decoder.exe

# Train RVQ codebooks (Python)
.venv_wubumm/Scripts/python.exe tools/train_rvq_real.py

# Scan media
.venv_wubumm/Scripts/python.exe tools/scan_media.py
```

---

## 🗂️ File Locations

| What | Where |
|------|-------|
| Media index | `.hermes/knowledge/media_index.json` (443K entries) |
| Audio manifest | `.hermes/knowledge/audio_training_manifest.json` |
| Architecture docs | `.hermes/knowledge/architecture_complete_dossier.md` |
| RVQ research | `.hermes/knowledge/music3_rvq_research.md` |
| Training tools | `tools/train_rvq_real.py`, `tools/train_rvq_master.py` |
| C11 sources | `src/wubumm_rvq_*.c`, `src/wubumm_rvq_*.h` |
| Build outputs | `build/wubumm_rvq_*.exe`, `build/rvq_codebooks/` |
| Flow-VAE weights | `D:/1aivoice/WuBuMM/models/MiniMax-Music3/dav.pth` |
| Music3 full model | `D:/1aivoice/WuBuMM/models/MiniMax-Music3/` |
