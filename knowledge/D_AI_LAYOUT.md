# D: — AI WORK DRIVE (target layout)

**Purpose after the 2026-11-30 reorganisation:** D: stops being a mixed stuff/games/profile drive
and becomes the **working store for WuBuMM and the AGI stack**. Everything user-facing moves to E:
via junctions; everything game-facing moves to E:.

## Why D: keeps AI

- Largest free space after the games leave (664 GB and rising).
- Holds the models already (`C:/AI_NVMe` is the fast NVMe copy; D: is the bulk store).
- E: is the game drive and is deliberately *not* where model caches live, so a game install can
  never evict a model mid-render.

## Layout

| Path | Contents |
|------|----------|
| `D:\AI\models\h3\` | `minimax_h3_pi2step_f16.safetensors`, VAE (`f16t4d24`), text encoder, Turbo/Sol distilled builds |
| `D:\AI\models\llm\` | GGUF quantisations (IQ2_M / Q4_K_M / Q6_K) used by wubuwizard |
| `D:\AI\models\audio\` | Kokoro-82M, H3 audio VAE |
| `D:\AI\cache\hf\` | HuggingFace cache (relocatable via `HF_HOME`) |
| `D:\AI\cache\swap\` | model swap space (was `swap/`) |
| `D:\AI\runs\` | render outputs: takes, latents, decoded frames, benchmark logs |
| `D:\AI\datasets\` | training/eval corpora |
| `D:\AI\engines\` | built binaries per engine (wubumm, wubuwizard) |
| `D:\AI\tmp\` | scratch that is safe to delete at any time |

## Rules

1. **Nothing on D: may be a junction target for the user profile or an application config.**
   Those live on E:. If something needs a junction, point it at E:.
2. **Caches under `D:\AI\cache\` are disposable** and may be cleared without asking; the model
   directories are *not* caches and are not disposable.
3. **Runs are evidence.** `D:\AI\runs\` is append-only; deleting a run deletes the artifact a claim
   was based on. Prune only with a manifest.
4. **No game content on D:.** Games, ROMs and mods belong on E:.

## Migration status

- [ ] Steam library (7 titles, 29.3 GB) → `E:\SteamLibrary` — in progress, verified per title
- [ ] C: user-profile junctions retargeted to `E:\Stuff\UserFolders` — script ready, awaiting sizes
- [ ] `D:\C_drive_archive` (CapCut, doomseeker junction targets) → `E:\C_drive_archive`
- [ ] `D:\Games\Roblox` (live junction target) → `E:\Games\Roblox`
- [ ] Standalone games (`Amazon Games`, `EmanGamer`, `DraugraKs`, `drcoomer`, `HL2MMod`, `XboxGames`) → `E:\Games\`
- [ ] Existing `D:\AI`, `models`, `hf_cache` consolidated under the layout above
- [ ] `DRIVE_MAP.md` rewritten on both drives to match
