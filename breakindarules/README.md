# breakindarules

Everything excluded from `docs/slerm/SLERM_LIST.md`, kept here so we build it anyway.

`items.json` is the register: every excluded model, why it was excluded, and how it gets out of here
if it ever needs to. Three kinds, and they are not the same problem:

- **`no_weights`** — hosted API only. There is no checkpoint to port. Nothing can be done in C11
  except call their endpoint or reproduce the capability with an open model. A folder does not give
  us Kling.
- **`licence`** — weights exist. Port it, quantise it, benchmark it, use it in tests. The row records
  the condition and the Apache/MIT twin already in the shipping list, so swapping later is mechanical.
- **`heavy`** — legal and available, just bigger than 8 GB. Needs GGUF + offload and patience.

## Layout

```
breakindarules/
  items.json          the register (source of truth for what is excluded)
  models/<name>/      weights we pulled here to work on
```

## Current status

| item | state |
|---|---|
| MMAudio v2 (`weights/mmaudio_large_44k_v2.pth` + 2 ext weights) | **paused** — 276 MB of ~6 GB pulled, resumes with the same `hf download` command; stopped because the box was streaming and lagging |
| everything else | registered, not pulled |

Resume a pull:

```bash
D:/code/Wan2GP/.venv_win/Scripts/hf.exe download hkchengrex/MMAudio \
  weights/mmaudio_large_44k_v2.pth ext_weights/synchformer_state_dict.pth ext_weights/v1-44.pth \
  --local-dir breakindarules/models/mmaudio
```

The partial files live under `models/mmaudio/.cache/huggingface/download/` and are picked up
automatically — nothing to clean up.
