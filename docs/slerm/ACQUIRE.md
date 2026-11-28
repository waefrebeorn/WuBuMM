# Acquiring the slerm list — credentials and gated repos

Verified 2026-11-28 against the live Hub with our own token.

## Where the credentials live

`C:/Users/eman5/AppData/Local/hermes/profiles/wubudesk/.env` holds (names only — values are never
printed, logged or put on a command line):

```
HF_TOKEN  HF_READ_TOKEN  HF_WRITE_TOKEN  GITHUB_TOKEN
DEEPSEEK_API_KEY  NVIDIA_API_KEY(_2,_3)  OPENROUTER_API_KEY(_2.._6)
```

**The `hf` CLI does not read the Hermes profile `.env`.** It only checks `HF_TOKEN` in the process
environment and `~/.cache/huggingface/token`, which is why `hf auth whoami` says *Not logged in* on
this box even though a perfectly good token is sitting in the profile. Two correct options:

1. `tools/slerm_acquire.py` (preferred) — reads the profile `.env` itself and passes the token
   straight into `huggingface_hub`. No shell history, no env leakage, no token in `ps`.
2. For a one-off CLI call, in a single shell command:

```bash
export HF_TOKEN="$(sed -n 's/^HF_TOKEN=//p' "$HOME/AppData/Local/hermes/profiles/wubudesk/.env" | head -1 | tr -d '\r')"
D:/code/Wan2GP/.venv_win/Scripts/hf.exe auth whoami      # username only
unset HF_TOKEN
```

Never `cat` the file into a transcript, never pass the token as a visible CLI argument, and never
paste it into chat — if a token ever lands in a log, revoke and reissue it at
https://huggingface.co/settings/tokens.

Token roles: `HF_READ_TOKEN` is enough to download; `HF_WRITE_TOKEN` is only needed to manage repos or
approve access requests for gated models you own.

## Gated models — the part that looks like a network bug

A gated repo answers **401/403 until the account has accepted its licence on the model page**. The
account is `WaefreBeorn` (user, org `discord-community`). Current state, probed live:

| repo | gated | state |
|---|---|---|
| `Lightricks/LTX-2.5` | yes | ✅ licence accepted |
| `black-forest-labs/flux-3-image-klein` | yes | ✅ licence accepted |
| `krea/Krea-2-Turbo` | yes | ✅ licence accepted |
| `stabilityai/stable-diffusion-3.5-large` | yes | ✅ licence accepted |
| `stabilityai/stable-audio-3-small-sfx` | yes | ✅ licence accepted |
| `briaai/Fibo-2.0-dev` | yes | ✅ licence accepted |
| `Qwen/Qwen-Image-2.1` | **no** | ✅ public |
| Kokoro / Wan-2.2 / MOSS / RelayVSR / BiRefNet / Real-ESRGAN / Kandinsky | no | ✅ public |

So **nothing blocks acquisition today**. If a new model is added later, `python
tools/slerm_acquire.py check` prints the one URL to click for each 403.

## How to acquire

```bash
# 1. confirm the identity being used
python tools/slerm_acquire.py whoami

# 2. confirm access before spending bandwidth
python tools/slerm_acquire.py check

# 3. see the plan without downloading
python tools/slerm_acquire.py get tier1 --dry-run
python tools/slerm_acquire.py get all --dry-run

# 4. acquire
python tools/slerm_acquire.py get tier1          # 1.06 GB — unblocks the zero-diffusion video path
python tools/slerm_acquire.py get tier2          # 33.24 GB
```

Destinations come from the manifest (`docs/slerm/data/slerm_manifest.json`), rooted at
`D:/engines/ComfyUI/models/<kind>/`.

### Two bugs this tool exists to prevent

1. **Nested paths.** `hf_hub_download(..., local_dir=dest)` preserves the repo-relative path, so a
   file at `split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors` landed in
   `diffusion_models/split_files/diffusion_models/...`. `slerm_acquire.py` flattens to the basename
   and moves the file up, so ComfyUI loaders find it.
2. **Silent size drift.** Every download is compared against the size recorded in the manifest
   (measured from the Hub), and prints `SIZE?` when they disagree — a truncated file is worse than a
   missing one.

### Speed

`huggingface_hub` uses **Xet** by default for repos that support it. For classic LFS repos set
`HF_HUB_ENABLE_HF_TRANSFER=1` (needs the `hf_transfer` package) for multi-threaded chunked
transfers. Neither is required for correctness.

## Credentials that are *not* in the .env

`browser_vault` is the separate mechanism for website logins (Hugging Face web UI, Civitai, provider
dashboards). Rule: the vault fills the live page; a password or 2FA code is never typed by hand into
a field and never appears in a chat message. Model downloads should never need it — the `.env` token
covers everything on the Hub.

## Do not download while streaming

These pulls saturate the HDD (measured: 13.4 GiB at ~4 MB/s took 39 minutes and made the desktop
chug). Run acquisition when the box is idle, and if a pull must be stopped, verify the child process
is actually gone — killing the wrapper PID is not always enough.
