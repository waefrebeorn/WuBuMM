# MAGI-2-preview on small machines: the "8 GB" number is system RAM, not VRAM

Source: @nonRealBrandon (Phil) reply to @waefrebeorn, 1 Dec 2026, quoting
`github.com/Colnb83/comfyui-magi2-native`. Read the repo's own measurement text, not the tweet.

## What the tweet claims vs what the repo measured

Tweet: *"this model already runs with limited vram configs on comfyui ... the ComfyUI process limited
to 24, 12 and 8 GB of RAM; peak use 7.8 GB under the 8 GB limit."*

Repo, README "System RAM and the low-RAM option":

> `text_encoder_device` on **MAGI-2 Text Encode** | System RAM needed | Behaviour
> ... measured at 272p, 8 steps: completes with the process capped at 8 GB **RAM** (cgroup peak
> 7.8 GB), **81 GiB GPU peak**; the CPU default is unchanged.

So the constraint that was solved is **host RAM** for the text encoder (it can run on the GPU and be
freed before the model loads). The **VRAM requirement is unchanged: ~81-82 GiB**, verified on an
RTX PRO 6000 Blackwell (96 GB). Other measured rows from the same repo:

| run | time | peak on the card |
|-----|------|------------------|
| 540p, 100 steps, GPU 1 | 36 min 21 s | 81.8 GiB allocated, 90.9 GiB on the card |
| 1080p, 3 preview + 5 refiner steps, GPU 0 | 16 min 49 s | 81.8 GiB allocated, 87.0 GiB on the card |

**Verdict: not runnable on the 8 GB Turing rig, and not a candidate for the WuBuMM C11 engine until
someone quantises it hard.** Do not repeat the tweet's framing back as fact.

## What is still worth taking from it

- **Two denoiser classes**, 1,587 and 281 tensors: a *preview* expert (few-step, distilled) and a
  *refiner* expert -- the same two-expert split MAGI-1 used. The 3+5 step 1080p run is preview then
  refiner.
- **MAGI-2 ships a Wan2.2 VAE** (`Wan2.2_VAE.pth`, 2.8 GB, "the release, unchanged"). If we ever want
  a second 3D causal video VAE for parity work, that is a real, downloadable target with a
  reference implementation, unlike H3's VAE which we had to reverse out of the reference fork.
- Clip length is **10 seconds, the only duration the model supports** -- a design choice, not a
  limitation of the sampler, and worth remembering when comparing against H3's flexible length.
- Their LoRA training numbers on the same 96 GB card: rank 16 on attention+MLP linears, 3.2 s/step at
  896x512 stills, 5.5 s/step at 448x256 clips, 88.9 GiB peak for a 10 s clip. A useful yardstick for
  what "training MAGI-2" costs before anyone proposes it here.

## Why this matters for us

It is the second time this week that a confident low-VRAM claim about a frontier video model turned
out to be a host-RAM measurement. The rule stands: a VRAM number counts only if it was read off the
card (nvidia-smi / Task Manager), by us, on this machine -- not from a tweet, and not from a README
row we did not read in full.
