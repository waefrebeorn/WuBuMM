# Self Refiner for the C11 H3 sampler — design, 2026-11-29

## Why

The 2-step distilled H3 sample fails intermittently: seeds 42 and 43 produced takes whose first
frames are right and whose tail becomes a frozen kaleidoscope / banded slab. Measured facts from
that investigation (do not re-derive):

- the latent's per-frame rms is healthy (cv 0.10-0.13, no NaN, no flat frames) -> not a write bug;
- the same latent decoded standalone reproduces the garbage -> not the mux, not the --audio path;
- an unanchored take at another seed is coherent to frame 123 -> not a decode limitation;
- the anchor layout is byte-correct (patch index = t*(H/2)*(W/2)+ph*(W/2)+pw, channel = c*4+dh*2+dw,
  verified against the engine's own patchify and a VAE round-trip at cos 0.996664).

So it is a sampling-mode failure, and WanGP's Self Refiner is the published remedy
(`knowledge/wubumm/sauce_wangp_v20_30_2026-11-29.md`, code in `D:/code/Wan2GP/shared/utils/self_refiner.py`).

## Mechanism to port (from the code, not from vibes)

For a step at `sigma`, with `x0 = x - sigma*v`:

```
x_next, x0 = step(v, x)
for attempt in 1..N-1:
    x_p = (1 - sigma) * x0 + sigma * noise()
    v'  = model(x_p)
    x0' = x_p - sigma * v'
    unc = ||x0' - x0|| / C            # per latent element
    mask = unc < ths                  # "certain" elements accept the refinement
    x0   = mask ? x0' : x0
    x_next, _ = step(v', x_p)
    if certain_fraction > p: break
```

## The blocker in our engine

The 50-block forward is inline inside the step loop in `h3vk2_safetensors_v2.c`, not a function, so
"call the model twice in one step" is not expressible today. Options, cheapest first:

1. **Extract the forward into `h3_forward(vk, patches_in, t_idx, x_out)`** — mechanical but touches
   a ~800-line region; the highest-value refactor in the engine, because it also unlocks two-phase
   generation and any future CFG.
2. **Process-level hack** — impossible: the sampler state lives in one process run.

## Gate before it ships

Take the exact seed 43 / S02 prompt / S02 anchor that produced the kaleidoscope, run 2 steps with
`refine step 2 x2`, and require the decoded take to be a coherent scene to frame 123 *and* the
frame-0 anchor to survive. Negative control: the same run without refinement must still fail
(today it does).

Cost: one extra 4144-patch forward = ~85 s on the 2080S at T=37, i.e. a take goes 7.7 -> 9.2 min.
