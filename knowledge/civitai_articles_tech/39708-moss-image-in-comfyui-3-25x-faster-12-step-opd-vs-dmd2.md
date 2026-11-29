# MOSS Image in ComfyUI: 3.25x Faster 12-Step OPD vs DMD2 Without Color Washout

_query: ComfyUI_

MOSS-Image-SFT delivers crisp anime lineart, rich painterly texture, and dependable prompt following, but its standard ComfyUI recipe (25 steps at CFG 2.5 with er_sde) runs two model evaluations per step — around 9.0 seconds per 1MP image on an RTX 5080. Dropping straight to a 4–8 step DMD or CFG-1 turbo adapter cuts latency, yet frequently washes out anime color saturation, flattens gouache/watercolor brushwork, and introduces stiff or merged fingers on complex prop grips.

To fix that trade-off without adding custom nodes or losing compatibility with style LoRAs, we trained [MOSS Image] Fast-12 Turbo (OPD) v1.0 using On-Policy Distillation (OPD) (rank 64, BF16) against the full 50-step BF16 teacher trajectory. Because OPD matches the teacher along the student's own sampling path at CFG 1.0, it eliminates the double CFG pass and reaches clean convergence in 12 to 16 steps.

You can download the LoRA and its zero-custom-node ComfyUI quickstart workflow here: MOSS Image Fast-12 Turbo — 3x Faster, 12 Steps, CFG 1 (OPD) v1.0.

Verified 32-Prompt RTX 5080 Benchmark (1MP, INT8 SFT)Every number below comes from a fixed-seed 32-prompt unseen evaluation suite spanning three categories: anime cel &amp; character portraits, painterly media (gouache/watercolor/oil), and complex hand/instrument poses. All runs used the same INT8 SFT UNET (1MP canvas) on an RTX 5080 with warm VRAM caching:

Mode                Sampler / Sched  CFG  Warm Time  Speedup  Tone Shift (Anime/Media/Hands)
------------------  ---------------  ---  ---------  -------  ------------------------------
Base SFT (25st)     er_sde / simple  2.5  9.02 s     1.00x    Reference (0% / 0% / 0%)
OPD Fast-12 (12st)  euler / normal   1.0  2.77 s     3.25x    +3.8% / -0.6% / -7.2%
OPD Fast-16 (16st)  euler / normal   1.0  3.46 s     2.61x    +4.3% / -3.3% / -6.9%Average vs Single-Subject Speed: Across the full 32-prompt suite, 12 steps averages 2.77s (3.25x); on clean single-subject 1MP renders, warm latency drops to 2.28–2.3s (up to 3.8x faster) versus the 25-step 8.6–9.0s baseline.

Zero Color Washout: Unlike aggressive 4–8 step DMD2 accelerators that desaturate midtones and smooth over brush grain, OPD keeps all three unseen tone/contrast groups within +/- 7.2% of the slow teacher baseline while keeping 4/4 unseen painterly media prompts crisp.

Honest 12-Step vs 16-Step Guidance (Hands &amp; Piano Keys)Fast-12 is designed for daily iteration, not blind magic on every edge case. On dense repeating geometry — specifically piano keyboards and crowded musical-instrument hand grips — 12 steps can occasionally produce a doubled key row or minor finger stiffness.

Use 12 steps (2.77s, 3.25x) for portraits, fashion scenes, architecture, landscapes, and rapid prompt/seed exploration.

Bump to 16 steps (3.46s, 2.61x) for close-up hands on keyboards, violins, cameras, or intricate prop interactions. Across our unseen benchmark, 16 steps delivered 12/12 clean hand/instrument prompts and 4/4 clean painterly media prompts while still running more than 2.6x faster than the 25-step baseline.

Zero-Custom-Node ComfyUI Recipe (ComfyUI &gt;= 0.42.0)No custom samplers, no patches, and no trigger word required. Wire the built-in nodes in this exact order:

UNETLoader (moss_image_sft_int8_convrot.safetensors or BF16 SFT)
  -&gt; LoraLoaderModelOnly (moss_opd_fast12_v1.safetensors, strength = 1.0)
  -&gt; [Optional] LoraLoaderModelOnly (your style LoRA, strength = 0.75 - 0.90)
  -&gt; ModelSamplingAuraFlow (shift = 5.0)
  -&gt; KSampler (sampler = euler, scheduler = normal, steps = 12 or 16, cfg = 1.0)
  -&gt; VAEDecode (flux2-vae_small.safetensors)Three settings matter most — getting any one wrong will degrade output quality:

Always use LoraLoaderModelOnly, never LoraLoaderBypassModelOnly: On MOSS Image, the bypass loader silently mismatches attention projections. Standard LoraLoaderModelOnly before ModelSamplingAuraFlow(shift=5.0) is mandatory.

Use scheduler normal, not simple: The OPD student was distilled on the normal sigma schedule. Using simple shifts early denoising steps off-trajectory and softens detail.

Keep CFG = 1.0: Because guidance is baked into the OPD weights, raising CFG above 1.0 both doubles generation time and over-cooks contrast.

Stacking OPD Fast-12 With MOSS Style LoRAsBecause OPD operates cleanly in model weight space via LoraLoaderModelOnly, it stacks directly in series with MOSS Image style LoRAs — cutting stylized generation time by 3x while keeping the style's color palette and brushwork intact. Load moss_opd_fast12_v1.safetensors at 1.0 first, then chain your style LoRA at 0.75–0.90 right before ModelSamplingAuraFlow(shift=5.0).

Flagship models to pair or download right now:

MOSS Image — Fast-12 Turbo (OPD) v1.0 — download the weights and drop the bundled zero-custom-node .ui.json workflow straight into ComfyUI.

MOSS Image / Anima — IceBrush — icy silver-blue painterly anime illustration.

Anima — CyBlue — cyanotype Prussian blue &amp; warm amber spot-color aesthetic (MOSS Image companion joining soon).
