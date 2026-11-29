# Making a Visually Consistent AI Comic with One Style LoRA (Local ComfyUI + Free Bulk Add Case Study)

_query: ComfyUI_

Most multi-panel AI comics fall apart between Panel 1 and Panel 4 for two reasons: the creator switches styles or generators mid-scene to fix a pose, or they ask the diffusion model to render speech bubbles directly inside the image, producing garbled pseudo-English and bubble tails that slice across faces.

While producing two live 6-panel short comics on Civitai Comics — Inkshift Station — Ch. 1: Three Bottles Before Midnight and The Frost-Line Courier — Ch. 1: Signal at Kilometer 44 — we converged on a fast, reproducible local ComfyUI workflow that keeps character identity, brushstroke texture, and color palette locked from the 16:9 Hero Banner to Panel 6, while spending zero Buzz via Civitai Comics' free Bulk Add -&gt; Upload only (free) path.

Two Live Case Studies: What Fixed Visual ContinuityComic Series (Live on Civitai)   Visual Lock             Render Pipeline               Buzz Cost
-------------------------------  ----------------------  ----------------------------  ---------
Inkshift Station (Ch. 1, #4988)  @Mina + Jewel Gouache   Unified 6-panel re-cut + PIL  260 Blue
The Frost-Line Courier (#4989)   Sora Vance + @icebrush  Local MOSS + Fast-12 + PIL    0 BuzzHere is what each production taught us:

Why mid-chapter style mixing fails (Inkshift Station, Comic #4988): In our initial draft of Chapter 1, Panels 1-4 and Panels 5-6 had slightly different style balance, and the 16:9 series banner was a three-panel collage. Even when the character face matched, the shift in brushwork broke the reading flow. Re-rendering Panels 1-4 and the 16:9 Hero Banner under a single locked Jewel Gouache style direction (100% unified across cover, banner, and all six panels) immediately made the chapter read like one authored book.

Zero-Buzz local ComfyUI production (The Frost-Line Courier, Comic #4989): For Series #2, we rendered the 1536x864 (16:9) Hero Banner, 1248x1664 (3:4) Vertical Cover, and all six 1248x1872 (2:3) vertical panels locally in ComfyUI using MOSS Image — IceBrush (strength = 0.85) stacked with MOSS Image — Fast-12 Turbo (OPD) v1.0 (strength = 1.0). Each plate took 5.1 to 7.3 seconds on an RTX 5080 (~3.5 minutes total GPU time for 2 seeds per panel plus 3 targeted re-rolls), then uploaded directly through Civitai Comics' Bulk Add -&gt; Upload only (free) workflow for 0 Blue, 0 Green, and 0 Yellow Buzz.

Rule 1: Lock Character Continuity With Five Invariant Prompt TokensYou do not need a dedicated character LoRA to hold a protagonist steady across six comic panels — and stacking a character LoRA on top of a heavy gouache or ink style LoRA often dilutes the brushwork. Instead, give your protagonist five invariant visual tokens (hair silhouette + headwear, eye color, outer garment + medium texture, neck/collar contrast, and one single saturated spot-color prop) and paste that block verbatim into every panel prompt.

For protagonist Sora Vance (27, alpine telegraph courier) in The Frost-Line Courier, our locked block was:

Adult woman courier Sora Vance in her late twenties, short asymmetric silver-white
bob under a dark slate wool cap, pale ice-grey eyes, wearing a heavy charcoal-slate
double-breasted wool trench coat in chunky flat-bristle opaque gouache planes over a
chalk-ivory knit scarf, with one vivid oxblood-red leather courier satchel strap
across her chestWhy that specific combination works on MOSS Image + IceBrush:

High-contrast value grouping: The dark slate wool cap, chalk-ivory scarf, and charcoal-slate coat frame the silver-white bob hair with clear tonal separation at every camera distance.

One single saturated spot accent: Everything in the alpine environment is muted snow white, slate grey, timber brown, or cobalt shadow. Locking one vivid oxblood-red element (the courier satchel strap on wide shots, or the red wax seal / red telegraph ink wheel on close-ups) gives the reader's eye an instant visual anchor from panel to panel.

Rule 2: What Broke on Panels 2, 4, and 6 (and How a 33-Second Re-Roll Fixed It)When we inspected our first 12 candidate renders of The Frost-Line Courier at 1:1 resolution, Panels 1, 3, and 5 locked 100% to Sora Vance on the first roll, but Panels 2, 4, and 6 drifted:

What went wrong: On Panel 2 (high angle three-quarter close-up brushing snow off a brass dispatch tube) and Panel 4 (dutch angle close-up at the telegraph sounder), shortening the headwear clause let the model drop the dark slate wool cap and lengthen her silver-white bob. On Panel 6 (skiing down the railway embankment), omitting an explicit medium-framing anchor let the figure shrink too far into the mountain background.

The fix: Never abbreviate the hair + headwear clause on close-ups, and explicitly anchor dynamic action panels as a low angle three-quarter cowboy shot so the protagonist's face and coat planes stay large in frame. Re-rolling those three panels with the full verbatim descriptor took 33 seconds total and locked all 8 assets (16:9 Hero, 3:4 Cover, and Panels 1..6) to the exact same woman.

Rule 3: Vary Camera Geometry Across Every Consecutive PanelIf six consecutive panels use an eye-level medium shot, the comic feels like a slideshow of portraits. We pre-assign a distinct camera distance and angle to every panel before writing the prose:

Panel    Story Beat                       Camera Distance &amp; Angle       Physical Light Source
-------  -------------------------------  ----------------------------  -------------------------
Panel 1  Severed copper telegraph cable   Low angle 3/4 cowboy shot     Cold overcast sky light
Panel 2  Red-wax brass tube in snowdrift  High angle 3/4 close-up       Crisp morning sunlight
Panel 3  Entering cold Relay Hut 44       Over-the-shoulder medium      Diagonal window light
Panel 4  Severed line tapping Morse back  Dutch angle 3/4 close-up      Warm brass oil lamplight
Panel 5  Reading punched paper tape       Side profile medium close-up  Frosty cabin window light
Panel 6  Alpine ski descent to viaduct    Low angle 3/4 cowboy shot     Bright morning sunlightRule 4: Bump Fast-12 OPD to 16 Steps for Hand-Prop PanelsHere is the exact zero-custom-node ComfyUI graph we used for every panel of *The Frost-Line Courier*:

UNETLoader (moss_image_sft_int8_convrot.safetensors or BF16)
  -&gt; LoraLoaderModelOnly (moss_opd_fast12_v1.safetensors, strength = 1.0)
  -&gt; LoraLoaderModelOnly (icebrush_moss_v1_s2000.safetensors, strength = 0.85)
  -&gt; ModelSamplingAuraFlow (shift = 5.0)
  -&gt; KSampler (euler, normal, steps = 16, cfg = 1.0, 1248 x 1872)
  -&gt; VAEDecode (flux2-vae_small.safetensors)Why 16 steps instead of 12? Comic storytelling relies on hands doing specific work: holding a sheared copper cable (Panel 1), brushing snow off a wax-sealed brass cylinder (Panel 2), guiding narrow paper telegraph tape (Panel 4 and Panel 5), and gripping bamboo ski poles (Panel 6). As shown in our Fast-12 OPD benchmark, bumping from 12 to 16 steps adds less than 1 second per render while clearing 12/12 complex hand-prop prompts with clean five-finger anatomy.

Rule 5: Keep Text Out of Diffusion and Letter Cleanly in Python PILEvery panel prompt ends with No text, watermark or signature appears in the image. Once all six raw panels pass 1:1 visual QC, we composite narration caption bars (top-left or bottom-left dark slate boxes with an oxblood accent rule) and rounded speech bubbles in Python (Pillow) using a deterministic layout script:

Zero typos: Because the dialogue lives in a JSON script rather than a diffusion prompt, technical terms (WHITEPASS RELAY KILOMETER 44, SNOWSHED GATE UNLOCKED. HALT THE 08:15 EXPRESS.) render with 100% typographic accuracy.

Zero face or hand occlusion: Placing bubbles programmatically after reviewing the raw art ensures no caption box ever covers a character's eyes or prop grip.

Read the Comics &amp; Download the Free LoRAsThe Frost-Line Courier — Ch. 1: Signal at Kilometer 44 — rendered 100% locally with IceBrush MOSS + Fast-12 OPD (0 Buzz).

Inkshift Station — Ch. 1: Three Bottles Before Midnight — unified Jewel Gouache 6-panel short comic.

MOSS Image / Anima — IceBrush — sculpted opaque gouache &amp; razor-sharp ink editorial style LoRA.

MOSS Image — Fast-12 Turbo (OPD) v1.0 — 12-to-16 step CFG-1 speed LoRA (3.25x faster in ComfyUI; see our Fast-12 OPD benchmark and Zero-Custom-Node 1.5x Hi-Res Fix guide).
