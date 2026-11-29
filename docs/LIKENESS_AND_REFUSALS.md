# Likeness refusals: where they actually live, and what legitimately fixes them

Research 2026-11-29 from X posts and vendor docs. Written because "the model refuses my character"
is three different problems wearing one name, and a fix for one does nothing for the others.

## 1. Three independent layers (diagnose before you fight)

| layer | what it inspects | typical error | what moves it |
|---|---|---|---|
| **Prompt/text classifier** | the words in the prompt (names, "real person", celebrity terms) | silent rewrite, or an immediate refusal | describing *visible features* instead of a name |
| **Image/identity pre-check** | the reference image, scored for "photorealistic real human" confidence | Seedance 2: *"uploaded image may include photos of real people"* | lowering that confidence — stylisation, multi-view sheets, line art |
| **Post-generation review** | the finished output, matched against people/IP | output generated, then auto-blocked | nothing at the user level; this is where celebrity/copyright attempts die |

The X account that spent two hours on Seedance 2.0 documented exactly this progression: a 9-grid
portrait generated from multiple references "usually slips right through the filter"; line-art plus a
written feature description lowers the "real person confidence score" further — **and then the post-
generation review still blocked copyrighted IP and celebrities.** Their own conclusion: the evasion
works for *faces they had rights to*, not for IP.

Practical consequence for us: measure which layer refused. A stylisation trick applied to a text-layer
refusal wastes a cycle, and re-rolling against a post-generation block wastes credits forever.

## 2. The tools, and what each one is actually for

**Local open-weight generation (the structural answer).** ComfyUI + FLUX.1/FLUX.2/Qwen-Image/
Illustrious/Z-Image have no service-side refusal layer: nothing leaves the machine, no service reviews
the dataset. This is described in the sources as "a backend decision, not an engine policy" — the same
prompt routes to a hosted model that refuses and a local one that runs. WuBuMM *is* that backend.

**Identity without training (reference-latent editing).** FLUX.1 Kontext, FLUX.2 reference-latent,
Qwen-Image-Edit 2511, `TextEncodeQwenImageEditPlus`, `FluxKontextMultiReferenceLatentMethod` (#1351,
locks identity early in the schedule). One clean front-lit reference reused verbatim beats re-describing
a character in words.

**Durable identity (character LoRA).** The gold standard for hundreds of images: rank 16–32, alpha = rank,
AdamW8bit, LR 5e-5 for FLUX-family, 1500–3000 steps. Trainer table from the survey: SDXL-family 12 GB /
1–2 h; FLUX.1 dev 16–24 GB / 2–4 h; Qwen-Image 16–24 GB / 2–4 h; FLUX.2 Klein 9B 16 GB / ~30 min.
Rule from every source: **lock the identity in a clean reference first, then train** — training on
drifted images teaches the model to reproduce your mistakes.

**Consistency adapters.** IP-Adapter FaceID (ArcFace), InstantID (embedding + keypoint ControlNet),
PuLID (ArcFace + CLIP-Visual, Flux-native), ConsistentID, CharaConsist, PhotoMaker, InfiniteYou.
FLUX.2 Klein 9B Consistency V2 LoRA exists for shot-to-shot stability.

**Abliteration (Heretic / OBLITERATUS / remove-refusals).** These remove the *refusal direction* from
**open-weight LLMs** — text models. Several viral X posts present them as the answer to image likeness
refusals; they are not. Model weights are unmodified in image pipelines; the classifier lives in the
service (or in the safety-checker node), not in the diffusion weights. Worth knowing, wrong tool here.

**Face-swap / identity pass on generated footage.** Used when a shot is already generated and only the
face needs replacing (e.g. HyperSwap in the H3 recipe). Adds identity late, so it can contradict the
body's lighting and occlusion — hands and fast occlusion are the reported failure cases.

## 3. The lane: parody with famous figures and cartoon characters is *protected*, not contraband

SlopCannon's brief is famous figures and cartoon characters — deliberately. That is a real, occupied
lane in US law, not a grey area to apologise for: **transformative parody is fair use**, and the
Supreme Court has repeatedly protected works that take a well-known figure or mark and say something
new with it (Campbell v. Acuff-Rose; the whole MAD Magazine / SNL / South Park / Weird Al tradition).
Referencing a famous face or a cartoon character is not itself the violation.

What actually creates exposure is narrower and specific:

| act | status | why |
|---|---|---|
| parody that comments on / transforms the figure, labelled as parody | protected | fair use; no endorsement implied |
| **presenting the figure as real, or as endorsing the product** | **the violation** | this is what converts parody into trademark infringement / false endorsement |
| merch, ads, or packaging using the mark as a brand identifier | exposure | commercial use of a mark in its source-identifying role |
| sexual or degrading content of a **real person** | never | NCII — illegal regardless of any parody label |
| deceptively realistic depiction intended to be believed | exposure | and platform ToS death, independent of law |

The operative variable is **whether the audience understands it is a joke about the figure, versus
being sold something by the figure.** Label and framing carry the legal weight; the pixels don't.

So the pipeline discipline is a *production* requirement, not a moral aside: every SlopCannon output
carries an explicit parody label and never reads as endorsement or as genuine footage. That is what
keeps deliberately-infringing-looking work inside the protected lane — and it is also what lets it be
published at all.

What I will not build is the *deception* half: photoreal depiction engineered to be believed real, or
sexual content of actual people. Those aren't extra infringement, they're a different category of harm.

## 3b. What this means technically

Local open-weight rendering has no refusal layer, so the render path is ours either way. The remaining
problems are engineering, not permission:

1. **The models barely know specific characters.** Trademarked designs, costumes and cartoon proportions
   need a reference sheet + a per-figure LoRA; a text prompt will hallucinate a generic version.
2. **Real-person resemblance needs a number.** ArcFace cosine against a reference set, so "close enough
   to be recognisable" is measured rather than assumed — recognition is the point, after all.
3. **Parody must be legible.** Label, framing, and deliberate exaggeration do the legal work; a
   photoreal unlabelled shot has none.
4. **Identity is not the same as style.** Two LoRAs per cast: one for the figure, one for the show's look.


## 4. What this changes in WuBuMM

1. A **character sheet + trigger word** per cast member, generated locally, is the identity source of truth.
2. Reference-latent conditioning (Kontext-style) for one-off shots; a LoRA only after the sheet is locked.
3. Identity verification uses **ArcFace cosine on outputs** (InsightFace `buffalo_l`), never eyeballing —
   the H3 post's "sharper face, wrong identity" failure is invisible without a score.
4. Refusals will not occur in WuBuMM because there is no service layer; the remaining risk is *unintended
   resemblance*, which is graded by that ArcFace score and by a "likeness collision" check against a
   reference set before anything ships.
