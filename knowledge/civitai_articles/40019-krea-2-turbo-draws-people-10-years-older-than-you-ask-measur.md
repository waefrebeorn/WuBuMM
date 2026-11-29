# Krea 2 Turbo draws people ~10 years older than you ask: measured on 3,000+ portraits

Ask Krea 2 Turbo for "a 24-year-old woman" and you often get someone who looks 35. We ran into this while building Krea 2 Human Diversity, a LoRA for people of every adult age and background, so we started measuring it. This article is what we found. Most of it is useful even if you never use our LoRA.

How we measuredA fixed bench of 80 portrait prompts with the age written as a number ("a 47-year-old Samoan man"), same seeds every time.

Each image was given an age estimate by a separate model that never saw the prompt. We call that the "seen age".

Two numbers: bias (seen age minus asked age, on average) and MAE (average distance either way).

We also counted extra people in single-person prompts, and whether the image matched the prompt at all.

One caveat: the age estimator has its own biases. The numbers are good for comparing versions on the same prompts and seeds, less good as absolute truth.

Finding 1: the base model ages people, and young adults the mostBase Krea 2 Turbo on our bench: bias +9.9 years, MAE 10.8. By band, people asked for at 18–29 came out about +25, 30–44 about +10, 45–59 about +9.5, 60+ about +4.

Finding 2: prompt tricks did not fix itOn a 48-prompt age test (bias in years):

Plain prompt, new seed: +13.7

Without the skin-texture realism LoRA we had used: +14.6

Adding "looks exactly N years old": +16.9 (worse)

Both changes: +13.8

Finding 3: some ordinary words add yearsFor people asked at 45 or younger, these words came with older-looking results (average extra years when the word was in the prompt):

thinning (hair): +21

wealthy / low-income / working-class: +8 to +14

laugh lines, crow's feet: +9

tired look: +6

receding (hairline): +5

documentary (style): +4

If you want a young adult, leave these out. Even without them the base model added about 6–7 years for ages 20–49.

Finding 4: heavy skin texture in training data teaches ageOur first version was trained on images rendered with strong skin texture. It made people look older: on the bench we used at the time, base +8.9 → v1 +10.4, worst at 45+. Rendering the training images with the texture LoRA at 0.4 instead of 1.0 was part of the fix.

What helped in the training dataNo aging words in captions for anyone under 45.

Every training image gets a seen age. If it is more than 8 years off, we redraw it, asking for a younger age by 0.5×, 0.8× and 1.0× the error (never below 21), keep the closest one, and keep the wanted age in the caption. Rewriting the caption to the seen age was the easy option; it would have taught the LoRA "24 looks like 45".

Details (freckles, moles, scars, wrinkles, sun spots) only in the caption when they are actually visible.

Every training image is an adult and passed an apparent-age check and a real-person check.

Results, same prompts and seedsBias: base +9.9 → v2 +8.9 (v3 about the same)

MAE: 10.8 → 9.3

18–29 band: +25 → +16

Extra people in single-person prompts: 11 → 3 of 80

Image matches the prompt: 66 → 72 of 80

Unasked freckles: v2 51 → v3 42 of 70

Separate bench of ages 19–39: +12.2 (base) → +8.8

Not solved yetAbout +9 years overall is still a lot. If you need a 22-year-old look, write a younger number.

Some groups were read as 20–35 years older than asked in both the base and the LoRA (in our bench: East African, Jamaican, Irish, Malay, Aboriginal Australian). Part of this may be the estimator, not the image. We are still working on it.

Freckles and sun spots still appear sometimes; "smooth skin" in the prompt helps.

A training note for Krea 2: NaN at one exact lengthIn our runs, training items whose text + image sequence came to exactly 4,160 tokens (72 text + 4,088 image tokens at 832×1216) gave NaN in the backward pass, every time. Swapping a word for a synonym often does not change the token count ("Realistic" and " realistic" tokenize differently). Prepending a short word such as "Photo: " to those captions fixed it in our later runs. If your Krea 2 run NaNs on a few items only, check their total length.

Quick tips for younger-looking people in Krea 2Write the age as a number, and 5–10 years under what you want for people in their 20s.

Leave out the words in the list above.

Krea 2 Turbo runs at CFG 1, so a negative prompt does nothing. Put what you want in the prompt.

Next: body-type LoRAs (height, muscle, build) on the same bench, and a Z-Image version. I post the measurements with every release — follow if that is useful to you.
