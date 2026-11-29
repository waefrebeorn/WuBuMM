# Celestial Ink on Krea 2 Turbo - full ComfyUI recipe (5 LoRAs, exact settings)

_query: ComfyUI_

Small figure, enormous sky, one red thing. That's the whole idea behind Celestial Ink, a mix of three Krea 2 style LoRAs that I tuned for one job: images that make you stop scrolling. Below is everything I used, the tests that settled the weights, and the prompt formula, with the exact prompt under every example.It runs locally in ComfyUI on Krea 2 Turbo: 8 steps, about 14 seconds per 1024 x 1536 image.

The idea: three styles, three jobsEach LoRA here is a strong style on its own. Mixed at full weight they fight, so each one gets a single job and a weight that only lets it do that job:

Niji Aesthetic = the light. Shinkai-style glow: prism leaks, lens flares, clouds lit from inside, clean anime faces.

Pulp Cosmos = the scale. Painted sci-fi cover art: giant planets, nebulas, colossal creatures, broad brushwork.

monmon + Hollow Void = the ink. Thin, elaborate linework and fine halftone grain over everything.

Together you get painted epic scenes that still read as drawn, with every cloud and wave edged in fine lines.

The recipe: models and LoRAsCheckpoint: Krea 2 Turbo (int8 convrot), text encoder Qwen3-VL-4B (abliterated), VAE qwen_image_vae

LoRAs, chained in this order (LoraLoaderModelOnly):

Niji Aesthetic v2.0 @ 0.7, trigger @Aesthetic2rough

Pulp Cosmos v1.0 @ 0.7, no trigger

monmon / mon2133 / mon2501 Style @ 0.5, trigger m0nm0n.

Hollow Void @ 0.5, no trigger

Krea2 TextFusion Refusal-Reduction v2 Full Rank @ 1.0

Settings: euler / simple, 8 steps, CFG 1, no negative prompt, 1024 x 1536, no hires fix. (Use 832 x 1248 for quick tests.)

The tests: how I picked the weightsSame prompt, same seed, three balances. The only thing that changes is the weights.

0.8 / 0.6 / 0.35: clean and pretty, but the ink almost disappears.

0.7 / 0.7 / 0.5 (picked): the richest linework and halftone, and the faces still look Niji.

0.9 / 0.5 / 0.25: the softest, closest to plain Niji Aesthetic. The planet loses its painted weight.

Then I ran each balance with and without TextFusion. Without it, the "white whale" in my prompt kept coming out dark grey. With it, the model draws what you write:

That's why TextFusion stays at 1.0 in this recipe. It's not there for refusals, it's there because it makes the mix listen.

The formula: three parts, always in this order1. Triggers + shot + the scene. Put the small figure and the huge thing in the same sentence.

@Aesthetic2rough m0nm0n. A breathtaking semi-realistic anime-style cinematic &lt;wide shot / close-up portrait&gt; of &lt;scene&gt;.2. The texture sentence. It never changes. It's what holds the three styles together.

Lush painted cover-art textures, broad smooth brushwork, thin elaborate linework and fine halftone grain, shallow depth of field, epic sense of scale.3. Light, mood, palette, and exactly one crimson object.

&lt;light&gt;. &lt;mood&gt; mood. Palette of deep teal, dusty rose and gold, one hot crimson accent in &lt;object&gt;.Why one crimson object? Everything else in the frame is teal and rose, so that single red spot is where the eye lands first. A lantern, a scarf, an airship, a koi. Name two and the picture loses its focus.

Examples: exact prompts, no edits1. Wide shot: the torii gate

@Aesthetic2rough m0nm0n. A breathtaking semi-realistic anime-style cinematic wide shot of an ancient stone torii gate standing alone in a shallow mirror lake at night, the Milky Way and a giant spiral galaxy reflected perfectly in the still water, a young man in a dark kimono walking toward the gate holding a paper lantern. Lush painted cover-art textures, broad smooth brushwork, thin elaborate linework and fine halftone grain, shallow depth of field, epic sense of scale. Starlight and warm lantern glow, fireflies. Sacred, dreamlike mood. Palette of deep indigo and teal, dusty rose nebula, one crimson accent in the lantern.Seed 29350102. Here the crimson object is the lantern, and the mirror lake doubles the scale for free.

2. Wide shot: the floating city

@Aesthetic2rough m0nm0n. A breathtaking semi-realistic anime-style cinematic wide shot of a floating island city with waterfalls pouring off its edges into the clouds below, a red airship sailing past, a young pilot standing on the airship's deck looking at the city. Lush painted cover-art textures, broad smooth brushwork, thin elaborate linework and fine halftone grain, shallow depth of field, epic sense of scale. Morning sun breaking through clouds, god rays, mist. Adventurous, epic mood. Palette of teal, dusty rose and gold, one hot crimson accent in the airship.Seed 29350105. Honest note: I asked for the pilot on the airship's deck and got him on a ledge in the foreground. Small placements like this can move around, so re-roll the seed instead of raising the weights.

3. Close-up: the koi girl

@Aesthetic2rough m0nm0n. A breathtaking semi-realistic anime-style cinematic close-up portrait of a young woman with long black hair floating in zero gravity, tiny glowing stars and koi fish swimming around her face, her eyes reflecting a distant nebula. Lush painted cover-art textures, broad smooth brushwork, thin elaborate linework and fine halftone grain, shallow depth of field, epic sense of scale. Soft nebula glow on her skin, prism light leak, sparkles. Dreamy, intimate mood. Palette of deep teal and dusty rose, one hot crimson accent in a koi fish.Seed 29350106. It works for close-ups too: the "huge thing" is the nebula in her eyes.

Cheat sheetScale = wonder. A small figure in front of something enormous: a planet, a whale, a dragon, a wave.

One crimson object. Only one. It's your focal point.

Keep the texture sentence word for word. Without it, Pulp Cosmos takes over and the ink fades.

TextFusion on if colours or objects come out wrong.

No text in scenes. Signs and train boards come out as gibberish.

Watch the edges. The @Aesthetic2rough trigger sometimes leaves a tiny fake signature. Crop it or re-roll.

Thanks to the creators of Niji Aesthetic, Pulp Cosmos, monmon, Hollow Void and TextFusion. This look is entirely built on your work, so go give them a ♡.

All images in this article were generated from the prompts shown, with no edits. Every one of my Celestial Ink posts carries full generation data, so you can open one and copy the exact settings. ♡
