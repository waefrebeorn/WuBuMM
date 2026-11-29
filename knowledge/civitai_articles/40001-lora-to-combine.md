# LoRA to combine

Rather than relying heavily on a single "style" LoRA, I recommend a setup that uses separate LoRAs to handle line art, shading, and highlights.

Specifically, you should aim for the following three elements:

1. Line art: Crisp, anime-style lines with varying thickness.

2. Shading: A combination of cel-shading and smooth, airbrushed gradients.

3. Highlights: Strong specular highlights on skin, hair, and clothing.

Avoid LoRAs that have also learned character body types or compositions, as these will force the output to conform to the specific traits of the original training images; instead, prioritize LoRAs that focus e1. 3 Recommended Picks xclusively on artistic techniques.

1. 3 Recommended PicksSoft-Gloss Anime v1.1 https://civitai.com/models/2798542/soft-gloss-anime

Bold LoRA for Anima – Line Weight Slider https://civitai.com/models/2823195/bold-lora-for-anima-line-weight-slider

Vixon's Styles – Dramatic Lighting https://civitai.com/models/888228/vixons-styles-dramatic-lighting

2. Actual Application SequenceSince "Soft-Gloss" is a style LoRA, do not layer it with other style LoRAs from the outset. Compare the results step-by-step as follows:

Test Soft-Gloss Bold Dramatic Lighting

A 　0.9 　　None 　 None

B　 None 　+0.8 　　 None

C 　None 　+0.8 　　0.5

D 　0.9 　　+0.5 　 　0.4

Test D is an experiment in combining LoRAs. As the creator of "Soft-Gloss" advises against using it in combination with other style LoRAs, revert to configuration A if the results are poor.

3. Prompts for Animamasterpiece, best quality, highly detailed anime illustration,
sharp expressive lineart, variable line weight,
strong cel shading, smooth gradient shading,
glossy highlights, specular reflections,
lustrous skin, glossy hair,
high contrast lighting, dramatic backlighting,
three-dimensional anime rendering,
rich saturated colors, intricate details4. Additional CandidatesAnima Detail Tweaker https://civitai.com/models/2620171/anima-detail-tweaker

5. Example of creation
