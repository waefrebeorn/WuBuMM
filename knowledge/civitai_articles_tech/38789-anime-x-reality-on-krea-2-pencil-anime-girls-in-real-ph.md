# Anime X Reality on Krea 2 - pencil anime girls in real photos (full ComfyUI recipe)

_query: ComfyUI_

Flat 2D anime characters drawn in coloured pencil, dropped into real photos: film light, shallow depth of field, sunbeams, steam and neon. Cafés, trains, alleys, rooftops and laundromats. It runs on Krea 2 Turbo in local ComfyUI at about 15 s per image.

Credit: matched from this image by Shiiro0, using their Anime X Reality LoRA. Go give it a ♡.

ModelsCheckpoint: Krea 2 Turbo (int8 convrot). The fp8 version works the same.

Text encoder: Qwen3-VL-4B. VAE: qwen_image_vae

LoRAsAnime X Reality | Shiiro's Styles (Krea) @ 1.0, trigger animephoto

Krea2 TextFusion Refusal-Reduction v2 Full Rank @ 1.0 (optional: it doesn't change the style, it just follows long prompts better)

SettingsSampler: euler / simple

Steps: 8, CFG: 1, no negative prompt

Size: 1152 x 1536 (3:4)

Prompt patternStart with Masterpiece, best quality,high quality, animephoto, then write one prose paragraph in this order:

The real place first: "A real photograph of &lt;place&gt;, with a girl drawn in colored pencil with soft graphite outlines &lt;doing something&gt; inside it".

Outfit and action.

Say the place is photographic and name real things in it: "real seats, real steel poles, real advertising panels".

Lens and focus: "shoot with a 35mm lens; the far doors fall softly out of focus. Her face stays sharp."

Light: sunbeams, steam, neon, dust in the light.

End with: "Let the pencil grain show only in her coat and hair."

Full example (the train image)Masterpiece, best quality,high quality, animephoto, A real photograph of a nearly empty Japanese commuter train carriage at golden hour, with a girl drawn in colored pencil with soft graphite outlines standing inside it, holding a hanging strap with one hand and a paperback with the other. She wears a long camel coat, a mustard scarf, a pleated charcoal skirt and black loafers. The carriage is photographic: real green velvet seats, real steel poles, real advertising panels, low sun pouring through the windows in long bright stripes across the floor. Shoot down the length of the carriage with a 35mm lens; the far doors fall softly out of focus. Her face and the book stay sharp. Dust floats in the sunbeams. Let the pencil grain show only in her coat and hair.TipsIf the background comes out half-illustrated, open with "A real photograph of..." and say "photographic: real ..." about the place. The word only in the last sentence keeps the pencil texture on the character.

Signs with text come out as gibberish, so keep neon signs out of focus or leave them out.

Describe the camera like a photographer (lens, height, what's blurred). The LoRA follows photo language well.

All my images in this style are on my profile with full generation data, so you can copy the exact settings from any of them. ♡
