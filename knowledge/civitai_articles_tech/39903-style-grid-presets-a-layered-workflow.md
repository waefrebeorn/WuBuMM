# Style Grid presets: a layered workflow

_query: workflow_

If you apply the same five styles at the start of every session, you're doing by hand what a preset does in one click. A preset in Style Grid is a saved set of styles and wildcards. This guide shows how to set them up in layers and combine them.

Presets work the same way in Style Grid for WebUI and Style Grid for ComfyUI.

Saving oneSelect the styles you want. They show up as chips in the tray at the bottom of the panel. Click Save set, give it a name, done. You can also open the Presets view in the sidebar and use the last tile, which saves whatever is currently selected.

What a preset card showsEvery preset is a card that lists the styles and wildcards inside it.

Apply adds the preset to your current selection. It doesn't replace what you already have.

An applied preset shows Applied · Remove, which takes its styles back out and leaves the rest alone.

The ⋯ menu renames or deletes the preset.

If a style in the preset no longer exists in your library, the card marks it as missing instead of failing quietly.

Build presets in layersBecause Apply merges, small presets that each do one job are more useful than one giant preset per image type. Four layers cover most sessions:

A base presetThe quality style for your model plus the negatives you always want. In my packs that's one BASE_…_Quality style and, when needed, a BASE_Anti_… style. This is the preset you apply first in every session.

Framing presetsOne for portraits, one for full-body shots, one for wide scenes. Each holds a camera style and a format style. Switching from portrait to full body becomes Remove on one card and Apply on another.

Mood presetsA lighting style plus a scene or an art style that you like together: rainy neon street, warm candlelit room, flat studio light for reference sheets.

Recipe presetsWildcards are saved in presets too. A preset with {sgd:clothes} and {sg:lighting} is a ready-made "give me variations" button. Apply it on top of any character.

A session with layered presetsApply the base preset.

Type your character into the prompt.

Apply a framing preset.

Try mood presets one at a time, using Remove to swap them.

When you like the look, apply a recipe preset and run a batch.

The tray always shows the full list of what's active, and you can drag the chips to change the order of the tags in your prompt.

Keep an eye on conflictsStacking presets makes it easy to end up with two styles that work against each other, where one style's negative removes tags the other adds. Style Grid shows a warning in the tray when that happens. Click it to see the pairs and remove one side, or choose Keep both if you did it on purpose.

Presets and packsA preset remembers which pack each style came from. If two packs have a style with the same name, the preset applies the one you saved, and it only counts as applied when that exact one is selected.

This also means a preset depends on the pack being present. If you remove a pack, its styles show as missing on the card.

Backing up and moving presetsPresets are included in ⋯ More → Backup &amp; restore… and in Import / Export…. Export writes a JSON file you can import on another machine. The WebUI and ComfyUI versions each keep their own presets, so a preset made in one doesn't appear in the other on its own.

NamingName presets by what they do, with the layer first: "Base NoobAI", "Frame full body", "Mood rainy neon", "Recipe outfits". Search works in the Presets view, and names like these sort themselves.

More guides are on my profile.
