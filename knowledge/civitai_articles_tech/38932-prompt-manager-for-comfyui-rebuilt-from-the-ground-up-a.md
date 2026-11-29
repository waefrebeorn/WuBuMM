# Prompt Manager for ComfyUI: rebuilt from the ground up, and it organizes prompts you already made

_query: ComfyUI_

Every prompt you run, every image it made, and every negative you tried, in one searchable library inside ComfyUI.

Prompt Manager is a free, open-source custom node for ComfyUI (MIT). It saves your prompts as you generate, links each image back to the prompt that made it, and gives you one page to browse, tag, compare and reuse all of it. Everything stays on your own machine, in a local SQLite database.

What's new: a complete rewriteThe old version grew into a dashboard, a gallery and a metadata page that each did part of the job. Since 3.4 (now 3.6), it replaces them with one app, the workspace, built from scratch:

One place for everything. Images, prompts, tags, review and settings in one page, opened from the PM button in ComfyUI's top bar.

Classic and Nodes 2.0. The nodes work in both ComfyUI renderers.

Tested end to end. Unit tests, browser tests in Chromium, Firefox, WebKit and touch emulation, and tests against a real ComfyUI running real workflows.

Linux and Windows, on Python 3.12 to 3.14. macOS should work, but isn't tested.

The old pages still work for now, so nothing breaks while you move over.

How it worksDrop a Prompt Manager node where you would put CLIP Text Encode. It takes the same CLIP input and gives the same CONDITIONING output, and it saves your prompt every time the workflow runs. Images that come out of that run are linked to the prompt automatically, from the metadata ComfyUI writes into the file.

There are six nodes under ComfyAssets &gt; Prompts: Classic, Focused (with a searchable library right on the node), Split, +/- (positive and negative as one pair), Text (outputs a STRING for workflows that need text) and Search List (runs every saved prompt that matches a search).

It works even if you never use our nodeYou don't have to rebuild your workflows. Prompt Manager reads the prompt out of the files themselves:

Your existing library. Run a scan from the workspace and it reads every image and video in your output folders (and any other folders you add), pulls out the positive and negative prompts, models and settings, and builds your library from them. Images made with plain CLIP Text Encode, or with other custom nodes, are included. Scans don't count as new runs.

New images. With "Save prompts from other workflows" on (it is by default), every new output of a workflow without a Prompt Manager node adds its prompt to the library as well.

Nothing gets guessed. When a file's metadata could belong to more than one prompt, Prompt Manager doesn't pick for you. The file waits in Needs review, where you choose the sampler path, link it to any prompt in your library, or leave it unresolved.

Organize what you've gotOnce your prompts are in, the workspace helps you sort them out.

Browse your whole output folder. Masonry, grid or list, with search, categories, filters and saved views. Images and videos sit side by side.

See how any image was made. The viewer shows the positive and negative prompts, tags, seed, steps, CFG, sampler and model next to the image. Send a prompt back to your canvas from there.

One positive prompt, many experiments. The Prompt library groups everything by positive prompt, so repeat runs and negative variants stay together instead of filling your list with near-duplicates.

Compare negatives term by term. See two negative variants side by side, with the terms one adds highlighted.

Auto-tag your images. Tag one image, a selection or your whole output with WD14 or JoyCaption, and review the suggestions before anything is saved. Auto-tags belong to the image, so they never change your prompt text.

Keep your tags and categories tidy. See every tag and category with how often it's used. Rename, merge and delete tags, and preview a category change before you apply it. Collections let you hand-pick sets of images on top of favorites and saved views.

InstallSearch for Prompt Manager in ComfyUI-Manager or the Comfy Registry, or clone it into ComfyUI/custom_nodes:

cd ComfyUI/custom_nodes/
git clone https://github.com/ComfyAssets/ComfyUI_PromptManager
pip install -r ComfyUI_PromptManager/requirements.txtRestart ComfyUI, then click PM in the top bar. ComfyUI and Python 3.12 or newer are required. Auto-tagging models are optional downloads, managed in System &gt; Auto-tagging.

Can't get the latest version from the Comfy Registry or ComfyUI-Manager? The Registry sometimes flags a release and holds it back. We've asked Comfy support what their guidelines for this are, and so far have only had vague replies, with a promise that more guidelines will be posted in the future. Until then, if the Registry or Manager doesn't offer the newest version, install it from GitHub with the git clone commands above. To update a clone later, run git pull in ComfyUI/custom_nodes/ComfyUI_PromptManager and restart ComfyUI.

Upgrading? Your library stays where it is until you choose to move it, and a one-time notice offers a scan that links your older images to their prompts. Back up first in System &gt; Backup &amp; export: going back to an older version isn't supported.

GitHub, full feature list and documentation: https://github.com/ComfyAssets/ComfyUI_PromptManager

Bug reports and ideas are welcome on GitHub issues.
