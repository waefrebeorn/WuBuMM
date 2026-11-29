# Free AI Ghost Mannequin + 360° Product Video in ComfyUI (Flux 2 Klein + MiniMax H3) Workflow

_query: MiniMax H3_

Turn one ordinary clothing photo (like a jacket on a hanger from an eBay listing) into a hollow ghost mannequin product photo and a full 360° spin video. Everything runs in ComfyUI with free, open models: Flux 2 Klein 9B, SAM 3 and MiniMax H3 with the 360 Orbit LoRA.

▶️ Video tutorial: 

📖 Full written guide: pixelailabs.com/blog/ai-ghost-mannequin-comfyui-360-product-video
📦 Workflow: JSON file is in the attachments of this article.

What you getA hollow ghost mannequin photo of the front and the back of your garment, on a white background, always square.

A seamless 360° spin video of the garment (90 frames, 24 fps).

What you need1. Custom nodesOpen ComfyUI Manager, click Install Missing Custom Nodes, then restart ComfyUI. The workflows use:

ComfyUI-SAM3

ComfyUI_LayerStyle

ComfyUI-Easy-Use

ComfyUI_essentials

WAS Node Suite

rgthree-comfy

comfyui-art-venture

2. Models for the ghost mannequin (Flux 2 Klein)flux-2-klein-9b-fp8.safetensors → models/diffusion_models

qwen_3_8b_fp8mixed.safetensors → models/text_encoders

flux2-vae.safetensors → models/vae

sam3.pt (SAM 3) → models/sam3

3. Models for the 360 spin (MiniMax H3)minimax_h3_hybrid_fl2va_ref2va_b15-49-int8.safetensors → models/diffusion_models

qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors → models/text_encoders

minimax_h3_video_vae_int8_convrot.safetensors → models/vae

minimax_h3_audio_vae_fp32.safetensors → models/vae

360 Orbit LoRA by Pablo Dawson (minimax_h3_flf2v_lora_v1.safetensors) → models/loras/h3

Part 1: Make the ghost mannequinWorkflow: image_flux2_klein_image_edit_9b_base.json

Step 1: Load your photoOpen the workflow and paste your garment photo into the Load Image node (Ctrl+V works). Any shape is fine: SAM 3 finds the garment and the output is always square.

Step 2: Check the settingsCFG 1, 4 steps, sampler euler

Input size 2 MP (use 4 MP if the garment has small text or a logo)

Step 3: Write the first pass promptSwap "jacket" for your garment (shirt, hoodie, jersey...):

put the exact jacket from picture 1 in the center of the image and on a front-facing mannequin on a white background.Step 4: Keep the second pass promptThe second pass removes the mannequin. It uses the first pass and your original photo as references:

remove the mannequin, keeping the garment's shape as a hollow ghost-mannequin product photo.Step 5: Run it, then do the backClick Run. Your hollow front saves as front-garment_XXXXX.png. Then load the back photo of the garment, change front-facing to back-facing in the first pass prompt and run again.

Part 2: Make the 360° spinWorkflow: video_minimax_h3_r2v.json

Step 6: Load the front and the backHollow front → first Load Image (Picture 1)

Hollow back → second Load Image (Picture 2)

Keep this order. If you swap them, the spin can stop at 180°.

Step 7: Check the settingsAspect 1:1, 90 frames (about 3.75 s at 24 fps)

28 steps, euler / beta

360 Orbit LoRA at 1.0, no turbo LoRA

ref_image_size: match

Resolution: 0.4 MP for a quick draft, 0.9 MP for the final

Step 8: Run itThe prompt is already in the workflow. Click Run and you get a full 360° spin that starts and ends on the front. Here is the full prompt if you want to use it in your own setup:

subject_definitions:
&lt;Subject 1&gt; is the same person, object, or complete frozen arrangement shown in &lt;Picture 1&gt; and &lt;Picture 2&gt;. &lt;Picture 1&gt; defines the front-facing appearance and initial captured state. &lt;Picture 2&gt; defines the rear-facing appearance of that same subject in that same captured state. Both images describe one consistent subject, including its identity, geometry, proportions, materials, clothing, pose, and any accompanying objects.
&lt;Subject 2&gt; is the seamless white background shown in &lt;Picture 1&gt;.
&lt;Picture 1&gt; is the front-view reference and the composition anchor for the beginning and end of [Shot 1].
&lt;Picture 2&gt; is the rear-view reference and the viewpoint anchor for the halfway point of the camera orbit in [Shot 1].

summary:
[keyframe completion + reference generation] A single continuous shot captures &lt;Subject 1&gt; in one frozen instant against &lt;Subject 2&gt;. Only the camera moves, completing one full 360-degree orbit. The shot begins with the front view established by &lt;Picture 1&gt;, reveals the rear appearance established by &lt;Picture 2&gt; halfway through, and returns to the original front view at the end.

retention_analysis:
&lt;Subject 1&gt; (appears throughout [Shot 1]): fully_preserved - preserve the same identity, shape, proportions, pose, materials, clothing, and arrangement throughout. Use &lt;Picture 1&gt; for front-facing details and &lt;Picture 2&gt; for rear-facing details.
&lt;Subject 2&gt; (appears throughout [Shot 1]): fully_preserved - retain the same seamless white background throughout.
&lt;Picture 1&gt; ([Shot 1] opening and closing front-view anchor): fully_preserved - retain the referenced front appearance and opening composition when the camera returns to its starting viewpoint.
&lt;Picture 2&gt; ([Shot 1] halfway rear-view anchor): fully_preserved - retain the referenced rear appearance when the camera reaches the opposite viewpoint.

detailed_description:
The video retains the natural appearance, materials, and lighting of the references, with the subject clearly visible against a seamless white background.

[Shot 1] One frozen instant. Only the camera moves. In a continuous 360 orbit. Preserve every person and object in exactly the same white background, orientation, shape and pose throughout the shot. Airborne objects remain suspended at the captured height and angle: no wobbling, shaking, spinning, drifting, falling or continued action. Keep faces, hands, clothing, liquids and the background motionless while retaining their natural appearance. Camera parallax is the only source of apparent movement. No cuts, zoom, morphing or added objects.

The shot begins from the front-view composition established by &lt;Picture 1&gt;, showing &lt;Subject 1&gt; in its captured pose and arrangement against &lt;Subject 2&gt;. Preserve the visible identity, silhouette, proportions, surface details, colors, clothing, accessories, and positions of all existing elements. Treat &lt;Picture 1&gt; and &lt;Picture 2&gt; as complementary views of this one frozen subject.

The camera follows a smooth circular path around &lt;Subject 1&gt; at a constant height, radius, focal length, and angular speed. Keep the same orbit center and maintain consistent framing. The camera remains directed toward the subject throughout. Its travel reveals the front, one side, the back, the opposite side, and finally the front again.

At the halfway point, after 180 degrees of camera travel, the rear-facing appearance corresponds to &lt;Picture 2&gt;. Use that reference for the subject's actual back-facing geometry, rear silhouette, rear surfaces, clothing construction, and other visible rear details. These features belong to the same subject from the opening frame and become visible naturally as the camera travels.

Between the supplied viewpoints, maintain coherent three-dimensional geometry and continuous surface appearance. Every element keeps its fixed position and orientation in the scene. Changes in visible silhouette, overlap, perspective, and occlusion arise solely from the camera observing the frozen arrangement from successive angles. Preserve the captured spatial relationships among all people, objects, and suspended elements.

Complete exactly one uninterrupted 360-degree orbit over the shot's full duration. The final view returns to the front appearance and composition established by &lt;Picture 1&gt;, with the same captured pose, arrangement, and framing. The scene remains silent throughout.

overall_soundscape:
Silence. No dialogue, ambience, or sound effects.

non_diegetic_music:
N/ATipsSpin stops at 180°? Make sure the front is Picture 1 and the back is Picture 2.

Output not square? Check that Image Size By Longer Side feeds the latent and the scheduler. Try clothing as the SAM 3 prompt.

Logo changed? Raise the input to 4 MP and use your sharpest photo.

Credits360 Orbit LoRA by Pablo Dawson. Flux 2 Klein by Black Forest Labs. MiniMax H3 and SAM 3 run natively or through the open source nodes listed above.

More from PixelAI Labs🌐 More free workflows: pixelailabs.com/comfyui-workflows

🚀 AI Influencer Pro: build one consistent AI character, train her LoRA, and make Krea 2 photos and H3 talking videos. See the course

▶️ YouTube: @BonnieAILab · 𝕏 @pixelailabs · Instagram @pixelai.labs
