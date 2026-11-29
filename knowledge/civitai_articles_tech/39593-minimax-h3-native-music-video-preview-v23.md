# MiniMax H3 Native Music Video Preview v23

_query: MiniMax H3_

ComfyUI workflow that turns a song and reference images into an editable music video. Every shot is LLM-directed. Whisper transcribes the selected audio, then Qwen interprets the song’s mood and subtext, develops a visual treatment, and writes individual prompts for all three types of footage:

A-roll: Qwen directs the singer’s location, framing, and performance. MiniMax H3 uses the matching section of the original song to drive the singing.

B-roll: Qwen stages fresh candid moments with new framing, blocking, and action, using the supplied images for visual continuity.

C-roll: Qwen develops connected cinematic story beats that build toward a visible payoff, drawing on the song’s emotional arc.

ComfyUI calculates the clip durations and placements, sends the references directly to MiniMax H3, and runs a second pass for refinement and upscaling.

Then the Apex Timeline Editor turns the generated clips into a video edit you can open right inside ComfyUI. It automatically lays out the singing, candid footage, and story scenes on three video tracks, with the original song underneath. You can preview the cut, move and trim clips, fine-tune where shots land against the music, and export the finished video from the same workflow.
