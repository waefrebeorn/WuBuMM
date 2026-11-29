# EVA_XL-6 on SDXL: Testing Natural Facial Harmony & Skin Texture with epiCRealism XL

Why I Tested EVA_XL-6

After dialing in my earlier versions and running tests in Stable Diffusion WebUI Forge with epiCRealism XL, I trained EVA_XL-6 on SDXL in Concept mode across a larger dataset (**802 images**, 18 epochs, 3,500 steps). The goal was simple: keep natural facial proportions, candid expressions, and genuine skin texture without plastic smoothing or one-face lock-in.

Training Curve &amp; Checkpoints

During training, the smoothed loss curve stayed steady all the way through 3,500 steps, with late checkpoints finishing cleanly E8: 0.1056, E9: 0.09996, E10: 0.1002). Rather than relying on a single number, comparing checkpoints and testing them in a real generation workflow matters most:

- Early epochs E1E4) already capture the core structure and lighting without heavy distortion.

- Late checkpoints E9E10) hold clean facial balance and subtle micro-details when paired with a realistic SDXL checkpoint.

Running at Strength 1.0 in Forge

A nice surprise with EVA_XL-6 is how cleanly it holds up even at weight 1.0 on epiCRealism XL (tested around 40 steps with SDE-style samplers like DPM++ 2M SDE):

- Natural skin &amp; micro-detail: pores, freckles, slight asymmetry, and natural lip/eye detail stay intact instead of turning into airbrushed doll skin.

- Lighting &amp; candid feel: window light, warm rim highlights on hair, and unposed expressions come through naturally without looking overly staged.

- Room to tune: 1.0 gives strong character and presence, while 0.6–0.85 works great when blending other LoRAs or tighter scene constraints.

Takeaway

For realistic SDXL portraits where you want natural facial harmony rather than over-processed perfection, EVA_XL-6 paired with epiCRealism XL gives a very grounded, lifelike result. If you try it out, test a couple of weights around 0.6–1.0 and see which balance fits your prompt and lighting best.
