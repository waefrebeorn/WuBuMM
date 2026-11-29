# How to use Motion Boost v1 with Wan 2.2 I2V A14B (high-noise LoRA)

_query: Wan 2.2_

Motion Boost v1 is a small LoRA that only touches the high-noise expert of Wan 2.2 I2V A14B. It was trained on motion-capture renders (CMU Graphics Lab database on neutral adult 3D characters) and CC BY real-world clips, so it carries no art style and no identities. It nudges how bodies move and leaves the look of your first frame alone.

1. Where it goes in ComfyUIWan 2.2 I2V A14B runs two experts: a high-noise model for the first steps (layout and motion) and a low-noise model for the rest (detail). Motion lives in the high-noise part, so:

Load the high-noise model (wan2.2_i2v_high_noise_14B_...).

If you use a 4-step / few-step distill LoRA, load it first.

Add a Load LoRA node after it (the one with only model as input and output; internal name LoraLoaderModelOnly) and pick motion_boost_v1_wan22_i2v_high.safetensors, strength 0.8.

Do not add it to the low-noise model. It was not trained for it and only softens detail there.

Everything else (sampler split, shift, CFG) stays as in your usual workflow.

2. Weight0.6: slightly more motion, safest for faces and hands

0.8: recommended. Turns finish, dance and floor moves get bigger

1.0: most motion; check hands and fast limbs

3. What changes (same first frame, same prompt, same seed, 1280x720, 5 s, 4 steps)We measured the average change between consecutive frames (higher = more movement). Without the LoRA → with it at 0.8:

Dance (red dress, spinning): 2.75 → 3.79. One extra turn, wider skirt, face and hands kept

Cooking (knife work): 4.58 → 5.31. Faster hands, finger count kept

Front kick: 4.01 → 4.29. About the same

Galloping horse: 14.01 → 14.62. About the same

Biggest gains: dance, breakdance floor moves and handstands (the body stays intact instead of folding). Little change: martial arts, animals and everyday motion that Wan already does well.

4. Known limitsTrained at 640x368 / 49 frames, so the effect is softer at 720p and above.

Later epochs of the same run learned the mocap camera and began moving the camera mid-shot. Only epoch 2 is released for that reason. If you see a camera drift, lower the weight to 0.6.

5. CreditsCMU Graphics Lab Motion Capture Database (free for all uses, please credit) and VideoUFO (CC BY). Base: Wan 2.2 (Apache-2.0). Trained with kohya-ss/musubi-tuner, rank 32, timesteps 900-1000.

Model page: https://civitai.com/models/3060163
