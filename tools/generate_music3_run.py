import sys, os, json, time
if 'PYTHONPATH' in os.environ: del os.environ['PYTHONPATH']
import torch
from diffusers.modular_pipelines.minimax_music3 import MiniMaxMusic3ModularPipeline

print('Loading pipeline...')
t0 = time.time()
pipe = MiniMaxMusic3ModularPipeline.from_pretrained(
    'D:/1aivoice/WuBuMM/models/MiniMax-Music3',
    trust_remote_code=True,
)
print(f'Loaded in {time.time()-t0:.1f}s')

# Generate with both prompt AND lyrics
print('Generating 30s...')
t0 = time.time()
result = pipe(
    prompt='Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate. Soft female vocals, fingerpicked guitar, soft piano, brushed drums, upright bass.',
    lyrics="""[verse 1]
Morning light filtering through the pine
Every quiet street is yours and mine
The world is waking up to something new
And every morning I wake up to you

[chorus]
Softly the world begins to breathe
Colors blooming underneath the trees
We are dancing in the morning light
Everything about this feels right

[verse 2]
Golden rays across the kitchen floor
I keep finding reasons to love you more
The coffee warm the radio plays
We living in the best of days

[chorus]
Softly the world begins to breathe
Colors blooming underneath the trees
We are dancing in the morning light
Everything about this feels right

[bridge]
And when the evening comes down slow
We watch the sky put on its show
Every star a wish we made
Every moment wont fade

[chorus]
Softly the world begins to breathe
Colors blooming underneath the trees
We are dancing in the morning light
Everything about this feels right

[outro]
Morning light filtering through the pine
Every quiet street is yours and mine""",
    num_inference_steps=20,
    guidance_scale=3.0,
    seed=42,
)
print(f'Generation done in {time.time()-t0:.1f}s')
print(f'Result type: {type(result)}')

# Save
from scipy.io import wavfile
import numpy as np
audio = result.audio
sr = 44100
if hasattr(audio, 'sample_rate'): sr = audio.sample_rate
if hasattr(audio, 'numpy'): data = audio.numpy()
elif isinstance(audio, np.ndarray): data = audio
else: data = np.array(audio, dtype=np.float32)

if sr == 32000:
    data = torch.from_numpy(data).float()
    data = torch.nn.functional.interpolate(data.unsqueeze(0).unsqueeze(0), size=1323000, mode='linear').squeeze().numpy()
    sr = 44100
elif sr != 44100:
    data = torch.from_numpy(data).float()
    target = int(30 * 44100)
    data = torch.nn.functional.interpolate(data.unsqueeze(0).unsqueeze(0), size=target, mode='linear').squeeze().numpy()
    sr = 44100

os.makedirs('D:/WuBuMM_build/music_output', exist_ok=True)
out = 'D:/WuBuMM_build/music_output/music3_30s.wav'
wavfile.write(out, sr, data.astype(np.float32))
print(f'Saved: {out} ({len(data)} samples, {len(data)/sr:.1f}s)')
print(f'Max amplitude: {np.abs(data).max():.4f}')
