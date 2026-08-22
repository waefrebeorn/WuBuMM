"""Create a video with a spectrogram visualization from the generated WAV."""
import os, sys, time, subprocess, struct, wave, math

WAV_PATH  = "D:/WuBuMM_build/music_output/music3_30s.wav"
MP4_PATH  = "D:/WuBuMM_build/music_output/music3_30s_video.mp4"
SPEC_PATH = "D:/WuBuMM_build/music_output/spectrogram.png"

SAMPLE_RATE = 44100
N_FFT = 2048
HOP = N_FFT // 4
N_BINS = N_FFT // 2 + 1

VIDEO_FPS = 30
W, H = 960, 540

t0 = time.time()

def log(msg):
    print(f"[{time.time()-t0:.0f}s] {msg}", flush=True)

# ── Read WAV ──
log("Reading WAV...")
wf = wave.open(WAV_PATH, 'rb')
n_frames = wf.getnframes()
raw = wf.readframes(n_frames)
wf.close()
samples16 = struct.unpack('<' + 'h' * n_frames, raw)
samples_f32 = [s / 32768.0 for s in samples16]
log(f"  {n_frames} frames, {n_frames/SAMPLE_RATE:.1f}s")

# ── STFT (manual) ──
log("Computing STFT...")
w = [0.5 * (1 - math.cos(2*math.pi*i/(N_FFT-1))) for i in range(N_FFT)]
n_spec_frames = (len(samples_f32) - N_FFT) // HOP + 1
spec_db = []
spec_max = -1e10
spec_min = 1e10

for fi in range(n_spec_frames):
    start = fi * HOP
    chunk = [samples_f32[start+i] * w[i] for i in range(N_FFT)]
    mags = []
    for k in range(N_BINS):
        re = sum(chunk[j]*math.cos(2*math.pi*k*j/N_FFT) for j in range(N_FFT))
        im = sum(-chunk[j]*math.sin(2*math.pi*k*j/N_FFT) for j in range(N_FFT))
        mag = math.sqrt(re*re+im*im)/N_FFT
        mags.append(mag)
    db_row = [20*math.log10(max(m, 1e-12)) for m in mags]
    spec_db.append(db_row)
    smax = max(db_row)
    smin = min(db_row)
    if smax > spec_max: spec_max = smax
    if smin < spec_min: spec_min = smin

log(f"  STFT done: {n_spec_frames} frames, dB range [{spec_min:.1f}, {spec_max:.1f}]")

# Normalize to 0-1
spec_norm = []
for row in spec_db:
    spec_norm.append([(v - spec_min) / (spec_max - spec_min + 1e-12) for v in row])

# ── Save spectrogram as PNG using matplotlib ──
log("Plotting spectrogram...")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(W/100, H/100), dpi=100)
# Transpose for imshow: [freq_bins, time_frames]
spec_t = [[spec_norm[t][f] for t in range(n_spec_frames)] for f in range(N_BINS)]
# Flip so low freq at bottom
spec_flipped = spec_t[::-1]

extent_t = n_spec_frames
extent_f = N_BINS
ax.imshow(spec_flipped, aspect='auto', cmap='inferno', origin='upper',
          extent=[0, extent_t, 0, extent_f])

# y-axis: frequency in kHz
ytick_positions = [N_BINS - 1 - i for i in range(0, N_BINS, N_BINS//8)]
ytick_labels = [f"{int((N_BINS-1-i)*SAMPLE_RATE/N_FFT/1000)}" for i in ytick_positions]
ax.set_yticks(ytick_positions)
ax.set_yticklabels(ytick_labels)
ax.set_ylabel('kHz')
ax.set_xlabel('time (frames)')
ax.set_title('MiniMax-Music3 — Spectrogram')
plt.tight_layout()
plt.savefig(SPEC_PATH, dpi=100)
plt.close()
log(f"  Saved: {os.path.getsize(SPEC_PATH)/1024:.0f}KB")

# ── Create video: static spectrogram + audio ──
log("Creating video...")
dur = n_frames / SAMPLE_RATE

cmd = [
    'ffmpeg', '-y',
    '-loop', '1', '-i', SPEC_PATH,
    '-i', WAV_PATH,
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
    '-r', str(VIDEO_FPS),
    '-vf', f'scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2',
    '-c:a', 'aac', '-b:a', '192k',
    '-shortest',
    '-t', str(dur),
    MP4_PATH
]
r = subprocess.run(cmd, capture_output=True, text=True)
if r.returncode == 0 and os.path.exists(MP4_PATH):
    sz = os.path.getsize(MP4_PATH)
    log(f"Video created: {MP4_PATH} ({sz/1e6:.1f}MB)")
else:
    log(f"ffmpeg error: {r.stderr[-500:]}")
    # fallback: don't pad
    cmd2 = [
        'ffmpeg', '-y',
        '-loop', '1', '-i', SPEC_PATH,
        '-i', WAV_PATH,
        '-c:v', 'libx264',
        '-r', str(VIDEO_FPS),
        '-c:a', 'aac', '-b:a', '192k',
        '-shortest',
        '-t', str(dur),
        MP4_PATH
    ]
    r2 = subprocess.run(cmd2, capture_output=True, text=True)
    if r2.returncode == 0:
        sz = os.path.getsize(MP4_PATH)
        log(f"Video (no pad): {MP4_PATH} ({sz/1e6:.1f}MB)")
    else:
        log(f"Fallback failed too: {r2.stderr[-500:]}")

log(f"Done in {time.time()-t0:.1f}s")
