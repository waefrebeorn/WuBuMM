#!/usr/bin/env python3
"""
train_rvq_gpu.py — Train RVQ codebooks on GPU using ALL music audio.
Optimized for RTX 2080 SUPER (8GB VRAM).

Strategy:
1. Load Flow-VAE encoder to GPU
2. Stream audio files in batches, encode on GPU
3. Collect latents on CPU (they're small: 64-dim vectors)
4. Train RVQ codebooks using k-means + EMA on collected latents
5. Save rvq_codebooks.bin

Run: .venv_wubumm/Scripts/python.exe train_rvq_gpu.py
"""
import os
import sys
import json
import struct
import time
import numpy as np
import torch
import torchaudio
from pathlib import Path
from collections import defaultdict

# === Config ===
SAMPLE_RATE = 32000
RVQ_DIM = 64
RVQ_CODES_LAYER0 = 16384
RVQ_CODES_REST = 1024
EMA_GAMMA = 0.99
BATCH_SIZE = 65536
MAX_LATENTS = 500_000  # target latent vectors (enough for good codebooks)
AUDIO_BATCH = 32  # files to load at once
CHUNK_SECONDS = 10  # process audio in 10-second chunks on GPU

DAV_PATH = r"D:\1aivoice\WuBuMM\models\MiniMax-Music3\dav.pth"
MANIFEST = r"C:\Users\eman5\WuBuMM\.hermes\knowledge\audio_training_manifest.json"
OUT_DIR = r"C:\Users\eman5\WuBuMM\build\rvq_codebooks"

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {DEVICE}")
if DEVICE == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# === Flow-VAE Encoder (GPU) ===
class Snake(torch.nn.Module):
    def __init__(self, alpha_data):
        super().__init__()
        self.alpha = torch.nn.Parameter(alpha_data.clone())
    def forward(self, x):
        return x + (1.0 / self.alpha) * torch.sin(self.alpha * x) ** 2

class WNConv1d(torch.nn.Module):
    def __init__(self, in_ch, out_ch, kernel, stride=1):
        super().__init__()
        self.stride = stride
        self.kernel = kernel
        self.v = torch.nn.Parameter(torch.randn(out_ch, in_ch, kernel) * 0.1)
        self.g = torch.nn.Parameter(torch.ones(out_ch, 1, 1))
        self.b = torch.nn.Parameter(torch.zeros(out_ch))
    def forward(self, x):
        v_norm = self.v / (self.v.norm(dim=(1,2), keepdim=True) + 1e-8)
        w = self.g * v_norm
        pad = self.kernel // 2
        x = torch.nn.functional.pad(x, (pad, pad))
        return torch.nn.functional.conv1d(x, w, bias=self.b, stride=self.stride)

class ResBlock(torch.nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.snake1 = Snake(torch.ones(1, ch, 1))
        self.conv1 = torch.nn.Conv1d(ch, ch, 7, padding=3)
        self.snake2 = Snake(torch.ones(1, ch, 1))
        self.conv2 = torch.nn.Conv1d(ch, ch, 1)
    def forward(self, x):
        h = self.snake1(x)
        h = self.conv1(h)
        h = self.snake2(h)
        h = self.conv2(h)
        return x + h

class FlowVAEEncoder(torch.nn.Module):
    def __init__(self, dav):
        super().__init__()
        self.block0 = WNConv1d(1, 64, 7)
        self.block0.v.data = dav['encoder.block.0.weight_v']
        self.block0.g.data = dav['encoder.block.0.weight_g']
        self.block0.b.data = dav['encoder.block.0.bias']
        
        self.block1_res = torch.nn.ModuleList([ResBlock(64) for _ in range(3)])
        self.block1_conv = WNConv1d(64, 128, 4, stride=4)
        self.block2_res = torch.nn.ModuleList([ResBlock(128) for _ in range(3)])
        self.block2_conv = WNConv1d(128, 256, 8, stride=8)
        self.block3_res = torch.nn.ModuleList([ResBlock(256) for _ in range(3)])
        self.block3_conv = WNConv1d(256, 512, 16, stride=16)
        self.block4_res = torch.nn.ModuleList([ResBlock(512) for _ in range(3)])
        self.block4_conv = WNConv1d(512, 1024, 16, stride=16)
        self.block5_snake = Snake(dav['encoder.block.5.alpha'])
        self.block6 = WNConv1d(512, 1024, 3)
        self.block6.v.data = dav['encoder.block.6.weight_v']
        self.block6.g.data = dav['encoder.block.6.weight_g']
        self.block6.b.data = dav['encoder.block.6.bias']
        
        self.mean_proj = torch.nn.Conv1d(1024, 64, 1)
        self.mean_proj.weight.data = dav['mean_proj.weight']
        self.mean_proj.bias.data = dav['mean_proj.bias']
        
        self._load_weights(dav)
    
    def _load_weights(self, dav):
        # block0
        self.block0.v.data = dav['encoder.block.0.weight_v']
        self.block0.g.data = dav['encoder.block.0.weight_g']
        self.block0.b.data = dav['encoder.block.0.bias']
        
        block_configs = [
            (1, 64, self.block1_res, self.block1_conv),
            (2, 128, self.block2_res, self.block2_conv),
            (3, 256, self.block3_res, self.block3_conv),
            (4, 512, self.block4_res, self.block4_conv),
        ]
        
        for block_num, ch, modules, conv in block_configs:
            for i in range(3):
                prefix = f'encoder.block.{block_num}.block.{i}'
                modules[i].snake1.alpha.data = dav[f'{prefix}.block.0.alpha']
                g = dav[f'{prefix}.block.1.weight_g']
                v = dav[f'{prefix}.block.1.weight_v']
                v_norm = v / (v.norm(dim=(1,2), keepdim=True) + 1e-8)
                modules[i].conv1.weight.data = g.squeeze(-1).unsqueeze(-1) * v_norm
                modules[i].conv1.bias.data = dav[f'{prefix}.block.1.bias']
                modules[i].snake2.alpha.data = dav[f'{prefix}.block.2.alpha']
                g = dav[f'{prefix}.block.3.weight_g']
                v = dav[f'{prefix}.block.3.weight_v']
                v_norm = v / (v.norm(dim=(1,2), keepdim=True) + 1e-8)
                modules[i].conv2.weight.data = g.squeeze(-1).unsqueeze(-1) * v_norm
                modules[i].conv2.bias.data = dav[f'{prefix}.block.3.bias']
            
            final_snake = Snake(dav[f'encoder.block.{block_num}.block.3.alpha'])
            setattr(self, f'block{block_num}_final_snake', final_snake)
            
            conv_prefix = f'encoder.block.{block_num}.block.4'
            conv.v.data = dav[f'{conv_prefix}.weight_v']
            conv.g.data = dav[f'{conv_prefix}.weight_g']
            conv.b.data = dav[f'{conv_prefix}.bias']
    
    def forward(self, x):
        h = self.block0(x)
        for res in self.block1_res:
            h = res(h)
        h = self.block1_final_snake(h)
        h = self.block1_conv(h)
        for res in self.block2_res:
            h = res(h)
        h = self.block2_final_snake(h)
        h = self.block2_conv(h)
        for res in self.block3_res:
            h = res(h)
        h = self.block3_final_snake(h)
        h = self.block3_conv(h)
        for res in self.block4_res:
            h = res(h)
        h = self.block4_final_snake(h)
        h = self.block4_conv(h)
        h = self.block5_snake(h)
        h = self.block6(h)
        mu = self.mean_proj(h)
        return mu

def get_audio_files():
    """Get audio files prioritized by musical relevance."""
    with open(MANIFEST) as f:
        manifest = json.load(f)
    
    # Priority: music only (skip game audio, SFX for speed)
    priority = [
        'cleveland_album', 'donda_stems', 'other_music', 'midi_music',
        'rvc_models_audio', 'drum_kits', 'voice_converted',
    ]
    
    files = []
    for cat in priority:
        for p in manifest.get(cat, []):
            if os.path.exists(p):
                sz = os.path.getsize(p)
                if 500000 < sz < 300_000_000:  # 500KB to 300MB (full music tracks only)
                    files.append(p)
    
    # Deduplicate
    seen = set()
    unique = []
    for f in files:
        if f not in seen:
            seen.add(f)
            unique.append(f)
    
    return unique

def collect_latents_gpu(encoder, audio_paths, max_latents):
    """Extract latents on GPU using batched audio loading for speed."""
    all_latents = []
    total_seconds = 0
    resampler_cache = {}
    
    chunk_samples = CHUNK_SECONDS * SAMPLE_RATE
    target_samples = 30 * SAMPLE_RATE  # 30 seconds per batch load
    
    for i, path in enumerate(audio_paths):
        try:
            info = torchaudio.info(path)
            duration = min(info.num_frames / info.sample_rate, 180)  # max 3 min per file
            
            waveform, sr = torchaudio.load(path, num_frames=int(duration * info.sample_rate))
            
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            if sr != SAMPLE_RATE:
                if sr not in resampler_cache:
                    resampler_cache[sr] = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
                waveform = resampler_cache[sr](waveform)
            
            total_seconds += duration
            
            # Process in chunks on GPU
            with torch.no_grad():
                for start in range(0, waveform.shape[1], chunk_samples):
                    chunk = waveform[:, start:start+chunk_samples]
                    if chunk.shape[1] < SAMPLE_RATE:
                        continue
                    
                    chunk_gpu = chunk.unsqueeze(0).to(DEVICE)
                    latent = encoder(chunk_gpu)
                    latent_cpu = latent.squeeze(0).T.cpu().numpy()
                    all_latents.append(latent_cpu)
                    
                    total_latents = sum(l.shape[0] for l in all_latents)
                    if total_latents >= max_latents:
                        result = np.concatenate(all_latents, axis=0)[:max_latents]
                        print(f"  Reached {max_latents} latents after {i+1} files ({total_seconds/3600:.1f}h audio)")
                        return result
            
            if i % 50 == 0:
                total_latents = sum(l.shape[0] for l in all_latents)
                vram_used = torch.cuda.memory_allocated() / 1024**3 if DEVICE == 'cuda' else 0
                print(f"  [{i}/{len(audio_paths)}] {total_latents} latents, {total_seconds/3600:.1f}h audio, VRAM: {vram_used:.2f}GB")
                
        except Exception as e:
            continue
    
    result = np.concatenate(all_latents, axis=0) if all_latents else np.zeros((1, 64), dtype=np.float32)
    print(f"\nTotal: {result.shape[0]} latents from {total_seconds/3600:.1f}h audio")
    return result

def train_rvq(latents):
    """Train RVQ codebooks with k-means + EMA."""
    print(f"\n=== TRAINING RVQ ===")
    print(f"Latents: {latents.shape}")
    
    codebooks = []
    residual = latents.copy()
    layer_sizes = [RVQ_CODES_LAYER0] + [RVQ_CODES_REST] * 7
    
    for layer in range(8):
        k = layer_sizes[layer]
        print(f"\n--- Layer {layer}: {k} codes ---")
        
        # K-means init
        from sklearn.cluster import MiniBatchKMeans
        sample_idx = np.random.choice(residual.shape[0], size=min(500000, residual.shape[0]), replace=False)
        sample = residual[sample_idx]
        
        print(f"  K-means init...")
        kmeans = MiniBatchKMeans(n_clusters=k, max_iter=20, batch_size=10000, random_state=42)
        kmeans.fit(sample)
        codebook = kmeans.cluster_centers_.astype(np.float32)
        
        # EMA refinement
        ema_count = np.ones(k, dtype=np.float32) * 100
        ema_sum = codebook.copy() * 100
        
        for epoch in range(5):
            perm = np.random.permutation(residual.shape[0])
            for batch_start in range(0, residual.shape[0], BATCH_SIZE):
                batch_end = min(batch_start + BATCH_SIZE, residual.shape[0])
                idx = perm[batch_start:batch_end]
                batch = residual[idx]
                
                dists = np.sum(batch**2, axis=1, keepdims=True) + np.sum(codebook**2, axis=1) - 2 * batch @ codebook.T
                labels = np.argmin(dists, axis=1)
                
                for c in range(k):
                    mask = labels == c
                    n = mask.sum()
                    if n > 0:
                        ema_count[c] = EMA_GAMMA * ema_count[c] + (1 - EMA_GAMMA) * n
                        ema_sum[c] = EMA_GAMMA * ema_sum[c] + (1 - EMA_GAMMA) * batch[mask].sum(axis=0)
                
                codebook = ema_sum / (ema_count[:, None] + 1e-8)
                
                dead = ema_count < 2
                if dead.any():
                    ridx = np.random.choice(residual.shape[0], size=dead.sum(), replace=False)
                    codebook[dead] = residual[ridx]
                    ema_count[dead] = 100
                    ema_sum[dead] = codebook[dead] * 100
            
            # Metrics
            all_labels = np.zeros(residual.shape[0], dtype=np.int32)
            for i in range(0, residual.shape[0], BATCH_SIZE):
                end = min(i+BATCH_SIZE, residual.shape[0])
                chunk = residual[i:end]
                dists = np.sum(chunk**2, axis=1, keepdims=True) + np.sum(codebook**2, axis=1) - 2 * chunk @ codebook.T
                all_labels[i:end] = np.argmin(dists, axis=1)
            
            usage = np.bincount(all_labels, minlength=k)
            p = usage / usage.sum()
            p = p[p > 0]
            perp = np.exp(-np.sum(p * np.log(p)))
            util = (usage > 0).sum() / k * 100
            print(f"  Epoch {epoch}: perplexity={perp:.1f}/{k}, util={util:.1f}%")
        
        codebooks.append(codebook.astype(np.float32))
        
        # Compute residual
        for i in range(0, residual.shape[0], BATCH_SIZE):
            end = min(i+BATCH_SIZE, residual.shape[0])
            chunk = residual[i:end]
            dists = np.sum(chunk**2, axis=1, keepdims=True) + np.sum(codebook**2, axis=1) - 2 * chunk @ codebook.T
            labels = np.argmin(dists, axis=1)
            residual[i:end] -= codebook[labels]
        
        avg_norm = np.mean(np.sqrt(np.sum(residual**2, axis=1)))
        print(f"  Done. Residual norm: {avg_norm:.6f}")
    
    return codebooks

def save_codebooks(codebooks, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    layer_sizes = [RVQ_CODES_LAYER0] + [RVQ_CODES_REST] * 7
    
    with open(path, 'wb') as f:
        f.write(struct.pack('<I', 0x51565277))
        f.write(struct.pack('<I', 1))
        f.write(struct.pack('<I', 8))
        f.write(struct.pack('<I', 64))
        f.write(struct.pack('<8I', *layer_sizes))
        for i, cb in enumerate(codebooks):
            f.write(cb.tobytes())
            print(f"  Layer {i}: {cb.shape} ({cb.nbytes/1024/1024:.1f} MB)")
    
    print(f"\nSaved: {path} ({os.path.getsize(path)/1024/1024:.1f} MB)")

def load_codebooks(path):
    """Load codebooks from binary file."""
    with open(path, 'rb') as f:
        magic = struct.unpack('<I', f.read(4))[0]
        assert magic == 0x51565277, f"Bad magic: {magic:#x}"
        version = struct.unpack('<I', f.read(4))[0]
        num_layers = struct.unpack('<I', f.read(4))[0]
        dim = struct.unpack('<I', f.read(4))[0]
        sizes = struct.unpack(f'<{num_layers}I', f.read(num_layers * 4))
        
        codebooks = []
        for s in sizes:
            cb = np.frombuffer(f.read(s * dim * 4), dtype=np.float32).reshape(s, dim)
            codebooks.append(cb)
        
    return codebooks, dim


def main():
    print("=" * 60)
    print("RVQ MASTER TRAINER — GPU Accelerated")
    print("=" * 60)
    
    # Load encoder to GPU
    print("\nLoading Flow-VAE encoder...")
    dav = torch.load(DAV_PATH, map_location='cpu', weights_only=False)
    encoder = FlowVAEEncoder(dav)
    encoder.eval()
    encoder.to(DEVICE)
    del dav
    print(f"Encoder on {DEVICE}")
    
    # Get audio files
    audio_paths = get_audio_files()
    print(f"Audio files: {len(audio_paths)}")
    
    # Collect latents on GPU
    print("\n=== COLLECTING LATENTS (GPU) ===")
    latents = collect_latents_gpu(encoder, audio_paths, MAX_LATENTS)
    print(f"Latents: {latents.shape}")
    
    # Free GPU memory
    del encoder
    torch.cuda.empty_cache()
    
    # Train RVQ
    codebooks = train_rvq(latents)
    
    # Save
    out_path = os.path.join(OUT_DIR, "rvq_codebooks.bin")
    save_codebooks(codebooks, out_path)
    
    print("\n=== COMPLETE ===")

if __name__ == '__main__':
    main()
