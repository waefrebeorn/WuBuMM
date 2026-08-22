#!/usr/bin/env python3
"""
train_rvq_real.py — Extract REAL latents from audio using Flow-VAE encoder,
then train RVQ codebooks. Uses all available audio data.

Output: rvq_codebooks.bin (C11-compatible)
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

# === Config ===
SAMPLE_RATE = 32000
RVQ_DIM = 64
RVQ_CODES_LAYER0 = 16384
RVQ_CODES_REST = 1024
EMA_GAMMA = 0.99
BATCH_SIZE = 65536
MAX_LATENTS = 2_000_000  # target number of latent vectors
MAX_AUDIO_SECONDS = 3600  # max 1 hour of audio per file (skip very long files)
CHUNK_SECONDS = 10  # process audio in 10-second chunks

DAV_PATH = r"D:\1aivoice\WuBuMM\models\MiniMax-Music3\dav.pth"
MANIFEST = r"C:\Users\eman5\WuBuMM\.hermes\knowledge\audio_training_manifest.json"
OUT_DIR = r"C:\Users\eman5\WuBuMM\build\rvq_codebooks"

# === Flow-VAE Encoder ===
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
        
        # block0: WNConv1d(1, 64, 7)
        self.block0 = WNConv1d(1, 64, 7)
        self.block0.v.data = dav['encoder.block.0.weight_v']
        self.block0.g.data = dav['encoder.block.0.weight_g']
        self.block0.b.data = dav['encoder.block.0.bias']
        
        # block1: 3x ResBlock(64) + final Snake(64) + WNConv1d(64→128, s4)
        self.block1_res = torch.nn.ModuleList([ResBlock(64) for _ in range(3)])
        self.block1_conv = WNConv1d(64, 128, 4, stride=4)  # block.4 in dav
        
        # block2: 3x ResBlock(128) + final Snake(128) + WNConv1d(128→256, s8)
        self.block2_res = torch.nn.ModuleList([ResBlock(128) for _ in range(3)])
        self.block2_conv = WNConv1d(128, 256, 8, stride=8)
        
        # block3: 3x ResBlock(256) + final Snake(256) + WNConv1d(256→512, s16)
        self.block3_res = torch.nn.ModuleList([ResBlock(256) for _ in range(3)])
        self.block3_conv = WNConv1d(256, 512, 16, stride=16)
        
        # block4: 3x ResBlock(512) + final Snake(512) + WNConv1d(512→1024, s16)
        self.block4_res = torch.nn.ModuleList([ResBlock(512) for _ in range(3)])
        self.block4_conv = WNConv1d(512, 1024, 16, stride=16)
        
        # block5: Snake(1024)
        self.block5_snake = Snake(dav['encoder.block.5.alpha'])
        
        # block6: WNConv1d(512, 1024, 3)
        self.block6 = WNConv1d(512, 1024, 3)
        self.block6.v.data = dav['encoder.block.6.weight_v']
        self.block6.g.data = dav['encoder.block.6.weight_g']
        self.block6.b.data = dav['encoder.block.6.bias']
        
        # mean_proj: Conv1d(1024, 64, 1)
        self.mean_proj = torch.nn.Conv1d(1024, 64, 1)
        self.mean_proj.weight.data = dav['mean_proj.weight']
        self.mean_proj.bias.data = dav['mean_proj.bias']
        
        # Load resblock weights
        self._load_resblocks(dav)
    
    def _load_resblocks(self, dav):
        """Load all resblock weights from dav.pth."""
        # Structure: encoder.block.{N}.block.{M}.block.{K}.{param}
        # N = block index (1-4 for resblock groups)
        # M = res unit index (0-3)
        # K = 0 (snake1), 1 (conv1), 2 (snake2), 3 (conv2)
        # Plus: encoder.block.{N}.block.3.alpha (final snake after all 4 res units)
        # Plus: encoder.block.{N}.block.4.{weight_v,weight_g,bias} (strided conv)
        
        block_configs = [
            (1, 64, self.block1_res, self.block1_conv),
            (2, 128, self.block2_res, self.block2_conv),
            (3, 256, self.block3_res, self.block3_conv),
            (4, 512, self.block4_res, self.block4_conv),
        ]
        
        for block_num, ch, modules, conv in block_configs:
            # 3 res units per block (indices 0, 1, 2)
            for i in range(3):
                prefix = f'encoder.block.{block_num}.block.{i}'
                # snake1: .block.0.alpha
                modules[i].snake1.alpha.data = dav[f'{prefix}.block.0.alpha']
                # conv1: .block.1.{weight_g, weight_v, bias}
                g = dav[f'{prefix}.block.1.weight_g']
                v = dav[f'{prefix}.block.1.weight_v']
                v_norm = v / (v.norm(dim=(1,2), keepdim=True) + 1e-8)
                modules[i].conv1.weight.data = g.squeeze(-1).unsqueeze(-1) * v_norm
                modules[i].conv1.bias.data = dav[f'{prefix}.block.1.bias']
                # snake2: .block.2.alpha
                modules[i].snake2.alpha.data = dav[f'{prefix}.block.2.alpha']
                # conv2: .block.3.{weight_g, weight_v, bias}
                g = dav[f'{prefix}.block.3.weight_g']
                v = dav[f'{prefix}.block.3.weight_v']
                v_norm = v / (v.norm(dim=(1,2), keepdim=True) + 1e-8)
                modules[i].conv2.weight.data = g.squeeze(-1).unsqueeze(-1) * v_norm
                modules[i].conv2.bias.data = dav[f'{prefix}.block.3.bias']
            
            # Final snake: .block.3.alpha (after all 3 res units)
            final_snake = Snake(dav[f'encoder.block.{block_num}.block.3.alpha'])
            setattr(self, f'block{block_num}_final_snake', final_snake)
            
            # Strided conv: .block.4 (upchannels)
            conv_prefix = f'encoder.block.{block_num}.block.4'
            conv.v.data = dav[f'{conv_prefix}.weight_v']
            conv.g.data = dav[f'{conv_prefix}.weight_g']
            conv.b.data = dav[f'{conv_prefix}.bias']
    
    def forward(self, x):
        # x: [B, 1, T]
        h = self.block0(x)           # → 64ch
        for res in self.block1_res:  # 3x res at 64ch
            h = res(h)
        h = self.block1_final_snake(h)
        h = self.block1_conv(h)      # → 128ch
        for res in self.block2_res:  # 3x res at 128ch
            h = res(h)
        h = self.block2_final_snake(h)
        h = self.block2_conv(h)      # → 256ch
        for res in self.block3_res:  # 3x res at 256ch
            h = res(h)
        h = self.block3_final_snake(h)
        h = self.block3_conv(h)      # → 512ch
        for res in self.block4_res:  # 3x res at 512ch
            h = res(h)
        h = self.block4_final_snake(h)
        h = self.block4_conv(h)      # → 1024ch
        h = self.block5_snake(h)
        h = self.block6(h)           # → 1024ch
        mu = self.mean_proj(h)       # → 64ch
        return mu  # [B, 64, T']

def get_audio_files():
    """Get prioritized audio files."""
    with open(MANIFEST) as f:
        manifest = json.load(f)
    
    priority = [
        'cleveland_album', 'donda_stems', 'other_music', 'midi_music',
        'rvc_models_audio', 'drum_kits', 'voice_converted', 'game_audio', 'sound_effects'
    ]
    
    files = []
    for cat in priority:
        for p in manifest.get(cat, []):
            if os.path.exists(p) and 10000 < os.path.getsize(p) < 500_000_000:
                files.append(p)
    
    # Deduplicate
    seen = set()
    unique = []
    for f in files:
        if f not in seen:
            seen.add(f)
            unique.append(f)
    
    return unique

def collect_latents(encoder, audio_paths, max_latents):
    """Extract latent vectors from audio files."""
    all_latents = []
    total_seconds = 0
    
    resampler_cache = {}
    
    for i, path in enumerate(audio_paths):
        try:
            # Load audio metadata first
            info = torchaudio.info(path)
            duration = info.num_frames / info.sample_rate
            
            if duration > MAX_AUDIO_SECONDS:
                # For long files, only use first MAX_AUDIO_SECONDS
                duration = MAX_AUDIO_SECONDS
            
            total_seconds += duration
            
            # Load audio
            waveform, sr = torchaudio.load(path, num_frames=int(duration * info.sample_rate))
            
            # Mono
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            # Resample
            if sr != SAMPLE_RATE:
                if sr not in resampler_cache:
                    resampler_cache[sr] = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
                waveform = resampler_cache[sr](waveform)
            
            # Process in chunks
            chunk_samples = CHUNK_SECONDS * SAMPLE_RATE
            with torch.no_grad():
                for start in range(0, waveform.shape[1], chunk_samples):
                    chunk = waveform[:, start:start+chunk_samples]
                    if chunk.shape[1] < SAMPLE_RATE:  # skip chunks < 1 second
                        continue
                    
                    # Encode
                    latent = encoder(chunk.unsqueeze(0))  # [1, 64, T']
                    # Transpose to [T', 64]
                    latent = latent.squeeze(0).T.numpy()
                    all_latents.append(latent)
                    
                    total_latents = sum(l.shape[0] for l in all_latents)
                    if total_latents >= max_latents:
                        print(f"  Reached {max_latents} latents after {i+1} files")
                        result = np.concatenate(all_latents, axis=0)[:max_latents]
                        return result
            
            if i % 50 == 0:
                total_latents = sum(l.shape[0] for l in all_latents)
                print(f"  [{i}/{len(audio_paths)}] {total_latents} latents, {total_seconds/3600:.1f}h audio")
                
        except Exception as e:
            if i % 100 == 0:
                print(f"  [{i}] ERROR: {path[:50]}: {e}")
            continue
    
    result = np.concatenate(all_latents, axis=0) if all_latents else np.zeros((1, 64), dtype=np.float32)
    print(f"\nTotal: {result.shape[0]} latents from {total_seconds/3600:.1f}h audio")
    return result

def train_rvq(latents):
    """Train RVQ codebooks."""
    print(f"\n=== TRAINING RVQ ===")
    print(f"Latents: {latents.shape}")
    
    codebooks = []
    residual = latents.copy()
    layer_sizes = [RVQ_CODES_LAYER0] + [RVQ_CODES_REST] * 7
    
    for layer in range(8):
        k = layer_sizes[layer]
        print(f"\n--- Layer {layer}: {k} codes ---")
        
        # K-means init using mini-batch for speed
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
                
                # Nearest neighbor
                dists = np.sum(batch**2, axis=1, keepdims=True) + np.sum(codebook**2, axis=1) - 2 * batch @ codebook.T
                labels = np.argmin(dists, axis=1)
                
                # EMA update
                for c in range(k):
                    mask = labels == c
                    n = mask.sum()
                    if n > 0:
                        ema_count[c] = EMA_GAMMA * ema_count[c] + (1 - EMA_GAMMA) * n
                        ema_sum[c] = EMA_GAMMA * ema_sum[c] + (1 - EMA_GAMMA) * batch[mask].sum(axis=0)
                
                codebook = ema_sum / (ema_count[:, None] + 1e-8)
                
                # Dead code reinit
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
    """Save in C11-compatible format."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    layer_sizes = [RVQ_CODES_LAYER0] + [RVQ_CODES_REST] * 7
    
    with open(path, 'wb') as f:
        f.write(struct.pack('<I', 0x51565277))  # magic "wRVQ"
        f.write(struct.pack('<I', 1))  # version
        f.write(struct.pack('<I', 8))  # num_layers
        f.write(struct.pack('<I', 64))  # dim
        f.write(struct.pack('<8I', *layer_sizes))
        
        for i, cb in enumerate(codebooks):
            f.write(cb.tobytes())
            print(f"  Layer {i}: {cb.shape} ({cb.nbytes/1024/1024:.1f} MB)")
    
    print(f"\nSaved: {path} ({os.path.getsize(path)/1024/1024:.1f} MB)")

def main():
    print("=" * 60)
    print("RVQ MASTER TRAINER — Real Audio Latents")
    print("=" * 60)
    
    # Load encoder
    print("\nLoading Flow-VAE encoder...")
    dav = torch.load(DAV_PATH, map_location='cpu', weights_only=False)
    encoder = FlowVAEEncoder(dav)
    encoder.eval()
    print("Encoder loaded.")
    
    # Get audio files
    audio_paths = get_audio_files()
    print(f"Audio files: {len(audio_paths)}")
    
    # Collect latents
    print("\n=== COLLECTING LATENTS ===")
    latents = collect_latents(encoder, audio_paths, MAX_LATENTS)
    print(f"Latents: {latents.shape}")
    
    # Free encoder memory
    del encoder, dav
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # Train RVQ
    codebooks = train_rvq(latents)
    
    # Save
    out_path = os.path.join(OUT_DIR, "rvq_codebooks.bin")
    save_codebooks(codebooks, out_path)
    
    print("\n=== COMPLETE ===")

if __name__ == '__main__':
    main()
