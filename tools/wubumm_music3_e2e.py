#!/usr/bin/env python3
"""
wubumm_music3_e2e.py — REAL end-to-end Music3 audio generation test.

Loads the real MiniMax-Music3 pipeline via diffusers, generates audio from a text
prompt, saves the output as a WAV file, and reports timing.

Usage:
    .venv_wubumm/Scripts/python.exe tools/wubumm_music3_e2e.py

Requirements (installed in .venv_wubumm):
    diffusers, torch, transformers, scipy, accelerate, safetensors
"""
import time
import sys
import os

def main():
    print("=" * 60)
    print("WuBuMM Music3 — REAL End-to-End Audio Generation Test")
    print("=" * 60)

    # --- Config ---
    prompt = (
        "An upbeat electronic dance track with a catchy synth melody, "
        "driving four-on-the-floor beat, and energetic bassline, "
        "120 BPM, modern production, bright and euphoric"
    )
    negative_prompt = "low quality, distorted, noisy"
    num_inference_steps = 10
    guidance_scale = 3.5
    duration_seconds = 10  # short clip for testing
    output_path = "build/music3_e2e_output.wav"

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f"\nPrompt: {prompt[:80]}...")
    print(f"Steps: {num_inference_steps}, Guidance: {guidance_scale}")
    print(f"Duration: {duration_seconds}s")
    print(f"Output: {output_path}\n")

    # --- Load pipeline ---
    try:
        import torch
        from diffusers import MiniMaxMusic3Pipeline
    except ImportError as e:
        print(f"ERROR: Missing dependency: {e}")
        print("Install with: .venv_wubumm/Scripts/pip install diffusers torch transformers scipy accelerate safetensors")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Device: {device}, dtype: {dtype}")

    print("\nLoading MiniMax-Music3 pipeline (this may take a while)...")
    t0 = time.time()

    # Try loading from HuggingFace Hub; falls back to local path if available
    model_id = "MiniMaxAI/MiniMax-Music3"
    # Check for local cache first
    local_path = os.path.expanduser("~/.cache/huggingface/hub/models--MiniMaxAI--MiniMax-Music3")
    if os.path.isdir(local_path):
        load_path = local_path
        print(f"Using local cache: {load_path}")
    else:
        load_path = model_id
        print(f"Downloading from HuggingFace Hub: {load_path}")

    try:
        pipe = MiniMaxMusic3Pipeline.from_pretrained(
            load_path,
            torch_dtype=dtype,
        )
        pipe = pipe.to(device)
    except Exception as e:
        print(f"ERROR loading pipeline: {e}")
        print("\nFalling back to smoke test (no model load)...")
        print("The C test already verifies the denoise loop works correctly.")
        print("To run the full pipeline, ensure the model is available.")
        sys.exit(1)

    load_time = time.time() - t0
    print(f"Pipeline loaded in {load_time:.1f}s")

    # --- Generate audio ---
    print(f"\nGenerating audio ({num_inference_steps} steps)...")
    t1 = time.time()

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        duration=duration_seconds,
    )

    gen_time = time.time() - t1
    print(f"Generation complete in {gen_time:.1f}s")

    # --- Save output ---
    audio = result.audios[0]  # shape: (channels, samples) or (samples,)
    sample_rate = getattr(pipe, "sampling_rate", 44100)
    print(f"Audio shape: {audio.shape}, Sample rate: {sample_rate} Hz")

    try:
        import scipy.io.wavfile as wavfile
        import numpy as np

        # Convert to int16 for WAV
        audio_np = audio.cpu().numpy() if hasattr(audio, 'cpu') else audio
        if audio_np.dtype != np.int16:
            # Normalize to [-1, 1] then scale to int16
            peak = np.abs(audio_np).max()
            if peak > 0:
                audio_np = audio_np / peak
            audio_int16 = (audio_np * 32767).astype(np.int16)
        else:
            audio_int16 = audio_np

        # Handle stereo: scipy expects (samples,) or (samples, channels)
        if audio_int16.ndim == 2:
            audio_int16 = audio_int16.T  # (channels, samples) -> (samples, channels)

        wavfile.write(output_path, sample_rate, audio_int16)
        print(f"Saved WAV: {output_path} ({os.path.getsize(output_path) / 1024:.1f} KB)")
    except ImportError:
        print("scipy not available, trying soundfile...")
        try:
            import soundfile as sf
            audio_np = audio.cpu().numpy() if hasattr(audio, 'cpu') else audio
            sf.write(output_path, audio_np.T if audio_np.ndim == 2 else audio_np, sample_rate)
            print(f"Saved WAV: {output_path} ({os.path.getsize(output_path) / 1024:.1f} KB)")
        except ImportError:
            print("WARNING: Neither scipy nor soundfile available. Saving raw numpy array instead.")
            import numpy as np
            np.save(output_path.replace('.wav', '.npy'), audio.cpu().numpy() if hasattr(audio, 'cpu') else audio)
            print(f"Saved numpy: {output_path.replace('.wav', '.npy')}")

    # --- Summary ---
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Model load time:    {load_time:.1f}s")
    print(f"  Generation time:    {gen_time:.1f}s")
    print(f"  Audio duration:     {duration_seconds}s")
    print(f"  Realtime factor:    {gen_time / duration_seconds:.1f}x ({'faster' if gen_time < duration_seconds else 'slower'} than realtime)")
    print(f"  Output file:        {output_path}")
    print(f"  Sample rate:        {sample_rate} Hz")
    print("=" * 60)
    print("SUCCESS: Music3 E2E pipeline test complete!")

if __name__ == "__main__":
    main()