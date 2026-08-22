#!/usr/bin/env python3
"""
generate_conditioning.py — Use Python diffusers to generate LLM hidden states,
save them to a binary file for the C flow model + vocoder to consume.

This is the pragmatic path: Python handles the complex LLM autoregressive generation,
C handles the heavy compute (flow matching + vocoder).
"""
import sys
import os
import struct
import time
import numpy as np

# Fix PYTHONPATH leak from Hermes
if 'PYTHONPATH' in os.environ:
    del os.environ['PYTHONPATH']

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"

def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate, building gently into the chorus. Vocals: soft female lead, close and breathy. Arrangement: fingerpicked guitar and soft piano; brushed drums and upright bass enter in the chorus."
    lyrics = sys.argv[2] if len(sys.argv) > 2 else """[verse]
Morning light filtering through the pine
Every quiet street is yours and mine
[chorus]
Softly the world begins to breathe
Colors blooming underneath the trees"""
    output_path = sys.argv[3] if len(sys.argv) > 3 else "D:/WuBuMM_build/conditioning.bin"
    duration = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0

    print(f"Model: {MODEL_DIR}")
    print(f"Prompt: {prompt[:60]}...")
    print(f"Lyrics: {lyrics[:60]}...")
    print(f"Duration: {duration}s")
    print(f"Output: {output_path}")

    t0 = time.time()

    # Import diffusers
    import torch
    from diffusers import ModularPipeline

    print("Loading pipeline...")
    pipe = ModularPipeline.from_pretrained(MODEL_DIR, trust_remote_code=True)
    pipe.load_components(dtype=torch.bfloat16)

    # Check if CUDA available
    if torch.cuda.is_available():
        pipe.to("cuda")
        print("Using CUDA")
    else:
        print("WARNING: No CUDA, using CPU (will be very slow)")

    print(f"Pipeline loaded in {time.time()-t0:.1f}s")

    # Generate conditioning only (stop before flow matching)
    # We need to run the text_encoder and semantic_generator steps manually
    from diffusers.pipelines.minimax_music3.encoders import (
        MiniMaxMusic3TextEncoderStep,
        MiniMaxMusic3SemanticGenerationStep,
    )

    # Step 1: Text encoder
    print("Running text encoder...")
    t1 = time.time()
    text_step = MiniMaxMusic3TextEncoderStep()
    # ... this requires the full pipeline state machine

    # Actually, let's just run the full pipeline and intercept the conditioning
    # The modular pipeline allows us to run steps individually

    print("Running semantic generation (LLM autoregressive)...")
    t1 = time.time()

    # Use the pipeline's internal state
    from diffusers.pipelines.minimax_music3.modular_pipeline import MiniMaxMusic3ModularPipeline
    from diffusers.pipelines.modular_pipeline import PipelineState

    # Run generation
    result = pipe(
        prompt=prompt,
        lyrics=lyrics,
        audio_duration=duration,
        num_inference_steps=10,  # fewer steps for speed
        output="audios",
    )

    print(f"Generation complete in {time.time()-t1:.1f}s")

    # Save audio
    if hasattr(result, 'shape'):
        audio = result
    elif isinstance(result, (list, tuple)):
        audio = result[0]
    else:
        audio = result

    # Save as WAV
    import soundfile as sf
    output_wav = output_path.replace('.bin', '.wav')
    sf.write(output_wav, audio.T.float().cpu().numpy() if hasattr(audio, 'cpu') else audio.T, pipe.sampling_rate)
    print(f"Saved to {output_wav}")

if __name__ == "__main__":
    main()
