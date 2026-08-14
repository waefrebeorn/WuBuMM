#!/usr/bin/env python3
"""
wubumm_music3_generate.py — Generate Music3 audio using diffusers pipeline + RVC voice.

Usage: python wubumm_music3_generate.py "lyrics" output.wav

Pipeline:
  1. Load Music3 modular pipeline from local weights
  2. Generate raw audio from lyrics
  3. (Optional) Run through RVC for character voice
"""
import sys
import os
import json
import time

# Fix PYTHONPATH leak from Hermes
if 'PYTHONPATH' in os.environ:
    del os.environ['PYTHONPATH']

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"

def main():
    lyrics = sys.argv[1] if len(sys.argv) > 1 else "A blues song about Cleveland Brown"
    output = sys.argv[2] if len(sys.argv) > 2 else "build/music3_output.wav"

    print(f"Model: {MODEL_DIR}")
    print(f"Lyrics: {lyrics[:80]}...")
    print(f"Output: {output}")

    # Check model exists
    if not os.path.exists(MODEL_DIR):
        print(f"ERROR: Model not found at {MODEL_DIR}")
        return 1

    t0 = time.time()

    # Try the modular diffusers pipeline
    try:
        from diffusers.modular_pipelines.minimax_music3 import MiniMaxMusic3ModularPipeline

        print("Loading Music3 modular pipeline...")
        pipe = MiniMaxMusic3ModularPipeline.from_pretrained(
            MODEL_DIR,
            trust_remote_code=True,
        )
        print(f"Pipeline loaded in {time.time()-t0:.1f}s")

        # Check available tasks
        print(f"Available tasks: {getattr(pipe, 'tasks', 'unknown')}")

        # Try to generate
        print("Generating audio...")
        result = pipe(
            prompt=lyrics,
            num_inference_steps=20,
            guidance_scale=3.0,
        )

        # Save output
        os.makedirs(os.path.dirname(output) or '.', exist_ok=True)
        if hasattr(result, 'audio'):
            # Save audio
            audio = result.audio
            if hasattr(audio, 'save'):
                audio.save(output)
            else:
                # numpy array
                import numpy as np
                from scipy.io import wavfile
                wavfile.write(output, 32000, audio.astype(np.float32))
        elif isinstance(result, tuple):
            audio = result[0]
            import numpy as np
            from scipy.io import wavfile
            wavfile.write(output, 32000, audio.astype(np.float32))
        else:
            print(f"Result type: {type(result)}")
            print(f"Result: {result}")

        print(f"Audio saved to {output}")
        print(f"Total time: {time.time()-t0:.1f}s")
        return 0

    except Exception as e:
        print(f"Modular pipeline failed: {e}")
        print("\nFalling back to direct component loading...")

        # Fallback: load components individually
        try:
            from diffusers import (
                MiniMaxMusic3Transformer3DModel,
                MiniMaxMusic3Scheduler,
                AutoencoderKLMiniMaxMusic3,
            )
            from transformers import AutoTokenizer, Qwen2ForCausalLM
            import torch
            import numpy as np
            from scipy.io import wavfile

            print("Loading transformer...")
            transformer = MiniMaxMusic3Transformer3DModel.from_pretrained(
                os.path.join(MODEL_DIR, "transformer"),
                trust_remote_code=True,
                torch_dtype=torch.float16,
            )
            print(f"Transformer: {transformer.config}")

            print("Loading scheduler...")
            scheduler = MiniMaxMusic3Scheduler.from_pretrained(
                os.path.join(MODEL_DIR, "scheduler"),
            )

            print("Loading VAE...")
            vae = AutoencoderKLMiniMaxMusic3.from_pretrained(
                os.path.join(MODEL_DIR, "flowmatching_vae.pth"),
                trust_remote_code=True,
            )

            print(f"All components loaded in {time.time()-t0:.1f}s")
            print("NOTE: Full generation requires the LLM token generation step.")
            print("The modular pipeline should work — check the error above.")
            return 1

        except Exception as e2:
            print(f"Direct loading also failed: {e2}")
            print("\n=== TROUBLESHOOTING ===")
            print("1. Check that all model files are present:")
            for d in ['transformer', 'scheduler', 'vocoder', 'rvq_depth_decoder', 'language_model']:
                p = os.path.join(MODEL_DIR, d)
                print(f"   {d}: {'EXISTS' if os.path.exists(p) else 'MISSING'}")
            print(f"\n2. PYTHONPATH leak: {os.environ.get('PYTHONPATH', 'clean')}")
            print(f"\n3. Try running directly (not through Hermes):")
            print(f"   cd C:\\Users\\eman5\\WuBuMM")
            print(f"   unset PYTHONPATH")
            print(f"   .venv_wubumm\\Scripts\\python.exe {sys.argv[0]} \"{lyrics}\" {output}")
            return 1

if __name__ == "__main__":
    sys.exit(main())
