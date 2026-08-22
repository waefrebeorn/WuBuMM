#!/usr/bin/env python
"""WuBuMM — MiniMax-Music3 text-to-music generator (low VRAM path).

Runs the full model under 8 GB VRAM using automatic CPU offload + leaf-level
language-model streaming (documented in the MiniMax-Music3 model card).

Usage:
  wubumm_music3.py --lyrics "... [Verse]... [Chorus]..." --prompt "Genre: ..."
                   --duration 60 --seed 7 --out song.wav
"""
import argparse, sys, time
import torch, soundfile as sf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"D:\1aivoice\WuBuMM\models\MiniMax-Music3")
    ap.add_argument("--lyrics", required=True, help="Lyrics w/ [Verse]/[Chorus] tags")
    ap.add_argument("--prompt", required=True, help="Structured music description")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="out/song.wav")
    ap.add_argument("--lowvram", action="store_true",
                    help="force CPU offload + LM streaming (8GB path)")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[wubumm] torch={torch.__version__} cuda={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"[wubumm] device={torch.cuda.get_device_name(0)} vram={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB", flush=True)

    # Use generic ModularPipeline, not the broken minimax-specific subclass
    from diffusers import ComponentsManager, ModularPipeline
    manager = ComponentsManager()
    manager.enable_auto_cpu_offload(device="cuda")
    pipe = ModularPipeline.from_pretrained(args.model, components_manager=manager)
    pipe.load_components(dtype=torch.bfloat16)

    # Patch tokenizer if needed
    if pipe.tokenizer is None:
        from transformers import Qwen2Tokenizer
        pipe.tokenizer = Qwen2Tokenizer.from_pretrained(f"{args.model}/tokenizer")

    if args.lowvram:
        from diffusers.hooks import apply_group_offloading
        lm = pipe.components.get("language_model")
        if lm is not None:
            apply_group_offloading(
                lm, onload_device=torch.device("cuda"),
                offload_type="leaf_level", use_stream=True,
            )
    print(f"[wubumm] model loaded in {time.time()-t0:.1f}s", flush=True)

    gen = torch.Generator("cuda").manual_seed(args.seed)
    t1 = time.time()
    print(f"[wubumm] generating {args.duration}s...", flush=True)
    audio = pipe(
        prompt=args.prompt,
        lyrics=args.lyrics,
        audio_duration=args.duration,
        generator=gen,
        output="audios",
    )[0]
    sr = pipe.sampling_rate
    print(f"[wubumm] generated {audio.T.numel()/sr:.1f}s in {time.time()-t1:.1f}s", flush=True)

    sf.write(args.out, audio.T.float().cpu().numpy(), sr)
    print(f"[wubumm] WROTE {args.out} @{sr}Hz", flush=True)
    print(f"[wubumm] DONE total={time.time()-t0:.1f}s")

if __name__ == "__main__":
    sys.exit(main())
