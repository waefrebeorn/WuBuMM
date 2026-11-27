#!/usr/bin/env python3
"""
wubu_wangp_api.py — WuBu WanGP API wrapper for programmatic video generation.

Wraps the Wan2GP Python API (shared/api.py) with:
- Session management (init once, reuse across jobs)
- Progress callbacks
- Model switching
- Batch job submission
- MiniMax H3 + VSA support

Prerequisites:
  1. Install Wan2GP: https://github.com/deepbeepmeep/Wan2GP
  2. Set WANGP_ROOT env var to WanGP installation path

Usage:
  export WANGP_ROOT="D:/code/Wan2GP"
  python wubu_wangp_api.py --model h3 --prompt "A cyberpunk city at night" --steps 4
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

try:
    from shared.api import init, GenerationResult, ProgressUpdate
except ImportError:
    print("ERROR: Wan2GP not found. Set WANGP_ROOT and ensure shared/api.py exists.")
    sys.exit(1)


class WuBuProgress:
    """Progress callback handler."""

    def on_progress(self, progress):
        pct = progress.progress * 100
        step = f" {progress.current_step}/{progress.total_steps}" if hasattr(progress, 'current_step') else ""
        print(f"\r  [{pct:5.1f}%] {progress.phase}{step}", end="", flush=True)

    def on_preview(self, preview):
        if preview.image is not None:
            preview.image.save("latest_preview.png")

    def on_stream(self, line):
        pass  # Suppress verbose output

    def on_complete(self, result):
        print(f"\n  Done! Success: {result.success}")
        if result.generated_files:
            for f in result.generated_files:
                print(f"  Output: {f}")

    def on_error(self, error):
        print(f"\n  ERROR: {error.message}")


class WuBuWanGP:
    """WanGP session wrapper."""

    def __init__(self, root=None, profile="4", attention="sdpa"):
        self.root = Path(root or os.environ.get("WANGP_ROOT", "D:/code/Wan2GP"))
        self.profile = profile
        self.attention = attention
        self.session = None

    def start(self):
        """Initialize WanGP session."""
        print(f"Starting WanGP (root={self.root}, profile={self.profile})...")
        self.session = init(
            root=self.root,
            cli_args=["--attention", self.attention, "--profile", self.profile],
            console_output=False,
        )
        print("WanGP ready.")
        return self

    def submit(self, settings, callbacks=None):
        """Submit a generation job."""
        if not self.session:
            raise RuntimeError("Call start() first")
        cb = callbacks or WuBuProgress()
        return self.session.submit_task(settings, callbacks=cb)

    def generate(self, prompt, model_type="h3", steps=4, resolution="1280x720",
                 duration_sec=5, fps=24, wait=True):
        """High-level generation."""
        settings = {
            "model_type": model_type,
            "prompt": prompt,
            "resolution": resolution,
            "num_inference_steps": steps,
            "duration_seconds": duration_sec,
            "force_fps": fps,
        }

        # H3-specific: enable audio
        if model_type.startswith("h3"):
            settings["generate_audio"] = True

        job = self.submit(settings)
        if wait:
            result = job.result()
            return result
        return job

    def list_models(self):
        """List available models."""
        if not self.session:
            raise RuntimeError("Call start() first")
        return self.session.list_model_metadata(include_availability=True)

    def get_defaults(self, model_type):
        """Get default settings for a model."""
        return self.session.get_default_settings(model_type)


def main():
    parser = argparse.ArgumentParser(description="WuBu WanGP API wrapper")
    sub = parser.add_subparsers(dest="command")

    # Generate
    gen = sub.add_parser("generate", help="Generate video")
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--model", default="h3", help="Model type (h3, ltx2, wan, etc.)")
    gen.add_argument("--steps", type=int, default=4)
    gen.add_argument("--resolution", default="1280x720")
    gen.add_argument("--duration", type=int, default=5)
    gen.add_argument("--fps", type=int, default=24)
    gen.add_argument("--profile", default="4", help="Hardware profile (1-5)")
    gen.add_argument("--attention", default="sdpa", help="Attention backend")

    # List models
    sub.add_parser("list-models", help="List available models")

    # Defaults
    defs = sub.add_parser("defaults", help="Get model defaults")
    defs.add_argument("--model", default="h3")

    args = parser.parse_args()

    wubu = WuBuWanGP(profile=args.profile, attention=getattr(args, 'attention', 'sdpa'))
    wubu.start()

    if args.command == "generate":
        result = wubu.generate(
            prompt=args.prompt,
            model_type=args.model,
            steps=args.steps,
            resolution=args.resolution,
            duration_sec=args.duration,
            fps=args.fps,
        )
        if result and result.success:
            print("Files:", result.generated_files)
    elif args.command == "list-models":
        models = wubu.list_models()
        for m in models:
            print(f"  {m.get('type', '?'):30s} {m.get('name', '?'):40s} {'[local]' if m.get('available') else ''}")
    elif args.command == "defaults":
        d = wubu.get_defaults(args.model)
        print(json.dumps(d, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
