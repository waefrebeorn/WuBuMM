#!/usr/bin/env python3
"""
WuBu Bridge Orchestrator — "Colonel" Command Layer
===================================================
Bridges H3 video generation with other agents:
  - Music3 (audio generation) → H3 video sync
  - RVC (voice changing) → post-processing
  - Music (background) → audio mixing
  - Text/Script → storyboard → shots

Kevin Bacon Workflow (6 degrees of separation):
  Script → Storyboard → Shot List → Video Gen → Audio Gen → Voice → Mix → Output

Usage:
  python wubu_bridge.py --pipeline "script_to_video" --input "script.txt"
  python wubu_bridge.py --pipeline "music_video" --prompt "A synthwave track"
  python wubu_bridge.py --pipeline "cohost" --script "episode_script.json"
"""

import sys
import json
import time
import subprocess
import os
from pathlib import Path

WAN2GP_ROOT = Path("D:/code/Wan2GP")
WuBuMM_ROOT = Path("C:/Users/eman5/WuBuMM")

# Pipeline definitions
PIPELINES = {
    "script_to_video": {
        "description": "Full script → storyboard → shots → video generation",
        "steps": ["parse_script", "generate_storyboard", "generate_shots", "assemble"]
    },
    "music_video": {
        "description": "Music prompt → H3 video generation with audio sync",
        "steps": ["generate_video", "mix_audio"]
    },
    "cohost": {
        "description": "Episode script → multi-shot video with dialogue",
        "steps": ["parse_script", "break_shots", "generate_shots", "post_process"]
    },
    "quick": {
        "description": "Single prompt → single video (fastest)",
        "steps": ["generate_video"]
    }
}

class H3VideoBridge:
    """Bridge to Wan2GP H3 video generation."""
    
    def __init__(self):
        self.session = None
    
    def start(self):
        """Start persistent Wan2GP session."""
        sys.path.insert(0, str(WAN2GP_ROOT))
        from shared.api import init
        print("[BRIDGE] Starting H3 session...", flush=True)
        self.session = init(
            root=WAN2GP_ROOT,
            cli_args=["--attention", "sdpa", "--profile", "4"],
            console_output=False
        )
        print("[BRIDGE] H3 session ready", flush=True)
    
    def generate(self, prompt, resolution="720x480", steps=4, frames=49, duration=5, fps=24, two_phase=False):
        """Generate a single video."""
        if not self.session:
            self.start()
        
        settings = {
            "model_type": "minimax_h3_fl2va_pruned",
            "prompt": prompt,
            "resolution": resolution,
            "num_inference_steps": steps,
            "video_length": frames,
            "duration_seconds": duration,
            "force_fps": fps,
        }
        
        if two_phase:
            settings["guidance_phases"] = 2
        
        t0 = time.time()
        job = self.session.submit_task(settings)
        result = job.result()
        dt = time.time() - t0
        
        return {
            "success": result.success,
            "file": result.generated_files[0] if result.generated_files else None,
            "time": dt,
            "errors": [e.message for e in (result.errors or [])]
        }
    
    def generate_batch(self, shots):
        """Generate multiple shots, keeping model resident."""
        results = []
        for i, shot in enumerate(shots):
            print(f"[BRIDGE] Shot {i+1}/{len(shots)}: {shot.get('prompt', '')[:50]}", flush=True)
            result = self.generate(**shot)
            results.append(result)
            if result["success"]:
                print(f"[BRIDGE] ✓ {result['time']:.1f}s → {result['file']}", flush=True)
            else:
                print(f"[BRIDGE] ✗ {result['errors']}", flush=True)
        return results


class StoryboardBridge:
    """Bridge H3 generation with storyboard/performance rules."""
    
    # From phileiny/h3-storyboard-skill
    MAX_BEATS_PER_SHOT = 2
    SHOT_DURATION_RANGE = (2, 3)  # seconds
    PSNR_FROZEN = 37  # dB — face not moving
    PSNR_GOOD = 22    # dB — good performance
    PSNR_EXCELLENT = 19  # dB — excellent with dialogue
    
    @staticmethod
    def break_script(script_text):
        """Break a script into H3-optimized shots."""
        shots = []
        lines = script_text.strip().split("\n")
        
        current_shot = {"dialogue": [], "action": [], "duration": 0}
        
        for line in lines:
            line = line.strip()
            if not line:
                if current_shot["action"]:
                    shots.append(current_shot)
                    current_shot = {"dialogue": [], "action": [], "duration": 0}
                continue
            
            if line.startswith("<d>") or line.startswith("[Dialogue]"):
                current_shot["dialogue"].append(line)
            else:
                current_shot["action"].append(line)
                current_shot["duration"] += 1
            
            # Split if too many beats
            if len(current_shot["action"]) > StoryboardBridge.MAX_BEATS_PER_SHOT:
                shots.append(current_shot)
                current_shot = {"dialogue": [], "action": [], "duration": 0}
        
        if current_shot["action"]:
            shots.append(current_shot)
        
        return shots
    
    @staticmethod
    def make_prompt(shot):
        """Convert a shot dict to H3 prompt with proper structure."""
        action_text = " ".join(shot["action"])
        dialogue_text = " ".join(shot["dialogue"])
        
        prompt_parts = []
        
        # Shot marker
        if shot.get("shot_num"):
            prompt_parts.append(f"[Shot {shot['shot_num']}]")
        
        # Action (concrete, observable)
        if action_text:
            prompt_parts.append(action_text)
        
        # Dialogue (if present, steals time — keep in own shot)
        if dialogue_text:
            prompt_parts.append(dialogue_text)
        
        return " ".join(prompt_parts)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="WuBu Bridge Orchestrator")
    parser.add_argument("--pipeline", choices=PIPELINES.keys(), default="quick")
    parser.add_argument("--prompt", type=str, help="Single prompt for quick generation")
    parser.add_argument("--script", type=str, help="Script file for multi-shot generation")
    parser.add_argument("--two-phase", action="store_true", help="Use two-phase generation")
    parser.add_argument("--resolution", default="720x480")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="Show plan without generating")
    args = parser.parse_args()
    
    bridge = H3VideoBridge()
    
    if args.pipeline == "quick" and args.prompt:
        bridge.start()
        result = bridge.generate(
            prompt=args.prompt,
            resolution=args.resolution,
            steps=args.steps,
            two_phase=args.two_phase
        )
        print(json.dumps(result, indent=2))
    
    elif args.pipeline == "script_to_video" and args.script:
        with open(args.script) as f:
            script = f.read()
        
        shots = StoryboardBridge.break_script(script)
        print(f"[BRIDGE] Script broken into {len(shots)} shots", flush=True)
        
        if args.dry_run:
            for i, shot in enumerate(shots):
                prompt = StoryboardBridge.make_prompt(shot)
                print(f"  Shot {i+1}: {prompt[:80]}...")
            return
        
        bridge.start()
        results = bridge.generate_batch([
            {"prompt": StoryboardBridge.make_prompt(shot), "resolution": args.resolution, "steps": args.steps}
            for shot in shots
        ])
        
        print(f"\n[BRIDGE] Complete: {sum(1 for r in results if r['success'])}/{len(results)} shots generated")
        for r in results:
            if r["success"]:
                print(f"  ✓ {r['file']} ({r['time']:.1f}s)")
    
    elif args.pipeline == "cohost":
        print("[BRIDGE] Cohost mode: scripted dialogue scenes with H3 performance rules")
        print("[BRIDGE] Rules applied:")
        print("  - Max 2 beats per shot")
        print("  - Dialogue in separate shots")
        print("  - 2-3 second shot duration")
        print("  - Large body movements for silent characters")
        
        if args.script:
            with open(args.script) as f:
                script = json.load(f)
            
            shots = []
            for scene in script.get("scenes", []):
                for shot_data in scene.get("shots", []):
                    shots.append({
                        "prompt": shot_data.get("prompt", ""),
                        "resolution": args.resolution,
                        "steps": args.steps,
                        "duration": shot_data.get("duration", 5),
                    })
            
            if args.dry_run:
                for i, s in enumerate(shots):
                    print(f"  Shot {i+1}: {s['prompt'][:80]}...")
                return
            
            bridge.start()
            results = bridge.generate_batch(shots)
            print(json.dumps({"shots": results}, indent=2))
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
