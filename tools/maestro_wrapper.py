#!/usr/bin/env python3
"""
maestro_wrapper.py — Maestro API wrapper for audio-reference short film generation.

Uses the Maestro API via Ace Data Cloud to generate short films from audio references.
Handles: submit job → poll status → download result.

API endpoints:
  POST https://api.acedata.cloud/maestro/videos     — submit generation job
  POST https://api.acedata.cloud/maestro/tasks       — poll task status

Usage:
  export MAESTRO_API_KEY="your-key"
  python maestro_wrapper.py --audio-ref track.mp3 --prompt "A cyberpunk short film" --duration 30
  python maestro_wrapper.py --task-id <id> --poll
"""

import argparse
import json
import os
import sys
import time
import urllib.request
import urllib.error

MAESTRO_VIDEOS_URL = "https://api.acedata.cloud/maestro/videos"
MAESTRO_TASKS_URL = "https://api.acedata.cloud/maestro/tasks"

def get_api_key():
    key = os.environ.get("MAESTRO_API_KEY")
    if not key:
        print("ERROR: Set MAESTRO_API_KEY environment variable")
        sys.exit(1)
    return key

def maestro_submit(prompt, audio_ref=None, image_refs=None, duration=30,
                   aspect="9:16", quality="standard", scenario="auto",
                   style="auto", voice="auto", langs=None, action="generate",
                   ref_task_id=None):
    """Submit a video generation job to Maestro."""
    key = get_api_key()

    payload = {
        "prompt": prompt,
        "duration": duration,
        "aspect": aspect,
        "quality": quality,
        "scenario": scenario,
        "style": style,
        "voice": voice,
        "action": action,
    }

    if langs:
        payload["langs"] = langs
    else:
        payload["langs"] = ["en"]

    # Reference media
    file_urls = []
    if audio_ref:
        file_urls.append(audio_ref)
    if image_refs:
        file_urls.extend(image_refs)
    if file_urls:
        payload["file_urls"] = file_urls

    if ref_task_id:
        payload["ref_task_id"] = ref_task_id

    headers = {
        "accept": "application/json",
        "authorization": f"Bearer {key}",
        "content-type": "application/json",
    }

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(MAESTRO_VIDEOS_URL, data=data, headers=headers, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8") if e.fp else ""
        print(f"HTTP {e.code}: {body}")
        return None

    if result.get("success"):
        print(f"Task submitted: {result['task_id']}")
        print(f"Trace ID: {result.get('trace_id', 'N/A')}")
        return result["task_id"]
    else:
        print(f"Submit failed: {result}")
        return None

def maestro_poll(task_id):
    """Poll task status. Returns dict with status, progress, urls, etc."""
    key = get_api_key()

    payload = {"id": task_id}
    headers = {
        "accept": "application/json",
        "authorization": f"Bearer {key}",
        "content-type": "application/json",
    }

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(MAESTRO_TASKS_URL, data=data, headers=headers, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8") if e.fp else ""
        print(f"HTTP {e.code}: {body}")
        return None

    return result

def maestro_download(task_id, output_path="maestro_output.mp4", variant="video"):
    """Download completed video."""
    key = get_api_key()
    url = f"https://api.acedata.cloud/maestro/videos/{task_id}/content?variant={variant}"

    headers = {"authorization": f"Bearer {key}"}
    req = urllib.request.Request(url, headers=headers)

    print(f"Downloading {variant}...")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            with open(output_path, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
        print(f"Saved: {output_path}")
        return True
    except urllib.error.HTTPError as e:
        print(f"Download failed: HTTP {e.code}")
        return False

def wait_for_completion(task_id, poll_interval=10, timeout=600):
    """Poll until task completes or times out. Returns final result."""
    start = time.time()
    while time.time() - start < timeout:
        result = maestro_poll(task_id)
        if not result:
            time.sleep(poll_interval)
            continue

        status = result.get("status", "unknown")
        progress = result.get("progress", 0)

        print(f"  Status: {status}, Progress: {progress:.1f}%")

        if status == "completed":
            print("  COMPLETED!")
            return result
        elif status == "failed":
            print(f"  FAILED: {result.get('error', 'unknown error')}")
            return result

        time.sleep(poll_interval)

    print(f"  TIMEOUT after {timeout}s")
    return None

def generate_short_film(audio_ref, prompt, duration=30, style="cinematic",
                        voice="auto", wait=True, output="short_film.mp4"):
    """High-level: generate a short film from audio reference."""

    print("=" * 60)
    print("  MAESTRO SHORT FILM GENERATOR")
    print("=" * 60)
    print(f"Audio ref: {audio_ref}")
    print(f"Prompt: {prompt}")
    print(f"Duration: {duration}s, Style: {style}")
    print()

    # Submit
    print("[1/3] Submitting job...")
    task_id = maestro_submit(
        prompt=prompt,
        audio_ref=audio_ref,
        duration=duration,
        aspect="9:16",
        quality="pro",
        scenario="drama",
        style=style,
        voice=voice,
    )

    if not task_id:
        return False

    if not wait:
        print(f"Task ID: {task_id}")
        return task_id

    # Poll
    print(f"\n[2/3] Polling for completion...")
    result = wait_for_completion(task_id)

    if not result or result.get("status") != "completed":
        return False

    # Download
    print(f"\n[3/3] Downloading video...")
    success = maestro_download(task_id, output)

    if success:
        print(f"\nDONE! Output: {output}")

    return success

def main():
    parser = argparse.ArgumentParser(description="Maestro API wrapper")
    sub = parser.add_subparsers(dest="command")

    # Generate command
    gen = sub.add_parser("generate", help="Generate a short film")
    gen.add_argument("--audio-ref", help="URL to audio reference track")
    gen.add_argument("--prompt", required=True, help="Video description/prompt")
    gen.add_argument("--duration", type=int, default=30, help="Duration in seconds")
    gen.add_argument("--style", default="cinematic", help="Visual style")
    gen.add_argument("--voice", default="auto", help="Voiceover tone")
    gen.add_argument("--quality", default="standard", choices=["lite", "standard", "pro"])
    gen.add_argument("--aspect", default="9:16", help="Aspect ratio")
    gen.add_argument("--output", default="short_film.mp4", help="Output file")
    gen.add_argument("--no-wait", action="store_true", help="Don't poll for completion")

    # Poll command
    poll = sub.add_parser("poll", help="Poll task status")
    poll.add_argument("--task-id", required=True, help="Task ID to poll")

    # Download command
    dl = sub.add_parser("download", help="Download completed video")
    dl.add_argument("--task-id", required=True, help="Task ID")
    dl.add_argument("--output", default="maestro_output.mp4")
    dl.add_argument("--variant", default="video", help="video/thumbnail/spritesheet")

    args = parser.parse_args()

    if args.command == "generate":
        generate_short_film(
            audio_ref=args.audio_ref,
            prompt=args.prompt,
            duration=args.duration,
            style=args.style,
            voice=args.voice,
            output=args.output,
        )
    elif args.command == "poll":
        result = maestro_poll(args.task_id)
        print(json.dumps(result, indent=2) if result else "Poll failed")
    elif args.command == "download":
        maestro_download(args.task_id, args.output, args.variant)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
