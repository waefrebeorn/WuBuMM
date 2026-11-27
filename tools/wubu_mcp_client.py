#!/usr/bin/env python3
"""
wubu_mcp_client.py — MCP client for Wan2GP's MCP server.

Connects to Wan2GP's MCP server to submit generation jobs programmatically.
This is the most agent-friendly way to orchestrate video generation.

Prerequisites:
  1. Start Wan2GP MCP server:
     python wgp.py --mcp --config D:/code/Wan2GP --output-dir D:/code/Wan2GP/outputs
  2. Or use streamable-http transport:
     python wgp.py --mcp --mcp-transport streamable-http --mcp-host 127.0.0.1 --mcp-port 7866

Usage:
  python wubu_mcp_client.py --prompt "A cyberpunk city" --model h3
  python wubu_mcp_client.py --action list-models
  python wubu_mcp_client.py --action status --job-id <id>
"""

import argparse
import json
import os
import sys
import urllib.request


class WanGPClient:
    """HTTP client for Wan2GP MCP server."""

    def __init__(self, host="127.0.0.1", port=7866):
        self.base_url = f"http://{host}:{port}"

    def call(self, method, params=None):
        """Call an MCP method."""
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params or {},
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/mcp",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"Error: {e}")
            return None

    def list_models(self):
        """List available models."""
        return self.call("tools/call", {"name": "list_models", "arguments": {}})

    def submit_task(self, settings):
        """Submit a generation task."""
        return self.call("tools/call", {"name": "submit_task", "arguments": settings})

    def get_status(self, job_id):
        """Get job status."""
        return self.call("tools/call", {"name": "get_status", "arguments": {"job_id": job_id}})


def main():
    parser = argparse.ArgumentParser(description="WuBu WanGP MCP client")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7866)
    sub = parser.add_subparsers(dest="command")

    # Generate
    gen = sub.add_parser("generate")
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--model", default="h3")
    gen.add_argument("--steps", type=int, default=4)
    gen.add_argument("--resolution", default="1280x720")
    gen.add_argument("--duration", type=int, default=5)

    # List models
    sub.add_parser("list-models")

    # Status
    status = sub.add_parser("status")
    status.add_argument("--job-id", required=True)

    args = parser.parse_args()
    client = WanGPClient(args.host, args.port)

    if args.command == "generate":
        settings = {
            "model_type": args.model,
            "prompt": args.prompt,
            "num_inference_steps": args.steps,
            "resolution": args.resolution,
            "duration_seconds": args.duration,
        }
        result = client.submit_task(settings)
        print(json.dumps(result, indent=2) if result else "Failed")

    elif args.command == "list-models":
        result = client.list_models()
        print(json.dumps(result, indent=2) if result else "Failed")

    elif args.command == "status":
        result = client.get_status(args.job_id)
        print(json.dumps(result, indent=2) if result else "Failed")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
