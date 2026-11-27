#!/usr/bin/env python3
"""analyze_timing.py — turn H3_TIMING/H3_STAGE_TIMING output into an attribution table.

  python tools/analyze_timing.py build/attrib.log [--wall 77.3]

Groups blocks into steps (a new step starts when block numbering restarts at 1), sums each
stage, and reports how much of the measured wall clock is accounted for. That last number
is goal S1: it must be <= 5%.
"""
import argparse
import re
import statistics as st
import sys


def parse(path):
    steps, cur = [], None
    pat_t = re.compile(r"TIMING block (\d+) load\+upload=([\d.]+)ms compute=([\d.]+)ms")
    pat_s = re.compile(r"STAGE qkv=([\d.]+)ms attn=([\d.]+)ms outproj=([\d.]+)ms ffn=([\d.]+)ms")
    pat_p = re.compile(r"PREQKV adaln=([\d.]+)ms copy=([\d.]+)ms norm=([\d.]+)ms mod=([\d.]+)ms")
    pat_f = re.compile(r"FFNSPLIT gateup=([\d.]+)ms swiglu=([\d.]+)ms down=([\d.]+)ms resid=([\d.]+)ms")
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = pat_t.search(ln)
        if m:
            blk = int(m.group(1))
            if blk == 1 or cur is None:
                cur = {"blocks": []}
                steps.append(cur)
            cur["blocks"].append({"blk": blk, "load": float(m.group(2)),
                                  "compute": float(m.group(3)), "stage": None,
                                  "pre": None, "ffn": None})
            continue
        m = pat_s.search(ln)
        if m and cur and cur["blocks"]:
            cur["blocks"][-1]["stage"] = [float(x) for x in m.groups()]; continue
        m = pat_p.search(ln)
        if m and cur and cur["blocks"]:
            cur["blocks"][-1]["pre"] = [float(x) for x in m.groups()]; continue
        m = pat_f.search(ln)
        if m and cur and cur["blocks"]:
            cur["blocks"][-1]["ffn"] = [float(x) for x in m.groups()]
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--wall", type=float, default=None, help="measured wall for these steps, seconds")
    ap.add_argument("--process", type=float, default=None, help="process load/init time, seconds")
    a = ap.parse_args()

    steps = parse(a.log)
    if not steps:
        sys.exit("no TIMING lines found - did the run use H3_TIMING=1?")

    for si, s in enumerate(steps, 1):
        b = s["blocks"]
        load = sum(x["load"] for x in b) / 1000.0
        comp = sum(x["compute"] for x in b) / 1000.0
        print(f"\n=== step {si}: {len(b)} blocks ===")
        print(f"  load+upload : {load:8.2f} s")
        print(f"  compute     : {comp:8.2f} s")
        print(f"  step total  : {load + comp:8.2f} s")
        first = b[0]["compute"] / 1000.0
        rest = [x["compute"] / 1000.0 for x in b[1:]]
        if rest:
            print(f"  block 1 compute : {first:8.2f} s   <-- the 'first block' cost")
            print(f"  blocks 2-N med  : {st.median(rest)*1000:8.1f} ms  (max {max(rest)*1000:.1f} ms)")
            print(f"  if block 1 behaved like the rest: {-first + st.median(rest):+.2f} s saved")
        for i, name in enumerate(("qkv", "attn", "outproj", "ffn")):
            vals = [x["stage"][i] for x in b if x["stage"]]
            if vals:
                print(f"  STAGE {name:8s}: total {sum(vals)/1000:7.2f} s  med {st.median(vals):7.1f} ms  max {max(vals):7.1f} ms")
        for i, name in enumerate(("gateup", "swiglu", "down", "resid")):
            vals = [x["ffn"][i] for x in b if x["ffn"]]
            if vals:
                print(f"  FFN   {name:8s}: total {sum(vals)/1000:7.2f} s  med {st.median(vals):7.1f} ms")
        for i, name in enumerate(("adaln", "copy", "norm", "mod")):
            vals = [x["pre"][i] for x in b if x["pre"]]
            if vals:
                print(f"  PRE   {name:8s}: total {sum(vals)/1000:7.2f} s  med {st.median(vals):7.1f} ms")

    if a.wall:
        total_load = sum(sum(x["load"] for x in s["blocks"]) for s in steps) / 1000.0
        total_comp = sum(sum(x["compute"] for x in s["blocks"]) for s in steps) / 1000.0
        acc = total_load + total_comp + (a.process or 0.0)
        gap = a.wall - acc
        pct = 100.0 * gap / a.wall
        print(f"\n=== attribution vs wall {a.wall:.1f} s ===")
        print(f"  load+upload {total_load:7.2f} s")
        print(f"  compute     {total_comp:7.2f} s")
        if a.process:
            print(f"  process/init{a.process:7.2f} s")
        print(f"  UNEXPLAINED {gap:7.2f} s  ({pct:.1f}%)   <- goal S1 needs <= 5%")


if __name__ == "__main__":
    main()
