"""Throughput of the C11 tokenizer server, measured in the pattern the engine actually uses.

Three costs matter and they are different by orders of magnitude, so one "tokens/sec" headline would hide all of them:

  spawn+load   process start, tokenizer.json parse, table build -- paid once per engine start
  encode       prompt text -> ids, per frame
  decode-batch a whole id list at once
  decode-step  ONE id per frame, streamed: this is autoregressive generation, and its latency per token is what the
               sampler loop actually pays between GPU steps

Usage:
  python tools/tok_bench.py                 # human table
  python tools/tok_bench.py --json out.json  # machine-readable, for tracking over time
  python tools/tok_bench.py --floor-step-us 40   # exit 1 if per-token decode exceeds the floor
"""

import argparse
import json
import subprocess
import sys
import time

PROMPT = ("The quick brown fox jumps over the lazy dog, and then it does so again with rather more ceremony than the "
          "situation strictly requires, because a sentence long enough to be interesting is a sentence worth measuring "
          "end to end. ") * 3


class Client:
    def __init__(self, binary, json_path, mode):
        self.args = [binary, json_path, mode] + (["--stream"] if mode != "--serve" else [])
        # --serve answers with a plain "id id id\n" line; the decode modes answer with "<len>\n" + raw text, because text
        # can be far longer than a readline and can contain newlines itself.
        self.framed = mode != "--serve"
        # Default buffering, NOT bufsize=0: on a raw pipe Python's readline() issues one read syscall per byte, so a
        # 607-byte reply was measured at 616 us/frame against 254 us buffered -- 360 us of harness, blamed on the server.
        self.p = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=-1)

    def frame(self, payload: bytes):
        self.p.stdin.write(str(len(payload)).encode() + bytes([10]) + payload)
        self.p.stdin.flush()
        header = self.p.stdout.readline()
        if not header:
            raise RuntimeError("server died")
        if not self.framed:
            return header.strip()
        n = int(header.strip())
        out = b""
        while len(out) < n:
            part = self.p.stdout.read(n - len(out))
            if not part:
                raise RuntimeError("short read")
            out += part
        return out

    def close(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            return self.p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.p.kill()
            return -9


def bench(fn, n, warmup=20):
    for _ in range(min(warmup, n)):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    dt = time.perf_counter() - t0
    return dt / n * 1e6, n / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=r"D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/tokenizer.json")
    ap.add_argument("--bin", default=r"C:/Users/eman5/WuBuMM/build/wubumm_tok_encode.exe")
    ap.add_argument("--out", default=None, help="write results as JSON here")
    ap.add_argument("--encode-n", type=int, default=300)
    ap.add_argument("--decode-n", type=int, default=300)
    ap.add_argument("--step-n", type=int, default=2000)
    ap.add_argument("--floor-step-us", type=float, default=None, help="fail if per-token decode is slower than this")
    ap.add_argument("--floor-encode-us", type=float, default=None)
    args = ap.parse_args()

    res = {}

    # spawn + load: time from fork to the first answer, which includes reading tokenizer.json and building tables
    t0 = time.perf_counter()
    enc = Client(args.bin, args.json, "--serve")
    first = enc.frame(PROMPT.encode())
    res["spawn_load_ms"] = (time.perf_counter() - t0) * 1000.0
    n_ids = len(first.split())
    res["prompt_ids"] = n_ids

    us, rate = bench(lambda: enc.frame(PROMPT.encode()), args.encode_n)
    res["encode_us_per_frame"] = us
    res["encode_ids_per_s"] = n_ids * rate
    res["encode_long_prompt_ids"] = n_ids

    dec = Client(args.bin, args.json, "--serve-decode")
    ids_payload = first
    us2, _ = bench(lambda: dec.frame(ids_payload), args.decode_n)
    res["decode_batch_us_per_frame"] = us2

    # one id per frame: the generation pattern
    stream = Client(args.bin, args.json, "--serve-decode")
    token_ids = [int(t) for t in first.split()][:400]
    idx = [0]

    def step():
        i = token_ids[idx[0] % len(token_ids)]
        idx[0] += 1
        stream.frame(str(i).encode())

    us3, rate3 = bench(step, args.step_n)
    res["decode_step_us_per_token"] = us3
    res["decode_step_tokens_per_s"] = rate3

    # sanity: the streamed text must equal the batch decode
    dec_text = dec.frame(ids_payload)
    stream2 = Client(args.bin, args.json, "--serve-decode")
    joined = b"".join(stream2.frame(str(i).encode()) for i in token_ids)
    res["stream_matches_batch_subset"] = joined == dec_text[:len(joined)]

    rc = 0
    rc |= enc.close()
    rc |= dec.close()
    rc |= stream.close()
    rc |= stream2.close()
    res["server_exit_all_zero"] = rc == 0

    print("spawn+load            %8.1f ms   (%d ids for a 3x sentence)" % (res["spawn_load_ms"], n_ids))
    print("encode                %8.2f us/frame   %8.0f ids/s" % (res["encode_us_per_frame"], res["encode_ids_per_s"]))
    print("decode batch          %8.2f us/frame" % res["decode_batch_us_per_frame"])
    print("decode ONE id/step    %8.2f us/token   %8.0f tokens/s  <- generation floor"
          % (res["decode_step_us_per_token"], res["decode_step_tokens_per_s"]))
    print("stream==batch         %s" % ("yes" if res["stream_matches_batch_subset"] else "NO"))
    print("servers exited 0      %s" % ("yes" if res["server_exit_all_zero"] else "NO"))

    bad = []
    if not res["server_exit_all_zero"]:
        bad.append("server exit code")
    if args.floor_step_us is not None and res["decode_step_us_per_token"] > args.floor_step_us:
        bad.append("per-token %.2fus > floor %.2fus" % (res["decode_step_us_per_token"], args.floor_step_us))
    if args.floor_encode_us is not None and res["encode_us_per_frame"] > args.floor_encode_us:
        bad.append("encode %.2fus > floor %.2fus" % (res["encode_us_per_frame"], args.floor_encode_us))

    if args.out:
        res["floors"] = {"step_us": args.floor_step_us, "encode_us": args.floor_encode_us}
        open(args.out, "w").write(json.dumps(res, indent=2))

    for b in bad:
        print("  FAIL", b)
    print("BENCH: %s" % ("FAIL" if bad else "PASS"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
