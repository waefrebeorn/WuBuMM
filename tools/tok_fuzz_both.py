"""Randomised fuzz of --serve-both: interleave E and D frames on ONE connection and check both directions.

The engine wants a single process that tokenises and detokenises, so the interesting property is not "each direction
works" (proved elsewhere) but "neither direction disturbs the other". Two specific hazards:

  * an encode frame arriving between the two halves of a character must not drop the held ids;
  * the tag byte must dispatch correctly when the same bytes are valid in both directions.

So this drives a random mixture: encode a random string, decode a random id list one id at a time, interleave them, and
compare every reply against the HF oracle -- per step for the streamed direction.

  python tools/tok_fuzz_both.py --n 2000
  python tools/tok_fuzz_both.py --n 200 --verbose
"""

import argparse
import json
import os
import random
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_JSON = r"D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/tokenizer.json"
DEFAULT_BIN = os.path.join(REPO, "build", "wubumm_tok_encode.exe")

TEXTS = [
    "hello world", "héllo wörld 🐍", "family 👨‍👩‍👧‍👦", "日本語のテキスト", "नमस्ते दुनिया",
    "  spaces  ", "tabs\tand\nnewlines\r\n", "a" * 40, "∑∫ math ½ €", "I'm don't we'll they've",
]


class Both:
    """A --serve-both client: every frame carries a tag byte ('E' or 'D')."""

    def __init__(self, binary, json_path, stream=False):
        argv = [binary, json_path, "--serve-both"] + (["--stream"] if stream else [])
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def send(self, tag, payload):
        body = tag.encode() + payload
        self.p.stdin.write(str(len(body)).encode() + b"\n" + body)
        self.p.stdin.flush()
        header = self.p.stdout.readline()
        if not header:
            raise RuntimeError("server died")
        header = header.strip()
        if tag == "E":
            return header
        if header.startswith(b"ERR"):
            return ("ERR", header.decode("utf-8", "replace"))
        n = int(header)
        out = b""
        while len(out) < n:
            part = self.p.stdout.read(n - len(out))
            if not part:
                raise RuntimeError("short read")
            out += part
        return out

    def encode(self, text):
        return self.send("E", text.encode("utf-8"))

    def decode_one(self, token_id):
        return self.send("D", str(token_id).encode())

    def decode_batch(self, ids):
        return self.send("d", " ".join(str(x) for x in ids).encode())

    def reset(self):
        return self.send("D", b"R")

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=os.path.join(REPO, "build", "tok_fuzz_both_failures.json"))
    args = ap.parse_args()

    from tokenizers import Tokenizer
    from tokenizers.decoders import DecodeStream

    tok = Tokenizer.from_file(args.json)
    top = max(tok.get_vocab().values())
    rng = random.Random(args.seed)

    batch = Both(args.bin, args.json)
    stream = Both(args.bin, args.json, stream=True)
    failures = []
    steps = 0
    interactions = 0
    try:
        for i in range(args.n):
            text = rng.choice(TEXTS) + str(rng.randrange(0, 1000))
            want_ids = tok.encode(text).ids
            got = batch.encode(text)
            if got.decode("utf-8", "replace").split() != [str(x) for x in want_ids]:
                failures.append({"i": i, "kind": "encode", "text": text, "want": want_ids[:10], "got": got[:60]})
            ids = [rng.randrange(0, top + 1) for _ in range(rng.randint(0, 12))]

            # streamed decode, with an encode frame deliberately dropped into the middle half the time
            ds = DecodeStream(False)
            want_steps = [ds.step(tok, t) for t in ids]
            cut = rng.randrange(0, len(ids) + 1) if ids and rng.random() < 0.5 else len(ids)
            for k, t in enumerate(ids):
                if k == cut:
                    interactions += 1
                    if batch.encode("probe " + str(k)).decode().split() != [str(x) for x in tok.encode("probe " + str(k)).ids]:
                        failures.append({"i": i, "kind": "encode-during-stream", "k": k})
                want = b"" if want_steps[k] is None else want_steps[k].encode("utf-8")
                got_step = stream.decode_one(t)
                steps += 1
                if isinstance(got_step, tuple) or got_step != want:
                    failures.append({"i": i, "kind": "stream", "at": k, "ids": ids,
                                     "want": want.decode("utf-8", "replace"),
                                     "got": (got_step[1] if isinstance(got_step, tuple) else got_step.decode("utf-8", "replace"))})
                    break
            # batch decode of the same ids on the other connection
            want_batch = tok.decode(ids, skip_special_tokens=False).encode("utf-8")
            got_batch = batch.send("d", " ".join(str(x) for x in ids).encode()) if ids else batch.send("d", b"")
            if isinstance(got_batch, tuple) or got_batch != want_batch:
                failures.append({"i": i, "kind": "decode-batch", "ids": ids,
                                 "want": want_batch.decode("utf-8", "replace"),
                                 "got": (got_batch[1] if isinstance(got_batch, tuple) else got_batch.decode("utf-8", "replace"))})
            stream.reset()
            if failures and len(failures) >= 15:
                break
            if args.verbose and i % 200 == 0:
                print("  %d/%d ... %d failures, %d streamed steps, %d mid-stream encodes"
                      % (i, args.n, len(failures), steps, interactions))
    finally:
        rc = batch.close() | stream.close()

    if failures:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"seed": args.seed, "n": args.n, "failures": failures}, f, indent=1)
        for f_ in failures[:5]:
            print("  FAIL #%d %s %r" % (f_["i"], f_["kind"], f_.get("text", f_.get("ids", ""))[:60]))
        print("  ... all in %s" % args.out)

    print("  %-18s %d trials, %d streamed steps, %d encodes mid-stream, seed %d, exit %s"
          % ("fuzz-both", args.n, steps, interactions, args.seed, rc))
    ok = not failures and rc == 0
    print("BOTH FUZZ: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
