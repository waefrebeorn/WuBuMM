"""Randomised differential fuzz of DECODE, batch and per-step, against HF.

Decode has been verified on texts a human chose. This feeds id lists nobody chose -- random ids across the whole
vocabulary, so most of them are byte fragments, single bytes, specials, control characters and half-characters -- and
compares both directions of the contract:

  batch   ids frame -> bytes must equal tokenizer.decode(ids, skip_special_tokens=X)
  stream  ids one per frame -> the SEQUENCE of chunks must equal HF's DecodeStream(X).step() per step (None => b"")

Per-step comparison matters more than the concatenation: random ids hold back bytes constantly, and a decoder that
emits a prefix early still concatenates to the right text.

  python tools/tok_fuzz_decode.py --n 3000
  python tools/tok_fuzz_decode.py --n 300 --verbose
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


class Server:
    def __init__(self, binary, json_path, stream=False, skip_special=False):
        argv = [binary, json_path, "--serve-decode"]
        if stream:
            argv.append("--stream")
        if skip_special:
            argv.append("--skip-special")
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def frame(self, ids):
        payload = " ".join(str(i) for i in ids).encode()
        self.p.stdin.write(str(len(payload)).encode() + b"\n" + payload)
        self.p.stdin.flush()
        header = self.p.stdout.readline()
        if not header:
            raise RuntimeError("server died")
        header = header.strip()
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

    def reset(self):
        """Start a new generation: the server drops ids it was holding for the previous one."""
        self.frame(["R"])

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
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=os.path.join(REPO, "build", "tok_fuzz_decode_failures.json"))
    args = ap.parse_args()

    from tokenizers import Tokenizer
    from tokenizers.decoders import DecodeStream

    tok = Tokenizer.from_file(args.json)
    vocab_ids = sorted(tok.get_vocab().values())
    specials = sorted(tok.get_added_tokens_decoder().keys())
    top = max(vocab_ids)
    rng = random.Random(args.seed)

    batch = {False: Server(args.bin, args.json), True: Server(args.bin, args.json, skip_special=True)}
    stream = {False: Server(args.bin, args.json, stream=True), True: Server(args.bin, args.json, stream=True, skip_special=True)}

    failures = []
    steps = 0
    held = 0
    try:
        for i in range(args.n):
            ln = rng.randint(0, 24)
            ids = []
            for _ in range(ln):
                if specials and rng.random() < 0.12:
                    ids.append(rng.choice(specials))
                else:
                    ids.append(rng.randrange(0, top + 1))
            for skip in (False, True) if i % 3 == 0 else (False,):
                want = tok.decode(ids, skip_special_tokens=skip).encode("utf-8")
                got = batch[skip].frame(ids)
                if isinstance(got, tuple) or got != want:
                    failures.append({"i": i, "skip": skip, "kind": "batch", "ids": ids,
                                     "want": want.decode("utf-8", "replace")[:80],
                                     "got": (got[1] if isinstance(got, tuple) else got.decode("utf-8", "replace")[:80])})
                    continue
                ds = DecodeStream(skip)
                want_steps = [b"" if c is None else c.encode("utf-8") for c in (ds.step(tok, t) for t in ids)]
                got_steps = [stream[skip].frame([t]) for t in ids]
                for k, (w, g) in enumerate(zip(want_steps, got_steps)):
                    steps += 1
                    if w == b"":
                        held += 1
                    if isinstance(g, tuple) or w != g:
                        failures.append({"i": i, "skip": skip, "kind": "stream", "ids": ids, "at": k,
                                         "want": w.decode("utf-8", "replace"), "got": (g[1] if isinstance(g, tuple) else g.decode("utf-8", "replace"))})
                        break
                if len(got_steps) != len(want_steps):
                    failures.append({"i": i, "skip": skip, "kind": "step-count", "ids": ids})
            for sp in (False, True):
                stream[sp].reset()
            if failures and len(failures) >= 20:
                break
            if args.verbose and i % 500 == 0:
                print("  %d/%d ... %d failures, %d steps" % (i, args.n, len(failures), steps))
    finally:
        rc = 0
        for s in (batch[False], batch[True], stream[False], stream[True]):
            rc |= s.close()

    if failures:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"seed": args.seed, "n": args.n, "failures": failures}, f, indent=1)
        for f_ in failures[:5]:
            print("  FAIL #%d %s skip=%s ids=%s" % (f_["i"], f_["kind"], f_["skip"], f_["ids"][:10]))
            print("        want %r got %r" % (f_.get("want"), f_.get("got")))
        print("  ... all in %s" % args.out)

    print("  %-18s %d trials, %d streamed steps (%d held), seed %d, servers exit %s"
          % ("fuzz-decode", args.n, steps, held, args.seed, rc))
    ok = not failures and rc == 0
    print("DECODE FUZZ: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
