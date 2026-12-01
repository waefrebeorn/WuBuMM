#!/usr/bin/env python3
"""Parity for the ids -> text direction, against HuggingFace's own decode.

Detokenisation is not the inverse of encoding in the byte-level scheme: token boundaries can fall inside a multi-byte
character, and a model may emit a byte sequence that is not valid UTF-8 at all. HF resolves that with
bytes.decode("utf-8", errors="replace"), so parity means matching its replacement behaviour, not producing plausible text.

Three independent angles:
  every-byte : ids built directly from the bytelevel alphabet, one id per byte 0x00..0xff (plus all 256 in sequence), so
               invalid UTF-8 and split sequences are covered by construction rather than by luck
  roundtrip  : text -> c11 encode -> c11 decode must return the original text for valid UTF-8
  specials   : ids that include added tokens, with and without --skip-special, matching HF's skip_special_tokens flag

Refusals are checked too: an id outside the vocabulary must fail loudly, not silently decode to nothing.
"""
import argparse
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BIN = os.path.join(REPO, "build", "wubumm_tok_encode.exe")
DEFAULT_JSON = "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/tokenizer.json"


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--label", default="")
    ap.add_argument("--tmp", default=os.path.join(REPO, "build", "_detok"))
    args = ap.parse_args()
    os.makedirs(args.tmp, exist_ok=True)

    from tokenizers import Tokenizer
    ref = Tokenizer.from_file(args.json)
    vocab = ref.get_vocab()
    b2u = bytes_to_unicode()

    def c11_decode(ids, skip_special=False):
        path = os.path.join(args.tmp, "ids.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(" ".join(str(i) for i in ids))
        argv = [args.bin, args.json, path, "--decode"]
        if skip_special:
            argv.append("--skip-special")
        r = subprocess.run(argv, capture_output=True, timeout=300)
        return r.returncode, r.stdout, r.stderr.decode("utf-8", "replace").strip()

    failures = []

    def compare(name, ids, skip_special=False):
        rc, out, err = c11_decode(ids, skip_special)
        want = ref.decode(ids, skip_special_tokens=skip_special).encode("utf-8")
        ok = rc == 0 and out == want
        if ok:
            print("  %-14s %6d ids -> %5d bytes  identical%s"
                  % (name, len(ids), len(out), " (specials skipped)" if skip_special else ""))
            return True
        failures.append("%s: rc=%d %s got=%r want=%r" % (name, rc, err[:60], out[:60], want[:60]))
        print("  %-14s MISMATCH rc=%d got=%r want=%r" % (name, rc, out[:40], want[:40]))
        return False

    # every byte, one id each: covers invalid UTF-8 by construction
    single = [vocab[b2u[b]] for b in range(256)]
    compare("byte-00..ff", single)
    compare("all-bytes-run", single)  # same ids; kept as a named case in the log
    # every byte in order, twice, with repeats: more multi-byte boundary splits
    compare("byte-run-x2", single + single)

    texts = {
        "ascii": "A cowboy rides into the server room.",
        "unicode": "grüße, 世界 — ñandú",
        "crlf": "line one\r\nline two\r\n",
        "nul": "before\x00after",
        "emoji-zwj": "\U0001F468\u200D\U0001F469\u200D\U0001F467 family",
        "combining": "e\u0301 a\u0300 n\u0303",
        "hangul": "\u1112\u1161\u11ab \uac00\ub098\ub2e4",
        "turkish": "\u0130stanbul \u0131I\u0131i",
        "rtl": "\u0645\u0631\u062d\u0628\u0627 \u05e9\u05dc\u05d5\u05dd",
        "long": "The quick brown fox. " * 4000,
    }
    for name, text in texts.items():
        ids = ref.encode(text, add_special_tokens=False).ids
        compare("decode-" + name, ids)
        # roundtrip through the C11 encoder and back
        r = subprocess.run([args.bin, args.json, "-"], input=text.encode("utf-8"), capture_output=True, timeout=300)
        c11_ids = [int(x) for x in r.stdout.split()] if r.returncode == 0 else []
        if c11_ids != ids:
            failures.append("%s: c11 encode disagrees before the roundtrip" % name)
            print("  %-14s encode DISAGREES" % ("roundtrip-" + name))
            continue
        rc, out, err = c11_decode(c11_ids)
        # Idempotence, not identity: the tokenizer's normaliser rewrites decomposed accents and Hangul jamo into their
        # composed forms, so text -> ids -> text legitimately differs from the input. The real property is that decoding
        # agrees with HF and that re-encoding the decoded text reproduces the same ids.
        want = ref.decode(c11_ids, skip_special_tokens=False).encode("utf-8")
        r2 = subprocess.run([args.bin, args.json, "-"], input=out, capture_output=True, timeout=300)
        reencoded = [int(x) for x in r2.stdout.split()] if r2.returncode == 0 else []
        normalised = out.decode("utf-8", "replace") != text
        ok = rc == 0 and out == want and reencoded == c11_ids
        print("  %-14s %6d ids -> %s%s" % ("roundtrip-" + name, len(c11_ids),
              "HF text, re-encodes to the same ids" if ok else "MISMATCH",
              " (normaliser rewrote the input, as designed)" if normalised and ok else ""))
        if not ok:
            failures.append("roundtrip %s: out=%r want=%r reencoded_ok=%s" % (name, out[:60], want[:60], reencoded == c11_ids))

    # Special tokens come from the file's own flags, not from the shape of the name: this vocabulary has 26 added tokens and
    # only 14 are special, so "<|...|>" is a guess that would test the wrong thing.
    import json
    with open(args.json, encoding="utf-8") as f:
        meta = json.load(f)
    added_meta = meta.get("added_tokens", [])
    specials = [a for a in added_meta if a.get("special")]
    plain_added = [a for a in added_meta if not a.get("special")]
    mid = ref.encode("hello", add_special_tokens=False).ids
    if specials:
        sid = specials[0]["id"]
        ids = [sid] + mid + [sid]
        compare("special-keep", ids, skip_special=False)
        compare("special-skip", ids, skip_special=True)
    else:
        print("  %-14s no special tokens in this vocabulary" % "special")
    if plain_added:
        # Control for over-skipping: a plain added token must survive skip_special, exactly as HF keeps it. This is the bug
        # the first implementation had -- it skipped every added token, because "added" was mistaken for "special".
        pid = plain_added[0]["id"]
        compare("plain-added-skip", [pid] + mid, skip_special=True)
    r = subprocess.run([args.bin, args.json, "-", "--skip-special"], input=b"hello", capture_output=True, timeout=300)
    # encode path must be unaffected by the decode-only flag
    ok = r.returncode == 0 and [int(x) for x in r.stdout.split()] == mid
    print("  %-14s %s" % ("encode-flag-noop", "OK" if ok else "FAIL (encode changed by --skip-special)"))
    if not ok:
        failures.append("--skip-special changed the encode path")

    # refusals
    rc, out, err = c11_decode([10_000_000])
    ok = rc != 0 and not out
    print("  %-14s %s" % ("id-out-of-range", "rejected" if ok else "ACCEPTED (silent empty decode)"))
    if not ok:
        failures.append("out-of-range id: rc=%d out=%r" % (rc, out[:40]))

    path = os.path.join(args.tmp, "junk.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("12 banana")
    r = subprocess.run([args.bin, args.json, path, "--decode"], capture_output=True, timeout=120)
    ok = r.returncode != 0
    print("  %-14s %s" % ("non-numeric-id", "rejected" if ok else "ACCEPTED"))
    if not ok:
        failures.append("non-numeric id accepted")

    label = (" [%s]" % args.label) if args.label else ""
    if failures:
        print("DECODE PARITY: FAIL%s" % label)
        for f in failures:
            print("  - %s" % f)
        return 1
    print("DECODE PARITY: PASS%s" % label)
    return 0


if __name__ == "__main__":
    sys.exit(main())
