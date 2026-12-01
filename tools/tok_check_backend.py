#!/usr/bin/env python3
"""c11 vs HF transformers cross-check, as a gate stage.

The C11 tokenizer is verified against the Rust `tokenizers` library by every other harness. That is a different oracle from
the one the engine's Python side actually calls: `wubu_tokenizer.get_tokenizer("check")` compares against the model's own
`transformers` implementation, which applies its own normalisation quirks. Agreement with `tokenizers` but divergence from
`transformers` would be a real bug that no other test can see.

Exit codes are part of the contract so the gate can tell "cannot run here" from "found a divergence":
  0  every case agrees
  1  divergence (prints the first differing index per case)
  2  prerequisites missing (transformers, model dir, c11 binary) -- the gate reports SKIP, not FAIL

Why the case list looks like this: each entry is a place where two independent implementations plausibly differ.
Decomposed accents force NFC before byte-level split; ZWJ emoji and Hangul jamo sit on multi-codepoint boundaries;
Turkish dotted I is the classic case-folding trap; CRLF and NUL bytes probe pre-tokenizer whitespace handling.
"""
import argparse
import os
import sys

CASES = [
    ("ascii", "plain words, commas, and 1 2 3"),
    ("empty", ""),
    ("whitespace", "   \t  \n\n  "),
    ("nul", "before\x00after"),
    ("crlf", "line one\r\nline two"),
    ("combining", "e\u0301 a\u0300 n\u0303"),
    ("already-nfc", "\u00e9 \u00e0 \u00f1"),
    ("emoji-zwj", "\U0001F468\u200D\U0001F469\u200D\U0001F467 family"),
    ("hangul-jamo", "\u1112\u1161\u11ab \uac00\ub098\ub2e4"),
    ("turkish", "\u0130stanbul \u0131I\u0131i"),
    ("rtl", "\u0645\u0631\u062d\u0628\u0627 \u05e9\u05dc\u05d5\u05dd"),
    ("long", "The quick brown fox. " * 4000),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None, help="tokenizer.json for the c11 backend (defaults to wubu_tokenizer's)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    # A missing vocabulary is a missing prerequisite, not a divergence: exit 2 so the gate reports SKIP instead of FAIL.
    if args.json and not os.path.exists(args.json):
        print("check backend needs the tokenizer json: %s does not exist" % args.json)
        return 2

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, repo)
    try:
        import wubu_tokenizer as w
    except Exception as exc:  # noqa: BLE001 - any import failure means "cannot run here"
        print("check backend unavailable: %s" % exc)
        return 2

    try:
        # Construct both sides explicitly. First draft set an env var and hoped: the module reads WUBUMM_TOKENIZER_JSON,
        # the tool set WUBUMM_TOK_JSON, so --json was ignored and the negative control "passed" against the real
        # vocabulary. Never let a harness depend on a name it has not verified.
        c11 = w.C11Tokenizer(tokenizer_json=args.json) if args.json else w.C11Tokenizer()
        tok = w.CheckingTokenizer(c11=c11, hf=w.HFTokenizer())
    except ImportError as exc:
        print("check backend needs transformers: %s" % exc)
        return 2
    except FileNotFoundError as exc:
        print("check backend needs the c11 binary: %s" % exc)
        return 2
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        if "transformers" in msg or "not installed" in msg.lower():
            print("check backend needs transformers: %s" % msg)
            return 2
        print("check backend failed to start: %s" % msg)
        return 1

    failures = []
    try:
        for name, text in CASES:
            try:
                ids = tok.encode(text)
            except Exception as exc:  # noqa: BLE001 - divergence surfaces as an exception from the checker
                failures.append("%s: %s" % (name, str(exc)[:200]))
                print("  %-12s DIVERGED" % name)
                continue
            if not args.quiet:
                print("  %-12s %6d chars -> %6d ids  c11 == hf" % (name, len(text), len(ids)))
    finally:
        try:
            tok.close()
        except Exception:
            pass

    if failures:
        print("CHECK BACKEND: FAIL")
        for f in failures:
            print("  - %s" % f)
        return 1
    print("CHECK BACKEND: PASS (%d cases, no divergence)" % len(CASES))
    return 0


if __name__ == "__main__":
    sys.exit(main())
