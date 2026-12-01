"""Gate the engine-facing wrapper API, not just the C binary: encode, decode, per-token stream, and reset.

The C side has parity gates, but the engine talks to `wubu_tokenizer.C11Tokenizer`, and that class had no decode at all --
the module could tokenise a prompt and could not answer what it generated. These checks run through the wrapper exactly as
the engine does (one `--serve-both` process, tagged frames) and compare with HF:

  encode      text -> ids
  decode      ids -> text, batch
  stream      one id at a time, per-step equality with HF DecodeStream (None => "")
  reset       a new generation must not inherit the previous half-character
  interleave  an encode between two halves of a character must not disturb the stream

  python tools/check_wrapper_api.py
"""

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from wubu_tokenizer import C11Tokenizer  # noqa: E402

TEXTS = [
    "hello world", "héllo wörld 🐍", "family 👨‍👩‍👧‍👦", "日本語のテキスト", "مرحبا بالعالم",
    "नमस्ते दुनिया", "tabs\tand\nnewlines\r\n", "  spaces  ", "∑∫ math ½ €", "a" * 60,
    "<|im_start|>user\nhi<|im_end|>",
]


def main():
    from tokenizers import Tokenizer
    from tokenizers.decoders import DecodeStream as HfStream

    json_path = os.environ.get("WUBUMM_TOKENIZER_JSON") or r"D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/tokenizer.json"
    ref = Tokenizer.from_file(json_path)
    tok = C11Tokenizer(tokenizer_json=json_path)
    tok_s = C11Tokenizer(tokenizer_json=json_path, skip_special=True)
    failures = []
    steps = 0

    try:
        for text in TEXTS:
            ids = ref.encode(text).ids
            if tok.encode(text) != ids:
                failures.append("encode %r: %r vs %r" % (text, tok.encode(text)[:8], ids[:8]))
            got, want = tok.decode(ids), ref.decode(ids, skip_special_tokens=False)
            if got != want:
                failures.append("decode %r: %r vs %r" % (text, got, want))
            got_s, want_s = tok_s.decode(ids), ref.decode(ids, skip_special_tokens=True)
            if got_s != want_s:
                failures.append("decode(skip) %r: %r vs %r" % (text, got_s, want_s))

            st = tok.stream()
            hf = HfStream(False)
            joined = ""
            for k, t in enumerate(ids):
                want_chunk = hf.step(ref, t)
                want_chunk = "" if want_chunk is None else want_chunk
                got_chunk = st.step(t)
                steps += 1
                if got_chunk != want_chunk:
                    failures.append("stream %r step %d: %r vs %r" % (text, k, got_chunk, want_chunk))
                    break
                joined += got_chunk
            if joined != want:
                failures.append("stream join %r: %r vs %r" % (text, joined, want))

        # reset semantics: half a character, new generation, then a clean character
        st = tok.stream()
        c3 = ref.get_vocab()["Ã"]   # the byte-level stand-in for 0xC3
        a_id = ref.get_vocab()["A"]
        held = st.step(c3)
        st.reset()
        after = st.step(a_id)
        if held != "" or after != "A":
            failures.append("reset: held %r then %r (expected '' then 'A')" % (held, after))

        # an encode frame between the halves must not disturb the held state
        st = tok.stream()
        a9 = ref.get_vocab()["©"]   # 0xA9
        first = st.step(c3)
        tok.encode("interleaved encode between the halves")
        second = st.step(a9)
        if first != "" or second != "é":
            failures.append("interleave: %r then %r (expected '' then 'é')" % (first, second))

        # encode still correct after all that streaming
        if tok.encode("hello world") != ref.encode("hello world").ids:
            failures.append("encode after streaming: wrong ids")
    finally:
        tok.close()
        tok_s.close()

    for f in failures[:6]:
        print("  FAIL", f)
    print("  %-18s %d texts, %d streamed steps, encode+decode+stream+reset+interleave" % ("wrapper-api", len(TEXTS), steps))
    print("WRAPPER API: %s" % ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
