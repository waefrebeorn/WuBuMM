"""Prompt text -> token ids. C11 by default, with the HF tokenizer available as an oracle.

    WUBUMM_TOK_BACKEND = "c11" (default) | "hf" | "check"

  c11   : build/wubumm_tok_encode.exe --serve, no transformers import at all. The 151k-entry tokenizer.json parse costs
          ~80 ms, the encode ~0.36 ms, so one process is kept alive and fed one prompt per line.
  hf    : transformers AutoTokenizer, the reference.
  check : run both and raise on any difference. Use this whenever the C side changes, so a divergence is caught by the
          next real encode instead of by a stale golden file.

Text containing a newline cannot ride the line protocol, so it falls back to a one-shot process reading stdin.
Paths are overridable: WUBUMM_TOK_BIN, WUBUMM_TOKENIZER_JSON, WUBUMM_MODEL_DIR.
"""
import json
import os
import subprocess

REPO = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BIN = os.path.join(REPO, "build", "wubumm_tok_encode.exe")
DEFAULT_MODEL_DIR = r"D:\code\Wan2GP\ckpts\Qwen3-VL-32B-Instruct"


def _model_dir():
    return os.environ.get("WUBUMM_MODEL_DIR", DEFAULT_MODEL_DIR)


def _tok_json():
    p = os.environ.get("WUBUMM_TOKENIZER_JSON")
    if p:
        return p
    return os.path.join(_model_dir(), "tokenizer.json")


class C11Tokenizer:
    """The engine's tokenizer. Speaks to the C11 binary over a line protocol."""

    def __init__(self, binary=None, tokenizer_json=None):
        self.binary = binary or os.environ.get("WUBUMM_TOK_BIN", DEFAULT_BIN)
        self.tokenizer_json = tokenizer_json or _tok_json()
        self._proc = None
        if not os.path.exists(self.binary):
            raise FileNotFoundError(
                "%s missing; build it with: gcc -O2 -std=c11 -I src tools/tok_encode.c -o build/wubumm_tok_encode.exe"
                % self.binary)

    def _ensure(self):
        if self._proc is None or self._proc.poll() is not None:
            # Binary pipes on purpose: text mode would rewrite "\n" as "\r\n" on Windows and the C side reads bytes.
            # Buffered output on purpose too: with bufsize=0 this readline() was one read syscall per byte, so a 400-token
            # prompt (1,959 bytes of ids) cost 1,675 us/call against ~130 us of actual encoding -- 1,500 us of syscalls
            # inside the engine's own prompt path. bufsize=-1 is still binary; it just reads in chunks.
            self._proc = subprocess.Popen(
                [self.binary, self.tokenizer_json, "--serve"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                bufsize=-1,
            )
        return self._proc

    def encode(self, text):
        """Returns a list of ids. Length-prefixed frame: '<n>\\n' then n raw bytes, reply is one line of ids."""
        data = text.encode("utf-8")
        p = self._ensure()
        p.stdin.write(b"%d\n" % len(data))
        if data:
            p.stdin.write(data)
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            err = p.stderr.read() if p.stderr else b""
            raise RuntimeError("tokenizer process died: %r" % (err[:400],))
        line = line.decode("utf-8").rstrip("\r\n")
        # The server answers "ERR <reason>" when it cannot tokenise. Treating that (or an empty reply) as "zero ids"
        # would hand the model an empty prompt and call it a successful encode.
        if not line:
            raise RuntimeError("tokenizer replied with an empty line (expected ids, EMPTY or ERR)")
        if line == "EMPTY":  # zero ids for an empty prompt is a real answer, not a failure
            return []
        if line.startswith("ERR"):
            raise RuntimeError("tokenizer refused the frame: %s" % line[3:].strip())
        return [int(x) for x in line.split()]

    def _encode_oneshot(self, text):
        r = subprocess.run([self.binary, self.tokenizer_json, "-"],
                           input=text.encode("utf-8"), capture_output=True)
        if r.returncode != 0:
            raise RuntimeError("tokenizer failed rc=%d: %r" % (r.returncode, r.stderr[:400]))
        out = r.stdout.decode("utf-8").strip()
        return [int(x) for x in out.split()] if out else []

    def close(self):
        if self._proc and self._proc.poll() is None:
            self._proc.stdin.close()
            self._proc.wait(timeout=5)
        self._proc = None


class HFTokenizer:
    def __init__(self, model_dir=None):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir or _model_dir(), trust_remote_code=True)

    def encode(self, text):
        return list(self.tok.encode(text, add_special_tokens=False))


class CheckingTokenizer:
    """Runs both; the C side is what gets returned, but any disagreement is fatal and loud."""

    def __init__(self, c11=None, hf=None):
        self.c11 = c11 or C11Tokenizer()
        self.hf = hf or HFTokenizer()

    def encode(self, text):
        got = self.c11.encode(text)
        want = self.hf.encode(text)
        if got != want:
            n = min(len(got), len(want))
            first = next((i for i in range(n) if got[i] != want[i]), n)
            raise ValueError("tokenizer divergence at id %d for %r: c11 %s vs hf %s (len %d vs %d)"
                             % (first, text[:80], got[max(0, first - 2):first + 3], want[max(0, first - 2):first + 3],
                                len(got), len(want)))
        return got

    def close(self):
        self.c11.close()


def get_tokenizer(backend=None):
    backend = (backend or os.environ.get("WUBUMM_TOK_BACKEND") or "c11").lower()
    if backend == "c11":
        return C11Tokenizer()
    if backend == "hf":
        return HFTokenizer()
    if backend == "check":
        return CheckingTokenizer()
    raise ValueError("WUBUMM_TOK_BACKEND must be c11, hf or check, not %r" % backend)


def spec():
    """The parts of tokenizer.json that decide ids, for recording next to any golden."""
    d = json.load(open(_tok_json(), encoding="utf-8"))
    return {
        "normalizer": d.get("normalizer"),
        "pre_tokenizer": d.get("pre_tokenizer"),
        "added_tokens": len(d.get("added_tokens", [])),
        "vocab_size": len(d["model"]["vocab"]),
        "merges": len(d["model"]["merges"]),
    }
