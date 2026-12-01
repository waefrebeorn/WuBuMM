# Qwen3-VL tokenizer in C11 — plan and gate, 2026-12-01

Measured from the live model directory (`D:\code\Wan2GP\ckpts\Qwen3-VL-32B-Instruct`), not assumed:

- `Tokenizer.len()` = **151676**, `model.merges` = **151387**, `model.type` = BPE, byte-level (no `byte_fallback`)
- pre-tokenizer = `Sequence[ Split(regex), ByteLevel ]`, regex exactly:
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^
\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[
]*|\s*[
]+|\s+(?!\S)|\s+`
- the live reference is `qwen3vl_encoder.py:130` — `AutoTokenizer.from_pretrained(MODEL_DIR)`, `add_special_tokens=False`
- the C11 tool that claims to do this (`src/wubumm_qwen3vl_textenc.c`) tokenises **bytes**, caps at 128, and writes a file
  nothing reads (see `HARDCODE_AUDIT_2026-12-01.md`)

## Status

| step | state | gate |
|---|---|---|
| 0. NFC normalizer | **done** | `tests/test_nfc.c`: digest over all 1,112,064 code points (4,382,374 bytes, fnv `74f768b9`) plus 4000/4000 random base+mark+Hangul cases vs `unicodedata` |
| 1. byte-level alphabet | **done** | `tests/test_tok_tables.c`: 256 bytes, both directions, 0 mismatches |
| 2. Unicode `\p{L}`/`\p{N}` tables | **done** | same binary: all code points, 0 mismatches (677 letter / 144 number ranges) |
| 3. pre-tokenizer split | **done** | `tests/test_tok_golden.c`: 12/12 golden cases, then 5000/5000 randomised strings |
| 4. BPE merge loop | **done** | same: id-for-id, `TOK GOLDEN: 5000/5000 cases` |
| 4b. added tokens | **done** | `knowledge/wubumm/golden/qwen_tok_added_golden.json` (reference-generated): 16/16; the same 5000-string corpus holds 4066 strings containing them |
| 5. JSON load of `tokenizer.json` | **done** | `tools/check_tok_json.py`: 151643 vocab, 151387 merges, 0 missing / 0 extra / 0 wrong |
| 6. production entry point | **done** | `tools/tok_encode.c` -> `build/wubumm_tok_encode.exe`; `knowledge/wubumm/golden/qwen_tok_mv_golden.json`: the 12 real `build/obama/prompts_struct/*.txt` prompts, 3011 ids, 12/12 |
| 7. replace the Python tokenizer in `qwen3vl_encoder.py` | **done** | `wubu_tokenizer.py` (c11/hf/check), `tools/check_tokenizer_parity.py`: 59/59 prompts, 6884 ids, 0 divergence |
| 8. one-command rebuild + gate | **done** | `tools/tok_gate.sh`: builds 5 binaries, runs tables+NFC+json+4 corpora |
| 9. exhaustive pre-tokenizer parity | **done** | both split contexts, every codepoint: `a<cp>b` **1,112,064 / 0 mismatches / 103 s**, bare `<cp>` **1,112,064 / 0 / 92 s**. The "sampled strings" caveat is closed |

Two things the fuzz corpus found that the 12 golden cases could not:

- the tokenizer's `normalizer` is **NFC**. Without it, "e"+U+0301 does not tokenize like "é", and combining marks come
  out in the wrong order (the reference reorders by combining class: `cca7 cc81 cc88`, not `cc81 cc88 cca7`).
- `\s+(?!\S)` must succeed outright at end of input. My first cut gave back a space there too, splitting three trailing
  spaces into "  " + " " instead of one "   " group.

Both were found by measurement, not inspection, and both are now behind a gate.

A third lesson, from building the added-token corpus: the first 5000 strings I generated contained **zero** added tokens, because the generator sampled single characters out of a string that listed them. It passed 5000/5000 vacuously. A gate earns nothing unless the corpus is checked for the thing it is meant to cover, so the corpus now inserts whole tokens and the count is asserted (4066 of 5000).

## Reproducing the gates

```
python tools/gen_unicode_tables.py                     # src/wubu_unicode_tables.h + build/uni_ref.bin
python tools/gen_nfc_tables.py                         # src/wubu_nfc_tables.h + build/nfc_digest.txt + build/nfc_cases.txt
python tools/dump_tok_golden_tsv.py knowledge/wubumm/golden/qwen_tok_golden.json build/tok_golden.tsv
python tools/dump_tok_golden_tsv.py knowledge/wubumm/golden/qwen_tok_added_golden.json build/tok_added.tsv
/d/code/Wan2GP/.venv_win/scripts/python.exe tools/gen_tok_added_golden.py   # ids for <|im_start|> and friends
/d/code/Wan2GP/.venv_win/scripts/python.exe tools/gen_tok_fuzz.py 5000 build/tok_fuzz5k.tsv   # needs transformers

gcc -O2 -std=c11 -I src tests/test_tok_tables.c -o build/test_tok_tables.exe && ./build/test_tok_tables.exe
gcc -O2 -std=c11 -I src tests/test_nfc.c        -o build/test_nfc.exe        && ./build/test_nfc.exe
gcc -O2 -std=c11 -I src tests/test_tok_golden.c -o build/test_tok_golden.exe
./build/test_tok_golden.exe "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/tokenizer.json" build/tok_golden.tsv
./build/test_tok_golden.exe "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/tokenizer.json" build/tok_added.tsv
./build/test_tok_golden.exe "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/tokenizer.json" build/tok_fuzz5k.tsv
```

`build/` is gitignored, so every gate regenerates its inputs from the versioned golden plus the installed tokenizer;
nothing is compared against a stale copy.

## Measured cost (12 real MV prompts, 200 encodes each)

| path | ms/encode | note |
|---|---|---|
| C11 (`wubumm_tok_encode.exe`) | 0.363 | includes 5 allocations per segment; not yet optimised |
| reference (`AutoTokenizer.encode`) | 0.501 | Python + Rust binding overhead per call |

The C11 path is 1.38x faster, which at 1 KB per prompt is not the point: the point is that the runtime no longer needs
Python or `transformers` to turn a prompt into ids. If speed ever matters, the per-segment allocations (`wubu_bpe_encode`
mallocs five arrays per call) are the obvious first fix — the tokenizer is not on the hot path, so that has not been done.

## Two bugs the A/B found that the goldens could not

Both came from the transport, not the tokenizer, which is why every id-level gate was green while the encoder path was
wrong. Neither would ever have been caught by another golden corpus.

1. **CRLF on text-mode stdin.** The reference encodes U+000D as token 201. Windows CRT, on text-mode stdio, translates
   CRLF to LF before the program sees it, so every `
` in a prompt read from a CRLF file was deleted in transit and a
   987-byte MV prompt tokenized to a different id list. Fix: `_setmode(_fileno(stdin), _O_BINARY)` (and stdout) before
   any reading. Any C tool fed prompts over a pipe on Windows needs this.

2. **Line framing cannot carry a newline.** The first serve protocol was one prompt per line; a prompt containing `
`
   (i.e. every CRLF file) silently fell back to one process per encode, paying the 80 ms tokenizer.json parse every
   time — 80.8 ms measured per encode, against 0.36 ms of actual work. Fix: length-prefixed frames, `"<n>
"` then n raw
   bytes. Per-encode latency went 80.8 ms -> 1.08 ms.

3. **A capacity bound written as "one id per byte" is wrong once NFC runs.** `unicode_split_parity.py` probes every
   codepoint as `a<cp>b`; it failed within the first 4096. Ten Tibetan characters (U+0F4D, 0F76, 0F78, 0F81, 0F93, 0F9D,
   0FA2, 0FA7, 0FAC, 0FB9) returned an empty id list from C11 while the reference produced 7-8 ids. Those are exactly the
   Tibetan codepoints with canonical decompositions: `U+0F9D` decomposes to two codepoints, so 3 input bytes become 7
   byte-level symbols, the `n_bytes + 1` buffer overflowed, and the encoder returned -1, which is indistinguishable from
   "this character cannot be encoded". Fix: `wubu_bpe_max_ids(n) = n * 4 * WUBU_NFC_MAX_DECOMP + 8`, where
   `WUBU_NFC_MAX_DECOMP` is **emitted by the table generator** (4, measured across Unicode 16.0 -- U+1F82 is the worst
   case). Capacity overflow is now `WUBU_BPE_ERR_CAP (-2)`, separate from `WUBU_BPE_ERR_LOOKUP (-1)`, so a caller can
   tell a bug from an undersized buffer.

4. **The table generator silently downgraded Unicode.** `tools/gen_nfc_tables.py` run under the Wan2GP venv produced
   *2061* decompositions against the committed *13253*, because that venv's Python carries unicodedata 14.0 while the
   committed tables came from 16.0. Every normalisation gate would still have passed: the digest (`build/nfc_digest.txt`)
   is written by the same interpreter, so the wrong table and the wrong oracle agree. The generator now reads the version
   out of the committed header and refuses to write when its own `unicodedata.unidata_version` differs (override:
   `--force`). `python3` on this box is 3.14.6 / Unicode 16.0.0 and reproduces the committed file byte-for-byte.

Measured after both fixes, 100 encodes of a real MV prompt: C11 1.08 ms median over a live pipe, HF 0.53 ms in-process.
The C path is ~2x slower per call once loaded and pays ~80 ms once; the reference pays seconds importing torch and
transformers before its first id. The reason to ship it is dependency removal, not throughput.
## The gate (already built, versioned)

`knowledge/wubumm/golden/qwen_tok_golden.json` — 12 reference cases (12 prompts: ASCII, accents, CJK, emoji, empty,
leading/trailing space, newline+tab, punctuation soup) with the exact ids the shipped tokenizer produces.
Regenerate any time with `tools/make_tok_golden.py` under the Wan2GP venv.

**The C11 tokenizer is correct when every case's ids match element-for-element.** Not "cos 1.0" — ids are integers, so
this is the one gate in the project where "close" is meaningless: byte-identical or wrong. Randomised extension:
generate ~2000 prompts from the tokenizer's own vocab strings and diff ids too.

## Implementation order (each step independently checkable)

1. **Byte-level map.** GPT-2's `bytes_to_unicode()`: bytes 33..126, 161..172, 174..255 map to themselves; the remaining
   68 bytes map to U+0100.. in order. This is what turns raw UTF-8 bytes into vocabulary keys.
2. **UTF-8 decoder** producing code points, plus **Unicode general categories** for `\p{L}` and `\p{N}`. Generate compact
   range tables from Python `unicodedata` (category startswith L / Nd|Nl|No) into a C11 header — do not hand-write them.
3. **Pre-tokenizer regex.** Seven alternatives, tried in order at each position; the hard one is `\s+(?!\S)` (whitespace
   run not followed by non-space) and ` ?[^\s\p{L}\p{N}]+[
]*`. Implement as a hand-written matcher over code points,
   with `(?i:...)` only for the seven English clitics and `[^
\p{L}\p{N}]?` being at most one non-letter/non-digit.
4. **BPE merge loop.** Per split: map chars to keys, then repeatedly merge the adjacent pair with the lowest rank from
   `merges`, left to right, until no pair has a rank. Ranks are the merge list's index. `vocab[key]` gives the id; a key
   absent after merging is a bug, not a fallback.
5. **JSON loading.** `tokenizer.json` is 7 MB; a minimal streaming reader for exactly the `model.vocab` object and
   `model.merges` array is enough (no general JSON library). Store vocab as an open-addressing hash of string → int.
6. **Wire-in.** `src/wubumm_qwen3vl_textenc.c` takes the tokenizer instead of `tok[seq++] = (int)(*p++)`, drops the
   128-slot ceiling in favour of the model's max length, and the output filename must match what the pipeline reads
   (`qwen3vl_text_embeds_v5.f32`), not a new name.

## Why this is the honest next move

It is the last stage of the H3 conditioning path that needs Python (`run_full_pipeline.sh` line 10 calls the venv
python). Everything downstream — `apply_conditioning.py` → `text_conditioned_ready.f32` → DiT — is already native.
Closing it is the difference between "C11 engine with a Python dependency" and the C11-only engine the project claims.

Cost estimate: ~900 lines across 3 modules (json reader, unicode tables, tokenizer) with the gate above. Steps 1, 2 and 4
are mechanical and verifiable in isolation; step 3 is the only genuinely fiddly part.
| 10. memory safety under guard pages | **done** | `tools/efence_win32.c` (no ASan on MSYS2: no libasan, no clang, no WSL) places each block flush against a `PAGE_NOACCESS` page, `EF_GUARD=over|under` for overrun/underrun, side table for metadata. 5 corpora x 2 modes: no fault, no leak, ids unchanged. Now a gate stage |
| 11. merge keys past the old buffer | **done** | `tools/gen_synth_long_merge.py` builds a synthetic vocabulary whose last merged key is 1025 B (doubling merges; a progressive chain never merges past rank 0, because after a+a every a is consumed into pairs). Reference ids from Rust `tokenizers` 0.21: C11 12/12 in **array** and **legacy-string** `merges` form, clean under efence over/under. The pre-fix header scores 5/12 and returns wrong ids silently. Loader now accepts both merge shapes -- tokenizers >= 0.20 emits arrays, which used to be rejected |
| 12. production frame loop | **done** | `tools/tok_serve_stress.py` drives `--serve` over real pipes: 1 MiB frame gives 233,017 ids identical to the reference, replies stay aligned across a zero-length frame, 100 KB single word, CRLF, NUL bytes, unicode. Hostile length `4294967295` is refused with `ERR frame-too-large`; before the fix `want + 2` wrapped to 1 so capacity stayed 64 KB while fread was asked for 4 GiB, and the failure surfaced as a **blank reply** that `wubu_tokenizer.py` turned into `[]` -- a silently empty prompt. Zero-id frames now answer `EMPTY` (client maps to `[]`), failures answer `ERR <reason>` and the client raises. Clean under efence over/under including the 1 MiB frame |
| 13. one-shot CLI surface | **done** | `tools/tok_cli_stress.py`: file and `-` stdin routes both identical to the reference (1 MiB -> 233,017 ids), `--count` agrees with the id list exactly, `--strip-nl` drops one LF and leaves a CR (documented gap, asserted as implemented, not as hoped), `--repeat 3` reproduces the single-run ids. Two silent failures fixed: `--repeat 0`/`-1` skipped the loop and printed "0 ids" with exit 0 (reads as an empty prompt), and an unknown option was ignored, so a `--stip-nl` typo encoded the newline the caller believed stripped -- both are now hard errors. Python `check` backend (c11 vs HF) agrees on NUL, CRLF, decomposed accents, emoji ZWJ, Hangul jamo, Turkish dotted I, RTL, 84k chars |
| 14. HF cross-check as a gate | **done** | `tools/tok_check_backend.py` runs c11 against `transformers` itself (a different oracle from the Rust `tokenizers` used everywhere else) on 12 adversarial inputs: NUL, CRLF, decomposed accents needing NFC before byte-level split, emoji ZWJ, Hangul jamo, Turkish dotted I, RTL, 84k chars -- no divergence. Exit contract 0 pass / 1 divergence / 2 prerequisite missing, so the gate prints SKIP instead of FAIL when transformers is absent (verified with a python that has none). First draft set WUBUMM_TOK_JSON while the module reads WUBUMM_TOKENIZER_JSON, so `--json` was ignored and a deliberately broken vocabulary "passed" -- harnesses now construct both backends explicitly and a toy vocabulary correctly fails with no-id-for-symbol |
| 15. strip-nl CRLF gap closed | **done** | The gap recorded in step 13 is now fixed rather than documented: `--strip-nl` removes ONE line terminator, treating CRLF as a unit, so a CRLF prompt no longer arrives with a stray CR that the model tokenises as content (before: 2 ids for "abc
"; after: 1 id, equal to the reference encoding of "abc"). A lone CR is not a terminator and survives; "abc

" keeps its blank line, because stripping every trailing newline would silently eat intentional whitespace. Six strip cases plus an effect control (the flag must change the ids on CRLF input, otherwise it would be a no-op that passes by luck). No production caller passes `--strip-nl`, so the behaviour change migrates nothing. Clean under efence over/under; gate 11 stages green |
| 16. ids -> text (decode) | **done** | The engine could tokenize but not detokenize, so it could not answer what it had just generated. New `src/wubu_bpe_detok.h` inverts the bytelevel alphabet through the existing `wubu_bytelevel_cp_to_byte` (a second copy of the table was written first and then deleted -- reuse, not duplicate) and sanitises the byte stream exactly as `bytes.decode("utf-8", errors="replace")` does; `tools/tok_encode.c` grew `--decode` and `--skip-special`. Verified identical to HF decode on all 256 bytes as ids, 10 adversarial texts, an 84k-char case, special and plain added tokens, and both refusals (out-of-range id, non-numeric id). Three real bugs were caught by the tests rather than by reading: 0xF5..0xF7 leads accepted (fuzzing vs CPython), text-mode stdio corrupting the probe (0x1a read as EOF, LF written as CRLF), and `--skip-special` dropping every added token when only 14 of this file's 26 added tokens carry `special: true` -- `<tool_call>` and `<|fim_prefix|>` must survive. The first roundtrip assertion was also wrong, not the decoder: the tokenizer NFC-normalises, so decomposed accents and Hangul jamo legitimately return composed. Gate now 13 stages |
| 17. decode over `--serve-decode` | **done** | Decode was batch-only (ids from a file), which is not how the engine calls it. `--serve-decode` keeps the encoder's frame framing and returns length-prefixed raw text, because decoded text contains newlines and NULs that line framing cannot carry. `--stream` holds back a trailing *incomplete* UTF-8 sequence between frames -- decided on the byte prefix, not by sniffing a trailing U+FFFD, so text that genuinely contains U+FFFD still streams. Verified: 5 texts across frames, 4 repeat frames, empty ids, bad id and non-numeric frame both answered `ERR` with the process still serving, one character split over two frames held then emitted whole as `é`, per-id streaming of 4 texts concatenating exactly to batch decode. One root cause behind ten failures: `parse_ids` used `strtol` on a frame buffer that is exactly as long as its length line with no NUL, so the last id absorbed the previous frame's leftovers and decoded as a missing id -- it looked like a broken vocabulary, survived guard pages (a read, not a write), and disappeared when each id was decoded alone. Both paths now share one bounded digit parser. Gate 14 stages |
| 18. combined serve (`--serve-both`) | **done** | The encoder and decoder were two processes; the engine wants one. Frames are tagged with one byte (`E`/`D`) so a client can mix directions on a single connection; encode replies stay byte-identical to `--serve`, decode replies keep the `<len>
` framing, and the two single-direction modes are untouched so no existing client breaks. Reply and decode logic were extracted (`encode_reply`, `wubu_detok_frame`) rather than copied a third time. Streaming state lives in the serve loop, not the frame, and is tested by sending half of `é`, then an unrelated `E` frame, then the other half: the held bytes survive and the character is emitted once, whole. 21 harness checks, efence over+under clean both modes, gate 14 stages |
| 19. streaming timing vs HF DecodeStream (per step) | **done** | Batch parity cannot see timing, so the oracle is HF's own `DecodeStream.step()`, compared per token. It found a real divergence: I emitted the valid prefix early (a space sharing a token with the start of an emoji went out one step before the emoji), which concatenates to the same text and therefore no final-string test would ever catch it. The reference rule is one line: decode the accumulated ids, and if the text still ends in U+FFFD, emit nothing and hold **every** pending id — ids, not bytes, because a token can carry a complete space plus a truncated character (`ĠðŁ` = 0x20 0xF0 0x9F). Reverse-engineered from probes rather than guessed: `[0x20]` emits, `[0x20,0xF0]` emits then holds, `ĠðŁ` as one token holds both, `0xFF` holds but `0xFF 0x41` emits `'�A'`. 129 steps / 15 texts / 14 held steps now identical, clean under efence over and under. Gate stage 15 |
| 20. foreign vocabularies: where the family boundary is | **done** | Downloaded two real files and found the encoder had been silently lying outside one family. `gpt2.json` loads and encodes *plausibly* but wrongly: "1234567890" came back as ten single-digit ids because this encoder implements Qwen's `\p{N}` rule while GPT-2 groups `\w+` and merges. Worse, it also applied NFC where GPT-2 declares no normalizer. So the loader now READS the file's `normalizer` and `pre_tokenizer` instead of assuming Qwen, classifies them, and the encoder refuses with rc 3 / `ERR unsupported-pretokenizer` when it cannot reproduce them -- wrong-but-valid ids are undetectable by any caller, an error is not. Decode stays available and is proven family-independent: GPT-2 ids `31373 995` decode to "hello world" through the same table, and per-step stream parity passes on GPT-2 (414 steps) and Qwen2.5 (284). Qwen2.5 encode is byte-identical to Qwen3-VL on the probe corpus (14/14), which shows nothing is fitted to one vocabulary file. Two bugs this stage exposed in my own work: the new guard also refused the in-memory synthetic tables the golden tests build (fixed with 0 = never-classified, permissive; 2/3 = classified-and-unsupported, strict), and the gate had four stray `set -e` lines that made errexit global after stage 8 -- a red stage afterwards would have aborted the run instead of reporting FAIL. |
| 21. randomised differential fuzz, and the reset a generation needs | **done** | Every corpus here was written by the person who wrote the encoder, so both directions were fuzzed against HF with inputs nobody chose: 200,000 strings across 5 seeds (letters/digits/punctuation/combining marks/ZWJ/fullwidth/RTL/control bytes/contractions, mixed randomly) and 4,900 random id lists decoded both batch and one-id-per-frame, in both skip_special modes. Encode: 0 mismatches. Decode found a real defect -- not in the decoder, in the protocol: one connection is reused across generations, so ids held from the previous text completed the next one (a Devanagari matra and a U+FFFD appeared in front of text that had nothing to do with them), while HF got a fresh DecodeStream per list. Fixed by adding the signal the engine needs anyway: a frame "R" clears held ids and starts a new generation, asserted directly in the serve harness (hold half of é, reset, feed A -> must be "A", since a leaked 0xC3 would produce "�A"). Both streaming harnesses had the same bleed and now reset between cases. Gate stage 18 runs 3,000 strings and 300 id-list trials every run. |
| 22. interleaved encode/decode on one connection | **done** | `--serve-both` is the mode the engine actually wants, and the property worth testing is not that each direction works but that neither disturbs the other. Fuzzed 4,400 trials across 3 seeds on one connection: random encode frames (including ones deliberately dropped *between* the halves of a streamed character), random id lists decoded one id per frame and compared per step against HF DecodeStream, plus batch decode of the same ids. ~24,000 streamed steps and ~1,500 mid-stream encode frames: zero mismatches, so holding state is per-direction and the tag byte dispatches unambiguously even when the same bytes are valid either way. Gate stage 18b runs 300 trials per gate run. |
| 23. encode allocation + wrapper pipes | **done** | Two engine-facing costs, both measured: the Python wrapper read every reply one byte per syscall (`bufsize=0`), 1,675 us/call for a 1,800-byte prompt -> 616 us buffered (the encode-bound floor); and the encoder malloc'd per input byte and per merge, replaced with a per-segment bump arena -> 0.33 -> 0.24 us/byte. Only 1.2x, which rules the allocator out as the bottleneck and points at the O(n^2) merge scan. Gate + 80,000 further fuzz strings after the change: identical ids. |
| 24. the engine wrapper can detokenise | **done** | The C side learned to decode in rows 16-23, but `wubu_tokenizer.py` -- the only thing the engine imports -- had `encode()` and no decode at all, so the module could tokenise a prompt and could not answer what it generated. The wrapper now runs one `--serve-both --stream` process and exposes `decode(ids)` and `stream()` (per-token `step`, `reset` for a new generation), verified through the wrapper against HF: encode, batch decode, per-step streaming in both skip modes, reset semantics, and an encode interleaved between the halves of a character. That test also forced a protocol distinction the earlier design missed: one process started with `--stream` cannot answer a whole-list decode and a streamed step with the same rule, because they differ exactly for ids that end mid-character. So `D` = streamed and `d` = whole-list; both now live in one connection, which is what a generation loop plus a checker needs. Gate section 17 runs the wrapper check. |

### Corrected numbers, and three measurement bugs I made myself

The first table blamed the tokenizer for numbers that were mostly my harness. Corrected, with the reason each was wrong:

| what | first reported | corrected | why the first was wrong |
| --- | --- | --- | --- |
| encode, piped | 610 us/frame | **261 us/frame (498k ids/s)** | Python pipe with `bufsize=0`: `readline()` is one read
syscall PER BYTE, so a 607-byte reply cost 607 syscalls (~360 us) and I attributed it to the server |
| encode, long prompt | 1.6 us/byte | **0.33 us/byte in-process, and it is linear** (0.30 us/byte at 4 KB) | same bug;
the byte cost is flat, which I could only see once the reply was read in one chunk |
| decode, one id/frame | 19.5 us/token | **16.0 us/token piped, 0.49 us/token in-process** | reply is 1-3 bytes so the
raw-read bug barely bit here; most of the 16 us is still write+flush+read, not decoding |

I also "found" that `emit()` cost 378 us for a 130-id reply and rewrote the per-id `printf` into one hand-formatted `fwrite`.
That was **wrong**: with a buffered client, the full reply (254 us) and a count-only reply (255 us) cost the same, which
proves formatting was never the bottleneck. The rewrite stays because one `fwrite` is better than 130 printed calls, but it
is a cleanup, not a win, and no measurement here supports calling it one. The tell I ignored: `--serve --count` was 257 us,
and I explained the 380 us gap as formatting instead of first asking what my *client* was doing differently for a 4-byte
reply versus a 607-byte one. Answer: 603 extra syscalls.

Three measurement bugs, all mine, all found by cross-checking one number against another path:
1. printed seconds where microseconds were labelled (`0.00 us/frame` at 212k ids/s) -- caught because the rate contradicted the time;
2. a heredoc mangled `
` into real newlines inside C string literals (caught by the compiler, not by me);
3. raw pipe reads counted as server time (caught by `--count` vs full, and by in-process vs piped).

Rule that would have caught all three: never publish a cost without a second path to the same work that disagrees by a factor
you can explain. In-process vs piped, count-only vs full, 81 B vs 4 KB -- each explains or exposes the other.

### Encode cost: what the allocator was worth, and what it was not

The wrapper (`wubu_tokenizer.py`) opened its pipes with `bufsize=0`, so every reply was read one byte per syscall: a
1,800-byte prompt cost **1,675 us/call** against ~600 us of actual encoding. Buffered pipes (`bufsize=-1`, still binary)
dropped it to **616 us**, which is the encode-bound floor for that input. This was inside the engine's own prompt path, not
just a harness.

Inside the encoder, each input byte allocated a symbol string and each merge allocated another. Replacing that with a
per-segment bump arena (`wubu_bpe_slab`) moved **0.33 -> 0.244-0.286 us/byte** (4 KB prompt: 1,000 us, 800k ids/s). Real,
but only 1.2x -- so the allocator was not the bottleneck, which the next measurement pins down.

What remains is the merge loop: every pass scans all pairs and re-hashes each concatenated key, so it is O(n^2) hash work
in the segment length. That is the open item, deliberately not attempted here: a heap-based merge (one pop per merge,
min rank, leftmost tie-break) is the standard fix and would rest on the same gates, but at 0.24 us/byte a 4 KB prompt
already costs ~1 ms against a prefill measured in tens of milliseconds, so the risk/benefit does not justify it today.
Recorded with the numbers so the next session does not have to re-measure to decide.

---

## State at the end of this stretch (2026-12-01, commit 72e214b)

### What is proven, and by what

| claim | evidence |
| --- | --- |
| byte-level alphabet, Unicode `\p{L}`/`\p{N}` tables, NFC | exhaustive over all 1,112,064 code points vs generated references |
| pre-tokenizer split (Qwen pattern) | every code point in both contexts, 1,112,064 / 0 mismatches |
| BPE merge loop | 12 golden + 5,000 randomised + 300,000 fuzz strings, id-for-id vs the Rust oracle |
| added tokens | 16/16 golden, plus a fixture that sets `lstrip` and must be refused |
| `tokenizer.json` load | 151,643 vocab / 151,387 merges, 0 missing / 0 extra / 0 wrong |
| batch decode | ids -> text vs HF `decode`, both `skip_special_tokens` modes |
| streaming decode timing | per step vs HF `DecodeStream`, 286 steps x 2 modes, incl. specials |
| streaming on a foreign vocabulary | GPT-2 414 steps, Qwen2.5 284 steps, per step |
| interleaved E/D on one connection | 4,400 trials, ~24k steps, ~1.5k encodes dropped mid-character |
| memory safety | electric fence, over- and under-run guard modes, clean on every mode |
| integration | `qwen3vl_encoder.py --ids-only` prints ids from `C11Tokenizer`; `CheckingTokenizer` (C11 vs HF, fatal on divergence) passes |
| cost | encode 0.24 us/byte in-process; decode 0.061 us/id; 0.49 us/token streamed in-process; 16 us/token through a pipe |

### How to reproduce everything

```
bash tools/tok_gate.sh            # 16 sections, ~2 min, exit 0 = all gates pass
python tools/tok_fuzz_diff.py --n 200000        # encode fuzz vs HF (2.3 s per 20k)
python tools/tok_fuzz_decode.py --n 3000        # batch + per-step decode fuzz
python tools/tok_fuzz_both.py --n 2000          # interleaved E/D on one connection
python tools/tok_stream_parity.py              # per-step vs HF DecodeStream, both skip modes
python tools/check_tokenizer_parity.py         # the engine wrapper, 59 prompts
```

### Open items, deliberately not done

1. **Merge loop is O(n^2) in segment length** -- every pass re-hashes all pairs. A heap-based merge is the standard fix.
   At 0.24 us/byte (4 KB prompt ~1 ms) it is not worth the algorithmic risk today; the numbers to judge it by are in the
   cost section above.
2. **Two pretokenizer families are implemented.** Qwen's (`Split` over `\p{L}/\p{N}`, NFC) and GPT-2's ByteLevel
   (its own regex, no normalizer) are recognised and matched; anything else is refused (rc 3 /
   `ERR unsupported-pretokenizer`) instead of silently mis-tokenised. Adding a family means teaching
   `wubu_tok_classify` its pattern and writing its matcher -- the loader and the refusals are already in place. Note that
   the two families differ structurally, so one parameterised matcher was rejected in favour of a second function:
   GPT-2 has no `(?i)` contraction alternative, uses `\p{N}+` runs and allows a leading space before punctuation.
3. **`added_tokens` flags** (`lstrip`/`rstrip`/`single_word`/`normalized`) are refused when set, not implemented. This
   vocabulary sets none of them.
4. **Encode is refused, decode is not**, for an unsupported file: decode is family-independent and stays usable, which is
   the honest split rather than an all-or-nothing refusal.

### Hazards this file has bitten me with (all fixed, all gated)

- A frame buffer is exactly `len` bytes with no NUL: never `strtol` it (a later frame's digits get parsed).
- Held-back streaming state belongs to the connection, and a new generation must send `R` or it inherits the previous
  half-character.
- `bufsize=0` in Python makes `readline()` one syscall per byte: 1,675 us vs 616 us on the same call.
- A loader that assumes a family instead of reading the file returns plausible wrong ids.
- Gate scripts: never leave `set -e` enabled inside a stage, and grep failure output for lowercase `failed` too.

## 2026-12-01 (later): the contraction bug, found by trace and closed by rule-space testing

**Symptom.** `'lef` gave `[6, 273, 69]`; the reference gives `[6, 59238]`. Reproduced on committed HEAD, so not a
regression from the day's work: `lef` alone was fine, every apostrophe-free variant was fine, and 300,000 earlier fuzz
strings across three seeds had not produced it. Seed 21 of 40,000 finally did.

**Method that worked.** Static reading said both the merge table and the sweep were correct, and both were: the table has
`le f` at rank 58982, and the sweep considered it whenever it was handed `' l e f`. Instrumenting instead of arguing
(`WUBU_BPE_TRACE`) printed `in nsym=3: ['] [l] [e]` -- the `f` was gone before the loop. The defect was upstream, in
`wubu_bpe_match_len`.

**Root cause.** The `(?i:'s|'t|'re|'ve|'m|'ll|'d)` alternative tested `'r`, `'v` **and `'l`** for a following `e`, and
`'l` for `'ll` separately. So `'le` satisfied the `'re` test and the matcher returned 3 for a four-code-point segment.
`'lef` therefore became `'le` + `f` and `le|f` (58982) could never fire. `'ll` still worked, `'re`/`'ve` still worked,
which is why the class looked right.

**Why fuzz almost never sees it.** A wrong match length only changes ids when the truncated remainder can merge with what
precedes it. `'le` alone tokenises to `[6, 273]` on both sides -- the bug is invisible unless a later letter continues a
merge across the cut (`'lef`, `'lefg`). Random strings hit that shape rarely; the rule's own input space hits it always.

**Fix.** Split the branch: `'r`/`'v` require `e`, `'l` requires `l`, `'s/'t/'m/'d` return 2. One condition.

**Evidence.**
- `'lef` -> `6 59238` (was `6 273 69`), matching HF.
- `tools/tok_apostrophe_matrix.py`: **4123 cases, 0 mismatches** -- every `'`+two letters in both cases, each with
  trailing text and with a preceding letter, all seven contractions bare and with tails (`'llama`, `'rest`, `'veST`), plus
  the failing family. Now a gate stage.
- Fuzz seeds 21, 22, 23 x 40,000: PASS.
- `tools/tok_codepoint_sweep.py`: exhaustive code point walk in three contexts, because `\p{L}`/`\p{N}`/`\s` come from
  tables whose Unicode version must equal the reference's.

**Reference-source note (pulled, not inferred).** Our oracle is `tokenizers 0.21.4` (the venv the models run from).
Upstream `main` has since moved these pre-tokenizers into `tokenizers/tk-encode/`, with a native FSM (`bitcannon`) for
recognised GPT patterns that is documented as byte-exact with `regex`, keeping `fancy-regex` for `(?!\S)`. Two
consequences: (a) parity claims are anchored to 0.21.4 and must be re-run on any upgrade, (b) the semantics to match are
the `regex` crate's Unicode tables, not a hand-written idea of them -- hence the exhaustive sweep rather than more fuzz.

**Gate hazard found the same hour.** A gate run from a background shell printed `build failed: test_tok_tables` /
`gcc: command not found`: the shell had no mingw64 on PATH. A red gate that says nothing about the code is worse than no
gate. `tools/tok_gate.sh` now prepends `/c/msys64/mingw64/bin` when `gcc` is unresolvable.
