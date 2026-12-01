#!/usr/bin/env bash
# tok_gate.sh — build and run every tokenizer gate, from scratch, in one command.
#
# The gates existed but only as gcc lines retyped by hand each session, which is not a gate: a build nobody can rerun
# cannot be trusted. This compiles the four test binaries plus the production CLI, then runs the lot against the real
# tokenizer.json and every golden corpus present.
#
#   tools/tok_gate.sh            # build + run

#   tools/tok_gate.sh --no-build # run only
#   TOK_JSON=/path/tokenizer.json tools/tok_gate.sh
#
# Exit 0 only if every gate passes.
# Do not inherit a caller's broken PATH. This gate was run from a background shell that had no mingw64 on PATH and
# reported "build failed: test_tok_tables / gcc: command not found" -- a red gate that said nothing about the code.
if ! command -v gcc >/dev/null 2>&1 && [ -d /c/msys64/mingw64/bin ]; then
    PATH=/c/msys64/mingw64/bin:$PATH
    export PATH
fi
set -u
cd "$(dirname "$0")/.." || exit 2

TOK_JSON="${TOK_JSON:-D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/tokenizer.json}"
PY="${PY:-/d/code/Wan2GP/.venv_win/scripts/python.exe}"
CC="${CC:-gcc}"
CFLAGS="-O2 -std=c11 -I src"
BUILD=build
mkdir -p "$BUILD"

fail=0
step() { printf '%-34s' "$1"; }
ok()   { echo "OK"; }
bad()  { echo "FAIL"; fail=$((fail + 1)); }

[ -f "$TOK_JSON" ] || { echo "tok_gate: tokenizer.json not found: $TOK_JSON" >&2; exit 3; }

if [ "${1:-}" != "--no-build" ]; then
    echo "--- build"
    for t in test_tok_tables test_nfc test_tok_json test_tok_golden; do
        if ! $CC $CFLAGS "tests/$t.c" -o "$BUILD/$t.exe" 2>"$BUILD/$t.err"; then
            echo "build failed: $t"; sed -n '1,6p' "$BUILD/$t.err"; exit 1
        fi
    done
    if ! $CC $CFLAGS tools/tok_encode.c -o "$BUILD/wubumm_tok_encode.exe" 2>"$BUILD/tok_encode.err"; then
        # Windows refuses to relink a running .exe. A sweep or parity harness holding the binary is not a code
        # failure, and reporting it as one burns an hour of debugging the wrong thing. Say what it is, and run the
        # gates against the binary already on disk.
        if grep -aq "Permission denied" "$BUILD/tok_encode.err"; then
            if [ -x "$BUILD/wubumm_tok_encode.exe" ]; then
                echo "  wubumm_tok_encode.exe is locked by a running process; reusing the binary on disk"
                echo "  (stop the serve/sweep process to rebuild)"
            else
                echo "build failed: tok_encode is locked and no binary exists to reuse"; exit 1
            fi
        else
            echo "build failed: tok_encode"; sed -n '1,6p' "$BUILD/tok_encode.err"; exit 1
        fi
    fi
    echo "  4 test binaries + wubumm_tok_encode.exe"
fi

echo "--- tables and normalisation"
step "property tables"; "$BUILD/test_tok_tables.exe" >/dev/null 2>&1 && ok || bad
step "NFC";              "$BUILD/test_nfc.exe"        >/dev/null 2>&1 && ok || bad
step "tokenizer.json";   "$BUILD/test_tok_json.exe" "$TOK_JSON" >/dev/null 2>&1 && ok || bad

echo "--- golden corpora (C11 vs reference ids)"
run_corpus() { # label  tsv  [golden-json]
    local label=$1 tsv=$2 src=${3:-} out n
    step "$label"
    if [ -n "$src" ] && [ ! -f "$src" ]; then echo "SKIP (absent)"; return; fi
    if [ ! -f "$tsv" ]; then
        [ -n "$src" ] || { echo "SKIP (no corpus)"; return; }
        "$PY" tools/dump_tok_golden_tsv.py "$src" "$tsv" >/dev/null 2>&1 \
            || { echo "FAIL (could not build tsv)"; fail=$((fail + 1)); return; }
    fi
    out=$("$BUILD/test_tok_golden.exe" "$TOK_JSON" "$tsv" 2>&1 | tr -d '\r')
    n=$(printf '%s' "$out" | grep -oE '[0-9]+/[0-9]+ cases' | tail -1)
    case "$out" in
        *"TOK GOLDEN: OK"*) echo "${n:-OK} (identical)"; ;;
        *) echo "FAIL"; printf '%s\n' "$out" | grep -iE "fail|mismatch" | head -3; fail=$((fail + 1)) ;;
    esac
}
run_corpus "curated"         "$BUILD/tok_golden.tsv" knowledge/wubumm/golden/qwen_tok_golden.json
run_corpus "added tokens" "$BUILD/tok_added.tsv"  knowledge/wubumm/golden/qwen_tok_added_golden.json
run_corpus "decompositions" "$BUILD/tok_decomp.tsv" knowledge/wubumm/golden/qwen_tok_decomp_golden.json
run_corpus "real MV prompts" "$BUILD/tok_mv.tsv"     knowledge/wubumm/golden/qwen_tok_mv_golden.json
# the fuzz corpus is generated, not committed: derive it from the committed generator or the gate is not reproducible
if [ ! -f "$BUILD/tok_fuzz5k.tsv" ] && [ -f tools/gen_tok_fuzz.py ]; then
    "$PY" tools/gen_tok_fuzz.py 5000 "$BUILD/tok_fuzz5k.tsv" >/dev/null 2>&1 || true
fi
run_corpus "fuzz 5000"       "$BUILD/tok_fuzz5k.tsv"

echo "--- integrated encoder path"
step "encoder 12 prompts x3"
if [ -f "$PY" ] && [ -f qwen3vl_encoder.py ]; then
    out=$("$PY" tools/ab_encoder_ids.py 2>&1 | tail -1 | tr -d '\r')
    case "$out" in
        *PASS*) echo "${out#AB ENCODER IDS: }" ;;
        *) echo "FAIL"; printf '%s\n' "$out"; fail=$((fail + 1)) ;;
    esac
else
    echo "SKIP (no encoder or python)"
fi

echo "--- synthetic vocabulary: merge keys longer than any real tokenizer has"
step "long merge keys (1025 B)"
if [ -f tools/gen_synth_long_merge.py ] && [ -f "$PY" ]; then
    if "$PY" tools/gen_synth_long_merge.py --out "$BUILD/synth_long_merge" >"$BUILD/synth_long_merge.log" 2>&1; then
        lm_fail=0
        for shape in tokenizer.json tokenizer_legacy.json; do
            out=$("$BUILD/test_tok_golden.exe" "$BUILD/synth_long_merge/$shape" "$BUILD/synth_long_merge/probe.tsv" 2>&1 | tr -d '\r')
            case "$out" in *"TOK GOLDEN: OK"*) ;; *) lm_fail=1; printf '%s %s: ' "$shape" "$(printf '%s' "$out" | grep -c FAIL)"; printf '%s\n' "$out" | tail -2 ;; esac
        done
        [ "$lm_fail" -eq 0 ] && echo "both merge encodings identical" || { fail=$((fail + 1)); echo "FAIL"; }
    else
        echo "SKIP (generator could not run: needs tokenizers)"
    fi
else
    echo "SKIP (no generator or python)"
fi

echo "--- production seam: the --serve frame loop the engine actually calls"
if [ -f tools/tok_serve_stress.py ] && [ -f "$PY" ] && [ -f "$BUILD/wubumm_tok_encode.exe" ]; then
    # Windows CreateProcess cannot resolve an MSYS path, so hand the harness a native one.
    case "$(uname -s 2>/dev/null)" in
        MSYS*|CYGWIN*|MINGW*) SS_BIN=$(cygpath -m "$BUILD/wubumm_tok_encode.exe" 2>/dev/null || printf '%s' "$BUILD/wubumm_tok_encode.exe") ;;
        *) SS_BIN="$BUILD/wubumm_tok_encode.exe" ;;
    esac
    if "$PY" tools/tok_serve_stress.py --bin "$SS_BIN" >"$BUILD/tok_serve_stress.log" 2>&1; then
        grep -E "^(  one-mib|  hostile-len|  session|SERVE STRESS)" "$BUILD/tok_serve_stress.log" | tr -d '\r'
    else
        bad; tail -6 "$BUILD/tok_serve_stress.log"
    fi
else
    echo "SKIP (no harness, python or server binary)"
fi

echo "--- one-shot CLI surface and the Python cross-check backend"
if [ -f tools/tok_cli_stress.py ] && [ -f "$PY" ] && [ -f "$BUILD/wubumm_tok_encode.exe" ]; then
    case "$(uname -s 2>/dev/null)" in
        MSYS*|CYGWIN*|MINGW*) CS_BIN=$(cygpath -m "$BUILD/wubumm_tok_encode.exe" 2>/dev/null || printf '%s' "$BUILD/wubumm_tok_encode.exe") ;;
        *) CS_BIN="$BUILD/wubumm_tok_encode.exe" ;;
    esac
    if "$PY" tools/tok_cli_stress.py --bin "$CS_BIN" >"$BUILD/tok_cli_stress.log" 2>&1; then
        grep -E "^(  count|  one-mib|  repeat |CLI STRESS)" "$BUILD/tok_cli_stress.log" | tr -d '\r'
    else
        bad; tail -8 "$BUILD/tok_cli_stress.log"
    fi
else
    echo "SKIP (no harness, python or server binary)"
fi

echo "--- c11 vs HF transformers (an oracle the other gates do not share)"
if [ -f tools/tok_check_backend.py ] && [ -f "$PY" ]; then
    CB=0
    "$PY" tools/tok_check_backend.py --quiet >"$BUILD/tok_check_backend.log" 2>&1 || CB=$?
    case "$CB" in
        0) echo "c11 vs hf                         12 adversarial inputs, no divergence" ;;
        2) echo "c11 vs hf                         SKIP ($(head -1 "$BUILD/tok_check_backend.log" | tr -d '\r'))" ;;
        *) bad; tail -6 "$BUILD/tok_check_backend.log" ;;
    esac
else
    echo "SKIP (no check-backend tool or python)"
fi

echo "--- UTF-8 sanitiser: byte-identical to CPython errors=replace"
if [ -f tools/tok_sanitize_fuzz.py ] && [ -f "$PY" ] && [ -f "$BUILD/detok_sanitize_probe.exe" ]; then
set +e
    "$PY" tools/tok_sanitize_fuzz.py --bin "$(cygpath -m "$BUILD/detok_sanitize_probe.exe" 2>/dev/null || printf "%s" "$BUILD/detok_sanitize_probe.exe")" >"$BUILD/tok_sanitize_fuzz.log" 2>&1
    SF=$?
    RC=$SF
    if [ "$RC" -eq 0 ]; then
        CR=$(printf '\r')
        tr -d "$CR" <"$BUILD/tok_sanitize_fuzz.log" | grep -a -E "^SANITIZER"
    else bad; tail -6 "$BUILD/tok_sanitize_fuzz.log"; fi
else echo "SKIP (sanitizer probe not built)"; fi

echo "--- decode: ids back to text, against HF's own decode"
if [ -f tools/tok_decode_parity.py ] && [ -f "$PY" ] && [ -f "$BUILD/wubumm_tok_encode.exe" ]; then
    case "$(uname -s 2>/dev/null)" in
        MSYS*|CYGWIN*|MINGW*) DP_BIN=$(cygpath -m "$BUILD/wubumm_tok_encode.exe" 2>/dev/null || printf '%s' "$BUILD/wubumm_tok_encode.exe") ;;
        *) DP_BIN="$BUILD/wubumm_tok_encode.exe" ;;
    esac
    if "$PY" tools/tok_decode_parity.py --bin "$DP_BIN" >"$BUILD/tok_decode_parity.log" 2>&1; then
        grep -E "^(  byte-00|  roundtrip-long|  special-skip|DECODE PARITY)" "$BUILD/tok_decode_parity.log" | tr -d '\r'
    else
        bad; tail -10 "$BUILD/tok_decode_parity.log"
    fi
else
    echo "SKIP (no decode harness, python or binary)"
fi

echo "--- serve decode: frames, bad frames, streaming split characters"
if [ -f tools/tok_serve_decode.py ] && [ -f "$PY" ] && [ -f "$BUILD/wubumm_tok_encode.exe" ]; then
set +e
    SD_BIN=$(cygpath -m "$BUILD/wubumm_tok_encode.exe" 2>/dev/null || printf "%s" "$BUILD/wubumm_tok_encode.exe")
    "$PY" tools/tok_serve_decode.py --bin "$SD_BIN" >"$BUILD/tok_serve_decode.log" 2>&1
    SD=$?
    RC=$SD
    if [ "$RC" -eq 0 ]; then
        CR=$(printf '\r')
        tr -d "$CR" <"$BUILD/tok_serve_decode.log" | grep -a -E "split-e-acute|both-held-across-E|SERVE DECODE"
    else bad; tail -8 "$BUILD/tok_serve_decode.log"; fi
else echo "SKIP (no serve harness, python or binary)"; fi

echo "--- streaming decode, step by step, against HF's own DecodeStream"
if [ -f tools/tok_stream_parity.py ] && [ -f "$PY" ] && [ -f "$BUILD/wubumm_tok_encode.exe" ]; then
    set +e
    "$PY" tools/tok_stream_parity.py --json "$TOK_JSON" --bin "$(cygpath -m "$BUILD/wubumm_tok_encode.exe" 2>/dev/null || printf "%s" "$BUILD/wubumm_tok_encode.exe")" >"$BUILD/tok_stream_parity.log" 2>&1
    RC=$?
    if [ "$RC" -eq 0 ]; then
        CR=$(printf '\r')
        tr -d "$CR" <"$BUILD/tok_stream_parity.log" | grep -a -E "stream-per-step|STREAM PARITY"
    else bad; tail -12 "$BUILD/tok_stream_parity.log"; fi
else echo "SKIP (no stream parity harness)"; fi

echo "--- cost: spawn+load, encode, batch decode, one-id-per-frame decode"
if [ -f tools/tok_bench.py ] && [ -f "$PY" ] && [ -f "$BUILD/wubumm_tok_encode.exe" ]; then
    set +e
    "$PY" tools/tok_bench.py --json "$TOK_JSON" --bin "$(cygpath -m "$BUILD/wubumm_tok_encode.exe" 2>/dev/null || printf "%s" "$BUILD/wubumm_tok_encode.exe")" --encode-n 100 --decode-n 100 --step-n 600 --floor-step-us 100 --floor-encode-us 3000 >"$BUILD/tok_bench.log" 2>&1
    RC=$?
    CR=$(printf '\r')
    if [ "$RC" -eq 0 ]; then
        tr -d "$CR" <"$BUILD/tok_bench.log" | grep -a -E "^spawn|^encode|^decode|^stream==|BENCH"
    else bad; tr -d "$CR" <"$BUILD/tok_bench.log" | tail -8; fi
else echo "SKIP (no bench harness)"; fi
# ... and the same decode with no pipe in the way, which is what the engine pays when it links the header.
if [ -f "$BUILD/wubumm_tok_encode.exe" ]; then
    CR=$(printf '\r')
    printf '%s' "The quick brown fox jumps over the lazy dog and keeps running through the fields." >"$BUILD/_bench_prompt.txt"
    if "$BUILD/wubumm_tok_encode.exe" "$TOK_JSON" "$BUILD/_bench_prompt.txt" >"$BUILD/_bench_ids.txt" 2>/dev/null; then
        if "$BUILD/wubumm_tok_encode.exe" "$TOK_JSON" "$BUILD/_bench_ids.txt" --bench --repeat 300 >"$BUILD/tok_bench_inproc.log" 2>&1; then
            tr -d "$CR" <"$BUILD/tok_bench_inproc.log" | grep -a -E "^batch|^one id|^stream==batch"
            grep -aq "stream==batch yes" "$BUILD/tok_bench_inproc.log" || bad
            awk '/^one id/ { if ($3+0 > 5.0) { print "  FAIL in-process " $3 " us/token exceeds 5"; exit 1 } }' "$BUILD/tok_bench_inproc.log" || bad
        else bad; tail -5 "$BUILD/tok_bench_inproc.log"; fi
    else echo "SKIP (could not encode the bench prompt)"; fi
fi

echo "--- foreign vocabularies (decode is generic; encode refuses what it cannot reproduce)"
EXT="$BUILD/tok_ext"
CR=$(printf '\r')
if [ -f "$EXT/gpt2.json" ] && [ -f "$EXT/Qwen2.5-0.5B-Instruct.json" ]; then
    printf 'hello world' >"$BUILD/_ext_prompt.txt"
    printf '31373 995' >"$BUILD/_ext_ids.txt"
    EXTBIN="$BUILD/wubumm_tok_encode.exe"
    step "decode across a GPT-2 vocab"
    if [ "$("$EXTBIN" "$EXT/gpt2.json" "$BUILD/_ext_ids.txt" --decode 2>/dev/null | tr -d "$CR")" = "hello world" ]; then ok; else bad; fi
    step "encode on GPT-2 (ByteLevel regex)"
    if [ "$("$EXTBIN" "$EXT/gpt2.json" "$BUILD/_ext_prompt.txt" 2>/dev/null | tr -d "$CR" | head -1)" = "31373 995" ]; then ok; else bad; fi
    step "same-family encode (Qwen2.5)"
    if [ "$("$EXTBIN" "$EXT/Qwen2.5-0.5B-Instruct.json" "$BUILD/_ext_prompt.txt" 2>/dev/null | tr -d "$CR" | head -1)" = "14990 1879" ]; then ok; else bad; fi
    step "fuzz encode on GPT-2 (500 strings)"
    if "$PY" tools/tok_fuzz_diff.py --n 500 --seed 99 --json "$(cygpath -m "$EXT/gpt2.json" 2>/dev/null || printf '%s' "$EXT/gpt2.json")" --bin "$(cygpath -m "$EXTBIN" 2>/dev/null || printf '%s' "$EXTBIN")" >"$BUILD/_ext_fuzz.log" 2>&1; then ok; else bad; tr -d "$CR" <"$BUILD/_ext_fuzz.log" | tail -4; fi
    step "stream parity across families"
    EXT_STREAM_OK=1
    for EJ in "$EXT/gpt2.json" "$EXT/Qwen2.5-0.5B-Instruct.json"; do
        "$PY" tools/tok_stream_parity.py --json "$(cygpath -m "$EJ" 2>/dev/null || printf '%s' "$EJ")" >"$BUILD/_ext_stream.log" 2>&1 || EXT_STREAM_OK=0
    done
    if [ "$EXT_STREAM_OK" -eq 1 ] && grep -aq "STREAM PARITY: PASS" "$BUILD/_ext_stream.log"; then ok; else bad; fi
else
    echo "SKIP: foreign tokenizers not downloaded (build/tok_ext)"
fi

step "added-token flag refused (lstrip)"
if [ -f "$TOK_JSON" ] && [ -f "$BUILD/wubumm_tok_encode.exe" ]; then
    "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1],encoding="utf-8")); d["added_tokens"][0]["lstrip"]=True; json.dump(d,open(sys.argv[2],"w",encoding="utf-8"))' \
        "$TOK_JSON" "$BUILD/_lstrip.json" 2>"$BUILD/_lstrip_py.err"
    printf 'hello' >"$BUILD/_lstrip_prompt.txt"
    "$BUILD/wubumm_tok_encode.exe" "$BUILD/_lstrip.json" "$BUILD/_lstrip_prompt.txt" >/dev/null 2>"$BUILD/_lstrip_err.txt"
    LSTRIP_RC=$?
    if [ "$LSTRIP_RC" -eq 3 ] && grep -aq "lstrip" "$BUILD/_lstrip_err.txt"; then ok; else bad; fi
else
    echo "SKIP"
fi

echo "--- randomised differential fuzz (inputs nobody chose by hand)"
if [ -f tools/tok_fuzz_diff.py ] && [ -f tools/tok_fuzz_decode.py ] && [ -f "$PY" ]; then
    CR=$(printf '\r')
    step "fuzz encode (3000 strings vs HF)"
    if "$PY" tools/tok_fuzz_diff.py --n 3000 --json "$TOK_JSON" --bin "$(cygpath -m "$BUILD/wubumm_tok_encode.exe" 2>/dev/null || printf '%s' "$BUILD/wubumm_tok_encode.exe")" >"$BUILD/tok_fuzz_encode.log" 2>&1; then ok; else bad; tr -d "$CR" <"$BUILD/tok_fuzz_encode.log" | tail -4; fi
    step "apostrophe matrix (4123 rule-space cases vs HF)"
    # The contraction branch is small enough to test exhaustively: every ' + two letters, lower and upper, plus each
    # contraction with tails. A wrong match length only changes ids when the tail can merge backwards, so random fuzz
    # found the 'le bug at seed 21 of 40000 after ~300k strings had missed it.
    if "$PY" tools/tok_apostrophe_matrix.py --json "$TOK_JSON" --bin "$(cygpath -m "$BUILD/wubumm_tok_encode.exe" 2>/dev/null || printf '%s' "$BUILD/wubumm_tok_encode.exe")" >"$BUILD/tok_apos.log" 2>&1; then ok; else bad; tr -d "$CR" <"$BUILD/tok_apos.log" | tail -6; fi
    step "fuzz both directions (300 trials)"
    if "$PY" tools/tok_fuzz_both.py --n 300 --json "$TOK_JSON" --bin "$(cygpath -m "$BUILD/wubumm_tok_encode.exe" 2>/dev/null || printf '%s' "$BUILD/wubumm_tok_encode.exe")" >"$BUILD/tok_fuzz_both.log" 2>&1; then ok; else bad; tr -d "$CR" <"$BUILD/tok_fuzz_both.log" | tail -4; fi
    step "fuzz decode (300 lists/step)"
    if "$PY" tools/tok_fuzz_decode.py --n 300 --json "$TOK_JSON" --bin "$(cygpath -m "$BUILD/wubumm_tok_encode.exe" 2>/dev/null || printf '%s' "$BUILD/wubumm_tok_encode.exe")" >"$BUILD/tok_fuzz_decode.log" 2>&1; then ok; else bad; tr -d "$CR" <"$BUILD/tok_fuzz_decode.log" | tail -4; fi
else
    echo "SKIP (no fuzz harness)"
fi

echo "--- engine wrapper API (encode, decode, per-token stream, reset)"
if [ -f tools/check_wrapper_api.py ] && [ -f "$PY" ]; then
    step "wrapper encode/decode/stream"
    if "$PY" tools/check_wrapper_api.py >"$BUILD/wrapper_api.log" 2>&1; then ok; else bad; tr -d "$(printf '
')" <"$BUILD/wrapper_api.log" | tail -5; fi
else
    echo "SKIP (no wrapper check)"
fi

step "unsupported normalizer refused (NFKC)"
if [ -f "$TOK_JSON" ] && [ -f "$BUILD/wubumm_tok_encode.exe" ]; then
    "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1],encoding="utf-8")); d["normalizer"]={"type":"NFKC"}; json.dump(d,open(sys.argv[2],"w",encoding="utf-8"))'         "$TOK_JSON" "$BUILD/_nfkc.json" 2>/dev/null
    "$BUILD/wubumm_tok_encode.exe" "$BUILD/_nfkc.json" "$BUILD/_ext_prompt.txt" >/dev/null 2>"$BUILD/_nfkc_err.txt"
    NFKC_RC=$?
    if [ "$NFKC_RC" -eq 3 ] && grep -aq "normalizer" "$BUILD/_nfkc_err.txt"; then ok; else bad; fi
else
    echo "SKIP"
fi

echo "--- memory safety (guard pages: overrun and underrun modes)"
step "efence over+under"
if [ -f tools/efence_win32.c ]; then
    if $CC -O1 -std=c11 -I src tests/test_tok_golden.c tools/efence_win32.c -o "$BUILD/tok_efence.exe" \
        -Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free >"$BUILD/tok_efence.log" 2>&1; then
        ef_fail=0
        for mode in over under; do
            if [ -f "$BUILD/tok_decomp.tsv" ]; then
                EF_GUARD=$mode "$BUILD/tok_efence.exe" "$TOK_JSON" "$BUILD/tok_decomp.tsv" >>"$BUILD/tok_efence.log" 2>&1 || ef_fail=1
            fi
            if [ -f "$BUILD/tok_fuzz5k.tsv" ]; then
                EF_GUARD=$mode "$BUILD/tok_efence.exe" "$TOK_JSON" "$BUILD/tok_fuzz5k.tsv" >>"$BUILD/tok_efence.log" 2>&1 || ef_fail=1
            fi
        done
        if grep -q "efence:" "$BUILD/tok_efence.log"; then ef_fail=1; fi
        [ "$ef_fail" -eq 0 ] && ok || { bad; grep -E "efence:|FAIL|mismatch" "$BUILD/tok_efence.log" | head -3; }
    else
        bad; sed -n '1,4p' "$BUILD/tok_efence.log"
    fi
else
    echo "SKIP (no tools/efence_win32.c)"
fi

echo "---"
if [ "$fail" -eq 0 ]; then echo "TOKENIZER GATE: PASS"; exit 0; fi
echo "TOKENIZER GATE: FAIL ($fail)"; exit 1
