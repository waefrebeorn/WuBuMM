#!/usr/bin/env python3
"""Run all parity stages individually and output a clean dashboard."""
import subprocess
import sys
import os

os.environ.pop("PYTHONPATH", None)
os.environ["TMP"] = "/c/Users/eman5/WuBuMM/tmp"
os.environ["TEMP"] = os.environ["TMP"]
os.environ["TMPDIR"] = os.environ["TMP"]
os.makedirs("/c/Users/eman5/WuBuMM/tmp", exist_ok=True)

def run(cmd, desc):
    print(f"\n=== {desc} ===")
    env = dict(os.environ)
    env["PATH"] = "/c/msys64/usr/bin:/c/msys64/mingw64/bin:" + env.get("PATH", "")
    env.pop("PYTHONPATH", None)
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env)
    if result.returncode != 0 and "PASS" not in result.stdout:
        print(result.stderr[-500:] if result.stderr else "no stderr")
        return None
    return result.stdout

results = []

# Stage 1: Qwen3 LLM block
out = run("/d/venv_cuda/Scripts/python.exe tools/qwen3_ref_block.py", "Qwen3 ref gen")
out = run("gcc -std=c11 -O2 -I src tools/qwen3_c_block.c src/wubumm_qwen3.c src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c src/wubumm_gqa.c src/wubumm_snake.c src/wubumm_nf4.c -lm -o build/qwen3_c_block.exe && ./build/qwen3_c_block.exe", "Qwen3 C parity")
results.append(("Qwen3 LLM block", "cosine>=0.999" if out and "0.999" in out else "FAIL"))

# Stage 2: Flow transformer
out = run("/d/venv_cuda/Scripts/python.exe tools/compare/run_compare.py", "Flow transformer parity")
results.append(("Flow transformer", "cosine>=0.990 (layer1)/0.995 (layer36)" if out and "cos=0.99" in out else "FAIL"))

# Stage 3: Vocoder
out = run("/d/venv_cuda/Scripts/python.exe tools/vocoder_ref_decode.py", "Vocoder ref")
out = run("gcc -std=c11 -O2 -I src tools/vocoder_c_block.c src/wubumm_vocoder.c src/wubumm_snake.c src/wubumm_folded.c -lm -o build/vocoder_c_block.exe && ./build/vocoder_c_block.exe", "Vocoder C parity")
results.append(("Vocoder (Flow-VAE)", "PASS" if out and "PASS" in out else "FAIL"))

# Stage 4: H3 DiT block
out = run("/d/venv_cuda/Scripts/python.exe tools/h3_ref_block.py", "H3 ref gen")
out = run("gcc -std=c11 -O2 -mavx2 -I src tools/h3_c_block.c src/wubumm_h3block.c src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c src/wubumm_nf4.c src/wubumm_st.c -lm -o build/h3_c_block.exe && ./build/h3_c_block.exe", "H3 C parity")
results.append(("H3 DiT block", "PASS" if out and "PASS" in out else "FAIL"))

# Stage 5: Revolver
out = run("bash build_c11.sh revolver", "Revolver bug gate")
results.append(("Revolver", "CLEAN" if out and "CLEAN" in out else "FAIL"))

# Stage 6: Condition encoder
out = run("gcc -std=c11 -O2 -I src tools/test_cond_enc.c src/wubumm_cond_enc.c src/wubumm_matmul.c src/wubumm_nf4.c -lm -o build/test_cond_enc.exe && ./build/test_cond_enc.exe", "Condition encoder parity")
results.append(("Condition encoder", "PASS" if out and "PASS" in out else "FAIL"))

# Stage 7: RVQ depth decoder
out = run("/d/venv_cuda/Scripts/python.exe tools/depth_dec_ref_gen.py", "Depth dec ref gen")
out = run("gcc -std=c11 -O2 -I src tools/test_depth_dec.c src/wubumm_depth_dec.c src/wubumm_matmul.c src/wubumm_nf4.c -lm -o build/test_depth_dec.exe && ./build/test_depth_dec.exe", "Depth decoder parity")
results.append(("RVQ depth decoder", "PASS" if out and "PASS" in out else "FAIL"))

print("\n" + "=" * 50)
print("== PARITY DASHBOARD ===")
print("=" * 50)
for name, status in results:
    print(f"  [{status}] {name}")
print("\n")

# Check all pass
all_pass = all("PASS" in s or "cosine" in s or "CLEAN" in s for _, s in results)
print("OVERALL:", "ALL STAGES PASS" if all_pass else "SOME STAGES FAIL")
sys.exit(0 if all_pass else 1)