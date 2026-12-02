"""Compare the C11 engine against the reference oracle on the SAME tensors.

The oracle (tools/ref_h3_oracle.py) dumps its inputs, so this feeds the engine literally the same
rows and timestep and then diffs the final layer's output rows. That isolates model math: the
latent<->rows association order is bypassed on purpose (H3_INIT_ROWS96) and tested separately.

What each side does with the same input:
    text   8 rows  of 5120 -> condition_proj + 2 refiner blocks                    (engine: condition_rows)
    audio 26 rows  of 32   -> audio_patch_proj                                      (both)
    video 13 rows  of 96   -> video_patch_proj                                      (both)
    50 DiT blocks over 47 packed rows, tags text 1 / audio 2 / video 0
    final layer: RMSNorm * final_norm, AdaLN(shift, scale), video_out               (both)

    python tools/cmp_h3_oracle.py

Reads build/_ref_h3_{x,audio_x,prompt,pos,video,audio}.f32, writes build/_cmp_*.
"""
import json
import os
import subprocess
import sys

import numpy as np

WD = "D:/models/h3_q8_weights"
ENGINE = "build/wubumm_h3_engine_audio.exe"
P = "build/_ref_h3"

H = 5376
SEQ_TEXT, N_AUDIO, N_VIDEO, AUD = 8, 26, 13, 32
ROWS = SEQ_TEXT + N_AUDIO + N_VIDEO          # 47: text | audio | video (pad rows omitted)


def read(shape, name):
    return np.fromfile(f"{P}_{name}.f32", dtype=np.float32).reshape(shape)


def main():
    meta = json.load(open(f"{P}_meta.json"))
    x = read((meta["seq_len"], 96), "x")
    ax = read((meta["seq_len"], AUD), "audio_x")
    pos = np.fromfile(f"{P}_pos.f32", dtype=np.float64).reshape(meta["seq_len"], 3)
    want_v = read((N_VIDEO, 96), "video")
    want_a = read((N_AUDIO, AUD), "audio")

    img_pos = np.array(meta["img_pos"])
    audio_pos = np.array(meta["audio_pos"])
    text_pos = np.array(meta["text_pos"])
    print(f"oracle: img_pos {img_pos[:3]}..{img_pos[-1]}, audio_pos {audio_pos[0]}..{audio_pos[-1]}, "
          f"text_pos {text_pos[0]}..{text_pos[-1]}")

    # Same tensors the reference consumed.
    rows96 = np.ascontiguousarray(x[img_pos].reshape(-1))
    audio_lat = np.ascontiguousarray(ax[audio_pos].reshape(-1))
    rows96.tofile("build/_cmp_rows96.f32")
    audio_lat.tofile("build/_cmp_audio.f32")

    # The engine reads <weights_dir>/positions.txt: one "t h w" per packed row, and the count must be
    # its token count. Our sequence is text|audio|video with the pad rows dropped, i.e. the first 47
    # rows of the reference's 64.
    packed_pos = pos[:ROWS]
    assert ROWS == SEQ_TEXT + N_AUDIO + N_VIDEO
    with open(f"{WD}/positions.txt", "w") as fh:
        for t, h, w in packed_pos:
            fh.write(f"{t:.17g} {h:.17g} {w:.17g}\n")
    print(f"wrote {WD}/positions.txt ({ROWS} rows)")
    print(f"rope_inv_freq present: {os.path.exists(f'{WD}/rope_inv_freq.f32')}")

    env = {**os.environ, "H3_LATENT_T": "13", "H3_INIT_ROWS96": "build/_cmp_rows96.f32",
           "H3_AUDIO_LATENT": "build/_cmp_audio.f32", "H3_DUMP_X0": "build/_cmp_x0.f32",
           "H3_DUMP_AUDIO": "build/_cmp_audio_out.f32"}
    r = subprocess.run([ENGINE, "build/_dummy_text5120.f32", "build/_cmp_latent.f32", "1", "32", "32"],
                       env=env, capture_output=True, text=True)
    print("engine rc", r.returncode)
    for line in (r.stdout or "").strip().splitlines()[-6:]:
        print("  " + line)
    if r.returncode != 0:
        print(r.stderr[-2000:])
        return 1

    got_v = np.fromfile("build/_cmp_x0.f32", dtype=np.float32).reshape(N_VIDEO, 96)
    cos = float(got_v.ravel() @ want_v.ravel() /
                (np.linalg.norm(got_v) * np.linalg.norm(want_v) + 1e-30))
    rms_g, rms_w = float(np.sqrt((got_v ** 2).mean())), float(np.sqrt((want_v ** 2).mean()))
    mx = float(np.abs(got_v - want_v).max())
    print(f"\nvideo rows: cos {cos:.9f}  max|diff| {mx:.4g}  rms {rms_g:.6f} vs {rms_w:.6f}")
    got_a = np.fromfile("build/_cmp_audio_out.f32", dtype=np.float32).reshape(N_AUDIO, AUD)
    cos_a = float(got_a.ravel() @ want_a.ravel() /
                  (np.linalg.norm(got_a) * np.linalg.norm(want_a) + 1e-30))
    rms_ga, rms_wa = float(np.sqrt((got_a ** 2).mean())), float(np.sqrt((want_a ** 2).mean()))
    print(f"audio rows: cos {cos_a:.9f}  max|diff| {np.abs(got_a - want_a).max():.4g}  "
          f"rms {rms_ga:.6f} vs {rms_wa:.6f}")
    MIN = float(os.environ.get("H3_PARITY_MIN", "0.999"))
    print(f"H3 MODEL: {'PASS' if min(cos, cos_a) >= MIN else 'FAIL'} (threshold {MIN})")
    return 0 if min(cos, cos_a) >= MIN else 1


if __name__ == "__main__":
    sys.exit(main())
