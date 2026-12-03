#!/usr/bin/env python3
"""Recompile the shaders whose SPIR-V target is older than their features require, regenerate
their embedded headers, and keep the change ONLY if both output md5 gates still hold.

Validation reported 5 modules whose SPIR-V version is below 1.3 while they use
SPV_KHR_vulkan_memory_model or GroupNonUniform.  The embedded *_shader.h is the build input, so
recompiling the .spv alone changes nothing; the header must be regenerated too.

Rules encoded here:
  * every header is backed up before being touched;
  * if the build fails, or either md5 gate moves, every header is restored and 0 is returned;
  * nothing is committed - the caller decides.
"""
import os, re, struct, subprocess, sys, shutil, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VK = os.path.join(ROOT, "src", "vulkan")
SLANGC = r"C:/VulkanSDK/1.4.357.0/Bin/slangc.exe"
GLSLANG = r"C:/VulkanSDK/1.4.357.0/Bin/glslangValidator.exe"
TARGET_ENV = "vulkan1.2"          # SPIR-V 1.5 - comfortably above the 1.3 requirement
EXE = os.path.join(ROOT, "build", "h3vk2_pi_tiled_g16.exe")
MODEL = "C:/AI_NVMe/models/h3/minimax_h3_pi2step_i8.safetensors"

# md5 of the current output at each gate, measured before this script exists
GATES = [
    ("H3_NBLOCKS=1", "build/_sg1.bin", "c02f3faf5215050ccc4798251b3d8cd4",
     {"H3_NBLOCKS": "1"}),
    ("H3_NBLOCKS=3", "build/_sg3.bin", "a2f7fd129f165975995d1b5f907e9b4e",
     {"H3_NBLOCKS": "3", "H3_RESIDENT_IMAGE": "1", "H3_R2X": "1"}),
]


def spirv_version(path):
    with open(path, "rb") as f:
        d = f.read(8)
    v = struct.unpack("<I", d[4:8])[0]
    return (v >> 16, (v >> 8) & 0xFF)


def source_for(stem):
    for ext in (".slang", ".comp"):
        p = os.path.join(VK, stem + ext)
        if os.path.exists(p):
            return p
    return None


def write_header(stem, spv_path):
    """Regenerate a header IN THE FORMAT IT ALREADY USES.

    The tree contains two shapes and they are not interchangeable:
      * uint32_t <stem>_shader[]                      (adaln_modulate, gemm_i8_raw)
      * const unsigned char <stem>_shader_data[] plus
        const size_t <stem>_shader_size               (clamp, final_layer, final_layer2,
                                                       readback, rmsnorm_generic)
    Emitting the wrong one defines symbols nobody references and leaves the real ones stale, which is
    what broke the first run of this script.
    """
    data = open(spv_path, "rb").read()
    src = os.path.basename(source_for(stem))
    hdr = os.path.join(VK, stem + "_shader.h")
    existing = open(hdr).read() if os.path.exists(hdr) else ""

    if ("unsigned char %s_shader_data[]" % stem) in existing:
        body = ["    " + ", ".join("0x%02x" % b for b in data[i:i + 12]) + ","
                for i in range(0, len(data), 12)]
        out = (["// Auto-generated from %s" % src,
                "static const unsigned char %s_shader_data[] = {" % stem]
               + body
               + ["};",
                  "static const size_t %s_shader_size = %d;" % (stem, len(data))])
    elif ("uint32_t %s_shader[]" % stem) in existing:
        words = struct.unpack("<%dI" % (len(data) // 4), data)
        body = ["    " + ", ".join("0x%08x" % w for w in words[i:i + 8]) + ","
                for i in range(0, len(words), 8)]
        out = (["// Auto-generated from %s" % src,
                "static const uint32_t %s_shader[] = {" % stem] + body + ["};"])
    else:
        raise RuntimeError("no known declaration for %s in %s - refusing to guess"
                           % (stem, os.path.basename(hdr)))

    with open(hdr, "w", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def md5(path):
    if not os.path.exists(path):
        return None
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_gates():
    for label, out, want, env in GATES:
        if os.path.exists(os.path.join(ROOT, out)):
            os.remove(os.path.join(ROOT, out))
        e = dict(os.environ)
        e.update(env)
        with open(os.path.join(ROOT, "build", "_sg.log"), "wb") as log:
            p = subprocess.run([EXE, MODEL, "1", out], cwd=ROOT, env=e, stdout=log,
                               stderr=subprocess.STDOUT, timeout=900)
        got = md5(os.path.join(ROOT, out))
        print("  gate %-14s exit=%d md5=%s want=%s %s"
              % (label, p.returncode, got, want, "OK" if got == want else "*** MOVED ***"))
        if got != want:
            return False
    return True


def main():
    targets = [s[:-4] for s in os.listdir(VK) if s.endswith(".spv")]
    old = {}
    for t in targets:
        try:
            maj, mnr = spirv_version(os.path.join(VK, t + ".spv"))
        except Exception:
            continue
        if (maj, mnr) < (1, 3):
            old[t] = (maj, mnr)
    if not old:
        print("no modules below SPIR-V 1.3; nothing to do")
        return 0
    print("recompiling %d module(s) at %s: %s" % (len(old), TARGET_ENV, ", ".join(sorted(old))))

    backups = {}
    for stem in old:
        h = os.path.join(VK, stem + "_shader.h")
        if os.path.exists(h):
            b = h + ".bak"
            shutil.copy2(h, b)
            backups[h] = b

    try:
        for stem in sorted(old):
            src = source_for(stem)
            if not src:
                print("  no source for %s, skipping" % stem)
                continue
            spv = os.path.join(VK, stem + ".spv")
            if src.endswith(".comp"):
                # GLSL compute: slangc does not take these reliably, glslangValidator does.
                cmd = [GLSLANG, "-V", "--target-env", "vulkan1.2", "-o", spv, src]
            else:
                # Slang needs an explicit entry+stage, and the SPIR-V version comes from the PROFILE
                # (-target-env is not a slangc option; that was the first failure here).
                cmd = [SLANGC, "-target", "spirv", "-profile", "spirv_1_5",
                       "-entry", "main", "-stage", "compute", "-o", spv, src]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print("  slangc FAILED for %s: %s" % (stem, (r.stderr or r.stdout)[:400]))
                raise SystemExit(1)
            write_header(stem, spv)
            print("  %-18s -> SPIR-V %d.%d, header regenerated" % ((stem,) + spirv_version(spv)))

        print("rebuilding...")
        r = subprocess.run(["cmd.exe", "/c", "build_tiled.bat", "32", "16", "28", "_g16"],
                           cwd=ROOT, capture_output=True, text=True)
        # Always persist the build output: without it a failure here is undiagnosable, which cost
        # two full rebuild cycles on the first attempt.
        with open(os.path.join(ROOT, "build", "_regen_build.log"), "w") as bf:
            bf.write(r.stdout or "")
            bf.write(r.stderr or "")
        # Decide success on the exit code, not on a string in stdout. An empty capture previously
        # read as "build failed", so the pipeline rolled back three times without ever testing the
        # real compiler verdict - the log it wrote was empty and nobody noticed.
        out = (r.stdout or "") + (r.stderr or "")
        ok = (r.returncode == 0)
        print("  build rc=%d ok=%s (log: build/_regen_build.log)" % (r.returncode, ok))
        if not ok:
            print("  --- build output (tail) ---")
            for line in out.strip().splitlines()[-25:]:
                print("  " + line[:200])
            raise SystemExit(1)
        if not out.strip():
            print("  note: build produced no output but exited 0; trusting the exit code")

        print("md5 gates:")
        if not run_gates():
            raise SystemExit(2)

        for b in backups.values():
            if os.path.exists(b):
                os.remove(b)
        print("ACCEPTED: SPIR-V recompiled, both md5 gates held")
        return 0
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
        for h, b in backups.items():
            if os.path.exists(b):
                shutil.copy2(b, h)
                os.remove(b)
        subprocess.run(["cmd.exe", "/c", "build_tiled.bat", "32", "16", "28", "_g16"],
                       cwd=ROOT, capture_output=True, text=True)
        print("ROLLED BACK all headers (reason code %d)" % code)
        return code


if __name__ == "__main__":
    sys.exit(main())
