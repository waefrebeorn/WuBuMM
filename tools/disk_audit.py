"""disk_audit.py — full per-directory size audit that survives long runs.

Walks the given roots, writes one JSON line per completed top-level directory to
the output file as it goes, so progress is never lost. Skips reparse points
(junctions/symlinks) so a junctioned folder is not double-counted.

Usage: python disk_audit.py <out.json> <root> [<root> ...]
"""
import json
import os
import sys
import time


def du(p):
    tot, n = 0, 0
    for root, dirs, files in os.walk(p, onerror=lambda e: None, followlinks=False):
        # do not descend into reparse points
        dirs[:] = [d for d in dirs
                   if not os.path.islink(os.path.join(root, d))
                   and not _is_reparse(os.path.join(root, d))]
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
                n += 1
            except OSError:
                pass
    return tot, n


def _is_reparse(p):
    try:
        st = os.lstat(p)
        return bool(getattr(st, "st_file_attributes", 0) & 0x400)
    except OSError:
        return False


def main():
    out = sys.argv[1]
    roots = sys.argv[2:]
    with open(out, "a", encoding="utf-8") as fh:
        for r in roots:
            if not os.path.isdir(r):
                continue
            try:
                entries = [e for e in os.scandir(r) if e.is_dir(follow_symlinks=False)]
            except OSError:
                continue
            for e in sorted(entries, key=lambda x: x.name.lower()):
                if _is_reparse(e.path):
                    fh.write(json.dumps({"root": r, "dir": e.name, "skipped": "reparse"}) + "\n")
                    fh.flush()
                    continue
                t0 = time.time()
                s, n = du(e.path)
                fh.write(json.dumps({"root": r, "dir": e.name, "bytes": s, "files": n,
                                     "secs": round(time.time() - t0, 1)}) + "\n")
                fh.flush()
                print(f"{s/2**30:9.1f} GB  {r}{e.name}  ({n} files, {time.time()-t0:.0f}s)",
                      flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
