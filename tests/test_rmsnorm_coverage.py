#!/usr/bin/env python3
"""test_rmsnorm_coverage.py — every element of every row is summed EXACTLY once.

rmsnorm_wide.comp sums a row with 512 threads, four interleaved accumulators, then a tail loop.
That structure has one easy way to be wrong: if the tail recomputes its start position instead of
continuing from where the 4-way loop stopped, it re-sums elements the main loop already added.

That is not hypothetical. The first version of the shader did exactly that and passed H=5376
(the engine's real hidden size) while double-counting at H=2047 — 4091 terms summed for a
2047-element row. A bug that only appears at a hidden size this model does not currently use is
still a bug, and it would surface silently as a slightly wrong norm.

This enumerates the index each lane visits for a range of H, including awkward ones around the
unroll and thread-count boundaries, and requires the union to be exactly range(H) with no
duplicates.

Exit 0 = PASS.
"""
import sys


def coverage(H, T=512):
    visited = []
    for lid in range(T):
        i = lid
        while i + 3 * T < H:            # 4-way unrolled body
            for off in (0, T, 2 * T, 3 * T):
                visited.append(i + off)
            i += 4 * T
        while i < H:                    # tail continues from the same i
            visited.append(i)
            i += T
    return visited


def main():
    shapes = [5376, 7168, 4096, 2048, 2047, 1000, 3000, 1, 511, 512, 513, 1535, 1536, 1537, 10240]
    bad = 0
    print("== rmsnorm_wide index coverage ==")
    for H in shapes:
        v = coverage(H)
        exact = sorted(v) == list(range(H))
        dup = len(v) - len(set(v))
        if not exact:
            bad += 1
        print(f"  H={H:6d}  terms={len(v):6d}  unique={len(set(v)):6d}  duplicates={dup:5d}  "
              f"{'OK' if exact else 'FAIL'}")
    print(f"\n{'RESULT: FAIL' if bad else 'RESULT: PASS'} ({bad} failure(s))")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
