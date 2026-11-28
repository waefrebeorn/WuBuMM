"""model_registry.py — resolve and verify the model registry.

Every pipeline used to hardcode a weight path; when a file moved, the failure showed up
deep inside a kernel instead of at startup. This is the single lookup point.

Subcommands:
  check            verify every role exists with the recorded size; exit 1 on any drift
  get  <role>      print the resolved path (for shell substitution)
  path <role>      same, but exit 1 and print nothing if missing
  list             print role / owner / size

Exit codes: 0 ok, 1 drift or missing role, 2 usage.
"""
import argparse
import json
import os
import sys

DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "docs", "models", "registry.json")


def load(path=DEFAULT):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def check(reg):
    problems = []
    for role, e in reg.get("roles", {}).items():
        p = e.get("path")
        if not p:
            problems.append(f"{role}: no path recorded")
            continue
        if not os.path.exists(p):
            problems.append(f"{role}: MISSING  {p}")
            continue
        want = e.get("bytes")
        if want is not None:
            got = os.path.getsize(p)
            if got != want:
                problems.append(f"{role}: SIZE DRIFT {got} != {want} ({got - want:+d} B)  {p}")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "get", "path", "list"])
    ap.add_argument("role", nargs="?")
    ap.add_argument("--registry", default=DEFAULT)
    a = ap.parse_args()
    reg = load(a.registry)

    if a.cmd == "check":
        probs = check(reg)
        if not probs:
            print(f"registry OK: {len(reg['roles'])} roles verified")
            return 0
        for p in probs:
            print("DRIFT:", p)
        return 1
    if a.cmd in ("get", "path"):
        if not a.role:
            print("error: role required", file=sys.stderr)
            return 2
        e = reg["roles"].get(a.role)
        if not e or not os.path.exists(e.get("path", "")):
            if a.cmd == "path":
                return 1
            print(f"error: role {a.role!r} not resolvable", file=sys.stderr)
            return 1
        print(e["path"])
        return 0
    if a.cmd == "list":
        for role, e in sorted(reg["roles"].items()):
            ok = "ok " if os.path.exists(e.get("path", "")) else "MISS"
            print(f"{ok} {role:26s} {e.get('gib', 0):7.2f} GiB  {e.get('owner', ''):14s} {e.get('path', '')}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
