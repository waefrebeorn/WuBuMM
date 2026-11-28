"""rvc_weight_probe.py — read RVC/fairseq checkpoints without installing fairseq.

`hubert_base.pt` is a pickled fairseq model object, so plain `torch.load` dies with
`ModuleNotFoundError: No module named 'fairseq'`. We never want fairseq in the loop (the
target is a C11 engine), so this module unpickles with a shim that substitutes a
placeholder class for any missing module and then walks the resulting object graph for
tensors.

That gives us two things we actually need:
  1. proof a download is intact (tensor count, parameter count, dtype, shapes), and
  2. the tensor list + shapes required to emit a flat weight file for the C11 loader.

Usage:
  python tools/rvc_weight_probe.py <ckpt.pt> [--summary] [--list N]
"""
import argparse
import pickle
import sys

import torch


class _Shim:
    """Placeholder for any class we cannot import (fairseq models, args namespaces)."""

    def __new__(cls, *a, **k):
        obj = object.__new__(cls)
        obj.__dict__["_shim_args"] = (a, k)
        return obj

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            self.__dict__.update(state[1])


class _Missing:
    """Absorbs any fairseq class/attr we cannot import; keeps state it is given."""

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            self.__dict__.update(state[1])


def _install_placeholder_modules():
    """Make `import fairseq...` resolve to permissive stubs inside sys.modules.

    A module-level __getattr__ (PEP 562) means any attribute path under these
    packages yields _Missing instead of raising, so normal pickle find_class works.
    """
    import types
    for name in ("fairseq", "fairseq.data", "fairseq.models", "fairseq.models.hubert",
                 "fairseq.tasks", "fairseq.modules", "fairseq.optim"):
        if name in sys.modules:
            continue
        mod = types.ModuleType(name)
        mod.__getattr__ = lambda attr, _n=name: _Missing
        sys.modules[name] = mod


def load_checkpoint(path):
    """Load a possibly-fairseq checkpoint into a plain object graph."""
    _install_placeholder_modules()
    return torch.load(path, map_location="cpu", weights_only=False)


def walk_tensors(obj, prefix="", seen=None, depth=0):
    """Yield (name, tensor) for every tensor reachable from `obj`."""
    if seen is None:
        seen = set()
    if depth > 12:
        return
    if isinstance(obj, torch.Tensor):
        yield prefix, obj
        return
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk_tensors(v, f"{prefix}.{k}" if prefix else str(k), seen, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from walk_tensors(v, f"{prefix}[{i}]", seen, depth + 1)
    elif hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            if k.startswith("__"):
                continue
            yield from walk_tensors(v, f"{prefix}.{k}" if prefix else k, seen, depth + 1)


def summarize(path, list_n=0):
    obj = load_checkpoint(path)
    tensors = list(walk_tensors(obj))
    params = sum(t.numel() for _, t in tensors)
    dtypes = {}
    for _, t in tensors:
        dtypes[str(t.dtype)] = dtypes.get(str(t.dtype), 0) + 1
    print(f"{path}")
    print(f"  tensors     : {len(tensors)}")
    print(f"  parameters  : {params:,} ({params/1e6:.2f} M)")
    print(f"  dtypes      : {dtypes}")
    if tensors:
        print(f"  first       : {tensors[0][0]}  {tuple(tensors[0][1].shape)}")
    if list_n:
        for name, t in tensors[:list_n]:
            print(f"    {tuple(t.shape)!s:24s} {str(t.dtype):14s} {name}")
    return tensors


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--list", type=int, default=0, dest="list_n",
                    help="print the first N tensors with shapes")
    a = ap.parse_args()
    try:
        ts = summarize(a.checkpoint, a.list_n)
    except Exception as e:  # noqa: BLE001 - report, don't pretend
        print(f"FAILED to load {a.checkpoint}: {type(e).__name__}: {e}")
        return 1
    return 0 if ts else 1


if __name__ == "__main__":
    sys.exit(main())
