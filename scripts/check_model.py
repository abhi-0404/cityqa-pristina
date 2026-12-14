"""Refuse a generative model over the competition limit (about 3.2B total parameters).

Reads the GGUF header only (no weights are loaded): sums the element count of every tensor
listed in the file. Exit 0 and print the count when the model is within the limit, exit 4 otherwise.
    python scripts/check_model.py models/Qwen3.5-2B-Q4_K_M.gguf [--limit 3.2e9]
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

LIMIT = 3.2e9
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class _Reader:
    def __init__(self, f) -> None:
        self.f = f

    def take(self, fmt: str):
        size = struct.calcsize("<" + fmt)
        data = self.f.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF header")
        return struct.unpack("<" + fmt, data)[0]

    def string(self) -> str:
        n = self.take("Q")
        return self.f.read(n).decode("utf-8", "replace")

    def value(self, vtype: int):
        if vtype in _SCALAR:
            return self.take(_SCALAR[vtype])
        if vtype == 8:
            return self.string()
        if vtype == 9:
            itype, n = self.take("I"), self.take("Q")
            if itype in _SCALAR:   # skip numeric arrays (token scores, types) without building them
                self.f.seek(n * struct.calcsize("<" + _SCALAR[itype]), 1)
                return None
            return [self.value(itype) for _ in range(n)] if itype != 8 else [self.string() for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {vtype}")


def count_parameters(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        r = _Reader(f)
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version = r.take("I")
        if version < 2:
            raise ValueError(f"GGUF version {version} is not supported")
        n_tensors, n_kv = r.take("Q"), r.take("Q")
        meta: dict = {}
        for _ in range(n_kv):
            key = r.string()
            val = r.value(r.take("I"))
            if key in ("general.architecture", "general.name", "general.size_label", "general.license"):
                meta[key] = val
        total = 0
        last = 0
        for _ in range(n_tensors):
            r.string()
            dims = [r.take("Q") for _ in range(r.take("I"))]
            r.take("I")                # tensor type
            last = max(last, r.take("Q"))   # data offset, relative to the data section after the header
            n = 1
            for d in dims:
                n *= d
            total += n
        if path.stat().st_size <= f.tell() + last:
            raise ValueError("file is shorter than its tensor table says (truncated download?)")
    return total, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", type=Path)
    ap.add_argument("--limit", type=float, default=LIMIT)
    args = ap.parse_args(argv)
    if not args.model.is_file():
        print(f"MODEL ERROR: {args.model} not found", file=sys.stderr)
        return 4
    try:
        total, meta = count_parameters(args.model)
    except (OSError, ValueError, struct.error) as exc:
        print(f"MODEL ERROR: cannot read {args.model}: {exc}", file=sys.stderr)
        return 4
    desc = ", ".join(f"{k.split('.')[-1]}={v}" for k, v in meta.items())
    print(f"model: {args.model.name}: {total / 1e9:.3f}B parameters ({desc})")
    if total > args.limit:
        print(f"MODEL ERROR: {total / 1e9:.3f}B parameters is over the {args.limit / 1e9:.1f}B limit", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
