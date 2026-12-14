"""Key checks across two files: "Are any references present in only one file, and does either file
contain duplicate reference values?" Set differences and duplicate counts computed in Python.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

KEYS_Q = re.compile(r"\bonly (?:in|present in) one\b|\bin only one\b|\bpresent in only\b|\bnot in the other\b|"
                    r"\bin both (?:files|tables|datasets|layers)\b|"
                    r"\bduplicat\w*\s+(?:[\w-]+\s+){0,3}(?:values?|references?|ids?|identifiers?|keys?|codes?|records?)\b",
                    re.I)
# Two files must be in play: named, or referred to as 'either / both / one / two files'.
TWO_FILES = re.compile(r"\b(?:either|both|each|one|two|the other) (?:file|table|dataset|layer|source)s?\b", re.I)
_TYPES = [(re.compile(r"\bcsv\b", re.I), (".csv", ".tsv")),
          (re.compile(r"\bgeo ?package|\bgpkg\b", re.I), (".gpkg",)),
          (re.compile(r"\bgeo ?json\b", re.I), (".geojson", ".json")),
          (re.compile(r"\b(work ?book|spreadsheet|xlsx|excel)\b", re.I), (".xlsx", ".xls", ".ods")),
          (re.compile(r"\bods\b", re.I), (".ods",))]


def _keyset(df: Any, col: str) -> tuple[list[str], int]:
    vals = [str(v).strip() for v in df[col].tolist()]
    blank = sum(1 for v in vals if v in ("", "None", "nan", "<NA>"))
    return [v for v in vals if v not in ("", "None", "nan", "<NA>")], blank


def _key_col(question: str, df: Any) -> str | None:
    qw = {w.lower().rstrip("s") for w in re.findall(r"[^\W\d_]+", question)}
    for c in df.columns:
        if c == "__locator__":
            continue
        cw = [w.lower().rstrip("s") for w in re.findall(r"[^\W\d_]+", str(c))]
        if cw and all(w in qw for w in cw) and not all(w in ("id", "fid", "name") for w in cw) or \
                (cw and cw[-1] in ("id", "code", "ref", "reference") and len(cw) > 1 and cw[0] in qw):
            return str(c)
    return None


def answer_keys(question: str, frames: list[tuple[str, Path, Any, Any]]) -> tuple[str, list[tuple[str, str, str]]] | None:
    if not KEYS_Q.search(question):
        return None
    n_named = len(set(m.group(0).lower() for m in re.finditer(
        r"[\w.-]+\.(?:csv|tsv|xlsx|xls|ods|geojson|json|gpkg)\b", question, re.I)))
    n_types = sum(1 for rx, _ in _TYPES if rx.search(question))
    if n_named + n_types < 2 and not TWO_FILES.search(question):
        return None
    cands = []
    for sid, path, sheet, df in frames:
        if df is None or len(df) == 0:
            continue
        col = _key_col(question, df)
        if col:
            cands.append((sid, path, sheet, df, col))
    if len(cands) < 2:
        return None
    named = [m.group(0).lower() for m in re.finditer(r"[\w.-]+\.(?:csv|tsv|xlsx|xls|ods|geojson|json|gpkg)\b", question, re.I)]
    wanted_types = [exts for rx, exts in _TYPES if rx.search(question)]

    def fits(c: tuple, exts: tuple[str, ...]) -> bool:
        return c[1].suffix.lower() in exts

    by_name = [c for c in cands if any(c[1].name.lower().endswith(n) for n in named)]
    pools: list[list[tuple]] = []
    for n in named:
        pools.append([c for c in by_name if c[1].name.lower().endswith(n)])
    for exts in wanted_types:
        if len(pools) >= 2:
            break
        pools.append([c for c in cands if fits(c, exts)])
    while len(pools) < 2:
        pools.append(cands)
    pa, pb = [p for p in pools if p][:2] if len([p for p in pools if p]) >= 2 else (None, None)
    if not pa or not pb:
        return None
    best = None
    for a in pa:
        ka = set(_keyset(a[3], a[4])[0])
        for b in pb:
            if b[1] == a[1]:
                continue   # two sheets of one file are not two files
            kb = set(_keyset(b[3], b[4])[0])
            j = len(ka & kb) / max(1, len(ka | kb))
            if best is None or j > best[0]:
                best = (j, a, b)
    if best is None or best[0] == 0:
        return None
    _, a, b = best
    out, ev = [], []
    la, ba = _keyset(a[3], a[4])
    lb, bb = _keyset(b[3], b[4])
    sa, sb = set(la), set(lb)
    na, nb = a[1].name.split("__", 1)[-1], b[1].name.split("__", 1)[-1]
    only_a, only_b = sorted(sa - sb), sorted(sb - sa)
    if not only_a and not only_b:
        out.append(f"The {a[4]} sets match: no {a[4]} values are only in {na} or only in {nb} "
                   f"({len(sa):,} distinct values in each)")
    else:
        out.append(f"The {a[4]} sets differ: {len(only_a):,} only in {na}"
                   + (f" (e.g. {', '.join(only_a[:5])})" if only_a else "")
                   + f" and {len(only_b):,} only in {nb}" + (f" (e.g. {', '.join(only_b[:5])})" if only_b else "")
                   + f"; {len(sa & sb):,} are in both")
    dups = []
    for nm, lst in ((na, la), (nb, lb)):
        seen: dict[str, int] = {}
        for v in lst:
            seen[v] = seen.get(v, 0) + 1
        d = sorted(k for k, n in seen.items() if n > 1)
        dups.append((nm, d))
    if not dups[0][1] and not dups[1][1]:
        out.append(f"Neither file contains duplicate {a[4]} values")
    else:
        for nm, d in dups:
            out.append(f"{nm} has {len(d):,} duplicated {a[4]} values" + (f" (e.g. {', '.join(d[:5])})" if d else ""))
    if ba or bb:
        out.append(f"blank {a[4]} values: {ba} in {na}, {bb} in {nb}")
    for (sid, path, sheet, df, col), nm, lst in ((a, na, la), (b, nb, lb)):
        where = f"{nm}" + (f", layer {sheet}" if path.suffix.lower() == ".gpkg" and sheet else "") + f", {col} column"
        ev.append((sid, where, f"{len(lst):,} {col} values, {len(set(lst)):,} distinct"))
    return ". ".join(out) + ".", ev
