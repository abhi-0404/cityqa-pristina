"""Shorthand markers in statistics tables: may '[z]', '[x]', '[c]' entries be treated as zero?

Official tables define their shorthand in title or notes rows ('[z] = not applicable, [x] = not
available, [c] = confidential'). A question that asks whether such entries can be read as zeros is
answered from that definition and from the cells that carry the marker in the asked year. No model.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

ZERO_Q = re.compile(r"\bzeros?\b|\bnil\b|\bas 0\b|\bequal to 0\b", re.I)
MARK = re.compile(r"\[([A-Za-z]{1,3}|\.\.|-)\]")


def question_markers(q: str) -> list[str]:
    return list(dict.fromkeys(f"[{m}]" for m in MARK.findall(q) if m.lower() not in ("r", "p", "note")))


def marker_meaning(marker: str, texts: Iterable[str]) -> str | None:
    rx = re.compile(re.escape(marker) + r"\s*(?:=|:|means|is used for|denotes|indicates|-)\s*([^,;.\[\]\n]{3,60})", re.I)
    for t in texts:
        m = rx.search(t or "")
        if m:
            return m.group(1).strip().rstrip(".")
    return None


def answer_marker(question: str, frames: list[tuple[str, Any, Any, Any]], extra_texts: Iterable[str] = ()
                  ) -> tuple[str, list[tuple[str, str, str]]] | None:
    """(answer, [(source id, locator, claim)]) or None. frames: (sid, path, sheet, df)."""
    marks = question_markers(question)
    if not marks or not ZERO_Q.search(question):
        return None
    from .periods import _toks, _year_rows, question_years, title_score
    mk = marks[0]
    years = question_years(question)
    best = None
    for sid, path, sheet, df in frames:
        title = str(df.attrs.get("title", ""))
        cells = []
        if years and "__locator__" in df.columns:
            yr = _year_rows(df, years[:1])
            if yr:
                key, idx = yr
                row = df.iloc[idx[years[0]]]
                cells = [str(c) for c in df.columns
                         if c not in ("__locator__", key) and str(row[c]).strip() == mk and not re.match(r"notes?$", str(c), re.I)]
                loc = str(row["__locator__"])
        if not cells:
            continue
        qt = set(_toks(question))
        fit = sum(1 for c in cells if set(_toks(c)) & qt)
        score = (fit, title_score(question, f"{title} {sheet or ''}"))
        if best is None or score > best[0]:
            best = (score, sid, path, sheet, title, cells, loc)
    texts = [best[4]] if best else []
    texts += [str(df.attrs.get("title", "")) for _, _, _, df in frames]
    texts += list(extra_texts)
    meaning = marker_meaning(mk, texts)
    if meaning is None:
        return None
    zero_like = re.search(r"\b(zero|nil|none recorded)\b", meaning, re.I) and not re.search(r"\bnot\b", meaning, re.I)
    head = (f"Yes. The workbook uses {mk} to mean {meaning}." if zero_like else
            f"No. The workbook uses {mk} to mean {meaning}, not a measured zero, so {mk} entries must not be "
            f"treated as zeros.")
    ev = []
    if best:
        _, sid, path, sheet, title, cells, loc = best
        yr = years[0]
        names = ", ".join(re.sub(r"\s*\[note \d+\]", "", c) for c in cells[:4])
        head += (f" In {sheet}, the {yr} row shows {mk} for {names}: the workbook gives no value for "
                 f"{'that group' if len(cells) == 1 else 'these groups'} in {yr}, so "
                 f"{'it' if len(cells) == 1 else 'none of them'} can be assigned a zero (or a zero share) on that basis.")
        short = path.name.split("__", 1)[-1]
        ev.append((sid, f"{short}, sheet {sheet}, {loc}", f"{yr}: {mk} for {names}"))
        if title and mk in title:
            ev.append((sid, f"{short}, sheet {sheet}, title rows", f"{mk} = {meaning}"))
    return head, ev
