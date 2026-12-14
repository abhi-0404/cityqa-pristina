"""Write and validate the Markdown submission file.

Confirmed by Zindi staff on the forum: one UTF-8 .md file following
SampleSubmission.md, every Test ID exactly once, each answer followed by an
`### Evidence` list of `- SOURCE_ID | locator | claim` bullets.

The exact layout is learned from SampleSubmission.md when it is available
(learn_layout, which raises LayoutError when the sample is not understood);
DEFAULT_LAYOUT is used only when no sample exists or the caller forces it.

One function, parse_id_line, decides what an ID line is. learn_layout, validate
and the answer sanitiser all use it, so they cannot disagree.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping

from .types import Answer, Evidence

ABSTAIN_TEXT = "The provided sources do not contain enough information to answer this question."
UNKNOWN_SOURCE = "UNKNOWN_SOURCE"


class LayoutError(ValueError):
    """The sample submission could not be turned into a reliable layout."""


@dataclass
class Layout:
    # Template of the line that opens one answer block; {qid} marks the ID. It need not be a
    # heading: "## {qid}", "### {qid}", "**{qid}**", "ID: {qid}" are all fine.
    id_heading: str = "## {qid}"
    answer_heading: str | None = "### Answer"   # own line before the answer text, or None
    evidence_heading: str = "### Evidence"
    preamble: str = ""                          # text before the first block, copied from the sample
    answer_prefix: str = ""                     # label glued to the answer text, e.g. "**Answer:** "

    @property
    def id_prefix(self) -> str:
        return self.id_heading.partition("{qid}")[0]

    @property
    def id_suffix(self) -> str:
        return self.id_heading.partition("{qid}")[2].rstrip()

    def id_line(self, qid: str) -> str:
        return self.id_heading.replace("{qid}", qid)

    def describe(self) -> str:
        return (f"id line: {self.id_heading!r}; answer: "
                f"{self.answer_heading or (self.answer_prefix and repr(self.answer_prefix + '<text>')) or 'text directly after id line'}"
                f"; evidence heading: {self.evidence_heading!r}")


DEFAULT_LAYOUT = Layout()

# An ID-looking token: has a letter and a digit, only word chars and hyphens.
_GENERIC = r"(?=[\w-]*[A-Za-z])(?=[\w-]*\d)[A-Za-z0-9][\w-]*"
_GENERIC_FULL = re.compile(_GENERIC)
_GENERIC_TOKEN = re.compile(rf"(?<![\w-])(?:{_GENERIC})(?![\w-])")
_LABEL = r"(?:\*\*|__)?[A-Za-z][A-Za-z ]{0,24}:(?:\*\*|__)?[ \t]*"
_PREFIX_SHAPE = re.compile(rf"(?:#{{1,6}}[ \t]+)?(?:{_LABEL})?(?:\*\*|__)?")
_SUFFIX_SHAPE = re.compile(r"(?:\*\*|__)?[ \t]*:?[ \t]*(?:\*\*|__)?")
_SUBHEAD_WORDS = re.compile(r"evidence|answer", re.I)
_PLACEHOLDER = re.compile(r"answer text here|your answer here|<answer>|\{answer\}|\[answer\]", re.I)
_ANSWER_LABEL = re.compile(r"^((?:\*\*|__)?answer(?:\*\*|__)?[ \t]*:[ \t]*(?:\*\*|__)?[ \t]*)(.*)$", re.I)


def _is_bullet_or_table(line: str) -> bool:
    s = line.lstrip()
    return s.startswith(("- ", "* ", "+ ", "|"))


def _core(line: str) -> str:
    """Line reduced to its letters: '### Answer:' -> 'answer'."""
    return re.sub(r"[#*_:\s]", "", line).lower()


def _is_subheading(line: str) -> bool:
    """Evidence/Answer headings are sub-headings at any level (also non-# forms like '**Evidence**')."""
    s = line.strip()
    if not s:
        return False
    if s.startswith("#"):
        return bool(_SUBHEAD_WORDS.search(s))
    return _core(s) in ("evidence", "answer")


def _known_regex(known_ids: Iterable[str] | None) -> re.Pattern[str] | None:
    ids = sorted({q for q in (known_ids or []) if q}, key=lambda q: (-len(q), q))
    if not ids:
        return None
    # Longest first: Q_1 can never win over Q_10 at the same position; lookarounds force whole tokens.
    return re.compile(r"(?<![\w-])(?:" + "|".join(re.escape(q) for q in ids) + r")(?![\w-])")


def _find_id(line: str, known_re: re.Pattern[str] | None) -> tuple[str, int, int] | None:
    """Locate the ID in a line: longest known ID first, else the first generic ID-looking token."""
    if known_re is not None:
        best = None
        for m in known_re.finditer(line):
            if best is None or len(m.group()) > best[2] - best[1]:
                best = (m.group(), m.start(), m.end())
        if best:
            return best
    m = _GENERIC_TOKEN.search(line)
    return (m.group(), m.start(), m.end()) if m else None


def parse_id_line(line: str, layout: Layout, known_ids: Iterable[str] | None = None) -> str | None:
    """The ID if `line` opens an answer block under `layout`, else None.

    Lines equal to the evidence or answer heading never count, nor any heading about
    evidence/answers (unless it is exactly a known ID).
    """
    s = line.rstrip()
    st = s.strip()
    if not st or st == layout.evidence_heading.strip() or st == (layout.answer_heading or "").strip():
        return None
    prefix, suffix = layout.id_prefix, layout.id_suffix
    if len(s) < len(prefix) + len(suffix) or not s.startswith(prefix) or not s.endswith(suffix):
        return None
    cand = (s[len(prefix):len(s) - len(suffix)] if suffix else s[len(prefix):]).strip()
    known = known_ids if isinstance(known_ids, (set, frozenset)) else set(known_ids or [])
    if cand in known:
        return cand
    if _is_subheading(s):
        return None
    if (prefix or suffix) and _GENERIC_FULL.fullmatch(cand):
        return cand
    return None


def learn_layout(sample_text: str, known_ids: list[str] | None = None) -> Layout:
    """Infer the block layout from SampleSubmission.md or raise LayoutError.

    Supported id lines: `## Q_001`, `## ID: Q_001`, `### Q_001`, `**Q_001**`, `ID: Q_001`.
    Known Test IDs are matched as whole tokens (Q_1 never matches inside Q_10); when none
    matches, any ID-looking token is tried. The result is checked by parsing the sample again.
    """
    text = sample_text.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿")
    lines = text.split("\n")
    known_re = _known_regex(known_ids)

    hits: list[tuple[int, str, str, str]] = []   # (line index, qid, prefix, suffix)
    for i, line in enumerate(lines):
        if not line.strip() or _is_bullet_or_table(line) or _is_subheading(line):
            continue
        s = line.rstrip()
        found = _find_id(s, known_re)
        if not found:
            continue
        qid, a, b = found
        prefix, suffix = s[:a], s[b:]
        if _PREFIX_SHAPE.fullmatch(prefix) and _SUFFIX_SHAPE.fullmatch(suffix):
            hits.append((i, qid, prefix, suffix.rstrip()))
    if not hits:
        if sum(1 for l in lines if l.lstrip().startswith("|")) >= 2:
            raise LayoutError("SampleSubmission looks like a Markdown table; only heading/bold/'ID:' "
                              "block layouts are supported. Pass --force-default-layout to override.")
        raise LayoutError("no ID line found in SampleSubmission (expected e.g. '## Q_001', '**Q_001**' or "
                          "'ID: Q_001'). Pass --force-default-layout to override.")

    first, _, prefix, suffix = hits[0]
    template = f"{prefix}{{qid}}{suffix}"
    end = hits[1][0] if len(hits) > 1 else len(lines)

    answer_h: str | None = None
    answer_prefix = ""
    evidence_h = DEFAULT_LAYOUT.evidence_heading
    seen_evidence = False
    for line in lines[first + 1:end]:
        s = line.strip()
        if not s:
            continue
        if _is_subheading(s):
            if "evidence" in s.lower():
                if not seen_evidence:
                    evidence_h, seen_evidence = s, True
            elif answer_h is None and not seen_evidence:
                answer_h = s
        elif not seen_evidence and answer_h is None and not answer_prefix:
            m = _ANSWER_LABEL.match(s)
            if m:
                answer_prefix = m.group(1)

    layout = Layout(id_heading=template, answer_heading=answer_h, evidence_heading=evidence_h,
                    preamble="\n".join(lines[:first]).rstrip(), answer_prefix=answer_prefix)

    # Round trip: the learned layout must find exactly the IDs present in the sample, in order.
    expected = [h[1] for h in hits]
    got = [q for q in (parse_id_line(l, layout, known_ids) for l in lines) if q]
    if got != expected:
        raise LayoutError(f"learned layout {template!r} does not reproduce the sample's IDs "
                          f"(sample has {expected[:6]}, layout parses {got[:6]}). "
                          "Pass --force-default-layout to override.")
    return layout


def _clean(text: str, layout: Layout = DEFAULT_LAYOUT) -> str:
    """One answer must never open a heading, an ID line or a section of its own."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    text = re.sub(r"^#+\s*", "", text, flags=re.M)
    reserved = {layout.evidence_heading.strip(), (layout.answer_heading or "").strip()} - {""}
    out = []
    for ln in text.split("\n"):
        if ln.strip() in reserved or parse_id_line(ln, layout) is not None:
            ln = "\\" + ln.lstrip()      # escaped: shown as text, never parsed as structure
        out.append(ln)
    return "\n".join(out).strip() or ABSTAIN_TEXT


def _field(value: str, default: str) -> str:
    # '|' separates the three evidence fields, so it must not appear inside one.
    v = " ".join(str(value).replace("|", "/").split())
    return v or default


def render_evidence(e: Evidence, fallback_source: str = UNKNOWN_SOURCE) -> str:
    sid = _field(e.source_id, "")
    if not sid or sid.upper() == "NONE":
        sid = fallback_source
    return f"- {sid} | {_field(e.locator, 'n/a')} | {_field(e.claim, 'see source')}"


Fallback = Mapping[str, str] | Callable[[str], str | None] | str | None


def _fallback_for(fallback: Fallback, qid: str) -> str:
    if isinstance(fallback, str):
        got: str | None = fallback
    elif isinstance(fallback, Mapping):
        got = fallback.get(qid)
    elif callable(fallback):
        got = fallback(qid)
    else:
        got = None
    return _field(got or "", "") or UNKNOWN_SOURCE


def render(answers: list[Answer], layout: Layout = DEFAULT_LAYOUT, fallback_source: Fallback = None) -> str:
    """Render all answers. `fallback_source` (str, dict qid->source id, or callable) names the
    source cited when an answer has no evidence; the last resort is UNKNOWN_SOURCE."""
    out: list[str] = []
    if layout.preamble:
        out += [layout.preamble, ""]
    for a in answers:
        out += [layout.id_line(a.qid), ""]
        body = _clean(a.text, layout)
        if layout.answer_heading:
            out += [layout.answer_heading, ""]
        elif layout.answer_prefix:
            body = layout.answer_prefix + body
        out += [body, ""]
        out += [layout.evidence_heading, ""]
        fb = _fallback_for(fallback_source, a.qid)
        ev = [render_evidence(e, fb) for e in a.evidence] or [
            f"- {fb} | n/a | No supporting source passage was found."]
        out += ev
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


def write(path: Path, answers: list[Answer], layout: Layout = DEFAULT_LAYOUT,
          fallback_source: Fallback = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # UTF-8 without BOM, LF line endings (forum: BOM/encoding caused scoring errors).
    data = render(answers, layout, fallback_source).encode("utf-8")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)   # a crash never leaves a half-written submission


def validate(path: Path, expected_ids: list[str], layout: Layout = DEFAULT_LAYOUT) -> list[str]:
    """Return a list of problems; empty means the file is safe to upload."""
    problems: list[str] = []
    raw = Path(path).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        problems.append("file starts with a UTF-8 BOM")
    if b"\r\n" in raw:
        problems.append("file has CRLF line endings")
    try:
        text = raw.decode("utf-8").lstrip("﻿")  # BOM already reported; parse the rest
    except UnicodeDecodeError as exc:
        return problems + [f"not valid UTF-8: {exc}"]

    known = set(expected_ids)
    seen: dict[str, int] = {}
    blocks: dict[str, list[str]] = {}
    current = None
    for line in text.split("\n"):
        qid = parse_id_line(line, layout, known)
        if qid is not None:
            seen[qid] = seen.get(qid, 0) + 1
            current = qid
            blocks.setdefault(qid, [])
        elif current is not None:
            blocks[current].append(line)

    missing = [q for q in expected_ids if q not in seen]
    extra = [q for q in seen if q not in known]
    dupes = [q for q, n in seen.items() if n > 1]
    if missing:
        problems.append(f"{len(missing)} missing IDs, e.g. {missing[:5]}")
    if extra:
        problems.append(f"{len(extra)} unexpected IDs, e.g. {extra[:5]}")
    if dupes:
        problems.append(f"{len(dupes)} duplicated IDs, e.g. {dupes[:5]}")

    ev_h = layout.evidence_heading.strip()
    ans_h = (layout.answer_heading or "").strip()
    for qid, body in blocks.items():
        ev_at = next((i for i, l in enumerate(body) if l.strip() == ev_h), None)
        if ev_at is None:
            problems.append(f"{qid}: no '{layout.evidence_heading}' section")
            continue
        ans_lines = [l for l in body[:ev_at] if not (ans_h and l.strip() == ans_h)]
        ans = "\n".join(ans_lines).strip()
        if layout.answer_prefix and ans.startswith(layout.answer_prefix.strip()):
            ans = ans[len(layout.answer_prefix.strip()):].strip()
        if not ans:
            problems.append(f"{qid}: empty answer")
        elif _PLACEHOLDER.search(ans):
            problems.append(f"{qid}: answer still contains placeholder text: {ans[:60]!r}")
        bullets = [l for l in body[ev_at + 1:] if l.startswith("- ")]
        if not bullets:
            problems.append(f"{qid}: no evidence bullets")
        for b in bullets:
            parts = [p.strip() for p in b[2:].split("|")]
            if len(parts) < 3 or not parts[0] or not parts[1]:
                problems.append(f"{qid}: evidence bullet not 'SOURCE | locator | claim': {b[:80]}")
                break
    return problems
