"""Per-question answering: route -> deterministic tool or grounded extraction -> evidence by code.

The one small model is used for narrow jobs only:
  1. turning a question plus a table schema into a JSON query spec (table route)
  2. picking the two operands of a calculation from passages (text calc route);
     the operation itself is chosen by rules and done in Python
  3. extracting an answer from a few retrieved passages, as JSON, with the ids
     of the passages it used (text route)
Evidence lines are always built from chunk metadata, arithmetic is always done
in Python, and every path ends in a non-empty answer.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import math
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ingest import _detect_encoding
from .llm import LLM, Budget, BudgetExceeded
from .retrieval import Store, word_tokens
from .types import Answer, Chunk, Evidence

csv.field_size_limit(2**27)   # a question field can exceed the 128 KB default; ingest raises it too

ABSTAIN = "The provided sources do not contain enough information to answer this question"

# Questions in Albanian, Ukrainian, Macedonian and Serbian reach these rules glossed (lang.gloss), so every
# trigger below is English; the helpers that take raw text gloss it first (idempotent on English).
CALC_WORDS = re.compile(
    r"\b(how many|number of|count|total|sum|averag\w*|mean|median|maximum|minimum|highest|lowest|largest|smallest|"
    r"biggest|longest|shortest|tallest|greatest|cheapest|fewest|worst|combined|altogether|overall|in all|"
    r"most|least|percent|percentage|share|proportion|ratio|difference|increase|decrease|change|per cent|"
    r"rank|top \d+|exceed|more than|less than|at least|at most|which|list)\b", re.I)

TEXT_CALC = re.compile(
    r"\b(percent|percentage|per cent|share|proportion|ratio|difference|increase|decrease|change|reduction|"
    r"saving|savings|grew|growth|rose|rise|fell|dropped|declined?|how (much|many) (more|less|fewer|higher|lower)|"
    r"times (more|higher|larger))\b|%",
    re.I)

# The operation is decided by rules: a 2B-3B model is unreliable at choosing it.
OP_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("pct_change", re.compile(
        r"(percent(age)?|per cent|%)\b.{0,60}\b(chang\w*|increas\w*|decreas\w*|reduc\w*|grow\w*|grew|fell|fall\w*|"
        r"declin\w*|sav\w*|drop\w*|rose|rise|cut)\b|"
        r"\b(chang\w*|increas\w*|decreas\w*|reduc\w*|grow\w*|grew|fell|fall\w*|declin\w*|sav\w*|drop\w*|rose|rise)\b"
        r".{0,60}\b(percent(age)?|per cent|%)|by how many percent", re.I)),
    ("share", re.compile(r"\b(share|proportion|percent(age)? of|what percent(age)?|per cent of|fraction of)\b", re.I)),
    ("ratio", re.compile(r"\b(ratio|times (more|higher|larger|greater|bigger)|how many times)\b", re.I)),
    ("difference", re.compile(r"\b(difference|how (much|many) (more|less|fewer|higher|lower|larger|smaller)|gap between|"
                              r"by how much|exceed\w* by)\b", re.I)),
]

ROLE_TEXT = {
    "share": "a = the part, b = the total it is a share of",
    "pct_change": "a = the earlier (old, before) value, b = the later (new, after) value",
    "difference": "a = the smaller or earlier value, b = the larger or later value",
    "ratio": "a = the numerator, b = the denominator",
}


# The EARLIEST trigger in the question wins: "average number of trees" is a mean, "which bus drove the
# most km, and how many" a max, "how many trees in total" a count (that measure_column may turn into a
# sum over a 'trees' column). Temporal words (latest, newest, most recent) are not aggregations.
_GOOD_HIGH = (r"\b(?:on[- ]time|punctual\w*|share|percent\w*|rate|ratio|speed|rating|score|satisfaction|reliab\w*|"
              r"coverage|efficien\w*)\b|në kohë|ne kohe|na vreme|на време|вчасно")
AGG_RULES: list[tuple[str, re.Pattern[str]]] = [
    # 'worst' is the minimum of a measure where higher is better (on-time share, speed, rating), else the maximum.
    ("min", re.compile(r"\bworst\b(?=[^?.!]{0,40}(?:%s))|(?:%s)[^?.!]{0,30}\bworst\b" % ((_GOOD_HIGH,) * 2), re.I)),
    ("mean", re.compile(r"\b(averag(?:e|es|ed|ing)|mean)\b", re.I)),
    ("median", re.compile(r"\bmedian\b", re.I)),
    ("max", re.compile(r"\b(largest|highest|biggest|maximum|max|longest|greatest|tallest|heaviest|widest|worst)\b|"
                       r"(?<!at )\bmost\b(?! recent| recently)", re.I)),
    ("min", re.compile(r"\b(smallest|lowest|minimum|min|shortest|fewest|cheapest)\b|"
                       r"(?<!at )\bleast\b(?! recent)", re.I)),
    ("count", re.compile(r"\b(how many|number of|count of|count the)\b", re.I)),
    ("sum", re.compile(r"\b(total(?! number of)|sum|combined|altogether|in all|overall)\b", re.I)),
]

_META_SHEET = re.compile(r"^\s*(cover|cover[ _]?sheet|contents|table[ _]of[ _]contents|toc|notes?|read[ _]?me|"
                         r"about|metadata|definitions|glossary|index|info(rmation)?)\s*$", re.I)

# Only explicit per-group wording: "average trees per district" is still one average.
GROUP_WORDS = re.compile(r"\b(in|for|by|of) each\b|\bfor every\b|\bbroken down by\b", re.I)

# Words that end the noun phrase after "how many" / "number of" / "percentage of".
_PHRASE_STOP = set("""are is was were be been have has had do does did in on at of for by from to with within
across among per that which who whose served listed located planted driven registered used built
counted according than there and or under over between during belong belongs lie lies fall falls attend
attends account accounts go goes come comes make makes run runs operate operates drove drive drives
serve serves can could will would should
ka kanë kane kishte kishin janë jane ishin është eshte ishte në ne u te të nga për per me se
ima imaju imala imale imao je su bilo bila bio bile se na za od po iz u kod sa
има имају имала је су било била се на за од по из у код са имаат беше
є в у з із від для та і й що були було була був мають має зареєстровано розташовано записано
налічується становить становлять знаходяться
е во со и што имаат има""".split())
_PHRASE_SKIP = {"the", "all", "total", "a", "an", "new", "recorded"}


def agg_from_question(text: str) -> str | None:
    from .lang import gloss
    text = gloss(text)
    found = [(m.start(), i, func) for i, (func, rx) in enumerate(AGG_RULES) for m in [rx.search(text)] if m]
    return min(found)[2] if found else None


_WHICH = re.compile(r"\b(which|who|whose)\b", re.I)
_TAIL_TOTAL = re.compile(r"\b(?:in total|in all|overall|altogether|combined)\s*[?.!]*\s*$", re.I)
_NOT_BETWEEN = re.compile(r"[,;:]|\band\b|\bnumber of\b|\bhow many\b|\bwhich\b|\bwho\b", re.I)


def rank_group(text: str) -> tuple[str, str] | None:
    """('max'|'min', 'mean'|'median'|'sum'): 'which X has the highest average / total Y' groups by X,
    aggregates Y per group, then picks the best group. Strict: 'which' or 'who' comes before the superlative,
    and the aggregate sits next to it (at most two words between, none of them a comma, 'and', 'number of' or
    'how many'), or the question ends in 'in total' / 'overall'. Anything else is None (the old behaviour):
    'the average speed of the line which has the most stops', 'which park has the largest area, and what is
    its average tree height', 'which line has the highest number of trips in total'."""
    from .lang import gloss
    text = gloss(text)
    w = _WHICH.search(text)
    if not w:
        return None
    sups = [(m.start(), m.end(), func) for func, rx in AGG_RULES if func in ("max", "min")
            for m in [rx.search(text, w.end())] if m]
    if not sups:
        return None
    s_start, s_end, sup = min(sups)
    inners = [(m.start(), m.end(), func) for func, rx in AGG_RULES if func in ("mean", "median", "sum")
              for m in [rx.search(text)] if m]
    for i_start, i_end, func in sorted(inners):
        if i_start >= s_end:
            seg = text[s_end:i_start]
        elif i_end <= s_start:
            seg = text[i_end:s_start]
        else:
            continue
        if _NOT_BETWEEN.search(seg) or len(re.findall(r"[^\W_][\w-]*", seg)) > 2:
            continue
        return sup, func
    tail = _TAIL_TOTAL.search(text)
    if tail and tail.start() > s_end and not _NOT_BETWEEN.search(text[s_end:tail.start()]):
        return sup, "sum"
    return None


def measure_words(text: str, share_q: bool = False) -> list[str]:
    """Words naming what is counted or shared: 'how many trees are ...' -> ['trees'].
    Hyphenated compounds stay whole, so 'street-tree rows' never reads as 'trees'."""
    from .lang import gloss
    text = gloss(text)
    rx = r"\b(?:percent(?:age)?|share|proportion|fraction) of\b" if share_q else r"\b(?:how many|number of)\b"
    m = re.search(rx, text, re.I)
    if not m:
        return []
    toks = re.findall(r"[^\W_][\w-]*", text[m.end():].lower())
    words: list[str] = []
    i = 0
    while i < len(toks):
        w = toks[i]
        if w in _PHRASE_STOP or len(words) == 3:
            break
        if _participle(w):
            if words:
                break    # 'number of buses registered': the verb ends the phrase
            i += 1       # 'number of recorded trees': an adjective before the noun
            continue
        if w.isdigit() or (i + 1 < len(toks) and toks[i + 1].isdigit()):
            i += 1   # 'Line 4': a label with its number, not the counted thing
            continue
        if w not in _PHRASE_SKIP:
            words.append(w)
        i += 1
    return words


def _participle(w: str) -> bool:
    """'carried', 'planted', 'recorded': a verb form that ends the counted noun phrase ('speed', 'seed' do not)."""
    return len(w) >= 5 and w.endswith("ed") and not w.endswith("eed") and w.isalpha() and w.isascii() \
        and w not in {"hundred", "kindergarten"}


def op_from_question(text: str) -> str | None:
    from .lang import gloss
    text = gloss(text)
    for op, rx in OP_RULES:
        if rx.search(text):
            return op
    return None


# ---------------------------------------------------------------- questions

@dataclass
class Question:
    qid: str
    text: str
    source_ids: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


def _norm_col(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_")


_ID_NAMES = ("id", "qid", "q_id", "question_id", "questionid", "query_id", "test_id", "row_id", "ids")
_QUESTION_NAMES = ("question", "question_text", "query", "prompt", "text")


def _read_question_table(path: Path) -> tuple[list[str], list[list[str]], str]:
    """Header names, data rows (lists of cells) and the delimiter of a questions file.

    Decodes utf-8 (BOM or not), utf-16/32 with BOM, then cp1251/cp1252/latin-1 (the ingest detection),
    and picks the delimiter among , ; tab | (Excel in Albanian/Serbian locales writes ';').
    """
    raw = path.read_bytes()
    if not raw.strip():
        return [], [], ","
    text = raw.decode(_detect_encoding(raw), errors="replace").lstrip("\ufeff")
    if "\x00" in text:
        raise ValueError(f"{path.name}: not a text CSV file (binary content); expected UTF-8, UTF-16 or cp1251/cp1252 text")
    head = text[:65536]
    first = next((ln for ln in head.splitlines() if ln.strip()), "")
    best, best_n = ",", 1
    for d in (",", ";", "\t", "|"):
        try:
            n = len(next(csv.reader([first], delimiter=d), []))
        except csv.Error:
            continue
        if n > best_n:
            best, best_n = d, n
    if best_n == 1:   # a single column: commas inside the questions must not split them
        best = "\x1f"
    else:
        try:
            sniffed = csv.Sniffer().sniff(head, delimiters=",;\t|").delimiter
            if len(next(csv.reader([first], delimiter=sniffed), [])) >= best_n:
                best = sniffed   # the sniffer agrees or ties: keep its (data-based) choice
        except csv.Error:
            pass
    try:
        rows = [r for r in csv.reader(io.StringIO(text, newline=""), delimiter=best) if any(c.strip() for c in r)]
    except csv.Error as exc:
        raise ValueError(f"{path.name}: cannot read the questions file ({exc})") from exc
    if not rows:
        return [], [], best
    names: list[str] = []
    for i, h in enumerate(rows[0]):
        h = h.strip() or f"column_{i + 1}"
        names.append(h if h not in names else f"{h}_{i + 1}")
    return names, rows[1:], best


def load_questions(path: Path) -> list[Question]:
    """Read Test.csv / Train.csv with defensive column detection.

    The ID column is found by its header name first (id, ID, question_id, Q_ID ...) and kept even when
    it has blanks or duplicates: blank IDs get a stable synthetic id (Q_row<N>) and later rows that repeat
    an ID are dropped (the first one is answered), both with a loud warning. The submission therefore
    always has every distinct test ID, and a question text is never mistaken for the ID.
    """
    path = Path(path)
    cols, body, delim = _read_question_table(path)
    if not cols or not body:
        return []
    norm = {c: _norm_col(c) for c in cols}
    width = len(cols)
    rows = [dict(zip(cols, (r + [""] * width)[:width])) for r in body]   # extra cells are ignored below

    def unique(c: str) -> bool:
        vals = [r[c].strip() for r in rows]
        return all(vals) and len(set(vals)) == len(vals)

    def by_name(names: tuple[str, ...], pool: list[str]) -> str | None:
        return next((c for c in pool if norm[c] in names), None)

    id_col = by_name(_ID_NAMES, cols)
    if id_col is None:
        cand = [c for c in cols if (norm[c].endswith("_id") or norm[c].startswith("id")) and "source" not in norm[c]]
        id_col = next((c for c in cand if unique(c)), cand[0] if cand else None)
    q_by_name = by_name(_QUESTION_NAMES, [c for c in cols if c != id_col]) or next(
        (c for c in cols if c != id_col and "question" in norm[c] and not norm[c].endswith("id")), None)
    if id_col is None:   # no ID-like header: the first unique column that is not the question or sources
        id_col = next((c for c in cols if c != q_by_name and "source" not in norm[c] and unique(c)), None)
    rest = [c for c in cols if c != id_col]
    q_col = q_by_name
    if q_col is None and rest:  # longest average text
        q_col = max(rest, key=lambda c: sum(len(r[c]) for r in rows))
    if q_col is None:
        raise ValueError(f"{path.name}: no question column found (columns: {cols})")
    s_col = next((c for c in cols if "source" in norm[c] and c not in (id_col, q_col)), None)
    if id_col is None:
        logging.getLogger("cityqa.pipeline").warning(
            "%s: no ID column found (columns: %s); numbering the questions Q_row1, Q_row2, ...", path.name, cols)

    out: list[Question] = []
    seen: dict[str, int] = {}
    dups = blanks = 0
    for n, (r, raw_cells) in enumerate(zip(rows, body), 1):
        qid = r[id_col].strip() if id_col else ""
        if not qid:
            blanks += 1
            qid = f"Q_row{n}"
            while qid in seen:
                qid += "_"
        if qid in seen:
            dups += 1
            continue
        seen[qid] = n
        text = r[q_col].strip()
        if len(raw_cells) > width and q_col == cols[-1]:   # unquoted delimiter inside the last column
            text = delim.join([r[q_col]] + raw_cells[width:]).strip()
        srcs = list(dict.fromkeys(re.findall(r"SRC_[0-9A-Za-z]+", r[s_col] or ""))) if s_col else []
        if not srcs:   # no Source_IDs column or a blank cell: use source ids named in the question text
            srcs = list(dict.fromkeys(re.findall(r"SRC_[0-9A-Za-z]+", text)))
        extra = {k: v for k, v in r.items() if k not in (id_col, q_col)}
        out.append(Question(qid, text, srcs, extra))
    log = logging.getLogger("cityqa.pipeline")
    if blanks and id_col:
        log.warning("%s: %d row(s) have a blank %r; they were numbered Q_row<N> (N = data row)", path.name, blanks, id_col)
    if dups:
        log.warning("%s: %d row(s) repeat an ID in column %r; only the FIRST row of each ID is answered "
                    "(%d distinct IDs of %d rows). Check the file.", path.name, dups, id_col, len(out), len(body))
    return out


# ---------------------------------------------------------------- prompts and schemas

SYS_EXTRACT = (
    "You answer questions about city documents using ONLY the numbered passages, which may be in "
    "English, Albanian, Ukrainian, Macedonian or Serbian. "
    "answer: one short sentence IN ENGLISH that names what is asked and states the value with its unit; "
    "copy numbers exactly and translate units to English (kWh, m2, km). "
    "passages: the numbers of the passages that support the answer. "
    "found: true if the passages state the answer, false if they do not (then answer 'not stated'). "
    "Reply with JSON only."
)

_GENERIC_MEASURE = set("""energy consumption use usage total amount overall whole value values gwh mwh kwh
none all sector sectors category categories""".split())

SYS_LABELS = (
    "You map a sentence to the row labels of a statistics table. Labels may be in another language "
    "(for example Finnish, Swedish or German); translate them in your head. Reply with JSON only."
)

# Field order matters for small models: answer first, then the judgement about it.
EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "maxLength": 400},
        "passages": {"type": "array", "items": {"type": "integer"}, "maxItems": 4},
        "found": {"type": "boolean"},
    },
    "required": ["answer", "passages", "found"],
}

SYS_CALC = (
    "You prepare a calculation from city documents. Copy the two input numbers exactly as written in the "
    "numbered passages, with their units and passage numbers. label: a short English description of each number. "
    "If the two numbers are not both in the passages, set found to false. Reply with JSON only."
)

_OPERAND = {"type": "object", "properties": {
    "label": {"type": "string", "maxLength": 80},
    "value": {"type": "number"},
    "unit": {"type": "string", "maxLength": 30},
    "passage": {"type": "integer"}},
    "required": ["label", "value", "unit", "passage"]}


def calc_schema(free_op: bool) -> dict:
    props: dict[str, Any] = {"a": _OPERAND, "b": _OPERAND, "found": {"type": "boolean"}}
    req = ["a", "b", "found"]
    if free_op:
        props = {"operation": {"type": "string", "enum": ["share", "pct_change", "difference", "ratio", "sum", "none"]},
                 **props}
        req = ["operation"] + req
    return {"type": "object", "properties": props, "required": req}


SYS_TABLE = (
    "You write a JSON query over ONE table to answer a question. Use only column names from the schema, "
    "spelled exactly. Allowed ops: ==, !=, >, >=, <, <=, contains, in, not_null, is_null. "
    "Allowed agg funcs: count, sum, mean, median, min, max, nunique, list. "
    "For a share or percentage question, filters select the part and total_filters select the whole "
    "(empty list = all rows). Reply with JSON only."
)

_FILTERS = {"type": "array", "maxItems": 6, "items": {"type": "object", "properties": {
    "column": {"type": "string"}, "op": {"type": "string"}, "value": {}}, "required": ["column", "op"]}}

AGG_FUNCS = ["count", "sum", "mean", "median", "min", "max", "nunique", "list"]
FILTER_OPS = ["==", "!=", ">", ">=", "<", "<=", "contains", "in", "not_null", "is_null"]


def table_schema(columns: list[str], want: str | None, share_q: bool, group_q: bool = False,
                 agg_col: str | None = None) -> dict:
    """A JSON schema specific to one table: column names and functions are enums, so the
    grammar-constrained model cannot name a column that does not exist or drop the aggregation.
    agg_col pins the aggregated column when rules already know it (e.g. 'trees' for 'how many trees')."""
    cols = [str(c) for c in columns][:200]
    col = {"type": "string", "enum": cols} if cols else {"type": "string"}
    filters = {"type": "array", "maxItems": 6, "items": {"type": "object", "properties": {
        "column": col, "op": {"type": "string", "enum": FILTER_OPS},
        "value": {"type": ["string", "number", "array", "null"]}}, "required": ["column", "op", "value"]}}
    func = {"type": "string", "enum": [want] if want in AGG_FUNCS else (["count", "sum"] if share_q else AGG_FUNCS)}
    agg_req = ["func", "column"] if want in ("sum", "mean", "median", "min", "max") or agg_col else ["func"]
    agg_column = {"type": "string", "enum": [agg_col]} if agg_col else col
    props: dict[str, Any] = {
        "relevant": {"type": "boolean"},
        "filters": filters,
        "agg": {"type": "object", "properties": {"func": func, "column": agg_column}, "required": agg_req},
    }
    required = ["relevant", "filters"]
    if group_q:
        props["group_by"] = {"type": "array", "items": col, "minItems": 1, "maxItems": 2}
        required += ["group_by", "agg"]
    elif want or share_q:
        required.append("agg")
    else:
        props["group_by"] = {"type": "array", "items": col, "maxItems": 2}
        props["sort"] = {"type": "object", "properties": {"column": col, "desc": {"type": "boolean"}}}
        props["limit"] = {"type": "integer"}
    if share_q:
        props["share"] = {"type": "boolean", "enum": [True]}
        props["total_filters"] = filters
        required += ["share", "total_filters"]
    return {"type": "object", "properties": props, "required": required}

TABLE_SCHEMA = {
    "type": "object",
    "properties": {
        "relevant": {"type": "boolean"},
        "filters": _FILTERS,
        "group_by": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
        "agg": {"type": "object", "properties": {"column": {"type": "string"}, "func": {"type": "string"}},
                "required": ["func"]},
        "sort": {"type": "object", "properties": {"column": {"type": "string"}, "desc": {"type": "boolean"}}},
        "limit": {"type": "integer"},
        "share": {"type": "boolean"},
        "total_filters": _FILTERS,
    },
    "required": ["relevant"],
}


# ---------------------------------------------------------------- helpers

_NUM_IN_TEXT = re.compile(r"-?\d[\d.,   ]*\d|-?\d")
_SENT = re.compile(r"(?<=[.!?;])\s+|\n+")
# Abbreviations after which a period does not end a sentence (No. 5, Nr. 12, St. Clement, e.g., approx.).
_ABBREV = re.compile(r"(\b(no|nr|br|st|str|vol|fig|tab|approx|ca|e\.g|i\.e|etc|art|par|pp?|ul|bul|rr|sh|"
                     r"m|mr|mrs|dr|prof|ing|dipl|vs|incl|max|min|avg|tel|№)\.|\b[A-ZА-Я]\.)$", re.I)


def split_sentences(text: str) -> list[str]:
    parts = [p for p in _SENT.split(text) if p and p.strip()]
    out: list[str] = []
    for p in parts:
        if out and _ABBREV.search(out[-1].rstrip()):
            out[-1] = out[-1].rstrip() + " " + p.strip()
        else:
            out.append(p.strip())
    return out or [text]


def numbers_in(text: str) -> list[float]:
    from .numbers import parse_number
    out = []
    for m in _NUM_IN_TEXT.findall(text):
        # The span may join several numbers ("21.405, 42.005"): also try each piece on its own.
        pieces = [p for p in re.split(r"[,;]?\s+", m) if p]
        for cand in dict.fromkeys([m, m.replace(" ", ""), *pieces]):
            # "1.000" is 1 in English sources and 1000 in Ukrainian/Albanian ones: keep both readings.
            for dot_thousands in (False, True):
                v = parse_number(cand, dot_thousands=dot_thousands)
                if v is not None:
                    out.append(v)
    return out


def _appears(value: float, text: str) -> bool:
    """True when the number really occurs in the passage (guards against invented operands)."""
    return any(abs(v - value) <= 1e-6 * max(1.0, abs(value)) for v in numbers_in(text))


def _readings(value: float, text: str) -> list[float]:
    """All values in the passage that the model's number could stand for (1.0 vs 1000 for '1.000')."""
    c = [value]
    if _appears(value * 1000, text):
        c.append(value * 1000)
    if value >= 1000 and _appears(value / 1000, text):
        c.append(value / 1000)
    return [v for v in c if _appears(v, text)]


def _passages_block(hits: list[tuple[Chunk, float]], max_chars: int = 900) -> str:
    parts = []
    for i, (c, _) in enumerate(hits, 1):
        t = " ".join(c.text.split())[:max_chars]
        parts.append(f"[{i}] ({c.source_id}, {c.locator}) {t}")
    return "\n".join(parts)


def _claim(text: str, n: int = 160) -> str:
    t = " ".join(text.split()).replace("|", "/")
    return t if len(t) <= n else t[: n - 3].rsplit(" ", 1)[0] + "..."


_STOP = {"the", "and", "for", "with", "from", "that", "this", "which", "what", "were", "was", "are", "has", "have",
         "per", "than", "into", "about", "total", "number", "year"}


def supports(text: str, answer: str) -> bool:
    """True when a passage contains the answer's number, or (non-numeric answer) its content words."""
    nums = numbers_in(answer)
    if nums:
        have = numbers_in(text)
        return any(abs(v - h) <= 1e-6 * max(1.0, abs(v)) for v in nums for h in have)
    words = {w for w in word_tokens(answer) if len(w) >= 4 and w not in _STOP}
    if not words:
        return False
    return len(words & set(word_tokens(text))) >= max(1, (len(words) + 1) // 2)


_UNIT_FAMILIES = {
    "currency": r"euros?|eur|€|dollars?|usd|\$|denars?|mkd|ден\w*|hryvnias?|hryvnia|uah|грн|гривн\w*|lek[eë]?|"
                r"лек\w*|євро|евра?|evra?",
    "energy": r"[kmg]wh|kilowatt[- ]hours?|megawatt[- ]hours?|gigawatt[- ]hours?|[кмг]вт\W?год\w*|[кмг]вт\W?ч",
    "area": r"hectares?|ha|га|m2|m²|м2|м²|sq\.? ?m|кв\.? ?м|square (?:metres|meters|kilometres|kilometers)|km2|km²",
    "length": r"metres?|meters?|m|м|kilometres?|kilometers?|km|км",
}
# Only an explicit "in <unit>" that ends the question or qualifies the value ("in euros of School No. 5",
# "in km per day"): "the budget in EUR went to roads" is not a request for the answer's unit.
_ASKED_UNIT = re.compile(r"\bin (" + "|".join(f"(?:{v})" for v in _UNIT_FAMILIES.values()) + r")"
                         r"(?=\s*\??\s*$|\s*,|\s+(?:of|for|per|at|in|on)\b)", re.I)
_COUNT_OR_SHARE = re.compile(r"\b(how many|number of|share|proportion|percent\w*|per cent)\b|%", re.I)


def unit_mismatch(question: str, answer: str) -> bool:
    """The question asks for a value in a unit family (euros, kWh, ha, m) and the answer states a number
    in none of that family's units: a trap answered with a neighbouring figure (heat use for a cost).
    Fails open: counts, shares and percentages are never judged, and a unit may touch its digits (EUR2.4m)."""
    m = _ASKED_UNIT.search(question)
    if not m or not numbers_in(answer) or _COUNT_OR_SHARE.search(question) or "%" in answer:
        return False
    asked = m.group(1)
    for fam in _UNIT_FAMILIES.values():
        if re.fullmatch(fam, asked, re.I):
            return not re.search(rf"(?<![^\W\d_])(?:{fam})(?![^\W\d_])", answer, re.I)
    return False


def _search_text(q: "Question") -> str:
    """Retrieval query: the question as asked, plus its glossed rule words when it was glossed."""
    orig = q.extra.get("original_text") if isinstance(q.extra, dict) else None
    return f"{orig} {q.text}" if orig else q.text


def trim_evidence(chosen: list[Chunk], answer: str, limit: int = 2) -> list[Chunk]:
    """Cite only passages the answer came from, at most `limit`, best support first (the answer's
    non-year numbers weigh most); never a bare title or heading fragment."""
    def heading(c: Chunk) -> bool:
        return len(" ".join(c.text.split())) < 40 and not numbers_in(c.text)
    nums = numbers_in(answer)
    key = [v for v in nums if not (1900 <= v <= 2100 and v == int(v))] or nums

    def score(c: Chunk) -> int:
        have = numbers_in(c.text)
        return sum(any(abs(v - h) <= 1e-6 * max(1.0, abs(v)) for h in have) for v in set(key))
    keep = sorted([c for c in chosen if supports(c.text, answer) and not heading(c)], key=score, reverse=True)
    if not keep:
        keep = [c for c in chosen if not heading(c)] or chosen
    return keep[:limit]

def best_sentence(text: str, answer: str, question: str = "") -> str:
    """The sentence of a chunk that supports the answer: shares its numbers, else its words."""
    sents = split_sentences(text)
    nums = set(round(v, 6) for v in numbers_in(answer))
    words = set(word_tokens(answer + " " + question))

    def score(s: str) -> tuple[int, int]:
        sn = set(round(v, 6) for v in numbers_in(s))
        return (len(nums & sn), len(words & set(word_tokens(s))))

    return _claim(max(sents, key=score))


_GENERIC_LABEL = re.compile(r"^(a|b|part|total|value|number|x|y|old|new|before|after)?$", re.I)


def _label(lbl: str, fallback: str) -> str:
    lbl = " ".join(str(lbl).split())
    if _GENERIC_LABEL.match(lbl) or re.fullmatch(r"[\d.,\s%]+", lbl):
        return fallback
    return lbl


def _unit_from_column(col: str) -> str:
    m = re.search(r"[\(\[]\s*([^\)\]]{1,20})\s*[\)\]]", col)
    if m:
        return m.group(1).strip()
    m = re.search(r"_(m2|m3|km|kwh|mwh|gwh|ha|eur|uah|mkd|t|kg)$", col, re.I)
    return m.group(1) if m else ""


def _fmt_value(v: Any) -> str:
    from .numbers import fmt_number
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, float)):
        return fmt_number(v)
    if isinstance(v, list):
        items = []
        for x in v[:20]:
            if isinstance(x, dict):
                vals = [str(fmt_number(y) if isinstance(y, (int, float)) and not isinstance(y, bool) else y)
                        for k, y in x.items() if k != "__locator__"]
                if len(vals) == 2:   # a group result: "Aerodrom: 1,070"
                    items.append(f"{vals[0]}: {vals[1]}")
                else:
                    items.append(f"{vals[0]} ({', '.join(vals[1:])})" if len(vals) > 1 else (vals[0] if vals else ""))
            else:
                items.append(str(x))
        more = f" and {len(v) - 20} more" if len(v) > 20 else ""
        return "; ".join(items) + more
    return str(v)


_YEAR_VALUE = re.compile(r"^\s*(1[89]\d\d|20\d\d)\s*$")
_NOT_MEASURE = re.compile(r"(^|_|\b)(id|fid|code|objectid|lat|lon|lng|latitude|longitude|centroid\w*|x|y|year\w*)"
                          r"($|_|\b)", re.I)
# Tokens that say a column holds a measured quantity, not a count of things.
_QUANTITY_TOKENS = {"area", "height", "length", "size", "width", "depth", "consumption", "cost", "price", "use",
                    "budget", "km", "m", "m2", "ha", "kwh", "mwh", "eur", "age", "weight", "volume", "speed"}
# The same idea after translation to English measure nouns (lang.measure_terms): quantities, not countables.
_QUANTITY_CANON = {"area", "height", "length", "cost", "consumption", "energy", "heat", "electricity", "emission",
                   "tonne", "speed"}
_UNIT_TOKENS = {"m", "m2", "km", "km2", "ha", "kwh", "mwh", "gwh", "eur", "usd", "pcs", "no", "nr", "number",
                "of", "count", "total", "n", "qty", "quantity"}


def _tok_match(a: str, b: str, strict: bool = False) -> bool:
    """Loose word match across plurals: 'bus'/'buses', 'tree'/'trees', 'kindergarten'/'kindergartens'.
    strict=True allows only exact or plural forms (no shared 5-letter prefix: 'residents' != 'residential')."""
    a, b = a.lower(), b.lower()
    if a == b:
        return True
    short, long_ = sorted((a, b), key=len)
    if len(short) >= 3 and long_.startswith(short) and len(long_) - len(short) <= 2:
        return True
    return not strict and len(short) >= 5 and long_[:5] == short[:5]


def _col_tokens(name: str) -> list[str]:
    return re.findall(r"[^\W_]+", str(name).lower().replace("_", " "))


_COUNT_SYN = {"residents": "population", "inhabitants": "population", "people": "population"}


def _terms(word: str) -> set[str]:
    """The word itself plus the English measure nouns it stands for in any supported language."""
    from .lang import measure_terms
    w = word.lower()
    return {w, *measure_terms(w), *([_COUNT_SYN[w]] if w in _COUNT_SYN else [])}


def measure_column(df: Any, words: list[str], quantity_ok: bool = False, context: str = "",
                   any_word: bool = False) -> str | None:
    """The numeric column that IS the counted thing: ['trees'] -> 'trees' or 'Number of trees', but never
    'Tree height (m)' or 'Building area (m2)' (a measured quantity of the thing, not a count of it).
    A word in another language counts as its English measure noun ('дрвја' -> 'trees', 'площа' -> 'area').
    Only the head noun (the last word) names the column, so 'number of Line 4 buses' is about buses, not the
    'Line' column; any_word=True (Slavic genitive chains, 'кількість пасажирів лінії') lets any word be the head.
    context: the question, whose other words may name the rest of the header ('Trees planted')."""
    heads = [w for w in ([words[-1]] + (words[:-1] if any_word else [])) if re.fullmatch(r"[^\W\d_]{3,}", w)] \
        if words else []
    if not heads:
        return None
    head = set().union(*(_terms(w) for w in heads))
    word_terms = [_terms(w) for w in words]
    ctx_terms = [_terms(w) for w in re.findall(r"[^\W\d_]{3,}", context.lower())]
    from .tools.table_ops import _numeric_like
    for c in df.columns:
        name = str(c)
        if name == "__locator__" or _NOT_MEASURE.search(name):
            continue
        toks = [t for t in _col_tokens(name) if not re.fullmatch(r"(19|20)\d\d", t)]
        content = [t for t in toks if t not in _UNIT_TOKENS and "count" not in _terms(t)]
        # translated quantity words only for non-English tokens: 'electric buses' is not an electricity column
        if not content or (not quantity_ok and any(
                t in _QUANTITY_TOKENS or (not t.isascii() and set(_terms(t)) & _QUANTITY_CANON) for t in content)):
            continue
        if not any(_tok_match(h, x, strict=True) for h in head for t in content for x in _terms(t)):
            continue
        if all(any(_tok_match(w, x, strict=True) for ws in word_terms + ctx_terms for w in ws for x in _terms(t))
               for t in content) and _numeric_like(df[c]):
            return name
    return None


_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                 "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
                 "fifty": 50, "hundred": 100, "thousand": 1000, "million": 1e6, "billion": 1e9}


def _question_numbers(question: str) -> list[float]:
    """Numbers the question states, with scale words applied ('1 million' -> 1e6, 'ten' -> 10)."""
    out = list(numbers_in(question))
    for m in re.finditer(r"(\d[\d.,]*)\s*(thousand|million|billion|k|m|bn)\b", question, re.I):
        base = numbers_in(m[1])
        mult = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9}[m[2].lower()]
        out += [b * mult for b in base]
    out += [v for w, v in _NUMBER_WORDS.items() if re.search(rf"\b{w}\b", question, re.I)]
    return out


def _stated(n: float, q_nums: list[float]) -> bool:
    """n is a question number, possibly converted (1 km -> 1000 m, 20% -> 0.2, 2 ha -> 20,000 m2)."""
    for q in q_nums:
        for k in range(-6, 7):
            if q and abs(n - q * 10 ** k) <= 1e-6 * max(1.0, abs(n)):
                return True
        if abs(n - q) <= 1e-6 * max(1.0, abs(n)):
            return True
    return False


def ground_filters(spec: dict, question: str) -> tuple[dict, list[str]]:
    """Drop filters the question does not ask for. Small models copy values from the sample rows
    ('Year built > 1981', 'Heat use > 189') or re-filter a year already in the measure column
    ('Year == 2023' with agg 'Km 2023'). A number counts as stated after unit scaling (1 km = 1000 m).
    String equality filters are kept: their value may be a translation."""
    agg = spec.get("agg") or {}
    acol = str(agg.get("column") or "")
    q_nums = _question_numbers(question)
    ranges = [(float(a), float(b)) for a, b in re.findall(
        r"(\d+)\s*(?:-|\u2013|to|through|thru|until|and|do|deri|\u0434\u043e|\u043f\u043e)\s*(\d+)", question) if float(a) < float(b) <= float(a) + 200]

    def in_range(n: float) -> bool:
        return any(lo <= n <= hi for lo, hi in ranges)

    def stated(n: float) -> bool:
        return _stated(n, q_nums) or in_range(n) or (1900 <= n <= 2100 and n == int(n))   # years: not judged

    kept, dropped = [], []
    for f in spec.get("filters") or []:
        if not isinstance(f, dict):
            continue
        col, op, val = str(f.get("column", "")), str(f.get("op", "")), f.get("value")
        sval = str(val).strip() if isinstance(val, (str, int, float)) and not isinstance(val, bool) else None
        reason = ""
        if op == "in" and isinstance(val, list) and val:
            # 'Line in [2, 5, 8, 10, 12]' for 'the five bus lines': a list of numbers the question never states
            nums_in = [numbers_in(str(v)) for v in val if re.fullmatch(r"[\d\s.,%-]+", str(v).strip())]
            if any(n and not any(stated(x) for x in n) for n in nums_in):
                reason = "numbers not stated in the question"
        elif op == "in" and sval and re.fullmatch(r"[\d\s.,%-]+", sval) and numbers_in(sval) and \
                not any(_stated(n, q_nums) for n in numbers_in(sval)):
            reason = "number not stated in the question"
        if reason:
            pass
        elif sval and _YEAR_VALUE.match(sval) and col != acol and sval in acol:
            reason = "year already in the measure column"
        elif sval is not None and op in (">", ">=", "<", "<=", "==", "!=", "contains"):
            nums = numbers_in(sval)
            if nums and re.fullmatch(r"[\d\s.,%-]+", sval) and not any(_stated(n, q_nums) for n in nums):
                reason = "number not stated in the question"
        if reason:
            dropped.append(f"{col} {op} {val!r} ({reason})")
        else:
            kept.append(f)
    out = dict(spec)
    out["filters"] = kept
    return out, dropped


_CYR = dict(zip("абвгдѓежзѕијклљмнњопрстќуфхцчџшґєіїйщьюя",
                ["a", "b", "v", "g", "d", "gj", "e", "zh", "z", "dz", "i", "j", "k", "l", "lj", "m", "n", "nj",
                 "o", "p", "r", "s", "t", "kj", "u", "f", "h", "c", "ch", "dzh", "sh", "g", "ie", "i", "i", "i",
                 "shch", "", "iu", "ia"]))


def translit(s: str) -> str:
    """Cyrillic to Latin (Macedonian/Serbian/Ukrainian), lower case: 'Центар' -> 'centar'."""
    return "".join(_CYR.get(ch, ch) for ch in str(s).lower())


_NEGATION = re.compile(r"\b(not|no|non|except|excluding|other than|without|never|un)\W+(\w+\W+){0,3}$", re.I)


def _unstated(val: str, col: str, question: str) -> bool:
    """True when a Latin-script filter value and its column are both absent from the question. Values in
    another script are never judged: an English question may name 'Дитячий садок' as 'kindergarten'."""
    if re.search(r"[^\x00-ɏ]", val):
        return False   # not Latin script
    words = set(re.findall(r"[^\W\d_]{3,}", f"{val} {col.replace('_', ' ')}".lower()))
    if not words:
        return False
    qw = re.findall(r"[^\W\d_]{3,}", translit(question))
    return not any(_tok_match(w, t) for w in words for t in qw)


# Real case and number endings of a transliterated Slavic noun ('park' -> parka, parku, parkovi, parkovite, parkom,
# parkiv, parkam, parkiami); 'parking', 'parkirati' are other words.
_SLAVIC_END = re.compile(r"^(?:a|e|i|o|u|y|ov[aeiu]?|ovi?te|ovima|ev[aei]?|ama|ima|om|em|ot|ta|ata|ite|iv|am|iami)?$")


def _slavic_stem(word: str, stem: str) -> bool:
    """'parkovi' (a transliterated Cyrillic plural) for the value 'park': the word starts with the value and
    has only a case or number ending after it."""
    word, stem = word.lower(), stem.lower()
    return len(stem) >= 4 and word.startswith(stem) and bool(_SLAVIC_END.match(word[len(stem):]))


def prune_filters(df: Any, spec: dict, question: str, share_q: bool, table_name: str = "") -> dict | None:
    """Make the filters fit the table. A string == filter that matches no cell is repaired by
    transliteration ('Centar' -> cell 'Центар'); dropped only when it names the dataset itself
    ('Green cadastre' in skopje_green_cadastre.geojson); otherwise None: this table cannot answer,
    never widen the query to all rows. A question word that IS a one-word category value
    ('per park' -> type == 'park') becomes a filter when that column is unfiltered, unless negated.
    Share questions get no added filter: there a category word may describe the part or the whole."""
    from .lang import measure_terms
    from .tools.table_ops import _eq_mask, _numeric_like, norm_text
    kept = []
    agg_terms = {t for tok in _col_tokens(str((spec.get("agg") or {}).get("column") or "")) for t in measure_terms(tok)}
    tname = set(re.findall(r"[^\W\d_]{3,}", translit(table_name)))
    for f in spec.get("filters") or []:
        col, op, val = f.get("column"), f.get("op"), f.get("value")
        if op == "==" and isinstance(val, str) and col in df.columns and not _numeric_like(df[col]):
            if not _eq_mask(df[col], val, str(col), []).any():
                target = translit(val).strip()
                uniq_cells = df[col].dropna().astype(str).unique()
                cells = [c for c in uniq_cells if translit(c).strip() == target]
                if not cells:   # 'паркови' (parks) for the cell 'park': same measure noun, or a Slavic ending
                    vt = set(measure_terms(val))
                    cells = [c for c in uniq_cells if (vt and vt & set(measure_terms(c)))
                             or _slavic_stem(target, translit(c))]
                    cells = cells[:1] if len(cells) == 1 else []
                if cells:
                    f = {**f, "value": cells[0]}
                else:
                    vw = set(re.findall(r"[^\W\d_]{3,}", translit(val)))
                    if vw and all(any(_tok_match(w, t) for t in tname) for w in vw):
                        continue   # the filter names the dataset, not a subset of rows
                    return None
            elif _unstated(str(f.get("value")), str(col), question):
                continue   # 'district == Centar' when the question names no district: invented by the model
        kept.append(f)
    if not share_q:
        filtered = {f.get("column") for f in kept}
        for c in df.columns:
            if c == "__locator__" or c in filtered or _numeric_like(df[c]):
                continue
            vals = [v for v in df[c].dropna().astype(str).unique() if v.strip()]
            # A category column: few distinct one-word values. All-distinct columns only pass in tiny tables.
            if not (2 <= len(vals) <= 12) or (len(vals) == len(df) and len(df) > 8):
                continue
            hits = []
            nq = " " + norm_text(question) + " "
            for v in vals:
                if not re.fullmatch(r"[^\W\d_]{3,}", v.strip()):
                    # a multi-word value the question names in full ('Ura e Tabakëve'): the entity asked about
                    nv = norm_text(v)
                    if len(nv) >= 5 and " " in nv and f" {nv} " in nq and len(vals) <= 60 and \
                            not _NEGATION.search(question[:max(0, question.lower().find(nv.split()[0]))]):
                        hits.append(v)
                    continue
                for m in re.finditer(r"[^\W\d_]{3,}", question):
                    if not _NEGATION.search(question[:m.start()]) and (
                            _tok_match(v.strip(), m[0], strict=True)
                            or ((set(measure_terms(v)) & set(measure_terms(m[0])))
                                and not set(measure_terms(m[0])) & agg_terms)   # not the measured thing itself
                            or (not m[0].isascii() and _slavic_stem(translit(m[0]), v.strip().lower())
                                and not set(measure_terms(m[0])) & agg_terms)):
                        hits.append(v)
                        break
            if len(hits) == 1:
                kept.append({"column": c, "op": "==", "value": hits[0]})
    out = dict(spec)
    out["filters"] = kept
    return out


# What a measure word may be called in a column name or unit: "distance" is a 'Km 2023' column.
_MEASURE_SYNONYMS = {
    "distance": "km kilometres kilometers mileage", "kilometres": "km", "kilometers": "km", "mileage": "km",
    "length": "m km length_m", "height": "height_m elevation", "area": "m2 ha sq", "size": "m2 ha area",
    "cost": "eur euro usd price", "price": "eur cost", "budget": "eur cost", "spending": "eur cost",
    "consumption": "kwh mwh gwh use usage", "energy": "kwh mwh gwh consumption usage",
    "heat": "kwh mwh heating consumption", "electricity": "kwh mwh consumption", "emissions": "co2 t tco2", "emission": "co2 t tco2 emissions",
    "population": "inhabitants residents people", "tonnes": "t tco2 co2 emissions tonne",
    "tonne": "t tco2 co2 emissions tonnes",
}
_MEASURE_TRIGGER = re.compile(r"\b(average|mean|median|total|sum of|largest|highest|biggest|maximum|longest|"
                              r"greatest|tallest|smallest|lowest|minimum|shortest|most|least)\b(?! recent)", re.I)
_MEASURE_SKIP = {"the", "number", "of", "annual", "daily", "yearly", "monthly", "weekly", "per", "a", "an",
                 "recorded", "reported", "combined", "overall", "recent", "latest", "current", "new",
                 "average", "mean", "median", "total", "highest", "lowest", "largest", "smallest", "maximum",
                 "minimum", "daily", "ditore"}


def _headers_judged(df: Any) -> tuple[list[str], bool]:
    """(header tokens as English terms, whether the headers can be judged at all). English headers always
    can; headers in another language only when every numeric column has a recognised measure noun (or is
    a year / id), so an unknown word never turns into a false 'this table has no such column'."""
    from .tools.table_ops import _numeric_like
    cols = [c for c in df.columns if c != "__locator__"]
    toks: list[str] = []
    for c in cols:
        for t in _col_tokens(str(c)):
            toks.extend(sorted(_terms(t)))
    if all(str(c).isascii() for c in cols):
        return toks, True
    for c in cols:
        if str(c).isascii() or not _numeric_like(df[c]) or _NOT_MEASURE.search(str(c)):
            continue
        if not any(set(_terms(t)) - {t} for t in _col_tokens(str(c))):
            return toks, False
    return toks, True


def measure_mismatch(question: str, df: Any, agg_col: str, foreign: bool = False) -> str | None:
    """The measure word after 'average / total / largest' when no column of the table names it:
    'average age of the trees' over a table without an age column -> 'age' (the table cannot answer).
    English headers are judged on any measure word; headers or question words in another language only
    when the word is a known measure (lang.measure_terms): a Macedonian 'Потрошувачка' column is never
    rejected on a word we cannot translate. foreign: the question was not asked in English."""
    if not agg_col:
        return None
    toks, judged = _headers_judged(df)
    if not judged:
        return None
    if any(len(t) <= 4 and t.isalpha() and t not in _UNIT_TOKENS and t not in {"name", "type", "id"}
           for t in _col_tokens(agg_col)):
        return None   # abbreviated measure header ('Temp (C)', 'Amt'): cannot judge, accept
    for m in _MEASURE_TRIGGER.finditer(question):
        head = None
        for w in re.findall(r"[^\W_][\w-]*", question[m.end():].lower()):
            if w in _MEASURE_SKIP or w.isdigit():
                continue
            head = w
            break
        if not head or head in _PHRASE_STOP or not re.fullmatch(r"[^\W\d_]{3,}", head):
            continue
        if (foreign or not head.isascii()) and not (set(_terms(head)) - {head}):
            continue   # a word of another language we cannot translate: cannot judge
        cands = set(_terms(head))
        for k in list(cands):
            cands.update(_MEASURE_SYNONYMS.get(k, "").split())
        if any(_tok_match(c, t) or c == t or (len(t) >= 4 and c.startswith(t)) for c in cands for t in toks):
            return None
        return head
    return None


_COUNT_PHRASE = re.compile(r"\b(?:how many|number of)\b", re.I)
# A unit noun used as the thing counted ('how many tonnes of CO2', 'how many kWh'), never an adjective or a
# compound ('electric buses', 'speed cameras', 'heat pumps', 'energy-efficient buildings').
_UNIT_NOUN = re.compile(r"^(?:tonnes?|tons?|kg|kilograms?|kwh|mwh|gwh|hectares?|ha|m2|euros?|eur|uah|usd|mkd|"
                        r"hryvnias?|denars?|тон\w*|квт\w*|мвт\w*|гвт\w*|гектар\w*|євро|грн|гривн\w*)$", re.I)
_UNIT_FAMILY = [
    (re.compile(r"^(?:ton|тон|kg|kilogram)", re.I), "t tco2 co2 emissions emission tonne tonnes ton tons kg"),
    (re.compile(r"^(?:[kmg]wh|[кмг]вт)", re.I), "kwh mwh gwh energy consumption heat electricity use"),
    (re.compile(r"^(?:hectare|ha$|m2|гектар)", re.I), "ha hectares area m2"),
    (re.compile(r"^(?:eur|usd|uah|mkd|hryvn|denar|євро|грн|гривн)", re.I), "eur euro euros usd uah mkd cost price budget"),
]
_EMISSION_WORDS = re.compile(r"^(?:co2|carbon|emission\w*|emetim\w*|викид\w*|емисии|емисиј\w*)$", re.I)


def count_measure_gap(question: str, df: Any) -> str | None:
    """A count question that asks for a unit-like quantity ('how many tonnes of CO2', 'how many kWh') over
    a table with no column of that quantity: counting rows would answer something else (a trap, not a
    count). Returns the unit word, else None. Only a unit noun directly after 'how many' / 'number of'
    (followed by 'of', a verb or the end) counts: 'how many electric buses' is an ordinary count. Fails open
    on headers it cannot read."""
    m = _COUNT_PHRASE.search(question)
    if not m:
        return None
    toks_q = re.findall(r"[^\W_][\w-]*", question[m.end():].lower())
    i = 0
    while i < len(toks_q) and toks_q[i] in ("the", "all", "total"):
        i += 1
    if i >= len(toks_q) or not _UNIT_NOUN.match(toks_q[i]):
        return None
    w = toks_q[i]
    nxt = toks_q[i + 1] if i + 1 < len(toks_q) else None
    after = toks_q[i + 2] if nxt == "of" and i + 2 < len(toks_q) else nxt
    if nxt is not None and nxt != "of" and nxt not in _PHRASE_STOP and not _EMISSION_WORDS.match(nxt):
        return None   # 'how many kg bags': the unit is part of a compound, not the thing measured
    cands: set[str] = set()
    for rx, words in _UNIT_FAMILY:
        if rx.match(w):
            cands = set(words.split())
            break
    if not cands:
        return None
    if cands & {"co2"} and after and _EMISSION_WORDS.match(after):
        cands = {"co2", "tco2", "emissions", "emission"}   # tonnes of CO2 needs an emissions column
    toks, judged = _headers_judged(df)
    if not judged:
        return None
    if not any(_tok_match(c, t) or c == t or (len(t) >= 4 and c.startswith(t)) for c in cands for t in toks):
        return w
    return None


_PCT_ASKED = re.compile(r"\b(?:percent\w*|per cent)\b|%", re.I)
_PCT_HEADER = re.compile(r"%|percent|pct|postot|p[eë]rqind|відсот|процент|procen", re.I)
_RATIO_WORDS = {"share", "rate", "ratio", "pct", "percent", "percentage", "proportion", "fraction"}


def unit_interval(s: Any) -> bool:
    """A numeric column of shares stored as 0-1 fractions (0.93 for 93%): every value in [0, 1], some strictly
    between, at least three values."""
    from .tools.table_ops import _numeric, _numeric_like
    if _PCT_HEADER.search(str(getattr(s, "name", "") or "")) or not _numeric_like(s):
        return False   # a header that says percent already holds percent
    nums = _numeric(s)[0].dropna()
    return len(nums) >= 3 and bool(nums.min() >= 0 and nums.max() <= 1 and ((nums > 0) & (nums < 1)).any())


def ratio_column(df: Any, question: str) -> str | None:
    """The 0-1 share column a percent question is about ('Share on time' for 'what percentage of trips ran on
    time'): a ratio-named column whose other words occur in the question. None when the question is not a
    percent question or no column fits."""
    if not _PCT_ASKED.search(question) or op_from_question(question) in ("pct_change", "difference", "ratio"):
        return None
    qw = [w.lower() for w in re.findall(r"[^\W_]+", question)]
    for c in df.columns:
        name = str(c)
        if name == "__locator__":
            continue
        toks = _col_tokens(name)
        if not any(t in _RATIO_WORDS for t in toks) and "ontime" not in "".join(toks):
            continue
        rest = [t for t in toks if t not in _RATIO_WORDS and t not in _UNIT_TOKENS and not re.fullmatch(r"\d+", t)]
        if rest and not any(_tok_match(t, w) for t in rest for w in qw):
            continue
        if unit_interval(df[c]):
            return name
    return None


# "Using X from source A and Y from source B, what/how ...": two looked-up values and one calculation.
COMPOSE = re.compile(r"^\s*(?:using|taking|combining)\s+(?P<ab>.+?),\s*"
                     r"(?P<rest>(?:what|how|which|calculate|compute|estimate|give|find)\b.+)$", re.I)
_UNIT_IN = re.compile(r"\bin\s+([A-Za-zЀ-ӿ%][\w²³/%]*)\s*\??\s*$")
_SOURCE_REF = re.compile(r"\b(from|in|according to)\s+(the\s+)?\S+", re.I)

SYS_VALUE = (
    "You copy ONE number from city documents. value: the number exactly as written in the numbered passage "
    "that answers the request. unit: its unit IN ENGLISH (kWh, MWh, m2, km, EUR, passengers). passage: the "
    "passage number. If no passage states it, set found to false. Reply with JSON only."
)
VALUE_SCHEMA = {"type": "object", "properties": {"value": {"type": "number"}, "unit": {"type": "string", "maxLength": 30},
                                                  "passage": {"type": "integer"}, "found": {"type": "boolean"}},
                "required": ["value", "unit", "passage", "found"]}


def split_compose(text: str) -> tuple[str, str, str] | None:
    """('the annual heat consumption of X from A', 'the heated area of X from B', 'what is ...') or None.
    The split is at the first ' and ' after which BOTH parts name where they come from, so 'the heat and
    electricity use of X from A and its area from B' splits after 'from A'. 'its heated area from B'
    borrows the entity named in the first part."""
    m = COMPOSE.match(text)
    if not m:
        return None
    ab, rest = m["ab"], m["rest"].strip()
    for sm in re.finditer(r"\s+and\s+", ab):
        a, b = ab[:sm.start()].strip(), ab[sm.end():].strip()
        if _SOURCE_REF.search(a) and _SOURCE_REF.search(b) and re.match(r"(the|its|their)\b", b, re.I):
            break
    else:
        return None
    pm = re.match(r"(its|their)\s+(.+)$", b, re.I)
    if pm:
        ent = re.search(r"\bof\s+(.+?)(?=\s+(?:from|in|according to)\b|$)", a)
        if ent:
            body = pm[2]
            cut = re.search(r"\s+(?:from|in|according to)\b", body)
            b = (f"the {body[:cut.start()]} of {ent[1]}{body[cut.start():]}" if cut
                 else f"the {body} of {ent[1]}")
    return a, b, rest


_SRC_INTRO = re.compile(r"\b(?:from|in|according to)\s+(?:the\s+)?", re.I)
_CYRILLIC_LANGS = re.compile(r"\b(ukrainian|russian|macedonian|serbian|bulgarian|belarusian)\b", re.I)


def source_phrase(part: str) -> str:
    """'the number of Line 4 buses in the fleet register' -> 'fleet register' (what follows the last
    from / in / according to)."""
    last = None
    for last in _SRC_INTRO.finditer(part):
        pass
    return part[last.end():].strip(" .?") if last else ""


def _profile_words(chunks: list[Chunk]) -> set[str]:
    """Words that name a source: its file name (minus the SRC id) and the opening text of its first chunks."""
    words: set[str] = set()
    for c in chunks[:3]:
        stem = re.sub(r"\.[A-Za-z0-9]+$", "", c.file.replace("\\", "/").rsplit("/", 1)[-1])
        stem = re.sub(r"^SRC_[A-Za-z0-9]+", "", stem)
        words |= set(re.findall(r"[^\W\d_]{3,}", f"{stem.replace('_', ' ')} {c.text[:200]}".lower()))
    return words


def pick_source(phrase: str, source_ids: list[str], by_source: dict[str, list[Chunk]]) -> str | None:
    """The one source among source_ids that the phrase names ('fleet register' -> the fleet register
    workbook), or None when no source clearly wins (then every source of the question is searched)."""
    toks = [t for t in re.findall(r"[^\W\d_]{3,}", phrase.lower()) if t not in {"the", "and", "city"}]
    if not toks or len(source_ids) < 2:
        return None
    cyr = bool(_CYRILLIC_LANGS.search(phrase))
    scores = []
    for sid in source_ids:
        chunks = by_source.get(sid) or []
        words = _profile_words(chunks)
        s = sum(any(_tok_match(t, w) for w in words) for t in toks)
        if cyr and any(re.search(r"[Ѐ-ӿ]", c.text[:200]) for c in chunks[:3]):
            s += 1
        scores.append((s, sid))
    scores.sort(key=lambda x: -x[0])
    if scores[0][0] > 0 and scores[0][0] > scores[1][0]:
        return scores[0][1]
    return None


def _frame_from_rendered(text: str, locator: str) -> Any:
    """A PDF table chunk ('a | b | c' per line, header first) as a pandas frame with a row locator column, or
    None when it is not rectangular enough to be a table."""
    import pandas as pd
    rows = [[c.strip() for c in ln.split(" | ")] for ln in text.split("\n") if ln.strip()]
    if len(rows) < 2:
        return None
    width = len(rows[0])
    if width < 2 or sum(len(r) == width for r in rows) < 0.8 * len(rows):
        return None
    names: list[str] = []
    for i, h in enumerate(rows[0]):
        h = h or f"column {i + 1}"
        names.append(h if h not in names else f"{h} {i + 1}")
    body = [(r + [""] * width)[:width] for r in rows[1:]]
    df = pd.DataFrame(body, columns=names)
    df["__locator__"] = [f"{locator}, row {i}" for i in range(1, len(body) + 1)]
    return df


# ---------------------------------------------------------------- answerer

class Answerer:
    def __init__(self, store: Store, llm: LLM, tables: dict[str, list[Path]] | None = None,
                 k: int = 6) -> None:
        self.store = store
        self.llm = llm
        self.tables = tables or {}   # source_id -> table files (csv/xlsx) for the table route
        self.k = k
        self._tcache: dict[tuple[str, Any], Any] = {}
        self._pdfcache: dict[str, list[tuple[Path, str, Any]]] = {}
        self._tlock = threading.Lock()

    # -- routing
    def _table_sources(self, q: Question) -> list[str]:
        """Source ids the table route may use. The question's own Source_IDs when it has them;
        without any (no Source_IDs column, or a blank cell) the table sources among the top
        retrieved passages, so the table route still runs."""
        if q.source_ids:
            return list(q.source_ids)
        if not self.tables:
            return []
        try:
            hits = self.store.search(_search_text(q), None, k=max(self.k * 2, 12))
        except Exception:
            return []
        found = [c.source_id for c, _ in hits if c.source_id in self.tables]
        return list(dict.fromkeys(found))[:1]

    def route(self, q: Question) -> str:
        has_table = any(s in self.tables or self._pdf_tables(s) for s in self._table_sources(q))
        if not has_table or not CALC_WORDS.search(q.text):
            return "text"
        if not q.source_ids and agg_from_question(q.text) is None and op_from_question(q.text) is None:
            # no Source_IDs: the table route is a guess, so only for a clear aggregation or operation;
            # an unanswerable question without sources keeps its path to abstention
            return "text"
        return "table"

    # -- main entry: never raises, never returns a blank answer
    def answer(self, q: Question) -> Answer:
        from .lang import gloss
        g = gloss(q.text)
        if g != q.text:   # Albanian / Serbian operation words read by the English rule layer
            q = Question(q.qid, g, list(q.source_ids), {**q.extra, "original_text": q.text})
        budget = Budget(q.qid)
        route = "?"
        ans: Answer | None = None
        from .ingest import ODS_VALUES, ods_value_mode
        ctx_text = " ".join(str(v) for k, v in q.extra.items() if "context" in str(k).lower())
        mode_token = ODS_VALUES.set(ods_value_mode(ctx_text))   # 'visibly formatted' vs 'stored' numbers
        try:
            route = self.route(q)
            try:
                ans = self._marker(q)
            except Exception as exc:
                ans = None
                route = f"marker!{type(exc).__name__}>" + route
            if ans is not None:
                route = "marker"
            if ans is None:
                try:
                    ans = self._keys(q)
                except Exception as exc:
                    route = f"keys!{type(exc).__name__}>" + route
                if ans is not None:
                    route = "keys"
            try:
                ans = ans or self._lookup(q)
            except Exception as exc:  # a lookup that fails leaves the normal routes untouched
                ans = None
                route = f"lookup!{type(exc).__name__}>" + route
            if ans is not None and route not in ("marker", "keys"):
                route = "lookup"
            if ans is None and any(s in self.tables for s in q.source_ids):
                try:
                    from .periods import PER_Q, ratio_two_tables
                    if PER_Q.search(q.text):
                        res = ratio_two_tables(q.text, self._table_candidates(q))
                        if res is not None:
                            ans = Answer(q.qid, res[0], [Evidence(s, loc, c) for s, loc, c in res[1]])
                            route = "ratio"
                            ans = self._followups(q, ans, budget, PER_Q)
                except Exception as exc:
                    route = f"ratio!{type(exc).__name__}>" + route
            if ans is None and route.endswith("table"):
                try:
                    ans = self._periods(q, budget)
                except BudgetExceeded:
                    ans = None
                except Exception as exc:
                    route = f"periods!{type(exc).__name__}>" + route
                if ans is not None:
                    route = "periods"
            if ans is None and len(q.source_ids) >= 2 and split_compose(q.text):
                try:
                    ans = self._compose(q, budget)
                except BudgetExceeded:
                    ans = None
                except Exception as exc:
                    route = f"compose!{type(exc).__name__}>" + route
                if ans is not None:
                    route = "compose"
            if ans is None and route.endswith("table"):
                try:
                    ans = self._table(q, budget)
                except BudgetExceeded:
                    ans = None
                except Exception as exc:  # bad spec, unreadable workbook: the text route still runs
                    route += f"!{type(exc).__name__}"
                if ans is None:
                    route += ">text"
            if ans is None:
                try:
                    ans = self._text(q, budget)
                except BudgetExceeded:
                    ans = None
                except Exception as exc:  # model server down, bad JSON
                    route += f"!{type(exc).__name__}"
            if ans is None or not ans.text.strip():
                ans = self._fallback(q)
                route += ">fallback"
        except Exception as exc:  # last line of defence: the run must go on
            ans = Answer(q.qid, f"{ABSTAIN}.", [Evidence(q.source_ids[0] if q.source_ids else "UNKNOWN_SOURCE",
                                                         "whole source", "No relevant passage could be processed.")])
            route += f"!!{type(exc).__name__}"
        ODS_VALUES.reset(mode_token)
        ans.route, ans.calls, ans.gen_tokens = route, budget.calls, budget.gen_tokens
        return ans

    # -- '[z]' entries treated as zeros? answered from the marker's definition and the marked cells
    def _marker(self, q: Question) -> Answer | None:
        from .markers import ZERO_Q, answer_marker, question_markers
        marks = question_markers(q.text)
        if not marks or not ZERO_Q.search(q.text):
            return None
        frames = self._table_candidates(q) if any(s in self.tables for s in q.source_ids) else []
        hits = self.store.search(f"{marks[0]} = not applicable not available", q.source_ids, k=6)
        res = answer_marker(q.text, frames, [c.text for c, _ in hits])
        if res is None:
            return None
        text, ev = res
        if not ev and hits:
            c = hits[0][0]
            ev = [(c.source_id, c.locator, best_sentence(c.text, marks[0], q.text))]
        return Answer(q.qid, text, [Evidence(s, loc, claim) for s, loc, claim in ev])

    # -- multi-part questions: a sentence the rule-based answer did not cover is asked on its own
    def _followups(self, q: Question, ans: Answer, budget: Budget, covered: Any) -> Answer:
        sents = [x.strip() for x in re.split(r"(?<=[?.!])\s+", q.text) if x.strip()]
        rest = [x for x in sents if x.endswith("?") and not covered.search(x)]
        for sent in rest[:2]:
            if not budget.can_call(300):
                break
            try:
                sub = self._text(Question(q.qid, sent, q.source_ids, q.extra), budget)
            except BudgetExceeded:
                break
            except Exception:
                continue
            if sub is None or sub.text.startswith(ABSTAIN):
                continue
            ans = Answer(q.qid, ans.text.rstrip() + " " + sub.text.strip(), ans.evidence + sub.evidence[:2])
        return ans

    # -- key checks across two files (values only in one file, duplicates); no model call
    def _keys(self, q: Question) -> Answer | None:
        from .keys import KEYS_Q, answer_keys
        if not KEYS_Q.search(q.text) or sum(1 for s in q.source_ids if s in self.tables) < 1:
            return None
        res = answer_keys(q.text, self._table_candidates(q))
        if res is None:
            return None
        text, ev = res
        return Answer(q.qid, text, [Evidence(s, loc, claim) for s, loc, claim in ev])

    # -- record lookup by identifier ('TPO453', 'zone 1912/A1'): fields, day counts, areas; no model call
    def _lookup(self, q: Question) -> Answer | None:
        from .lookup import answer_lookup, id_tokens
        if not id_tokens(q.text) or not any(s in self.tables for s in q.source_ids):
            return None
        ctx = " ".join(str(v) for k, v in q.extra.items() if "context" in str(k).lower())
        res = answer_lookup(q.text, self._table_candidates(q), ctx)
        if res is None:
            return None
        text, ev = res
        return Answer(q.qid, text, [Evidence(s, loc, claim) for s, loc, claim in ev])

    # -- two-year comparison on a wide table: cells read and compared in Python
    def _periods(self, q: Question, budget: Budget) -> Answer | None:
        from .periods import CHANGE_Q, SHARE_Q, compare_periods, question_years, share_in_year
        from .periods import is_range_total
        ny = len(question_years(q.text))
        if is_range_total(q.text):
            return None   # a sum over a span of years is the table route's job
        if not ((ny == 2 and CHANGE_Q.search(q.text)) or (ny == 1 and SHARE_Q.search(q.text))):
            return None

        memo: dict[tuple, list[str]] = {}

        def pick(sentence: str, labels: list[str], total: str | None = None) -> list[str]:
            """The model names the category the sentence asks about (copied from the sentence) and the
            table label for it. A category that is not in the sentence, or only generic words, means
            the whole amount: the block's total row."""
            key = (sentence, tuple(labels), total)
            if key in memo:
                return memo[key]
            if not labels or len(labels) > 60 or not budget.can_call(120):
                return []
            schema = {"type": "object", "properties": {
                "category": {"type": "string", "maxLength": 60},
                "label": {"type": "string", "enum": labels}}, "required": ["category", "label"]}
            listing = "\n".join(f"- {x}" + ("   (= total of all categories)" if x == total else "") for x in labels)
            none_hint = f" ({total} when category is 'none')" if total else ""
            user = (f"Sentence: {sentence}\n\nRow labels:\n{listing}\n\n"
                    "category: the sector or category the sentence names (copy its words), or 'none' if it names "
                    f"no category and is about the whole amount. label: the row label for that category{none_hint}. JSON:")
            res = self.llm.chat(budget, "period_labels", SYS_LABELS, user, max_tokens=60, schema=schema)
            d = res.data if isinstance(res.data, dict) else {}
            cat, lab = str(d.get("category", "")).strip().lower(), d.get("label")
            sent_w = set(word_tokens(sentence))
            cat_w = [w for w in word_tokens(cat) if w not in _GENERIC_MEASURE]
            if lab not in labels:
                out = [total] if total else []
            elif total and (not cat_w or cat == "none" or not all(w in sent_w for w in cat_w)):
                out = [total]   # a choice between the whole and a category the sentence does not name
            else:
                out = [lab]
            memo[key] = out
            return out

        from .periods import title_score
        cands = self._table_candidates(q)
        # Rank by the table's title rows ('Passenger journeys on local bus services ...'), then by the
        # usual column overlap. Pass 1 matches labels by the question's words only; a stacked table found
        # that way is then re-read with the model mapping unmatched phrases ('residential') to its labels.
        # Pass 2 lets the model map labels on the best few tables when no words matched.
        from .periods import title_doc_freq
        titles = [f"{c[3].attrs.get('title', '')} {c[2] or ''}" for c in cands]
        dfreq = title_doc_freq(titles)
        order = sorted(range(len(cands)), key=lambda i: (-title_score(q.text, titles[i], dfreq, len(titles)), i))

        def run(i: int, picker: Any) -> Answer | None:
            sid, path, sheet, df = cands[i]
            name = f"{path.name}" + (f", sheet {sheet}" if sheet is not None else "")
            res = compare_periods(q.text, df, name, picker) if ny >= 2 else share_in_year(q.text, df, name, picker)
            if res is None:
                return None
            text, ev = res
            short = path.name.split("__", 1)[-1] + (f", sheet {sheet}" if sheet is not None else "")
            return Answer(q.qid, text, [Evidence(sid, f"{short}, {loc}", claim) for loc, claim in ev[:4]])

        for i in order[:40]:
            ans = run(i, None)
            if ans is not None:
                if "Section" in cands[i][3].columns:
                    better = run(i, pick)
                    if better is not None:
                        return better
                return ans
        for i in [i for i in order if "Section" in cands[i][3].columns][:3]:
            ans = run(i, pick)
            if ans is not None:
                return ans
        return None

    # -- text route: retrieve, extract with passage ids, cite those passages
    def _text(self, q: Question, budget: Budget) -> Answer | None:
        hits = self.store.search(_search_text(q), q.source_ids, k=self.k)
        if not hits:
            return None
        if TEXT_CALC.search(q.text):
            try:
                calc = self._text_calc(q, hits, budget)
            except BudgetExceeded:
                raise
            except Exception:
                calc = None
            if calc is not None:
                return calc
        user = f"Question: {q.text}\n\nPassages:\n{_passages_block(hits)}\n\nJSON:"
        res = self.llm.chat(budget, "extract", SYS_EXTRACT, user, max_tokens=300, schema=EXTRACT_SCHEMA)
        data = res.data if isinstance(res.data, dict) else {}
        used = [i for i in data.get("passages", []) if isinstance(i, int) and 1 <= i <= len(hits)]
        answer = str(data.get("answer", "")).strip()
        if data.get("found") is False or not answer or answer.lower().startswith("not stated"):
            return self._abstain(q, hits)
        if unit_mismatch(q.text, answer):
            return self._abstain(q, hits)
        chosen = [hits[i - 1][0] for i in dict.fromkeys(used)] or [hits[0][0]]
        chosen = trim_evidence(chosen, answer)
        ev = [Evidence(c.source_id, c.locator, best_sentence(c.text, answer, q.text)) for c in chosen]
        return Answer(q.qid, answer, ev)

    def _abstain(self, q: Question, hits: list[tuple[Chunk, float]]) -> Answer:
        checked = [c for c, _ in hits[:2]]
        where = "; ".join(f"{c.source_id}, {c.locator}" for c in checked)
        ev = [Evidence(c.source_id, c.locator, "Checked: this passage does not state the requested information.")
              for c in checked]
        return Answer(q.qid, f"{ABSTAIN}. The most relevant material ({where}) does not state it.", ev)

    # -- two values from two sources, combined by a rule-chosen operation computed in Python
    def _compose(self, q: Question, budget: Budget) -> Answer | None:
        from .numbers import convert, english_unit, fmt_number as f, is_unit
        parts = split_compose(q.text)
        if not parts:
            return None
        a_txt, b_txt, rest = parts
        target = _UNIT_IN.search(rest)
        tu = english_unit(target[1]) if target and is_unit(target[1]) else ""   # 'in Skopje' is no unit
        start = budget.calls
        vals = []
        for sub in (a_txt, b_txt):
            if budget.calls - start >= 4:
                return None   # leave the normal routes enough budget when composing does not work out
            sid = pick_source(source_phrase(sub), list(q.source_ids), getattr(self.store, "by_source", {}))
            sq = Question(q.qid, f"What is {sub}?", [sid] if sid else q.source_ids, q.extra)
            v = self._sub_value(sq, budget)
            if v is not None and "/" in tu and "/" in v[1] and budget.can_call(120):
                # The answer is asked as a rate (kWh/m2): an operand that already is one is the wrong number.
                num_u = tu.split("/")[0]
                v = self._sub_value(sq, budget, hint=f"Give the total amount in {num_u} or a similar unit, "
                                                     f"not a value per unit ({v[1]}).")
                if v is not None and "/" in v[1]:
                    return None
            if v is None:
                return None
            vals.append(v)
        (va, ua, eva), (vb, ub, evb) = vals
        op = op_from_question(rest)
        if op not in ("share", "pct_change"):
            if re.search(r"\bper\b(?!\s*cent)|/|\bdivided\b|\bratio\b|\bintensity\b", rest, re.I):
                op = "ratio"
            elif op is None and re.search(r"\b(total|combined|together|sum)\b", rest, re.I):
                op = "sum"
        if op is None:
            return None
        if op != "ratio" and bool(ua) != bool(ub):
            return None   # one unit unknown: adding or comparing could mix MWh with kWh
        if op == "pct_change":
            ya, yb = re.findall(r"\b(?:19|20)\d\d\b", a_txt), re.findall(r"\b(?:19|20)\d\d\b", b_txt)
            if not (ya and yb):
                return None   # which value is the earlier one is unknown
            if int(ya[0]) > int(yb[0]):
                (va, ua, eva), (vb, ub, evb), (a_txt, b_txt) = (vb, ub, evb), (va, ua, eva), (b_txt, a_txt)
        if op == "share" and vb and va / vb > 1:
            return None   # a share above 100%: the parts are the other way round or not part and whole
        la, lb = _label(re.sub(r"^the\s+", "", a_txt, flags=re.I), "first value"), \
            _label(re.sub(r"^the\s+", "", b_txt, flags=re.I), "second value")
        if op == "ratio":
            if vb == 0:
                return None
            num_u, _, den_u = tu.partition("/")
            if (num_u and not ua) or (den_u and not ub):
                return None   # the asked unit needs both operand units, else the result may be 1000x off
            try:   # 191.2 MWh over 1,250 m2 asked in kWh/m2: convert each operand to the asked unit first
                if num_u and english_unit(ua) != num_u:
                    va, ua = convert(va, ua, num_u), num_u
                if den_u and english_unit(ub) != den_u:
                    vb, ub = convert(vb, ub, den_u), den_u
            except ValueError:
                return None
            val = va / vb
            per = re.search(r"\bper\s+([^\W\d_]+(?:\s+[^\W\d_]+)?)", rest, re.I)
            unit = tu or (f"{ua} per {per[1]}" if per and ua else (f"{ua}/{ub}" if ua and ub else ua))
            text = (f"About {f(val)}{(' ' + unit) if unit else ''} ({la}: {f(va)}{(' ' + ua) if ua else ''} "
                    f"divided by {lb}: {f(vb)}{(' ' + ub) if ub else ''})")
        else:
            if ua and ub and ua.lower() != ub.lower():
                try:
                    vb, ub = convert(vb, ub, ua), ua
                except ValueError:
                    return None
            if op == "share":
                if vb == 0:
                    return None
                text = f"{f(va / vb * 100)}% ({la}: {f(va)} of {lb}: {f(vb)}{(' ' + ua) if ua else ''})"
            elif op == "pct_change":
                if va == 0:
                    return None
                val = (vb - va) / va * 100
                text = f"{'An increase' if val >= 0 else 'A decrease'} of {f(abs(val))}% (from {f(va)} to {f(vb)} {ua})"
            elif op == "difference":
                text = f"{f(abs(vb - va))} {ua} ({lb}: {f(vb)} versus {la}: {f(va)})"
            elif op == "sum":
                text = f"{f(va + vb)} {ua} ({la}: {f(va)} + {lb}: {f(vb)})"
            else:
                return None
        text = re.sub(r"\s+", " ", text).replace(" )", ")").strip()
        return Answer(q.qid, text + ".", (eva[:2] + evb[:2])[:4])

    def _sub_value(self, sq: Question, budget: Budget, hint: str = "") -> tuple[float, str, list[Evidence]] | None:
        """One number for a compose operand: a table query when the part asks for a count or total,
        else a single value copied from a retrieved passage and verified to occur there."""
        from .numbers import english_unit, fmt_number, parse_number
        if not hint and self.route(sq) == "table":
            ans = self._table(sq, budget)
            if ans is not None:
                head = ans.text.split(" (", 1)[0]
                head = head.split(": ", 1)[1] if ": " in head else head
                m = re.match(r"\s*(-?[\d.,\s]*\d)\s*([^\s(;.]*)", head)
                v = parse_number(m[1]) if m else None
                if v is not None:
                    return v, english_unit(m[2]) if m[2] and not m[2][0].isdigit() else "", ans.evidence
        hits = self.store.search(sq.text, sq.source_ids, k=self.k)
        if not hits:
            return None
        user = f"Request: {sq.text}{(' ' + hint) if hint else ''}\n\nPassages:\n{_passages_block(hits)}\n\nJSON:"
        res = self.llm.chat(budget, "compose_value", SYS_VALUE, user, max_tokens=120, schema=VALUE_SCHEMA)
        d = res.data if isinstance(res.data, dict) else {}
        try:
            i, v = int(d["passage"]), float(d["value"])
        except (KeyError, TypeError, ValueError):
            return None
        if not 1 <= i <= len(hits):
            return None
        c = hits[i - 1][0]
        readings = _readings(v, c.text)
        if not readings:
            return None   # not in the cited passage: never compute with an invented number
        v = readings[0]
        return v, english_unit(str(d.get("unit", ""))), [Evidence(c.source_id, c.locator,
                                                                  best_sentence(c.text, fmt_number(v), sq.text))]

    # -- calculation over numbers stated in text: rules pick the operation, the model picks operands
    def _text_calc(self, q: Question, hits: list[tuple[Chunk, float]], budget: Budget) -> Answer | None:
        from .numbers import convert, english_unit, fmt_number
        op = op_from_question(q.text)
        sys_prompt = SYS_CALC + (f" Roles: {ROLE_TEXT[op]}." if op else
                                 " Choose operation: share (a part of total b), pct_change (a old, b new), "
                                 "difference (b minus a), ratio (a / b), sum, or none.")
        user = f"Question: {q.text}\n\nPassages:\n{_passages_block(hits)}\n\nJSON:"
        res = self.llm.chat(budget, "calc_spec", sys_prompt, user, max_tokens=220, schema=calc_schema(op is None))
        d = res.data if isinstance(res.data, dict) else {}
        op = op or d.get("operation")
        a, b = d.get("a") or {}, d.get("b") or {}
        # 'found' is not trusted on its own: small models often say false while copying both operands
        # correctly. Each operand is checked against its cited passage below instead.
        if op in (None, "none"):
            return None
        try:
            ia, ib = int(a["passage"]), int(b["passage"])
            va, vb = float(a["value"]), float(b["value"])
        except (KeyError, TypeError, ValueError):
            return None
        if not (1 <= ia <= len(hits) and 1 <= ib <= len(hits)):
            return None
        ca, cb = hits[ia - 1][0], hits[ib - 1][0]
        ra, rb = _readings(va, ca.text), _readings(vb, cb.text)
        if not ra or not rb:
            return None  # an operand is not in its cited passage: do not trust the calculation
        # Resolve "1.000"-style ambiguity: compared quantities are of similar magnitude.
        va, vb = min(((x, y) for x in ra for y in rb),
                     key=lambda p: abs(math.log10(abs(p[0]) + 1e-9) - math.log10(abs(p[1]) + 1e-9)))
        ua, ub = english_unit(str(a.get("unit", ""))), english_unit(str(b.get("unit", "")))
        if op != "share" and ua and ub and ua.lower() != ub.lower():
            try:
                vb, ub = convert(vb, ub, ua), ua
            except ValueError:
                return None  # incompatible units: a wrong-unit answer scores zero, so do not guess
        unit = ua or ub
        la = _label(a.get("label", ""), "first value")
        lb = _label(b.get("label", ""), "second value")
        f = fmt_number
        if op == "share":
            if vb == 0:
                return None
            val = va / vb * 100
            text = f"{f(val)}% ({la}: {f(va)} of {lb}: {f(vb)}{(' ' + unit) if unit else ''})"
        elif op == "pct_change":
            if va == 0:
                return None
            val = (vb - va) / va * 100
            word = "An increase" if val >= 0 else "A decrease"
            text = f"{word} of {f(abs(val))}% (from {f(va)} {ua} to {f(vb)} {ub})"
        elif op == "difference":
            val = vb - va
            text = f"{f(abs(val))} {unit} ({lb}: {f(vb)} {unit} versus {la}: {f(va)} {unit})"
        elif op == "ratio":
            if vb == 0:
                return None
            val = va / vb
            text = f"{f(val)} times ({la}: {f(va)} {ua} / {lb}: {f(vb)} {ub})"
        elif op == "sum":
            val = va + vb
            text = f"{f(val)} {unit} ({la}: {f(va)} + {lb}: {f(vb)})"
        else:
            return None
        text = re.sub(r"\s+", " ", text).replace(" )", ")").strip()
        ev = [Evidence(ca.source_id, ca.locator, best_sentence(ca.text, f(va)))]
        if (cb.source_id, cb.locator) != (ca.source_id, ca.locator):
            ev.append(Evidence(cb.source_id, cb.locator, best_sentence(cb.text, f(vb))))
        return Answer(q.qid, text + ".", ev)

    # -- table route: the model writes a query spec, pandas computes the answer
    def _load(self, path: Path, sheet: Any = None):
        from .frames import load_frame
        from .ingest import ODS_VALUES
        key = (str(path), sheet, ODS_VALUES.get() if path.suffix.lower() == ".ods" else None)
        with self._tlock:
            if key in self._tcache:
                return self._tcache[key]
        df = load_frame(path, sheet=sheet)
        with self._tlock:
            if len(self._tcache) > 32:
                self._tcache.clear()
            self._tcache[key] = df
        return df

    def _sheets(self, path: Path) -> list[Any]:
        if path.suffix.lower() not in (".xlsx", ".xlsm", ".xls", ".ods", ".gpkg"):
            return [None]
        try:
            from .ingest import sheet_names
            names = sheet_names(path)
            return list(names) or [None]
        except Exception:
            return [None]

    def _pdf_tables(self, sid: str) -> list[tuple[Path, str, Any]]:
        """Tables the PDF ingest found in a source (chunks of kind 'table'), as frames: (file, 'p. 2, table 1',
        frame). Cell text stays text; the first row is the header. A PDF table is a table source like a sheet."""
        cache = self._pdfcache
        if sid in cache:
            return cache[sid]
        out: list[tuple[Path, str, Any]] = []
        for c in getattr(self.store, "by_source", {}).get(sid, []):
            if c.kind != "table" or not c.file.lower().endswith(".pdf"):
                continue
            df = _frame_from_rendered(c.text, c.locator)
            if df is not None:
                out.append((Path(c.file), c.locator, df))
        cache[sid] = out
        return out

    def _table_candidates(self, q: Question) -> list[tuple[str, Path, Any, Any]]:
        """(source_id, path, sheet, frame) ranked by column-name overlap with the question."""
        from .lang import measure_terms
        qw = set(word_tokens(q.text))
        qw |= {t for w in qw for t in measure_terms(w)}   # 'дрвја' also reads 'tree'

        def overlap_of(df: Any) -> int:
            cols = {t for w in word_tokens(" ".join(str(c) for c in df.columns if c != "__locator__"))
                    for t in (w, *measure_terms(w))}
            sample = " ".join(str(v) for v in df.head(30).astype(str).values.ravel().tolist())
            return len(qw & cols) * 2 + len(qw & set(word_tokens(sample)))

        cands = []
        for sid in self._table_sources(q):
            for path in self.tables.get(sid, [])[:6]:
                for sheet in self._sheets(path)[:16]:
                    try:
                        df = self._load(path, sheet)
                    except Exception:
                        continue
                    if df is None or len(df) == 0:
                        continue
                    n = overlap_of(df)
                    if sheet is not None and _META_SHEET.match(str(sheet)):
                        n -= 100   # cover, contents and notes sheets describe the workbook, not data
                    cands.append((n, sid, path, sheet, df))
            for path, loc, df in self._pdf_tables(sid)[:12]:
                n = overlap_of(df)
                if n > 0:   # a PDF table must share words with the question: its text route stays the default
                    cands.append((n, sid, path, loc, df))
        cands.sort(key=lambda t: -t[0])
        return [(sid, path, sheet, df) for _, sid, path, sheet, df in cands]

    def _table(self, q: Question, budget: Budget) -> Answer | None:
        from .numbers import fmt_number
        from .tools.table_ops import describe_df, run_query
        want0 = agg_from_question(q.text)
        share_q0 = op_from_question(q.text) == "share"
        rg = rank_group(q.text) if not share_q0 else None   # 'which X has the highest mean Y'
        if rg:
            want0 = rg[1]
        group_q = bool(rg) or (bool(GROUP_WORDS.search(q.text)) and not share_q0 and want0 not in ("max", "min"))
        foreign = bool(q.extra.get("original_text")) if isinstance(q.extra, dict) else False
        pct_q = bool(_PCT_ASKED.search(q.text))
        for sid, path, sheet, df in self._table_candidates(q)[:3]:
            if not budget.can_call(200):
                return None
            share_q = share_q0
            want, agg_col = want0, None
            rcol = None if rg else ratio_column(df, q.text)
            if rcol:   # a 0-1 share column answers a percent question directly: aggregate it, scale to percent
                share_q = False
                want = want0 if want0 in ("mean", "median", "min", "max") else "mean"
                agg_col = rcol
            elif want == "count" and count_measure_gap(q.text, df):
                continue   # 'how many tonnes of CO2' over a table with no such column: not a row count
            if want == "count" or share_q:
                # "how many trees" over a table with a numeric 'trees' column is a sum, not a row count.
                agg_col = measure_column(df, measure_words(q.text, share_q), quantity_ok=share_q)
                if agg_col:
                    want = "sum"
            scalar_expected = (want in ("count", "sum", "mean", "median") or share_q) and not group_q
            schema_txt = describe_df(df)
            if len(schema_txt) > 3500:
                schema_txt = schema_txt[:3500] + "\n..."
            name = f"{path.name}" + (f", sheet {sheet}" if sheet is not None else "")
            hint = ""
            if share_q:
                hint = ("Hint: share question: filters select the part, total_filters select the whole "
                        "(empty list = all rows).\n")
            elif rg:
                hint = (f"Hint: group_by the column the question asks 'which' of; agg func is '{want}' of the measured "
                        f"column; the {'highest' if rg[0] == 'max' else 'lowest'} group is picked afterwards.\n")
            elif group_q:
                hint = f"Hint: group_by the column the question says 'each' of; agg func is '{want or 'count'}'.\n"
            elif want:
                hint = f"Hint: agg func is '{want}'; filters select only the rows the question is about.\n"
            hint += "Add a filter only for a condition the question states.\n"
            user = (f"Question: {q.text}\n\nTable ({sid}, {name}), {len(df)} rows. Schema:\n{schema_txt}\n\n"
                    f"{hint}If this table cannot answer the question, set relevant to false. JSON:")
            schema = table_schema([c for c in df.columns if c != "__locator__"], want, share_q, group_q, agg_col)
            qr, spec = None, {}
            for attempt in range(2):
                if attempt and not budget.can_call(200):
                    break
                res = self.llm.chat(budget, "table_spec" if not attempt else "table_spec_retry", SYS_TABLE,
                                    user, max_tokens=300, schema=schema)
                spec = res.data if isinstance(res.data, dict) else {}
                if not spec.get("relevant"):
                    break
                spec, _dropped = ground_filters(spec, q.text)
                pruned = prune_filters(df, spec, q.text, bool(spec.get("share")) or share_q,
                                       f"{path.name} {sheet or ''}")
                if pruned is None:
                    break   # a filter value this table does not hold: try the next table, never all rows
                spec = pruned
                if spec.get("share"):
                    spec["total_filters"] = ground_filters({"agg": spec.get("agg"),
                                                            "filters": spec.get("total_filters")}, q.text)[0]["filters"]
                sagg = spec.get("agg") or {}
                if sagg.get("func") in ("sum", "mean", "median", "min", "max") and \
                        measure_mismatch(q.text, df, str(sagg.get("column") or ""), foreign):
                    break   # e.g. 'average age' answered with the mean of 'trees': this table cannot answer
                if sagg.get("func") == "count" and count_measure_gap(q.text, df):
                    break   # a count of rows cannot answer 'how many tonnes of CO2'
                if rg and spec.get("group_by"):
                    spec["sort"] = {"column": "agg", "desc": rg[0] == "max"}
                    spec["limit"] = 1
                try:
                    qr = run_query(df, spec)
                except Exception:
                    qr = None
                if qr is not None and qr.n_rows == 0 and any(
                        isinstance(f, dict) and str(f.get("op", "")).strip() in ("==", "=", "eq", "contains", "in")
                        for f in spec.get("filters") or []):
                    qr = None   # a named entity (line 9, zone Z9) this table does not hold: never answer 0
                    break
                ok = qr is not None and qr.value not in (None, [], "")
                if ok and scalar_expected and not spec.get("group_by") and not isinstance(qr.value, (int, float)):
                    ok = False  # a row listing where a single number was asked for: retry once
                    user += f"\n\nYour previous query returned rows, not one number. Use agg func '{want or 'count'}'."
                if ok:
                    break
                qr = None
            if qr is None:
                continue
            agg = spec.get("agg") or {}
            unit = _unit_from_column(str(agg.get("column", ""))) if agg.get("func") in ("sum", "mean", "median",
                                                                                         "min", "max") else ""
            if unit and not foreign:   # an English question gets English units (kWh/m2, not кВт·год/м²)
                from .numbers import english_unit
                unit = english_unit(unit) or unit
            if spec.get("share") and isinstance(qr.value, (int, float)):
                total_spec = {"filters": spec.get("total_filters") or [], "agg": agg}
                try:
                    tot = run_query(df, total_spec)
                except Exception:
                    continue
                if not isinstance(tot.value, (int, float)) or tot.value == 0:
                    continue
                pct = qr.value / tot.value * 100
                text = f"{fmt_number(pct)}% ({fmt_number(qr.value)} of {fmt_number(tot.value)}; {qr.explanation})."
            else:
                val = _fmt_value(qr.value)
                text = f"{val}{(' ' + unit) if unit and isinstance(qr.value, (int, float)) else ''}"
                acol_name = str(agg.get("column") or "")
                if (pct_q and agg.get("func") in ("mean", "median", "min", "max") and acol_name in df.columns
                        and isinstance(qr.value, (int, float)) and not isinstance(qr.value, bool)
                        and unit_interval(df[acol_name])):
                    text = f"{fmt_number(qr.value * 100)}%"   # a 0-1 share column, asked as a percent
                elif rg and isinstance(qr.value, list) and len(qr.value) == 1 and unit:
                    text = f"{val} {unit}"
                if agg.get("func") in ("max", "min") and not spec.get("group_by") and qr.rows_used:
                    # "Which X has the largest Y" needs the winning record, not only the value.
                    who = self._row_label(df, [str(r) for r in qr.rows_used[:3]], str(agg.get("column", "")))
                    if who:
                        text = f"{who}: {text}"
                text = f"{text} ({qr.explanation})."
            return Answer(q.qid, text, self._table_evidence(sid, name, df, qr))
        return None

    @staticmethod
    def _row_label(df: Any, locators: list[str], skip_col: str) -> str:
        """Name the winning rows by their first text-like columns (e.g. 'Gradski Park (park)')."""
        if "__locator__" not in getattr(df, "columns", []):
            return ""
        sub = df[df["__locator__"].astype(str).isin(locators)]
        name_like = re.compile(r"name|naziv|назв|наз|ime|emri|emër|title|label|street|rruga|ул|object|building", re.I)
        id_like = re.compile(r"(^|_)(id|fid|code|kod|objectid)$|^feature_id$", re.I)
        cols = [c for c in df.columns if c not in ("__locator__", skip_col) and not id_like.search(str(c))]
        cols = sorted(cols, key=lambda c: 0 if name_like.search(str(c)) else 1)  # stable: name columns first
        if not any(name_like.search(str(c)) for c in cols):
            # No name column (CityJSON objects): the id is how the source names the record.
            cols = [c for c in df.columns if c not in ("__locator__", skip_col) and id_like.search(str(c))] + cols
        labels = []
        for _, r in sub.head(3).iterrows():
            parts = [str(r[c]) for c in cols if isinstance(r[c], str) and r[c].strip()
                     and not re.fullmatch(r"[\d.,\s%-]+", r[c].strip())][:2]
            if not parts and cols and isinstance(r[cols[0]], str) and r[cols[0]].strip():
                parts = [f"{cols[0]} {r[cols[0]].strip()}"]   # a PDF table keyed by number: 'Line 11'
            if parts:
                labels.append(parts[0] + (f" ({parts[1]})" if len(parts) > 1 else ""))
        return "; ".join(labels)

    @staticmethod
    def _table_evidence(sid: str, name: str, df: Any, qr: Any) -> list[Evidence]:
        rows = [str(r) for r in (qr.rows_used or [])]
        ev = []
        if rows:
            span = rows[0] if len(rows) == 1 else f"{len(rows)} rows: {rows[0]} ... {rows[-1]}"
            ev.append(Evidence(sid, f"{name}, {span}", _claim(qr.explanation, 220)))
        else:
            ev.append(Evidence(sid, name, _claim(qr.explanation, 220)))
        if "__locator__" in getattr(df, "columns", []) and rows:
            sub = df[df["__locator__"].astype(str).isin(rows[:3])]
            for _, r in sub.head(3).iterrows():
                cells = "; ".join(f"{c}: {r[c]}" for c in df.columns if c != "__locator__" and str(r[c]) != "nan")
                ev.append(Evidence(sid, str(r["__locator__"]), _claim(cells, 200)))
        return ev

    # -- last resort when the model is unavailable: the single most relevant sentence, cited
    def _fallback(self, q: Question) -> Answer:
        hits = self.store.search(_search_text(q), q.source_ids, k=1)
        if not hits:
            src = q.source_ids[0] if q.source_ids else "UNKNOWN_SOURCE"
            return Answer(q.qid, f"{ABSTAIN}.", [Evidence(src, "whole source", "No relevant passage was found.")])
        c = hits[0][0]
        sent = best_sentence(c.text, q.text, q.text)
        return Answer(q.qid, f"{sent} (from {c.source_id}, {c.locator})", [Evidence(c.source_id, c.locator, sent)])
