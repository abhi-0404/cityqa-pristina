"""Record lookup: "What were the made and confirmed dates of TPO453?", "give the area of zone 1912/A1".

No model call. The question names a record by an identifier (letters and digits, or a code with a
slash); the identifier is matched exactly against the cells of the question's tables. When one
record (or a few) matches, the answer is that record's fields the question names, plus a day count
between two dates or a geometry area / length in a stated CRS when the question asks for one.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Iterable

# An identifier has a digit and is not a plain number, year, date, file name or measurement.
_ID = re.compile(r"(?<![\w/.-])([A-Za-z0-9]+(?:[/-][A-Za-z0-9]+)*)(?![\w/-])")
_CHEM = re.compile(r"^(m2|m3|km2|co2|co2e|pm10|pm2|no2|nox|o3|so2|ch4|n2o|h2|h2o|q[1-4]|[1-9]d|3d|2d)$", re.I)
_UNITS = re.compile(r"^\d+(\.\d+)?(m|km|m2|km2|ha|kwh|mwh|gwh|kg|t|h|s|min|mm|cm|st|nd|rd|th|b|gb|mb|x)$", re.I)
_FILE = re.compile(r"[\w.-]+\.(csv|tsv|xlsx|xls|ods|geojson|json|gpkg|txt|pdf|md|html|xml)\b", re.I)

_GENERIC = {"date", "dates", "id", "code", "name", "type", "value", "values", "number", "no", "the", "of",
            "and", "field", "fields", "column", "record", "row"}
_WORD = re.compile(r"[^\W_]+")

DAYS_Q = re.compile(r"\bhow many (?:calendar |working |whole |full )?days\b|\bdays? (?:elapsed|passed|between)\b|"
                    r"\bnumber of (?:calendar )?days\b|\belapsed\b", re.I)
AREA_Q = re.compile(r"\barea\b", re.I)
LENGTH_Q = re.compile(r"\b(length|perimeter)\b|\bhow long is (?:the |zone |segment |street |road )?(?!it\b)", re.I)
# Lookups answer "what is / were <fields> of <ID>"; questions about other records, distances,
# comparisons, judgements or yes/no questions belong to other routes.
STEP_ASIDE = re.compile(r"\b(nearest|closest|distance|other|compare[ds]?|comparison|can|could|should|enough|why|"
                        r"which|whether)\b", re.I)
YES_NO = re.compile(r"(?:^|[.?!]\s+)(?:is|are|was|were|does|do|did|has|have|had|will|would|can|could|should)\b", re.I)
ASKS_FIELDS = re.compile(r"\bwhat (?:is|are|was|were)\b|\b(?:give|state|report|list|tell me)\b|"
                         r"\bwhen (?:was|were|did)\b", re.I)
_CELL_CONTEXT = re.compile(r"\b(cell|cells|sheet|worksheet|range|column|row)\b", re.I)
AGG_Q = re.compile(r"\b(how many|number of|count|total|sum|average|mean|median|largest|smallest|most|least|"
                   r"highest|lowest|share|percentage|proportion)\b", re.I)

CRS_WORDS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"british national grid|\bBNG\b|OSGB ?36|ordnance survey national grid", re.I), 27700),
    (re.compile(r"\bRD New\b|Rijksdriehoek|Amersfoort", re.I), 28992),
    (re.compile(r"\bETRS89 ?/ ?TM35FIN\b|\bTM35FIN\b", re.I), 3067),
    (re.compile(r"\bWeb Mercator\b", re.I), 3857),
    (re.compile(r"\bWGS ?84\b|\blat(?:itude)? ?/ ?lon(?:gitude)?\b|\blon(?:gitude)? ?/ ?lat(?:itude)?\b", re.I), 4326),
]


def stated_crs(text: str) -> int | None:
    m = re.search(r"\bEPSG[: ]?(\d{4,5})\b", text, re.I)
    if m:
        return int(m[1])
    m = re.search(r"\bUTM zone (\d{1,2}) ?([NS])?\b", text, re.I)
    if m:
        return (32700 if (m[2] or "N").upper() == "S" else 32600) + int(m[1])
    for rx, code in CRS_WORDS:
        if rx.search(text):
            return code
    return None


def id_tokens(text: str) -> list[str]:
    """Record identifiers in a question: 'TPO453', '1912/A1', 'B-204'. Not years, dates, numbers,
    measurements or file names."""
    clean = _FILE.sub(" ", text)
    out = []
    for m in _ID.finditer(clean):
        tok = m.group(1).strip("-/")
        if not tok or re.fullmatch(r"\d+([.,]\d+)?", tok) or _UNITS.match(tok):
            continue
        if re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", tok) or re.fullmatch(r"\d{1,4}/\d{1,2}(/\d{2,4})?", tok):
            continue   # dates and 2023/24-style periods
        if not (re.search(r"[A-Za-z]", tok) and re.search(r"\d", tok)) or _CHEM.match(tok):
            continue
        if ":" in clean[m.end():m.end() + 1] or ":" in clean[max(0, m.start() - 1):m.start()]:
            continue   # a cell range such as B3:D9
        if re.fullmatch(r"[A-Z]{1,2}\d{1,7}", tok) or (re.fullmatch(r"[A-Z]{3}\d{1,7}", tok) and _CELL_CONTEXT.search(text)):
            continue   # a spreadsheet cell reference (AA9), not a record id
        nd, nl = sum(ch.isdigit() for ch in tok), sum(ch.isalpha() for ch in tok)
        if "/" not in tok and nd == 1 and nl >= 2:
            continue   # 'UTF-8', 'code-2', 'kgCO2': words with a digit, not ids
        out.append(tok)
    return list(dict.fromkeys(out))


def _words(s: str) -> list[str]:
    out = []
    for w in _WORD.findall(str(s).lower()):
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def asked_columns(question: str, columns: Iterable[str], key_col: str) -> list[str]:
    """Columns the question names: a column is asked for when one of its distinctive words
    ('made' in made_date) occurs in the question."""
    qw = set(_words(question))
    picked = []
    for c in columns:
        if c in ("__locator__", key_col):
            continue
        cw = [w for w in _words(c) if w not in _GENERIC and not w.isdigit()]
        if cw and any(w in qw for w in cw):
            picked.append(c)
    return picked


_MONTHS = ("%d %B %Y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b %d %Y")


def _as_date(v: Any, order: str | None = None) -> date | None:
    """ISO dates and dates with month names parse as written. Numeric dd/mm vs mm/dd follows `order`
    ('dmy' / 'mdy', from the column's own values); an ambiguous one without an order is not parsed."""
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    if not isinstance(v, str):
        return None
    s = v.strip()
    for fmt in _MONTHS:
        try:
            return datetime.strptime(re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s), fmt).date()
        except ValueError:
            pass
    if not re.match(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", s):
        return None
    head = re.split(r"[ T]", s, maxsplit=1)[0]
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d"):
        try:
            return datetime.strptime(head, fmt).date()
        except ValueError:
            continue
    m = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", head)
    if not m:
        return None
    a, b, y = int(m[1]), int(m[2]), int(m[3])
    if a > 12 or (order == "dmy" and b <= 12):
        d, mo = a, b
    elif b > 12 or order == "mdy":
        d, mo = b, a
    else:
        return None   # 03/04/2020 with no evidence of the order
    try:
        return date(y, mo, d)
    except ValueError:
        return None


def date_order(values: Iterable[Any], context: str = "") -> str | None:
    """'dmy' or 'mdy' from a column's numeric dates (a first part above 12 means day first); for an
    all-ambiguous column, day first only when the context points to the UK or Europe."""
    first = second = False
    for v in values:
        m = re.match(r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.]\d{4}", str(v))
        if m:
            first |= int(m[1]) > 12
            second |= int(m[2]) > 12
    if first and not second:
        return "dmy"
    if second and not first:
        return "mdy"
    if re.search(r"\b(UK|United Kingdom|Britain|British|England|English|Scotland|Wales|Ireland|Europe|European|EU)\b|£|€",
                 context):
        return "dmy"
    return None


def _fmt_date(d: date) -> str:
    return f"{d.day} {d.strftime('%B')} {d.year}"


def _fmt(v: Any, order: str | None = None) -> str:
    from .numbers import fmt_number
    d = _as_date(v, order)
    if d is not None:
        return _fmt_date(d)
    if isinstance(v, float) or isinstance(v, int):
        return fmt_number(v)
    return str(v)


def _label(col: str) -> str:
    return re.sub(r"[_\s]+", " ", str(col)).strip()


def _round_asked(question: str) -> int | None:
    m = re.search(r"\b(\w+) decimal places?\b", question, re.I)
    if not m:
        return None
    words = {"zero": 0, "no": 0, "one": 1, "two": 2, "three": 3, "four": 4}
    w = m[1].lower()
    return int(w) if w.isdigit() else words.get(w)


def find_records(question: str, frames: Iterable[tuple[str, Path, Any, Any]]) -> list[tuple[str, Path, Any, Any, str, Any]]:
    """(sid, path, sheet, df, key column, matching rows) for each table where an identifier of the
    question matches 1-3 rows exactly. Tables whose file the question names come first."""
    ids = id_tokens(question)
    if not ids:
        return []
    named = {m.group(0).lower() for m in _FILE.finditer(question)}
    out = []
    for sid, path, sheet, df in frames:
        if df is None or len(df) == 0:
            continue
        for tok in ids:
            hit = None
            for c in df.columns:
                if c == "__locator__":
                    continue
                s = df[c]
                if s.dtype.kind in "iufb":
                    continue
                mask = s.astype(str).str.strip().str.lower() == tok.lower()
                n = int(mask.sum())
                if 1 <= n <= 3:
                    hit = (c, df[mask])
                    break
            if hit:
                pri = 0 if any(path.name.lower().endswith(n) for n in named) else 1
                out.append((pri, sid, path, sheet, df, hit[0], hit[1]))
                break
    out.sort(key=lambda t: t[0])
    return [t[1:] for t in out]


def _geometry_for(path: Path, locator: str) -> Any:
    from .ingest import load_features
    for f in load_features(path):
        if (f.get("locator") or f"feature {f.get('id')}") == locator:
            return f.get("geometry")
    return None


def answer_lookup(question: str, frames: Iterable[tuple[str, Path, Any, Any]],
                  context: str = "") -> tuple[str, list[tuple[str, str, str]]] | None:
    """(answer text, [(source id, locator, claim)]) or None when this is not a record lookup."""
    q_wo_days = DAYS_Q.sub(" ", question)
    if AGG_Q.search(q_wo_days):
        return None   # "how many trees in zone X" is an aggregation, not a lookup
    if STEP_ASIDE.search(q_wo_days) or YES_NO.search(question.strip()) or not ASKS_FIELDS.search(question):
        return None
    recs = find_records(question, frames)
    if not recs:
        return None
    sid, path, sheet, df, key_col, rows = recs[0]
    from .frames import sniff_kind
    from .numbers import fmt_number
    is_geo = sniff_kind(path) == "geojson"
    cols = asked_columns(question, [c for c in df.columns], key_col)
    if is_geo:
        cols = [c for c in cols if not re.match(r"(area|length|centroid)", str(c))]
    want_area = is_geo and AREA_Q.search(question)
    want_len = is_geo and LENGTH_Q.search(question) and not want_area
    if not cols and not want_area and not want_len:
        return None
    name = path.name.split("__", 1)[-1] + (f", sheet {sheet}" if sheet is not None else "")
    parts, ev = [], []
    orders = {c: date_order(df[c].head(5000).tolist(), question + " " + context) for c in cols}
    for _, r in rows.head(3).iterrows():
        key = str(r[key_col])
        loc = str(r.get("__locator__", ""))
        fields = []
        for c in cols:
            v = r[c]
            if v is None or (isinstance(v, float) and v != v):
                fields.append(f"{_label(c)} is blank (no value recorded)")
            else:
                fields.append(f"{_label(c)}: {_fmt(v, orders.get(c))}")
        sent = f"{key}: " + "; ".join(fields) if fields else key
        if want_area or want_len:
            geom = _geometry_for(path, loc)
            if geom is not None:
                from .tools import spatial
                from pyproj import CRS as _CRS
                crs = stated_crs(question + " " + context)
                if spatial._looks_projected(geom):
                    g, how = geom, "the source's own projected metres"   # already metric: no reprojection
                elif crs and not _CRS.from_user_input(crs).is_geographic:
                    g, how = spatial.project(geom, 4326, crs), f"EPSG:{crs}"
                else:   # no CRS stated, or a geographic one (degrees): measure in the local UTM zone
                    g = spatial.to_metric(geom)
                    c = geom.centroid
                    how = f"EPSG:{spatial.utm_crs_for(c.x, c.y)} (local UTM metres)"
                if want_area:
                    m2 = abs(g.area)
                    nd = _round_asked(question)
                    if re.search(r"hectare|\bha\b", question, re.I):
                        val, unit = m2 / 10_000, "hectares"
                    elif re.search(r"square kilomet|km2|km²", question, re.I):
                        val, unit = m2 / 1e6, "km2"
                    else:
                        val, unit = m2, "m2"
                    txt = fmt_number(val, nd if nd is not None else 2 if unit != "m2" else None)
                    valid = "" if getattr(geom, "is_valid", True) else " (the published geometry is not valid; it was measured as published, without repair)"
                    fields.append(f"area {txt} {unit} ({fmt_number(m2, 2)} m2, computed from the published geometry in {how}){valid}")
                else:
                    val = g.length
                    unit = "km" if re.search(r"kilomet|\bkm\b", question, re.I) else "m"
                    val = val / 1000 if unit == "km" else val
                    fields.append(f"length {fmt_number(val, _round_asked(question))} {unit} (computed in {how})")
                sent = f"{key}: " + "; ".join(fields)
        if DAYS_Q.search(question):
            ds = [(c, _as_date(r[c], orders.get(c))) for c in cols]
            ds = [(c, d) for c, d in ds if d is not None]
            if len(ds) >= 2:
                (c1, d1), (c2, d2) = ds[0], ds[1]
                n = abs((d2 - d1).days)
                incl = re.search(r"\binclusive\b|including (both|the start)", question, re.I)
                n2 = n + 1 if incl else n
                sent += (f"; the elapsed time between {_label(c1)} and {_label(c2)} was {n2} calendar days"
                         f"{' (counting both days)' if incl else ' (excluding the starting day)'}")
        parts.append(sent)
        ev.append((sid, f"{name}, {loc}" if loc else name, sent[:220]))
    if len(rows) > 1:
        text = f"{len(rows)} records match: " + " | ".join(parts)
    else:
        text = parts[0]
    return text.rstrip(".") + ".", ev
