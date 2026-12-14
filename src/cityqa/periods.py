"""Two-period comparisons over wide statistics tables, computed in Python.

"How much did total consumption rise from 2023 to 2024, in GWh and percent?",
"Which is closer to its 2019 total: London or the rest of England? Compare 2025 with 2019."

The question names two years. A table holds them either as columns ('1990 | 2000 | ... | 2024',
rows are the compared things) or as rows of a year column ('Year ending March', columns are the
compared things). The compared things are found by the words of the question; a stacked table's
aggregate block ('metropolitan area', 'region', 'overall') and total rows are recognised by their
sums, so no language-specific label is needed. An optional `pick` callback (the model) maps
phrases that match no label, e.g. 'residential' to a Finnish row label, choosing only from the
table's own labels. Every value is read from a cell and every result is computed here.
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Callable, Iterable

from .numbers import fmt_number

YEAR = re.compile(r"(?<![\d.,/-])((?:19|20)\d\d)(?![\d%])")
_FILE = re.compile(r"[\w.-]+\.(csv|tsv|xlsx|xls|ods|geojson|json|gpkg|txt|pdf|md|html|xml)\b", re.I)
CHANGE_Q = re.compile(r"\b(rise|rose|risen|increase[ds]?|decrease[ds]?|grow|grew|growth|fell|fall|fallen|drop(ped)?|"
                      r"declined?|change[ds]?|compare[ds]?|comparison|closer|recover(ed|y)?|differ(ence)?|"
                      r"from \S+ to|versus|vs\.?|between)\b", re.I)
AGG_WORDS = re.compile(r"\b(metropolitan|metro|region(al)?|whole|overall|combined|all cities|capital area|"
                       r"area-wide|entire|aggregate)\b", re.I)
TOTAL_WORDS = re.compile(r"\b(total|overall|all sectors|altogether|combined|sum)\b", re.I)
CHANGE_COL = re.compile(r"%|change|muutos|ver[äa]nderung|wijziging|diff|growth|index", re.I)
_STOP = set("""a an and are as at be by for from has have in is it its of on or that the this to was were which with
what how many much does did do there their these those than then into per each any all not no our we i
can could would should please give us me tell between using use used year years calendar
gwh mwh kwh twh percent percentage percentages point points value values number total same both rise
rose increase increased decrease decreased change compare compared comparison closer close which who
whose more less higher lower largest smallest fastest slowest growth grew fell did does
each for one two decimal places rounded workbook workbooks table sheet supplied attached figures
displayed stored""".split())   # general English and question words only

# A total over a span of years ('combined', 'cumulative', 'every year') is a sum, not a two-year comparison.
RANGE_Q = re.compile(r"\b(across|through|throughout|combined|subtotal|cumulative(?:ly)?|every|each (?:month|year|quarter)|"
                     r"in total|summed|altogether)\b", re.I)
_CHANGE_CORE = re.compile(r"\b(rise|rose|risen|increase[ds]?|decrease[ds]?|grow|grew|growth|fell|fall|fallen|"
                          r"drop(?:ped)?|declined?|change[ds]?|closer|recover(?:ed|y)?|differ(?:ence)?)\b", re.I)


def is_range_total(question: str) -> bool:
    """'Total journeys from 2019 to 2023' or 'combined across 2020-2022': a span, not two points."""
    if RANGE_Q.search(question) or len(question_years(question)) > 2:
        return True
    for sent in re.split(r"(?<=[?.!])\s+", question):
        if re.search(r"\btotal\b.*\bfrom (?:19|20)\d\d to (?:19|20)\d\d\b", sent, re.I) and not _CHANGE_CORE.search(sent):
            return True
    return False


def _norm(s: Any) -> str:
    s = unicodedata.normalize("NFKD", str(s).lower())
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def _toks(s: Any) -> list[str]:
    out = []
    s = re.sub(r"\[[^\]]{0,40}\]", " ", str(s))   # footnote markers: 'London [note 2]', '2019 [r]'
    for w in re.findall(r"[^\W_]+", _norm(s)):
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def title_score(question: str, title: str, doc_freq: dict[str, int] | None = None, n_titles: int = 0) -> float:
    """How well a table title fits the question; 'per head' / 'index' tables lose unless asked for.
    With doc_freq (word -> number of candidate titles holding it), words found in most titles
    ('bus', a country name) weigh little and rarer ones ('journeys') decide."""
    # 'as a percentage', 'in percent': the answer's format, not what the table measures.
    q_measure = re.sub(r"\b(as an? |in |by )?(percentages?|per ?cent|percentage points?)\b(?! of)", " ", question, flags=re.I)
    qt, tt = set(_toks(q_measure)) - _STOP_T, set(_toks(title)) - _STOP_T
    if doc_freq and n_titles:
        score = sum(math.log((n_titles + 1) / (doc_freq.get(w, 0) + 0.5)) for w in qt & tt)
    else:
        score = float(len(qt & tt))
    for rx in (r"\bper (head|passenger|vehicle|journey|capita|person|resident|mile|kilomet)", r"\bindex\b",
               r"\bpercentage\b|\bproportion\b", r"\bconstant prices?\b|\badjusted for inflation\b"):
        if re.search(rx, title, re.I) and not re.search(rx, q_measure, re.I):
            score -= 2
    return score


_STOP_T = {"the", "of", "on", "in", "by", "and", "a", "an", "for", "to", "from", "at", "with", "as", "or", "is",
           "are", "was", "were", "this", "that", "note", "table", "r", "p", "x", "z", "c"}


def title_doc_freq(titles: list[str]) -> dict[str, int]:
    df: dict[str, int] = {}
    for t in titles:
        for w in set(_toks(t)) - _STOP_T:
            df[w] = df.get(w, 0) + 1
    return df


def question_years(q: str) -> list[int]:
    return list(dict.fromkeys(int(y) for y in YEAR.findall(_FILE.sub(" ", q))))


def _num(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def _year_cols(df: Any, years: list[int]) -> dict[int, str] | None:
    out = {}
    for y in years:
        exact = [c for c in df.columns if str(c).strip() == str(y)]
        loose = [c for c in df.columns if re.search(rf"(?<!\d){y}(?!\d)", str(c)) and not CHANGE_COL.search(str(c))
                 and not re.search(rf"{y}\s*[-/\u2013]\s*\d", str(c)) and not re.search(rf"\d\s*[-/\u2013]\s*{y}", str(c))]
        cols = exact or loose
        if len(cols) != 1:
            return None
        out[y] = cols[0]
    return out


def _year_rows(df: Any, years: list[int]) -> tuple[str, dict[int, int]] | None:
    for c in df.columns:
        if c == "__locator__":
            continue
        idx: dict[int, int] = {}
        for i, v in enumerate(df[c].tolist()):
            n = _num(v)
            s = str(v).strip()
            y = int(n) if n is not None and n.is_integer() else (int(s[:4]) if re.fullmatch(r"(19|20)\d\d\b.*", s) else None)
            if y in years:
                if y in idx:
                    idx = {}
                    break
                idx[y] = i
        if len(idx) == len(years):
            return str(c), idx
    return None


class Entity:
    def __init__(self, label: str, old: float, new: float, loc_old: str, loc_new: str) -> None:
        self.label, self.old, self.new, self.loc_old, self.loc_new = label, old, new, loc_old, loc_new

    @property
    def diff(self) -> float:
        return self.new - self.old

    @property
    def pct(self) -> float | None:
        return None if self.old == 0 else (self.new - self.old) / abs(self.old) * 100

    @property
    def ratio(self) -> float | None:
        return None if self.old == 0 else self.new / self.old * 100


def _match_labels(question: str, labels: list[str], others: Iterable[str] = ()) -> list[str]:
    """Labels all of whose distinctive words occur in the question (each question word used once).
    'the rest of England' with 'London' named matches a label like 'England outside London'."""
    qt = _toks(question)
    free = [t for t in qt]
    found: list[str] = []
    for m in re.finditer(r"\b(?:the )?rest of ([^\W\d_]+(?: [^\W\d_]+)?)", question, re.I):
        whole = _toks(m.group(1))[:1]
        for lab in labels:
            lt = _toks(lab)
            if whole and whole[0] in lt and re.search(r"outside|excluding|excl|except|without|other than|non",
                                                      _norm(lab)):
                rest = [t for t in lt if t not in whole and t not in ("outside", "excluding", "excl", "except",
                                                                         "without", "other", "than", "non")]
                if all(t in qt for t in rest):
                    found.append(lab)
                    if whole[0] in free:
                        free.remove(whole[0])
                    break
    scored = []
    for lab in labels:
        if lab in found:
            continue
        lt = [t for t in _toks(lab) if t not in _STOP and not t.isdigit()]
        if lt and all(t in free for t in lt):
            scored.append((len(lt), lab))
    # Longer labels first: 'England outside London' before 'England'.
    for _, lab in sorted(scored, key=lambda x: -x[0]):
        lt = [t for t in _toks(lab) if t not in _STOP and not t.isdigit()]
        if all(t in free for t in lt):
            for t in lt:
                free.remove(t)
            found.append(lab)
    return found


def _sections(df: Any) -> tuple[str | None, str | None]:
    """(section column, item column) of a stacked table, else (None, first text column)."""
    text_cols = [c for c in df.columns if c != "__locator__"
                 and df[c].map(lambda v: isinstance(v, str)).mean() > 0.8]
    if "Section" in df.columns and len(text_cols) >= 2:
        item = next((c for c in text_cols if c != "Section"), None)
        return "Section", item
    return None, (text_cols[0] if text_cols else None)


def _total_rows(vals: list[float | None]) -> set[int]:
    """Positions of rows equal to the sum of the rows since the previous total (at least two)."""
    out, run, n = set(), 0.0, 0
    for i, v in enumerate(vals):
        if v is None:
            continue
        if n >= 2 and abs(v - run) <= max(0.005 * abs(v), 0.01):
            out.add(i)
            run, n = 0.0, 0
            continue
        run += v
        n += 1
    return out


def _aggregate_section(rows: list[tuple[str, str, float]], totals: dict[str, float]) -> str | None:
    """The block whose total equals the sum of the other blocks' totals (the whole region)."""
    for s, t in totals.items():
        others = [v for k, v in totals.items() if k != s]
        if len(others) >= 2 and abs(sum(others) - t) <= 0.005 * abs(t):
            return s
    return None


# pick(sentence, labels, total=<label of the block's total row or None>) -> chosen labels
Picker = Callable[..., list[str]]


def compare_periods(question: str, df: Any, name: str, pick: Picker | None = None) -> tuple[str, list[tuple[str, str]]] | None:
    """(answer text, [(locator, claim)]) for a two-year comparison on this table, else None."""
    years = question_years(question)
    if len(years) < 2 or not CHANGE_Q.search(question) or is_range_total(question):
        return None
    y_old, y_new = min(years[:2]), max(years[:2])
    ents: list[Entity] = []
    loc = df["__locator__"].astype(str).tolist() if "__locator__" in df.columns else [""] * len(df)
    ycols = _year_cols(df, [y_old, y_new])
    if ycols:
        sec_col, item_col = _sections(df)
        if item_col is None:
            return None
        c_old, c_new = ycols[y_old], ycols[y_new]
        recs = []
        for i, r in enumerate(df.itertuples(index=False)):
            row = dict(zip(df.columns, r))
            a, b = _num(row[c_old]), _num(row[c_new])
            if a is None or b is None:
                continue
            recs.append((str(row[sec_col]) if sec_col else "", str(row[item_col]), a, b, loc[i]))
        if not recs:
            return None
        # Totals per section, found by sums (language independent).
        by_sec: dict[str, list[int]] = {}
        for k, rec in enumerate(recs):
            by_sec.setdefault(rec[0], []).append(k)
        total_idx: set[int] = set()
        for ks in by_sec.values():
            pos = _total_rows([recs[k][3] for k in ks])
            total_idx |= {ks[p] for p in pos}
        sec_total = {}
        for s, ks in by_sec.items():
            tk = [k for k in ks if k in total_idx]
            if tk:
                sec_total[s] = recs[tk[0]][3]
        secs = list(by_sec)
        chosen_secs = _match_labels(question, [s for s in secs if s]) if sec_col else [""]
        if sec_col and not chosen_secs and AGG_WORDS.search(question):
            agg = _aggregate_section([], sec_total)
            if agg:
                chosen_secs = [agg]
        if sec_col and not chosen_secs:
            return None
        # Items: per sentence, so "total ... ? Did residential ...?" yields both.
        items_all = list(dict.fromkeys(r[1] for r in recs))
        sentences = [s for s in re.split(r"(?<=[?.!])\s+", question) if s.strip()] or [question]
        wanted: list[tuple[str, str]] = []
        for sent in sentences:
            if not (CHANGE_Q.search(sent) or YEAR.search(sent) or re.search(r"\b(did|was|were|is)\b", sent, re.I)):
                continue
            s_secs = (_match_labels(sent, [s for s in secs if s]) if sec_col else []) or chosen_secs
            for s in s_secs:
                ks = by_sec.get(s, [])
                labels = list(dict.fromkeys(recs[k][1] for k in ks))
                hit = _match_labels(sent, labels)
                if not hit and pick is not None and not TOTAL_WORDS.search(sent):
                    tk = [k for k in ks if k in total_idx]
                    try:
                        hit = [h for h in pick(sent, labels, total=recs[tk[0]][1] if tk else None)
                               if h in labels][:1]
                    except Exception:
                        hit = []
                if not hit and (sec_col or TOTAL_WORDS.search(sent)):
                    tk = [k for k in ks if k in total_idx]
                    if tk:
                        hit = [recs[tk[0]][1]]
                for h in hit:
                    if (s, h) not in wanted:
                        wanted.append((s, h))
        for s, h in wanted[:6]:
            k = next((k for k, rec in enumerate(recs) if rec[0] == s and rec[1] == h), None)
            if k is None:
                continue
            rec = recs[k]
            lab = s if (s and len({w[1] for w in wanted}) == 1) else f"{s} {h}".strip()
            ents.append(Entity(lab, rec[2], rec[3], f"{rec[4]} ({c_old})", f"{rec[4]} ({c_new})"))
    else:
        yr = _year_rows(df, [y_old, y_new])
        if not yr:
            return None
        key, idx = yr
        cols = [c for c in df.columns if c not in ("__locator__", key) and not CHANGE_COL.search(str(c))]
        hit = _match_labels(question, [str(c) for c in cols])
        if not hit and pick is not None:
            try:
                hit = [h for h in pick(question, [str(c) for c in cols], total=None) if h in map(str, cols)][:4]
            except Exception:
                hit = []
        for h in hit[:6]:
            c = next(c for c in cols if str(c) == h)
            a, b = _num(df[c].iloc[idx[y_old]]), _num(df[c].iloc[idx[y_new]])
            if a is None or b is None:
                continue
            ents.append(Entity(h, a, b, f"{loc[idx[y_old]]} ({h})", f"{loc[idx[y_new]]} ({h})"))
    if not ents:
        return None
    f = fmt_number
    lines, ev = [], []
    unit = ""
    m = re.search(r"\bin (GWh|MWh|kWh|TWh|tonnes|km|miles|million|millions)\b", question, re.I)
    if m:
        unit = " " + m.group(1)
    for e in ents:
        word = "rose" if e.diff > 0 else ("fell" if e.diff < 0 else "did not change")
        s = f"{e.label}: {f(e.old)} in {y_old} and {f(e.new)} in {y_new}"
        if e.diff:
            s += f", so it {word} by {f(abs(e.diff))}{unit}"
            if e.pct is not None:
                s += f" ({f(abs(e.pct), 2)}%)"
        if e.ratio is not None:
            s += f"; {y_new} is {f(e.ratio, 2)}% of {y_old}"
        lines.append(s)
        where = e.loc_new if e.loc_new == e.loc_old else f"{e.loc_old}; {e.loc_new}"
        ev.append((where, f"{e.label} {y_old}: {f(e.old)}; {y_new}: {f(e.new)}"))
    text = ". ".join(lines) + "."
    if len(ents) >= 2:
        extra = []
        if re.search(r"\b(largest|biggest|greatest|most|highest|which)\b", question, re.I):
            big = max(ents, key=lambda e: e.diff)
            small = min(ents, key=lambda e: e.diff)
            if big.diff > 0:
                extra.append(f"largest increase: {big.label} (+{f(big.diff)}{unit})")
            if small.diff < 0:
                extra.append(f"largest decrease: {small.label} (-{f(abs(small.diff))}{unit})")
        pc = [e for e in ents if e.pct is not None]
        if pc and re.search(r"\b(fastest|percentage|per cent|percent|relative)\b", question, re.I):
            fast = max(pc, key=lambda e: e.pct or 0)
            if (fast.pct or 0) > 0:
                extra.append(f"fastest percentage growth: {fast.label} ({f(fast.pct or 0, 2)}%)")
        if re.search(r"\bcloser|closest|recover", question, re.I):
            rc = [e for e in ents if e.ratio is not None]
            if rc:
                near = min(rc, key=lambda e: abs(100 - (e.ratio or 0)))
                extra.append(f"closest to its {y_old} level: {near.label} ({f(near.ratio or 0, 2)}% of {y_old})")
        if re.search(r"\bsame\b", question, re.I) and len(ents) == 2:
            a, b = ents
            same = abs(a.diff - b.diff) <= 0.005 * max(abs(a.diff), abs(b.diff), 1e-9)
            extra.append(("Yes, " if same else "No, ") + f"{a.label} changed by {f(a.diff)}{unit} and "
                         f"{b.label} by {f(b.diff)}{unit}")
        if extra:
            text += " " + "; ".join(x[0].upper() + x[1:] for x in extra) + "."
    return text, ev


SHARE_Q = re.compile(r"\b(share|proportion|percentage of|per ?cent of|fraction)\b", re.I)


def share_in_year(question: str, df: Any, name: str, pick: Picker | None = None) -> tuple[str, list[tuple[str, str]]] | None:
    """'The residential sector's share of total energy use in Helsinki and Espoo for 2024': for each
    named block, the asked row divided by the block's total row (found by sums), in one year column."""
    years = question_years(question)
    if len(years) != 1 or not SHARE_Q.search(question):
        return None
    y = years[0]
    ycols = _year_cols(df, [y])
    sec_col, item_col = _sections(df)
    if not ycols or not sec_col or item_col is None:
        return None
    c = ycols[y]
    loc = df["__locator__"].astype(str).tolist() if "__locator__" in df.columns else [""] * len(df)
    recs = []
    for i, r in enumerate(df.itertuples(index=False)):
        row = dict(zip(df.columns, r))
        v = _num(row[c])
        if v is not None:
            recs.append((str(row[sec_col]), str(row[item_col]), v, loc[i]))
    by_sec: dict[str, list[int]] = {}
    for k, rec in enumerate(recs):
        by_sec.setdefault(rec[0], []).append(k)
    secs = _match_labels(question, list(by_sec))
    if not secs and AGG_WORDS.search(question):
        tot = {}
        for s_, ks in by_sec.items():
            pos = _total_rows([recs[k][2] for k in ks])
            if pos:
                tot[s_] = recs[ks[min(pos)]][2]
        agg = _aggregate_section([], tot)
        secs = [agg] if agg else []
    if not secs:
        return None
    f = fmt_number
    lines, ev, shares = [], [], []
    for s_ in secs[:6]:
        ks = by_sec[s_]
        vals = [recs[k][2] for k in ks]
        pos = sorted(_total_rows(vals))
        if not pos:
            continue
        labels = list(dict.fromkeys(recs[k][1] for k in ks))
        tot_labels = {recs[ks[p]][1] for p in pos}
        hit = [h for h in _match_labels(question, labels) if h not in tot_labels]
        if not hit and pick is not None:
            m = re.search(r"((?:[^\W\d_][\w-]*\s+){0,2}[^\W\d_][\w-]*?)(?:['’]s)?\s+(?:share|proportion|percentage)\s+of\b",
                          question, re.I)
            phrase = m.group(1) if m else question
            try:
                hit = [h for h in pick(phrase, [x for x in labels if x not in tot_labels], total=None)
                       if h in labels and h not in tot_labels][:1]
            except Exception:
                hit = []
        if not hit:
            continue
        kp = next(k for k in ks if recs[k][1] == hit[0])
        # The total that closes the part's own breakdown (blocks may hold several breakdowns).
        after = [p for p in pos if ks[p] > kp]
        kt = ks[after[0]] if after else ks[pos[-1]]
        part, whole = recs[kp][2], recs[kt][2]
        if whole == 0:
            continue
        sh = part / whole * 100
        shares.append((s_, sh))
        lines.append(f"{s_}: {hit[0]} {f(part)} of total {recs[kt][1]} {f(whole)} in {y} = {f(sh, 2)}%")
        ev.append((f"{recs[kp][3]}; {recs[kt][3]} ({c})", f"{s_} {hit[0]} {f(part)}; total {f(whole)} ({y})"))
    if not lines:
        return None
    text = "; ".join(lines) + "."
    if len(shares) >= 2:
        hi_, lo_ = max(shares, key=lambda t: t[1]), min(shares, key=lambda t: t[1])
        text += f" {hi_[0]}'s share was higher by {f(hi_[1] - lo_[1], 2)} percentage points than {lo_[0]}'s."
    return text, ev


PER_Q = re.compile(r"\bfrom the (?:displayed |published |stored |reported |total )?([^\W\d_][\w\s-]{2,40}?) and "
                   r"([^\W\d_][\w\s-]{2,40}?) (?:totals?|figures|values|numbers|counts)\b", re.I)
_SCALE = [(re.compile(r"\(\s*(?:in )?thousands?\b|\b000s\b", re.I), 1e3),
          (re.compile(r"\(\s*(?:in )?millions?\b|\(\s*m\s*\)", re.I), 1e6),
          (re.compile(r"\(\s*(?:in )?billions?\b|\(\s*bn\s*\)", re.I), 1e9)]


def table_scale(title: str) -> float:
    for rx, k in _SCALE:
        if rx.search(title or ""):
            return k
    return 1.0


def ratio_two_tables(question: str, frames: list[tuple[str, Any, Any, Any]]) -> tuple[str, list[tuple[str, str, str]]] | None:
    """'Estimate the average distance per passenger journey in England in 2025 from the displayed
    passenger-kilometre and journey totals': value of measure A / value of measure B, same place and
    year, each read from the table whose title best names it, scaled by the unit its title states."""
    m = PER_Q.search(question)
    years = question_years(question)
    if not m or len(years) != 1:
        return None
    y = years[0]
    phrases = [m.group(1), m.group(2)]
    picked = []
    used = set()
    for ph in phrases:
        best = None
        for k, (sid, path, sheet, df) in enumerate(frames):
            if k in used or df is None or len(df) == 0:
                continue
            title = str(df.attrs.get("title", ""))
            sc = title_score(ph, title)
            if sc <= 0:
                continue
            yr = _year_rows(df, [y])
            if not yr:
                continue
            if best is None or sc > best[0]:
                best = (sc, k, yr)
        if best is None:
            return None
        used.add(best[1])
        picked.append(best)
    (_, ka, (keya, ia)), (_, kb, (keyb, ib)) = picked
    fa, fb = frames[ka], frames[kb]
    cols_a = [str(c) for c in fa[3].columns if c not in ("__locator__", keya)]
    cols_b = [str(c) for c in fb[3].columns if c not in ("__locator__", keyb)]
    ents = [e for e in _match_labels(question, cols_a) if e in cols_b]
    if not ents:
        return None
    e = ents[0]
    va, vb = _num(fa[3][e].iloc[ia[y]]), _num(fb[3][e].iloc[ib[y]])
    if va is None or vb is None or vb == 0:
        return None
    sa, sb = table_scale(fa[3].attrs.get("title", "")), table_scale(fb[3].attrs.get("title", ""))
    ratio = va * sa / (vb * sb)
    unit = re.sub(r"^(passenger|vehicle|total)[\s-]+", "", phrases[0].strip(), flags=re.I)
    unit = re.sub(r"[\s-]+", " ", unit)
    unit = unit if unit.endswith("s") else unit + "s"
    per = re.sub(r"\s+", " ", phrases[1].strip())
    f = fmt_number

    def short(fr):
        return fr[1].name.split("__", 1)[-1] + (f", sheet {fr[2]}" if fr[2] is not None else "")
    text = (f"About {f(ratio, 2)} {unit} per {per} ({e}, {y}: {phrases[0]} {f(va)}"
            f"{' x ' + f(sa) if sa != 1 else ''} from {short(fa)}, divided by {phrases[1]} {f(vb)}"
            f"{' x ' + f(sb) if sb != 1 else ''} from {short(fb)}).")
    la, lb = str(fa[3]["__locator__"].iloc[ia[y]]), str(fb[3]["__locator__"].iloc[ib[y]])
    ev = [(fa[0], f"{short(fa)}, {la} ({e})", f"{e} {y}: {f(va)}"),
          (fb[0], f"{short(fb)}, {lb} ({e})", f"{e} {y}: {f(vb)}")]
    return text, ev
