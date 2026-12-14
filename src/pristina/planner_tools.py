"""Deterministic intent layer for planner questions (Albanian, Serbian Latin and Cyrillic, English).

    answer_planner(question, data_dir) -> {"answer", "evidence": [{source_id, locator, claim}], "route"} | None

The generic cityqa engine reads one table at a time. Planner questions often need a join (complaints per stop
NAME, stops served by a line, zones without a stop within 400 m) or a single cell of a table (on-time share of
line 5 in one week). This module recognises those questions by keyword patterns, extracts the entities
(line, stop, junction, zone, week, date, hour), computes the answer with pandas from the data files and cites
the rows it used. Nothing here calls a model, and nothing is tuned to a particular question: the patterns
cover the words of all four languages, so paraphrases work.

Returns None when no intent matches confidently (the caller then uses the cityqa engine). Answers the
cityqa abstention text, with evidence of what was checked, when the question names something the data does
not hold: a line, zone, stop, junction or week that does not exist, or a topic with no column at all
(passengers boarding, social media sentiment, fares).

Row numbers in evidence are the 1-based data rows of a CSV (header not counted) or the 1-based feature
number of the GeoJSON, the same convention as the flag engine.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from cityqa.lang import _CYR, gloss, language
from cityqa.pipeline import ABSTAIN

from .flags import compute_headways, zone_distances
from .make_data import to_cyrillic
from .planner_vocab import (DAY_NOUN, DAYPART, FOREIGN_LANG, HOUR_NOUN, JUNCTION_WORD, LINE_NOUN, WEEK_NOUN, WEEKDAY,
                            ClockError, absent_quantity, agg_of, categories_in, clock, departure_ranges, distance_m,
                            has_day_month, hour_bins, languages_in, rank_direction, strip_dates, top_n,
                            wants_percent, wants_share, zone_exclusion, zone_far)
from .planner_vocab import WHICH as WHICH_ANY

MAX_EVIDENCE = 8
FUZZY = 0.84
GENERIC = {"stacion", "stacioni", "stacionin", "stacionit", "stacione", "stanica", "stanicu", "stanice", "stanici",
           "stanicom", "stop", "stops", "station", "stations", "stajaliste", "zona", "zone", "zones", "zonen"}


# ---------------------------------------------------------------- text helpers
def fold(text: str) -> str:
    """Lower case, Cyrillic to Latin, accents removed (c, s, z, e for the Albanian and Serbian letters)."""
    s = "".join(_CYR.get(ch, ch) for ch in str(text).lower()).replace("đ", "dj")
    s = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def name_key(text: str) -> str:
    """Spelling-insensitive key for names: Albanian sh/zh and Serbian s/z, doubled letters, punctuation."""
    s = fold(text).replace("sh", "s").replace("zh", "z")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"([a-z])\1", r"\1", s).strip()


def _num(x: float, dec: int = 1) -> str:
    if abs(x - round(x)) < 1e-9 and dec == 0:
        return str(int(round(x)))
    return f"{x:.{dec}f}"


MONTHS = [
    (1, r"janar\w*|januar\w*|january"), (2, r"shkurt\w*|februar\w*|february"), (3, r"mars\w*|march|mart\w*"),
    (4, r"prill\w*|april\w*"), (5, r"maj\w{0,2}|may"), (6, r"qershor\w*|jun\w{0,2}|june"),
    (7, r"korrik\w*|jul\w{0,2}|july"), (8, r"gusht\w*|avgust\w*|august"),
    (9, r"shtator\w*|septembar\w*|septembr\w*|september"), (10, r"tetor\w*|oktobar\w*|oktobr\w*|october"),
    (11, r"nentor\w*|novembar\w*|novembr\w*|november"), (12, r"dhjetor(?!e\b)\w*|decembar\w*|decembr\w*|december"),
]
MONTH_RX = re.compile(r"(?<![a-z0-9])(" + "|".join(f"(?P<m{n}>{p})" for n, p in MONTHS) + r")(?![a-z0-9])")


def parse_dates(q: str, default_year: int | None = None) -> list[str]:
    """ISO dates in the folded question: 2026-11-16, 16.11.2026, 16/11/2026, 16 November 2026, and (with a
    default_year, the single year of the data) 16 November, 10 to 20 October, October 10-20."""
    found: list[tuple[int, str]] = []
    for m in re.finditer(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)", q):
        found.append((m.start(), f"{m[1]}-{m[2]}-{m[3]}"))
    for m in re.finditer(r"(?<!\d)(\d{1,2})[./](\d{1,2})[./](\d{4})(?!\d)", q):
        found.append((m.start(), f"{m[3]}-{int(m[2]):02d}-{int(m[1]):02d}"))

    def month_of(word: str) -> int | None:
        mm = MONTH_RX.fullmatch(word)
        return next(n for n, _ in MONTHS if mm.group(f"m{n}")) if mm else None

    sep = r"(?:-|to|and|until|till|do|deri|dhe|i)"
    for m in re.finditer(r"(?<!\d)(\d{1,2})\.?\s*(?:" + sep + r"\s*(\d{1,2})\.?\s*)?(?:of\s+)?([a-z]+)(?:,?\s*(\d{4})(?!\d))?", q):
        month = month_of(m[3])
        year = int(m[4]) if m[4] else default_year
        if month and year:
            for day in (m[1], m[2]):
                if day:
                    found.append((m.start(), f"{year}-{month:02d}-{int(day):02d}"))
    for m in re.finditer(r"(?<![a-z])([a-z]+)\s+(\d{1,2})(?!\d)(?:\s*" + sep + r"\s*(\d{1,2})(?!\d))?(?:,?\s*(\d{4})(?!\d))?", q):
        month = month_of(m[1])
        year = int(m[4]) if m[4] else default_year
        if month and year:
            for day in (m[2], m[3]):
                if day:
                    found.append((m.start(), f"{year}-{month:02d}-{int(day):02d}"))
    found.sort()
    out: list[str] = []
    for _, d in found:
        try:
            pd.Timestamp(d)
        except ValueError:
            continue
        if d not in out:
            out.append(d)
    return out


# ---------------------------------------------------------------- data
@dataclass
class Data:
    path: Path
    routes: pd.DataFrame
    stops: pd.DataFrame
    trips: pd.DataFrame
    times: pd.DataFrame
    punct: pd.DataFrame
    traffic: pd.DataFrame
    complaints: pd.DataFrame
    zones: list[dict]
    line_ids: dict[str, str] = field(default_factory=dict)   # short name -> route_id

    @property
    def lines(self) -> list[str]:
        return sorted(self.line_ids, key=lambda s: (len(s), s))


_CACHE: dict[tuple, Data] = {}


def load(data_dir: Path) -> Data:
    d = Path(data_dir)
    names = ["routes.txt", "stops.txt", "trips.txt", "stop_times.txt", "punctuality.csv", "traffic_counts.csv",
             "complaints.csv", "new_zones.geojson"]
    key = (str(d.resolve()), tuple((d / n).stat().st_mtime_ns for n in names))
    if key in _CACHE:
        return _CACHE[key]
    rd = lambda n: pd.read_csv(d / n, dtype=str, keep_default_na=False, encoding="utf-8")  # noqa: E731
    D = Data(d, rd("routes.txt"), rd("stops.txt"), rd("trips.txt"), rd("stop_times.txt"), rd("punctuality.csv"),
             rd("traffic_counts.csv"), rd("complaints.csv"),
             json.loads((d / "new_zones.geojson").read_text(encoding="utf-8"))["features"])
    D.line_ids = dict(zip(D.routes.route_short_name, D.routes.route_id))
    D.punct["on"] = D.punct.on_time_share.astype(float)
    D.punct["delay"] = D.punct.mean_delay_min.astype(float)
    D.traffic["veh"] = D.traffic.vehicles.astype(int)
    D.traffic["speed"] = D.traffic.avg_speed_kmh.astype(float)
    _CACHE.clear()
    _CACHE[key] = D
    return D


# ---------------------------------------------------------------- answer building
class Skip(Exception):
    """The question is understood only in part: leave it to the cityqa engine."""


class Abstain(Exception):
    def __init__(self, route: str, checked: list[dict]):
        self.route, self.checked = route, checked


def _v(x) -> str:
    """Mark a value taken from the data (a name, a code): it is quoted as stored, never transliterated."""
    return f"\x01{x}\x02"


def render(lang: str, en: str, sq: str, sr: str) -> str:
    """Pick the template of the question's language. Cyrillic: only the template text is transliterated."""
    tpl = {"en": en, "sq": sq}.get(lang, sr)
    out = []
    for part in re.split(r"(\x01.*?\x02)", tpl):
        if part.startswith("\x01"):
            out.append(part[1:-1])
        else:
            out.append(to_cyrillic(part) if lang == "sr-Cyrl" else part)
    return "".join(out)


def _rows(source: str, df: pd.DataFrame, idx, cols: list[str], note: str = "", limit: int = MAX_EVIDENCE,
          geo: bool = False) -> list[dict]:
    idx = list(idx)
    shown = idx[:limit]
    ev = []
    if len(idx) > limit or note:
        ev.append({"source_id": source, "locator": f"{len(idx)} rows used, first {len(shown)} cited",
                   "claim": note or f"{len(idx)} rows match"})
    for i in shown:
        ev.append({"source_id": source, "locator": f"{'feature' if geo else 'row'} {int(i) + 1}",
                   "claim": ", ".join(f"{c}={df.at[i, c]}" for c in cols)})
    return ev


def _result(route: str, answer: str, evidence: list[dict]) -> dict:
    clean = [{**e, "claim": e["claim"].replace("\x01", "").replace("\x02", "")} for e in evidence]
    return {"answer": answer, "evidence": clean, "route": f"planner:{route}"}


# ---------------------------------------------------------------- entity matching
def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def find_entity(qkey: str, cands: list[tuple[str, list[str]]]) -> tuple[str, float] | None:
    """Best (entity id, score) whose name appears in the question key, exactly or within a small edit distance.

    Windows of n-1..n+1 question words are compared with each name of n words; digits must agree (Mati 1 is
    not Mati 2). The longest matching name wins, so 'Dragodan Veri' beats 'Dragodan'.
    """
    qt = qkey.split()
    best: tuple[float, str, float] | None = None
    for eid, names in cands:
        for nk in names:
            nt = nk.split()
            if not nt:
                continue
            need = [t for t in nt if t.isdigit()]
            for size in sorted({max(1, len(nt) - 1), len(nt), len(nt) + 1}):
                for i in range(len(qt) - size + 1):
                    win = qt[i:i + size]
                    if [t for t in win if t.isdigit()] != need:
                        continue
                    text = " ".join(win)
                    r = _ratio(text, nk)
                    if text in GENERIC and r < 1.0:
                        continue   # 'stacion' must not fuzzy-match the stop 'Stadion'
                    if r >= (1.0 if len(nk) < 4 else FUZZY if len(nk) >= 8 else 0.88):
                        score = r * len(nk)
                        if best is None or score > best[0]:
                            best = (score, eid, r)
    return (best[1], best[2]) if best else None


def _named_after(raw: str, noun: str) -> str | None:
    """A capitalised name right after a noun ('stop Foobar Veri'): the user named an entity."""
    m = re.search(noun + r"(?:\s+(?:së|se|re|e|i|të|new|nove|novu|novoj|nova|novi|the|a))*\s+([A-ZÇËČŠŽĆĐА-ЯЂЈЉЊЋЏ][\w'’-]*(?:\s+(?:[A-ZÇËČŠŽĆĐА-ЯЂЈЉЊЋЏ0-9][\w'’-]*|[ei]))*)", raw)
    return m.group(1) if m else None


STOP_NOUN = r"(?:\b[Ss]tops?|[Ss]tacion\w*|[Ss]tanic\w*|[Ss]tajali\w*|станиц\w*|Станиц\w*)"
JUNCTION_NOUN = r"(?:[Jj]unction|[Ii]ntersection|[Kk]ryqëzim\w*|[Kk]ryqezim\w*|[Rr]askrsnic\w*|[Рр]аскрсниц\w*)"
ZONE_NOUN = r"(?:[Zz]ones?|[Zz]ona\w*|[Zz]onës|[Зз]он\w*)"


_SQ_WORDS = re.compile(r"\b(?:sa|cili|cila|cilat|cilet|eshte|ishte|ishin|jane|kane|ankesa|ankesave|linjen|linja|linjes|"
                       r"stacion\w*|jave\w*|kohe|per|dhe|nga|midis|brenda|gjithsej|mesatar\w*|vones\w*|popullsia|"
                       r"serbisht)\b")
_SR_WORDS = re.compile(r"\b(?:koliko|kolika|kolike|koja|koji|koje|liniju|linije|linija|liniji|stanic\w*|pritu\w*|nedelj\w*|"
                       r"vreme|prosecn\w*|ukupno|ukupna|je|su|za|izmedju|zona|raskrsnic\w*|kasnjenje|stanovnika|srpskom)\b")
_EN_WORDS = re.compile(r"\b(?:the|of|what|how|many|which|is|are|was|were|for|in|on|at|line|stop|complaints|week)\b")


def _lang(raw: str, q: str) -> str:
    """Language of the question for the answer text: sr-Cyrl, sr-Latn, sq or en."""
    if re.search(r"[Ѐ-ӿ]", raw):
        return "sr-Cyrl"
    n_en, n_sq, n_sr = len(_EN_WORDS.findall(q)), len(_SQ_WORDS.findall(q)), len(_SR_WORDS.findall(q))
    if n_en > max(n_sq, n_sr):
        return "en"
    if n_sq != n_sr:
        return "sq" if n_sq > n_sr else "sr-Latn"
    return language(raw)


class Parsed:
    """The question with the entities every intent needs."""

    def __init__(self, raw: str, D: Data):
        self.raw = " ".join(raw.split())
        self.D = D
        self.q = fold(self.raw)
        self.lang = _lang(self.raw, self.q)
        self.g = fold(gloss(self.raw))
        self.qg = self.q + " | " + self.g
        self.key = name_key(self.raw)
        years = {x[:4] for x in list(D.complaints.date) + list(D.traffic.date) + list(D.punct.week_start) if x}
        self.dates = parse_dates(self.q, int(next(iter(years))) if len(years) == 1 else None)
        self.qd = strip_dates(self.q)   # the question without its dates (hours and times are read from this)
        # a day and month in the question that no date was read from: the planner must not guess the period
        self.date_gap = has_day_month(self.q) and not self.dates
        self.lines = self._lines()

    def _lines(self) -> list[str]:
        out: list[str] = []
        pat = (r"(?<![a-z0-9])(?:linj\w*|linij\w*|line|lines|route|routes|bus|buses|autobus\w*|linja)\s*"
               r"(?:number|no\.?|nr\.?|br\.?|broj\w*|numri|numrin|#)?\s*[#:]?\s*(\d{1,3})(?![\d-])")
        for m in re.finditer(pat, self.q):
            if m[1] not in out:
                out.append(m[1])
        for m in re.finditer(r"(?<![a-z0-9])l(\d{1,2})(?![a-z0-9])", self.q):
            if m[1] not in out:
                out.append(m[1])
        return out

    def has(self, rx: str) -> bool:
        return re.search(rx, self.qg) is not None

    def say(self, en: str, sq: str, sr: str) -> str:
        return render(self.lang, en, sq, sr)

    # entities by namespace
    def stop(self) -> str | None:
        cands = [(r.stop_id, [k for k in (name_key(r.stop_name), name_key(r.stop_name_sr)) if k])
                 for r in self.D.stops.itertuples()]
        hit = find_entity(self.key, cands)
        return hit[0] if hit else None

    def junction(self) -> str | None:
        j = self.D.traffic.drop_duplicates("junction_id")
        cands = [(r.junction_id, [name_key(r.junction_name), name_key(r.junction_id)]) for r in j.itertuples()]
        hit = find_entity(self.key, cands)
        return hit[0] if hit else None

    def zone(self) -> str | None:
        ids = {z["properties"]["zone_id"] for z in self.D.zones}
        m = re.search(r"(?<![a-z0-9])z[- ]?(\d{1,3})(?![a-z0-9])", self.q)
        if m:
            return f"Z{m[1]}"
        cands = [(z["properties"]["zone_id"], [name_key(z["properties"]["name"])]) for z in self.D.zones]
        hit = find_entity(self.key, cands)
        return hit[0] if hit and hit[0] in ids else None

    def unmatched(self, noun: str) -> str | None:
        return _named_after(self.raw, noun)


def _abstain(route: str, checked: list[dict]) -> dict:
    return {"answer": ABSTAIN + ".", "evidence": checked, "route": f"planner:{route}"}


# ---------------------------------------------------------------- vocabulary (folded text: no accents, Latin)

def _sr_pritužba(n) -> str:
    """Serbian noun form after a number: 1 pritužba, 2-4 pritužbe, otherwise pritužbi (11-14 too)."""
    try:
        k = int(n)
    except (TypeError, ValueError):
        return "pritužbi"
    if k % 10 == 1 and k % 100 != 11:
        return "pritužba"
    if 2 <= k % 10 <= 4 and not 12 <= k % 100 <= 14:
        return "pritužbe"
    return "pritužbi"


def _sr_evidentirano(n) -> str:
    form = _sr_pritužba(n)
    return {"pritužba": "Evidentirana je", "pritužbe": "Evidentirane su"}.get(form, "Evidentirano je")
COMPLAINT = re.compile(r"complain|ankes|pritu|prigovor|zhalb|feedback")
ZONE = re.compile(r"(?<![a-z])zon\w*|stambe|banim|residential|popull|populac|populat|banor|stanovn|neighbou?rhood|(?<![a-z0-9])z\d+(?![a-z0-9])")
TRAFFIC = re.compile(r"kryqezim|raskrsn|junction|intersection|traffic|trafik|saobrac|automjet|vozil[ao]|vehicle|"
                     r"shpejt|brzin|speed|congest|guzv")
SCHED = re.compile(r"headway|interval|razmak|polaz|polask|depart|first bus|last bus|timetable|schedul|planifik|"
                   r"planiran|orar|niset|\bnisje|nisen|prvi autobus|autobusi i par|autobusi i fundit|"
                   r"poslednji autobus|frequen|frekuenc|trips (?:does|do|per|run|a day|each|daily)|"
                   r"udhetim\w* ka\b|serv\w+|sherben|opsluz|stajal|stops? (?:does|do)|(?:stops|stacione|stanica|stanice) "
                   r"(?:ka|ima|opsluz|has)|ndalon|zaustavl|calls? at|first (?:stop|trip)|earliest|latest|"
                   r"(?:stops?|stacion\w*|stanic\w*)\s+(?:of|on|for|e|te|za|na)\s+(?:the\s+)?(?:line|linj|linij)")
PUNCT = re.compile(r"on[- ]time|punctual|punktual|ne kohe|na vreme|tacnost|vones|kasn|(?<![a-z])delay|late\b|ontime|"
                   r"pikt\w* ne kohe|vonohet|vonuar")
SERBIAN_NAME = re.compile(r"serb|srpsk|srpski")
ALBANIAN_NAME = re.compile(r"albanian|shqip|albanski|albanskom")

def _not_in_data(P: Parsed, topic: str, why: str) -> dict:
    """The abstention for a quantity no column holds, with the columns that were checked."""
    cols = "; ".join(f"{n}: {', '.join(df.columns[:-1] if df.columns[-1] == 'synthetic' else df.columns)}"
                     for n, df in (("routes.txt", P.D.routes), ("stops.txt", P.D.stops),
                                   ("trips.txt", P.D.trips), ("stop_times.txt", P.D.times),
                                   ("punctuality.csv", P.D.punct.iloc[:, :5]),
                                   ("traffic_counts.csv", P.D.traffic.iloc[:, :8]),
                                   ("complaints.csv", P.D.complaints)))
    return _abstain("abstain_not_in_data", [{
        "source_id": "stops.txt", "locator": "columns of all data files",
        "claim": f"Checked: {why} ({topic}). Columns available: {cols}."}])


def _unsupported(P: Parsed) -> dict | None:
    """A quantity the data does not hold (fleet, vehicle age, fuel, fares, drivers, ...): abstain before any intent
    can answer with a nearby column."""
    hit = absent_quantity(P.q, bool(COMPLAINT.search(P.q)))
    return _not_in_data(P, hit[0], hit[1]) if hit else None


# ---------------------------------------------------------------- shared checks
def _need_line(P: Parsed) -> str | None:
    """Route id of the single line named in the question; abstains when it does not exist."""
    if not P.lines:
        return None
    bad = [n for n in P.lines if n not in P.D.line_ids]
    if bad:
        raise Abstain("abstain_unknown_line", [{
            "source_id": "routes.txt", "locator": f"rows 1-{len(P.D.routes)}",
            "claim": f"Checked route_short_name: lines {', '.join(P.D.lines)} exist; line {', '.join(bad)} is not "
                     f"in the data."}])
    if len(P.lines) > 1:
        raise Skip   # several lines named: every intent here answers about one line
    return P.D.line_ids[P.lines[0]]


def _line_no(rid: str) -> str:
    return rid[1:] if rid.startswith("L") else rid


def _week_for(P: Parsed) -> str | None:
    """The week_start (Monday) the question points at; abstains when no week of the data fits."""
    if not P.dates:
        return None
    weeks = sorted(P.D.punct.week_start.unique())
    d = pd.Timestamp(P.dates[0])
    if P.dates[0] in weeks:
        return P.dates[0]
    starting = P.has(r"starting|starts?|fillon|pocinje|poceti|from|nga")
    for w in weeks:
        if pd.Timestamp(w) <= d <= pd.Timestamp(w) + pd.Timedelta(days=6) and not starting:
            return w
    raise Abstain("abstain_unknown_week", [{
        "source_id": "punctuality.csv", "locator": f"rows 1-{len(P.D.punct)}",
        "claim": f"Checked week_start: the data holds {len(weeks)} weeks, {weeks[0]} to {weeks[-1]} "
                 f"(Mondays); {P.dates[0]} is not one of them."}])


LOW = r"lowest|least|worst|smallest|fewest|minimum|\bmin\b|me (?:i |e |te )?(?:ulet|vogel|keq)|najmanj|najnis|najlos|najgor|manj"
HIGH = r"highest|most|best|largest|biggest|maximum|\bmax\b|top|me (?:i |e |te )?(?:larte|madh|shume|mire)|najvis|najvec|najbolj|najvise|najbrojn"


def _pct_threshold(q: str) -> float | None:
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:%|percent|per qind|posto|procen)", q)
    return float(m[1].replace(",", ".")) if m else None


# ---------------------------------------------------------------- punctuality
def punctuality(P: Parsed) -> dict | None:
    D, p = P.D, P.D.punct
    rid = _need_line(P)
    if re.search(STOP_NOUN, P.raw) and P.stop() is not None:
        raise Abstain("abstain_punctuality_per_stop", [{
            "source_id": "punctuality.csv", "locator": f"rows 1-{len(p)}",
            "claim": "Checked punctuality.csv: on_time_share and mean_delay_min are per line and week "
                     "(week_start, route_id, trips_observed); no column gives punctuality per stop."}])
    def no_such_level(why: str) -> Abstain:
        return Abstain("abstain_punctuality_granularity", [{
            "source_id": "punctuality.csv", "locator": f"rows 1-{len(p)}",
            "claim": f"Checked punctuality.csv: values are per line and week_start (week_start, route_id, trips_observed, "
                     f"on_time_share, mean_delay_min); {why}."}])

    if P.date_gap or len(P.dates) > 1 or P.has(r"median|mediana|trend|improv|worsen|chang|increas|decreas|grow|progress|"
                                               r"ndryshim|permiresim|poboljsa|promen|pogorsa|\brast\b|"
                                               r"per (?:trip|departure)|per udhetim|po voznj|total delay|ukupno kasnj|"
                                               r"vonesa totale"):
        return None   # changes over time, medians, ranges of dates: not computed here
    if re.search(r"(?<![a-z])(?:direction|drejtim\w*|smer\w*)", P.qd) or DAYPART.search(P.qd) or WEEKDAY.search(P.qd) \
            or re.search(r"(?<![\d:.])\d{1,2}:\d{2}", P.qd):
        raise no_such_level("there is no split by hour of day, peak period, weekday or direction")
    years = {x[:4] for x in p.week_start}
    asked = set(re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", P.qd))
    if asked - years:
        raise no_such_level(f"the weeks cover {min(p.week_start)} to {max(p.week_start)}, not {', '.join(sorted(asked - years))}")
    if MONTH_RX.search(P.qd):
        raise no_such_level("a calendar month is not a unit of the data (weeks run Monday to Sunday and cross month ends)")
    if P.has(r"(?:last|first|past|previous|latest|recent|earliest|final)\s+(?:\w+\s+)?(?:weeks?|jave\w*|nedelj\w*)|"
             r"jave\w* e (?:fundit|pare)|(?:posledn|prv|zadnj|pret)\w*\s+(?:\w+\s+)?nedelj|"
             r"(?:weeks?|jave\w*|nedelj\w*)\s+(?:no\.?\s+|nr\.?\s+|br\.?\s+|number\s+)?\d{1,2}(?![\d-])|"
             r"(?<![\d-])\d{1,2}(?:st|nd|rd|th)\s+weeks?"):
        raise no_such_level("weeks are identified by their start date, not by a number or by 'first' and 'last'")
    delay_q = P.has(r"vones|kasn(?!ij)|(?<![a-z])delay|late\b(?!\s+(?:night|evening))|vonohet|vonuar") and \
        not P.has(r"on[- ]time|punctual|punktual|ne kohe|na vreme|tacnost")
    cols = ["week_start", "route_id", "trips_observed", "on_time_share", "mean_delay_min"]
    week = _week_for(P)
    if week is None:
        return _punct_over_weeks(P, rid, delay_q, wants_percent(P.q))
    wk = p[p.week_start == week]
    if rid is not None:
        row = wk[wk.route_id == rid]
        if row.empty:
            raise Abstain("abstain_unknown_line_week", [{
                "source_id": "punctuality.csv", "locator": f"rows 1-{len(p)}",
                "claim": f"Checked: no row for line {_line_no(rid)} in the week starting {week}."}])
        i = row.index[0]
        r = row.iloc[0]
        ev = _rows("punctuality.csv", p, [i], cols)
        if delay_q:
            val = float(r.delay)
            return _result("punctuality_delay", P.say(
                f"The mean delay of line {_line_no(rid)} in the week starting {week} was {_num(val)} minutes.",
                f"Vonesa mesatare e linjës {_line_no(rid)} në javën që fillon më {week} ishte {_num(val)} minuta.",
                f"Prosečno kašnjenje na liniji {_line_no(rid)} u nedelji koja počinje {week} bilo je {_num(val)} minuta."), ev)
        val = float(r.on) * 100
        return _result("punctuality_share", P.say(
            f"On line {_line_no(rid)}, {_num(val)}% of trips ran on time in the week starting {week} "
            f"({_v('on_time_share')} {r.on_time_share}).",
            f"Në linjën {_line_no(rid)}, {_num(val)}% e udhëtimeve ishin në kohë në javën që fillon më {week} "
            f"({_v('on_time_share')} {r.on_time_share}).",
            f"Na liniji {_line_no(rid)}, {_num(val)}% vožnji je bilo na vreme u nedelji koja počinje {week} "
            f"({_v('on_time_share')} {r.on_time_share})."), ev)
    # no line named: ranking or threshold over the lines of that week
    thr = _pct_threshold(P.q)
    below = P.has(r"less than|below|under|fewer|nen\b|me pak se|manje od|ispod|<")
    above = P.has(r"more than|above|over\b|exceed|mbi\b|me shume se|vise od|iznad|preko|>|at least")
    if thr is not None and (below or above) and not delay_q:
        sel = wk[wk.on < thr / 100] if below else wk[wk.on > thr / 100]
        names = sorted((_line_no(r) for r in sel.route_id), key=int)
        word = "below" if below else "above"
        ev = _rows("punctuality.csv", p, sel.index, cols,
                   note=f"week_start={week}: on_time_share {word} {thr / 100:g} (= {_num(thr)}%)")
        if not names:
            ev += _rows("punctuality.csv", p, wk.index, cols, limit=3)
            return _result("punctuality_threshold", P.say(
                f"No line was {word} {_num(thr, 0)}% on time in the week starting {week}.",
                f"Asnjë linjë nuk ishte {'nën' if below else 'mbi'} {_num(thr, 0)}% në kohë në javën që fillon më {week}.",
                f"Nijedna linija nije bila {'ispod' if below else 'iznad'} {_num(thr, 0)}% na vreme u nedelji koja počinje {week}."), ev)
        return _result("punctuality_threshold", P.say(
            f"Lines {word} {_num(thr, 0)}% on time in the week starting {week}: {'; '.join(names)}.",
            f"Linjat {'nën' if below else 'mbi'} {_num(thr, 0)}% në kohë në javën që fillon më {week}: {'; '.join(names)}.",
            f"Linije {'ispod' if below else 'iznad'} {_num(thr, 0)}% na vreme u nedelji koja počinje {week}: {'; '.join(names)}."), ev)
    direction, _ = rank_direction(P.q, good_is_high=not delay_q)
    if direction:
        # on time: the lowest share is the worst; delay: the highest is the worst (rank_direction resolves it)
        use = "delay" if delay_q else "on"
        want_low = direction == "min"
        col = wk[use]
        pick = col.min() if want_low else col.max()
        sel = wk[col == pick]
        names = sorted((_line_no(r) for r in sel.route_id), key=int)
        ev = _rows("punctuality.csv", p, sel.index, cols, note=f"week_start={week}: {'lowest' if want_low else 'highest'} "
                   f"{'mean_delay_min' if delay_q else 'on_time_share'} over {len(wk)} lines")
        ev += _route_ev(D, sel.route_id)
        val = f"{_num(pick, 1)} min" if delay_q else _share_txt(pick, wants_percent(P.q))
        lab_en = "mean delay" if delay_q else "on-time share"
        labels = "; ".join(_line_label(D, r) for r in sel.route_id)
        return _result("punctuality_extreme", P.say(
            f"Line {labels} had the {'lowest' if want_low else 'highest'} {lab_en} ({val}) in the week starting {week}.",
            f"Linja {labels} kishte {'vlerën më të ulët' if want_low else 'vlerën më të lartë'} "
            f"({'vonesa mesatare' if delay_q else 'përqindja në kohë'} {val}) në javën që fillon më {week}.",
            f"Linija {labels} imala je {'najnižu' if want_low else 'najvišu'} vrednost "
            f"({'prosečno kašnjenje' if delay_q else 'udeo na vreme'} {val}) u nedelji koja počinje {week}."), ev)
    return None


def _share_txt(v: float, pct: bool) -> str:
    """A 0-1 share: as a percent when the question asked for a percent (77.8%), else the share and its percent."""
    return f"{_num(v * 100)}%" if pct else f"{v:.3f} ({_num(v * 100)}%)"


def _line_label(D: Data, rid: str) -> str:
    """'5 (Sheshi Nëna Terezë - Hajvalia Qendra)': the line number and its full name from routes.txt."""
    r = D.routes[D.routes.route_id == rid]
    return f"{_line_no(rid)} ({_v(r.route_long_name.iloc[0])})" if len(r) else _line_no(rid)


def _route_ev(D: Data, rids) -> list[dict]:
    idx = D.routes.index[D.routes.route_id.isin(list(rids))]
    return _rows("routes.txt", D.routes, idx, ["route_id", "route_short_name", "route_long_name"], limit=4)


def _ranked(series: pd.Series, direction: str, n: int = 1) -> list[tuple]:
    """(key, value) pairs: the best n groups, or all groups tied for the extreme when n is 1."""
    s = series.dropna().sort_values(ascending=direction == "min", kind="stable")
    if s.empty:
        return []
    if n <= 1:
        return [(k, v) for k, v in s.items() if abs(v - s.iloc[0]) < 1e-9]
    return list(s.head(n).items())


def _punct_over_weeks(P: Parsed, rid: str | None, delay_q: bool, pct: bool) -> dict | None:
    """Punctuality questions that name no week: group by line (or by week of one line), then argmax / argmin or a
    mean over the weeks. A bare 'on-time share of line 2' with no aggregation or ranking word is left alone."""
    D, p = P.D, P.D.punct
    col = "delay" if delay_q else "on"
    direction, _ = rank_direction(P.q, good_is_high=not delay_q)
    agg = agg_of(P.q)
    each = P.has(r"per line|for each line|each line|every line|by line|cdo linj|secil\w* linj|svaku liniju|po linij|"
                 r"za svaku linij|per cdo linj")
    overall = P.has(r"all weeks|every week|across|overall|whole period|entire period|all the weeks|te gjitha javet|"
                    r"sve nedelje|svih nedelja|over time|ne total|in total|during the period|gjate periudhes|"
                    r"tokom perioda|u celom periodu")
    if direction is None and agg is None and not each and not overall:
        return None
    cols = ["week_start", "route_id", "trips_observed", "on_time_share", "mean_delay_min"]
    lab = {"en": "mean delay" if delay_q else "on-time share",
           "sq": "vonesa mesatare" if delay_q else "përqindja në kohë",
           "sr": "prosečno kašnjenje" if delay_q else "udeo vožnji na vreme"}
    nweeks = p.week_start.nunique()

    def show(v: float, mean: bool = True) -> str:
        return f"{v:.2f} min" if delay_q else _share_txt(v, pct)

    if rid is not None:
        sub = p[p.route_id == rid]
        if sub.empty:
            return None
        lbl = _line_label(D, rid)
        if direction and (P.has(WEEK_NOUN) or agg is None):
            ranked = _ranked(sub.set_index("week_start")[col], direction)
            weeks = [w for w, _v_ in ranked]
            idx = sub.index[sub.week_start.isin(weeks)]
            ev = _rows("punctuality.csv", p, idx, cols, note=f"line {_line_no(rid)}: {'lowest' if direction == 'min' else 'highest'} "
                       f"{'mean_delay_min' if delay_q else 'on_time_share'} over {len(sub)} weeks") + _route_ev(D, [rid])
            lo = direction == "min"
            wk_txt = ", ".join(weeks)
            return _result("punctuality_week_extreme", P.say(
                f"The week of line {lbl} with the {'lowest' if lo else 'highest'} {lab['en']} was the week starting "
                f"{wk_txt}: {show(ranked[0][1])}.",
                f"Java e linjës {lbl} me {'vlerën më të ulët' if lo else 'vlerën më të lartë'} ({lab['sq']}) ishte java që "
                f"fillon më {wk_txt}: {show(ranked[0][1])}.",
                f"Nedelja linije {lbl} sa {'najnižom' if lo else 'najvišom'} vrednošću ({lab['sr']}) bila je nedelja koja "
                f"počinje {wk_txt}: {show(ranked[0][1])}."), ev)
        val = float(sub[col].mean())
        ev = _rows("punctuality.csv", p, sub.index, cols, note=f"mean of {'mean_delay_min' if delay_q else 'on_time_share'} "
                   f"over {len(sub)} weeks for line {_line_no(rid)} = {val:.4f}") + _route_ev(D, [rid])
        return _result("punctuality_line_mean", P.say(
            f"The average {lab['en']} of line {lbl} over {len(sub)} weeks is {show(val)}.",
            f"{lab['sq'].capitalize()} mesatare e linjës {lbl} gjatë {len(sub)} javëve është {show(val)}.",
            f"Prosečna vrednost ({lab['sr']}) linije {lbl} tokom {len(sub)} nedelja je {show(val)}."), ev)
    # no line named
    which_week = P.has(r"(?:which|what|cil\w+|koj\w+)\s+(?:\w+\s+)?" + WEEK_NOUN)
    if direction and P.has(WEEK_NOUN) and (which_week or not P.has(LINE_NOUN)):
        series = p.groupby("week_start")[col].mean()
        ranked = _ranked(series, direction, top_n(P.q))
        idx = p.index[p.week_start.isin([w for w, _v_ in ranked])]
        lo = direction == "min"
        ev = _rows("punctuality.csv", p, idx, cols, note=f"mean over lines per week_start: {'lowest' if lo else 'highest'} "
                   f"{'mean_delay_min' if delay_q else 'on_time_share'}")
        txt = "; ".join(f"{w}: {show(v)}" for w, v in ranked)
        return _result("punctuality_week_group", P.say(
            f"Across all lines, the week with the {'lowest' if lo else 'highest'} average {lab['en']} starts {txt}.",
            f"Në të gjitha linjat, java me {'vlerën më të ulët' if lo else 'vlerën më të lartë'} mesatare ({lab['sq']}) fillon {txt}.",
            f"Na svim linijama, nedelja sa {'najnižom' if lo else 'najvišom'} prosečnom vrednošću ({lab['sr']}) počinje {txt}."), ev)
    series = p.groupby("route_id")[col].mean()
    if direction:
        n = top_n(P.q)
        ranked = _ranked(series, direction, n)
        lo = direction == "min"
        idx = p.index[p.route_id.isin([r for r, _v_ in ranked])]
        ev = _rows("punctuality.csv", p, idx, cols, note=f"mean of {'mean_delay_min' if delay_q else 'on_time_share'} per route_id "
                   f"over {nweeks} weeks: {'lowest' if lo else 'highest'} first = {ranked[0][0]} ({ranked[0][1]:.4f})")
        ev += _route_ev(D, [r for r, _v_ in ranked])
        one = len(ranked) == 1
        txt = f"{_line_label(D, ranked[0][0])}: {show(ranked[0][1])}" if one else \
            "; ".join(f"{_line_label(D, r)}: {show(v)}" for r, v in ranked)
        return _result("punctuality_line_extreme", P.say(
            f"{'Line' if one else 'Lines'} with the {'lowest' if lo else 'highest'} average {lab['en']} over {nweeks} weeks "
            f"{'is' if one else 'are'} {txt}.",
            f"{'Linja' if one else 'Linjat'} me {'vlerën më të ulët' if lo else 'vlerën më të lartë'} mesatare "
            f"({lab['sq']}) gjatë {nweeks} javëve {'është' if one else 'janë'}: {txt}.",
            f"{'Linija' if one else 'Linije'} sa {'najnižom' if lo else 'najvišom'} prosečnom vrednošću "
            f"({lab['sr']}) tokom {nweeks} nedelja {'je' if one else 'su'}: {txt}."), ev)
    if each:
        ev = _rows("punctuality.csv", p, p.index, cols, note=f"mean per route_id over {nweeks} weeks", limit=0)
        order = sorted(series.index, key=lambda r: int(_line_no(r)))
        txt = "; ".join(f"{_line_no(r)}: {show(series[r])}" for r in order)
        return _result("punctuality_per_line", P.say(
            f"Average {lab['en']} per line over {nweeks} weeks: {txt}.",
            f"{lab['sq'].capitalize()} mesatare për linjë gjatë {nweeks} javëve: {txt}.",
            f"Prosečna vrednost ({lab['sr']}) po liniji tokom {nweeks} nedelja: {txt}."), ev)
    val = float(p[col].mean())
    ev = _rows("punctuality.csv", p, p.index, cols, note=f"mean of {'mean_delay_min' if delay_q else 'on_time_share'} over "
               f"{len(p)} line-week rows = {val:.4f}", limit=0)
    return _result("punctuality_overall_mean", P.say(
        f"The average {lab['en']} over all lines and {nweeks} weeks is {show(val)}.",
        f"{lab['sq'].capitalize()} mesatare për të gjitha linjat dhe {nweeks} javët është {show(val)}.",
        f"Prosečna vrednost ({lab['sr']}) za sve linije i {nweeks} nedelja je {show(val)}."), ev)


# ---------------------------------------------------------------- complaints
_TOPIC_STOP = re.compile(r"^(?:the|a|an|of|and|or|all|any|our|their|its|bus\w*|service\w*|transport\w*|public|city|"
                         r"pristina|prishtina|kosovo|complaint\w*|line\w*|route\w*|stop\w*|station\w*|passenger\w*|"
                         r"autobus\w*|sherbim\w*|publik\w*|linj\w*|stacion\w*|ankes\w*|qytet\w*|usluz\w*|prevoz\w*|"
                         r"javn\w*|linij\w*|stanic\w*|pritu\w*|prigovor\w*|grad\w*|e|te|i|se|per|me)$")
_TOPIC = re.compile(r"(?:about|regarding|concerning|related to|relating to|mentioning|mentions?|complain\w* of|rreth|"
                    r"lidhur me|ne lidhje me|u vezi sa|u vezi|zbog|povodom|(?<![a-z])o)\s+(?:the\s+|a\s+|an\s+)?"
                    r"([a-z][a-z' -]{2,50}?)(?=\s+(?:on|in|at|during|between|from|by|for|since|before|after|that|which|"
                    r"were|was|are|is|ne|te|per|nga|gjate|na|u|za|od|do|tokom)\b|[?.,;]|$)")


def _topic_tokens(q: str) -> list[str]:
    """Content words after 'about / regarding / rreth / zbog ...' that name no line, stop, category or language."""
    m = _TOPIC.search(q)
    if not m:
        return []
    return [t for t in re.findall(r"[a-z]{4,}", m[1]) if not _TOPIC_STOP.match(t)]


def _stems(tokens: list[str]) -> list[str]:
    return [t[:max(4, len(t) - 2)] for t in tokens]


def complaints(P: Parsed) -> dict | None:
    D, c = P.D, P.D.complaints
    share_q = wants_share(P.q)
    if not share_q and P.has(r"per day|per week|per month|per line|average|mean\b|median|mesatar|prosec|prosj|trend|"
                             r"increase|compare|(?<![a-z])differ(?:ence|ences|s)?(?![a-z])|ndryshim\b|razlik"):
        return None
    rid = _need_line(P)
    stop = P.stop()
    if stop is None:
        nm = P.unmatched(STOP_NOUN)
        if nm:
            raise Abstain("abstain_unknown_stop", [{
                "source_id": "stops.txt", "locator": f"rows 1-{len(D.stops)}",
                "claim": f"Checked stop_name and stop_name_sr: no stop is called '{nm}'."}])
    have_cats = [x for x in c.category.unique() if x and x != "category"]
    cat_pos = categories_in(P.q, have_cats)
    cats = sorted(cat_pos)
    mask = pd.Series(True, index=c.index)
    desc: list[tuple[str, str, str]] = []   # (en, sq, sr) filter descriptions
    fams: dict[str, tuple[pd.Series, tuple[str, str, str], int]] = {}   # filter family -> (mask, description, position)

    def add(name: str, m: pd.Series, d: tuple[str, str, str], pos: int = 0) -> None:
        nonlocal mask
        mask &= m
        desc.append(d)
        fams[name] = (m, d, pos)

    if rid:
        pm = re.search(r"(?<![a-z0-9])(?:linj\w*|linij\w*|lines?|routes?|l\d)", P.q)
        add("line", c.line_id == rid, (f"line {_line_no(rid)}", f"linjën {_line_no(rid)}", f"liniju {_line_no(rid)}"),
            pm.start() if pm else 0)
    if stop:
        nm = D.stops.set_index("stop_id").stop_name[stop]
        pm = re.search(STOP_NOUN, P.raw)
        add("stop", c.stop_id == stop, (f"stop {_v(nm)}", f"stacionin {_v(nm)}", f"stanicu {_v(nm)}"), pm.start() if pm else 0)
    if cats:
        cv = _v("/".join(cats))
        add("category", c.category.isin(cats), (f"category {cv}", f"kategorinë {cv}", f"kategoriju {cv}"),
            min(cat_pos.values()))
    lang_ctx = P.has(r"gjuh|jezik|language|shkruar|napisan|written|(?<![a-z])kod|code|oznak")
    have_langs = sorted(x for x in c.language.unique() if x)
    codes = re.findall(r"(?<![a-z-])(sr-latn|sr-cyrl|sq|en)(?![a-z-])", P.q) if lang_ctx else []
    codes = [{"sr-latn": "sr-Latn", "sr-cyrl": "sr-Cyrl"}.get(x, x) for x in codes]
    named = languages_in(P.q, have_langs) if not codes else []
    if not codes and not named and FOREIGN_LANG.search(P.q):
        raise Abstain("abstain_unknown_language", [{
            "source_id": "complaints.csv", "locator": f"rows 1-{len(c)}",
            "claim": f"Checked language: complaints are written in {', '.join(have_langs)} only."}])
    codes = codes or named
    if codes:
        lv = _v("/".join(codes))
        pm = re.search(r"albanian|shqip|albanski|serb|srpsk|english|anglisht|engles|cyril|cirilic|kirilic|latin|"
                       r"(?<![a-z-])(?:sr-latn|sr-cyrl|sq|en)(?![a-z-])", P.q)
        add("language", c.language.isin(codes), (f"language code {lv}", f"gjuhën me kod {lv}", f"jezik sa oznakom {lv}"),
            pm.start() if pm else 0)
    # dates
    dmin, dmax = c.date.min(), c.date.max()
    lo = hi = None
    if len(P.dates) >= 2:
        lo, hi = min(P.dates[:2]), max(P.dates[:2])
    elif len(P.dates) == 1:
        d = P.dates[0]
        if P.has(r"since|from|after|nga\b|od\b|pas\b|posle|pocev"):
            lo = d
        elif P.has(r"until|before|by\b|deri|do\b|pre\b|para"):
            hi = d
        else:
            lo = hi = d
    else:
        m = MONTH_RX.search(P.q)
        if m:
            month = next(n for n, _ in MONTHS if m.group(f"m{n}"))
            ym = sorted({d[:7] for d in c.date if int(d[5:7]) == month})
            if not ym:
                raise Abstain("abstain_unknown_period", [{
                    "source_id": "complaints.csv", "locator": f"rows 1-{len(c)}",
                    "claim": f"Checked date: complaints cover {dmin} to {dmax}; no complaint falls in month {month}."}])
            lo = ym[0] + "-01"
            hi = (pd.Timestamp(lo) + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
    if lo or hi:
        if (hi and hi < dmin) or (lo and lo > dmax):
            raise Abstain("abstain_unknown_period", [{
                "source_id": "complaints.csv", "locator": f"rows 1-{len(c)}",
                "claim": f"Checked date: complaints cover {dmin} to {dmax}; the period asked "
                         f"({lo or '...'} to {hi or '...'}) lies outside it."}])
        dm = pd.Series(True, index=c.index)
        if lo:
            dm &= c.date >= lo
        if hi:
            dm &= c.date <= hi
        a, b = lo or "...", hi or "..."
        add("dates", dm, (f"dates {a} to {b}", f"datat {a} deri {b}", f"datume {a} do {b}"))
    if not cats:
        # fares, fuel, fleet ...: a complaint may be about it only if some complaint text says so
        hit = absent_quantity(P.q, False)
        if hit:
            words = [w for w in re.findall(r"[a-z]{4,}", hit[2]) if not _TOPIC_STOP.match(w)]
            folded_all = c.text.map(fold)
            if not any(folded_all.str.contains(re.escape(w[:max(4, len(w) - 2)])).any() for w in words):
                return _not_in_data(P, hit[0], f"{hit[1]}, and none of the {len(c)} complaint texts mentions "
                                                f"'{' '.join(words) or hit[2]}'")
    # a topic that is neither a category nor a line, stop, language or period: it must occur in the complaint texts
    topic = _topic_tokens(P.q) if not (rid or stop or cats or codes or lo or hi) else []
    if topic:
        folded = c.text.map(fold)
        tm = pd.Series(True, index=c.index)
        for st in _stems(topic):
            tm &= folded.str.contains(re.escape(st), regex=True)
        if not tm.any():
            raise Abstain("abstain_unknown_topic", [{
                "source_id": "complaints.csv", "locator": f"rows 1-{len(c)}",
                "claim": f"Checked category (one of {', '.join(sorted(have_cats))}) and the text of every complaint: "
                         f"none is about '{' '.join(topic)}'."}])
        tv = _v(" ".join(topic))
        add("topic", tm, (f'text mentioning "{tv}"', f'tekstin që përmend "{tv}"', f'tekst koji pominje "{tv}"'))
    if not fams.get("stop") and P.has(r"(?:with|has|have|mention\w*|name\w*|that|which|ka|kane|ima|imaju|pominj\w*|permend\w*)\s+"
                                      r"(?:a |an |the |any )?(?:stop|stacion|stanic)") and not stop:
        add("has_stop", c.stop_id != "", ("a stop recorded", "një stacion të regjistruar", "upisanu stanicu"))
    cols = ["complaint_id", "date", "line_id", "stop_id", "category", "language"]
    direction, _imp = rank_direction(P.q, good_is_high=False)   # worst / most: the largest count
    # the share of complaints with a property: percent of the complaints in the selected population
    if share_q:
        prop = None
        if "category" in fams and "language" in fams:
            prop = max(("category", "language"), key=lambda k: fams[k][2])
        else:
            for k in ("category", "language", "topic", "has_stop", "line", "stop", "dates"):
                if k in fams:
                    prop = k
                    break
        if prop is None:
            return None
        pop = pd.Series(True, index=c.index)
        for k, (m, _d, _p) in fams.items():
            if k != prop:
                pop &= m
        hit = pop & fams[prop][0]
        N, k_ = int(pop.sum()), int(hit.sum())
        pdesc = [d for k, (_m, d, _p) in fams.items() if k != prop]
        if N == 0:
            raise Abstain("abstain_empty_population", [{
                "source_id": "complaints.csv", "locator": f"rows 1-{len(c)}",
                "claim": "Checked complaints.csv: no complaint matches the selection the share is taken from."}])
        x = 100.0 * k_ / N
        pe = " among the complaints for " + ", ".join(d[0] for d in pdesc) if pdesc else " among all complaints"
        ps = " ndër ankesat për " + ", ".join(d[1] for d in pdesc) if pdesc else " ndër të gjitha ankesat"
        pr = " među pritužbama za " + ", ".join(d[2] for d in pdesc) if pdesc else " među svim pritužbama"
        d = fams[prop][1]
        ev = _rows("complaints.csv", c, c.index[hit], cols,
                   note=f"{k_} of {N} complaints match {d[0]}{pe}; share = {k_}/{N} = {x:.2f}%")
        return _result("complaints_share", P.say(
            f"{_num(x)}% of complaints have {d[0]}{pe} ({k_} of {N}).",
            f"{_num(x)}% e ankesave kanë {d[1]}{ps} ({k_} nga {N}).",
            f"{_num(x)}% pritužbi ima {d[2]}{pr} ({k_} od {N})."), ev)
    # which categories / languages occur (for a line, a stop, a period)
    list_dim = None
    for name, rx, col in (("category", r"categor|kategori|(?<![a-z])(?:types?|kinds?)(?![a-z])|lloj\w*|vrst\w*", "category"),
                          ("language", r"(?<![a-z])languages?(?![a-z])|gjuh\w*|jezi\w*", "language")):
        if name not in fams and re.search(rx, P.q):
            list_dim = (name, col)
            break
    if list_dim and direction is None and P.has(r"which|what|list|distinct|different|unique|kinds?|types?|appear|"
                                               r"named|cil\w+|koj\w+|sa\b|koliko|kolik\w*|lloj\w*|vrst\w*|razlic\w*|"
                                               r"ndryshm\w*"):
        name, col = list_dim
        sub = c[mask & (c[col] != "")]
        counts = sub[col].value_counts()
        items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        txt = _v("; ".join(f"{k} ({v})" for k, v in items)) if items else "-"
        where_en = (" for " + ", ".join(d[0] for d in desc)) if desc else ""
        where_sq = (" për " + ", ".join(d[1] for d in desc)) if desc else ""
        where_sr = (" za " + ", ".join(d[2] for d in desc)) if desc else ""
        ev = _rows("complaints.csv", c, sub.index, cols, note=f"distinct {col}{where_en or ' (no filter)'}: {len(items)} "
                   f"values over {len(sub)} complaints")
        lab = {"category": ("categories", "kategori", "Kategorije"), "language": ("languages", "gjuhë", "Jezici")}[name]
        return _result(f"complaints_distinct_{name}", P.say(
            f"The complaints{where_en} fall into {len(items)} distinct {lab[0]}: {txt} (number of complaints in brackets).",
            f"Ankesat{where_sq} kanë {len(items)} {lab[1]} të ndryshme: {txt} (numri i ankesave në kllapa).",
            f"{lab[2]} u pritužbama{where_sr} (ukupno {len(items)}): {txt} (broj pritužbi u zagradi)."), ev)
    # which line / stop / category has the most (or fewest) complaints
    extreme_hi = direction == "max"
    extreme_lo = direction == "min"
    dims = [("stop", r"stacion|stanic|stajal|(?<![a-z])stops?(?![a-z])", "stop_id"),
            ("line", r"linj\w*(?!\s*\d)|linij\w*(?!\s*\d)|(?<![a-z])lines?(?![a-z]|\s*\d)", "line_id"),
            ("category", r"kategori|categor", "category"), ("language", r"gjuh|jezik|language", "language")]
    pos = []
    for name, rx, col in dims:
        m = re.search(rx, P.q)
        if m and not (name == "line" and rid and not re.search(r"(?<![a-z])which line|cila linj|koja linij|najvise.*linij", P.q)):
            pos.append((m.start(), name, col))
    count_q = P.has(r"how many|number of|\bcount\b|\btotal\b") and not re.search(r"which|cil[ai]|koj[aie]", P.q[:12])
    if (extreme_hi or extreme_lo) and pos and not P.has(r"how many") and not (count_q and not P.has(r"which|cil|koj|what")):
        pos.sort()
        _, dim, col = pos[0]
        sub = c[mask & (c[col] != "")]
        counts = sub[col].value_counts()
        if counts.empty:
            return None
        target = counts.max() if extreme_hi else counts.min()
        winners = sorted(counts[counts == target].index)
        if dim == "stop":
            names = [D.stops.set_index("stop_id").stop_name[w] for w in winners]
        elif dim == "line":
            names = [_line_no(w) for w in winners]
        else:
            names = winners
        idx = sub[sub[col].isin(winners)].index
        ev = _rows("complaints.csv", c, idx, cols, note=f"{col} {'most' if extreme_hi else 'fewest'} complaints: "
                   f"{', '.join(winners)} with {target} each (counted over {len(sub)} complaints with a {col})")
        if dim == "stop":
            ev += _rows("stops.txt", D.stops, D.stops[D.stops.stop_id.isin(winners)].index,
                        ["stop_id", "stop_name", "stop_name_sr"])
        lab = {"stop": ("stop", "stacioni", "stanica"), "line": ("line", "linja", "linija"),
               "category": ("category", "kategoria", "kategorija"), "language": ("language", "gjuha", "jezik")}[dim]
        if dim == "line":
            names = [f"{n}" for n in names]
        joined = _v("; ".join(names)) if dim != "line" else "; ".join(names)
        return _result(f"complaints_top_{dim}", P.say(
            f"The {lab[0]} with the {'most' if extreme_hi else 'fewest'} complaints is {'line ' if dim == 'line' else ''}{joined} ({target} complaints).",
            f"{lab[1].capitalize()} me {'më shumë' if extreme_hi else 'më pak'} ankesa është {'linja ' if dim == 'line' else ''}{joined} ({target} ankesa).",
            f"{lab[2].capitalize()} sa {'najviše' if extreme_hi else 'najmanje'} pritužbi je {'linija ' if dim == 'line' else ''}{joined} ({target} {_sr_pritužba(target)})."), ev)
    if not count_q and not P.has(r"how many|number of|\bcount\b|\btotal\b"):
        return None
    sel = c[mask]
    n = len(sel)
    where_en = (" for " + ", ".join(d[0] for d in desc)) if desc else ""
    where_sq = (" për " + ", ".join(d[1] for d in desc)) if desc else ""
    where_sr = (" za " + ", ".join(d[2] for d in desc)) if desc else ""
    ev = _rows("complaints.csv", c, sel.index, cols,
               note=f"count of complaints{where_en or ' (no filter)'}: {n} rows")
    if stop:
        ev += _rows("stops.txt", D.stops, D.stops[D.stops.stop_id == stop].index, ["stop_id", "stop_name", "stop_name_sr"])
    return _result("complaints_count", P.say(
        f"{n} complaints were recorded{where_en}.", f"U regjistruan {n} ankesa{where_sq}.",
        f"{_sr_evidentirano(n)} {n} {_sr_pritužba(n)}{where_sr}."), ev)


# ---------------------------------------------------------------- traffic
_SPEED_WORD = r"shpejt|brzin|speed|km/h|kmh"
_VEH_WORD = r"automjet|vozil[ao]|vehicle|makina"
_MEAS = {("veh", "mean"): ("mean vehicle count", "numri mesatar i automjeteve", "prosečan broj vozila"),
         ("veh", "sum"): ("total vehicle count", "numri total i automjeteve", "ukupan broj vozila"),
         ("speed", "mean"): ("mean speed", "shpejtësia mesatare", "prosečna brzina")}


def traffic(P: Parsed) -> dict | None:
    D = P.D
    t = D.traffic.assign(hour_i=D.traffic.hour.astype(int))
    q = P.q
    if P.lines or re.search(LINE_NOUN, q):
        raise Abstain("abstain_traffic_per_line", [{
            "source_id": "traffic_counts.csv", "locator": f"rows 1-{len(t)}",
            "claim": "Checked traffic_counts.csv: counts and speeds are per junction, date and hour (junction_id, "
                     "junction_name, date, hour, vehicles, avg_speed_kmh); no column links traffic to a bus line."}])
    if re.search(r"(?<![a-z])(?:buses|busses|autobus(?:e|et|eve|a|i)?)(?![a-z])", q) and P.stop() is None:
        raise Abstain("abstain_traffic_buses", [{
            "source_id": "traffic_counts.csv", "locator": f"rows 1-{len(t)}",
            "claim": "Checked traffic_counts.csv: vehicles and avg_speed_kmh describe all traffic at a junction and hour, "
                     "with no split into buses or other vehicle types."}])
    jid = P.junction()
    if jid is None:
        nm = P.unmatched(JUNCTION_NOUN)
        if nm:
            raise Abstain("abstain_unknown_junction", [{
                "source_id": "traffic_counts.csv", "locator": f"rows 1-{len(t)}",
                "claim": f"Checked junction_name: no junction is called '{nm}'; the data has "
                         f"{', '.join(sorted(t.junction_name.unique()))}."}])
    direction, implied = rank_direction(q, good_is_high=True)
    if direction is None and P.has(HIGH):
        direction = "max"
    elif direction is None and P.has(LOW):
        direction = "min"
    # the measure: the one named first; a superlative such as slowest / busiest names it too
    speed_m, veh_m = re.search(_SPEED_WORD, q), re.search(_VEH_WORD, q)
    if speed_m and veh_m:
        measure = "speed" if speed_m.start() < veh_m.start() else "veh"
    elif speed_m or implied == "speed":
        measure = "speed"
    elif veh_m or implied == "count":
        measure = "veh"
    elif direction and re.search(r"trafik|traffic|saobrac", q) and rank_direction(q)[0] and \
            P.has(r"worst|best|me te keq|me te mir|najlos|najbolj"):
        measure = "speed"   # 'worst traffic' is the slowest traffic
        direction = "min" if rank_direction(q)[0] == "min" else "max"
    else:
        measure = "veh"
    hours = hour_range(q)
    if hours is None:
        for rx in (r"(?<![\d:-])(\d{1,2}):00\b", r"(?<![\d-])(\d{1,2})\s*(?:h\b|hrs?\b|hours?\b|o'?clock|cas\w*|sat\w*|ore\b)",
                   r"\bhours?\s*(\d{1,2})\b", r"\bor[ae]n?\s*(\d{1,2})\b", r"\bsat\s*(\d{1,2})\b", r"\bu\s+(\d{1,2})\s"):
            m = re.search(rx, q)
            if m and 0 <= int(m[1]) <= 23:
                hours = (int(m[1]), int(m[1]))
                break
    dates = sorted(set(t.date))
    date_lo = date_hi = None
    if P.dates:
        sel_dates = sorted(P.dates[:2])
        for d_ in sel_dates:
            if d_ < dates[0] or d_ > dates[-1] or (len(sel_dates) == 1 and d_ not in dates):
                raise Abstain("abstain_unknown_date", [{
                    "source_id": "traffic_counts.csv", "locator": f"rows 1-{len(t)}",
                    "claim": f"Checked date: traffic counts cover {dates[0]} to {dates[-1]}; {d_} is outside them."}])
        date_lo, date_hi = sel_dates[0], sel_dates[-1]
    date = date_lo if date_lo == date_hi else None
    # group-by questions: the hour / junction / day with the highest or lowest value
    sup = r"(?:busiest|quietest|slowest|fastest|heaviest|peak|worst|best|highest|lowest|most|least|top|najprometnij\w*|" \
          r"najmirnij\w*|najbrz\w*|najspor\w*|najgor\w*|najbolj\w*|najvis\w*|najnis\w*|najvise|najmanje)"
    after = r"(?:with|has|had|have|is|was|are|me|ka|kishte|sa|ima|imala|ima|najvise|najmanje|more|most|least)"

    def group_of(noun: str) -> bool:
        return bool(re.search(rf"(?:{WHICH_ANY}|at what|in what)\s+(?:\w+\s+){{0,2}}(?:{noun})|"
                              rf"{sup}\s+(?:\w+\s+)?(?:{noun})|(?:{noun})\s+{after}\b", q))

    group = None
    if direction:
        hour_g = (hours is None or hours[0] != hours[1]) and (group_of(HOUR_NOUN) or re.search(r"what time|which time|kur\b|u koje vreme|time of day", q))
        junc_g = jid is None and group_of(JUNCTION_WORD)
        day_g = date_lo is None and group_of(DAY_NOUN)
        if hour_g and junc_g:   # both nouns: the one asked for ('which junction ... at 8' has an hour, so no clash)
            hour_g = bool(jid) or re.search(HOUR_NOUN, q).start() < re.search(JUNCTION_WORD, q).start()
            junc_g = not hour_g
        group = "hour" if hour_g else "junction" if junc_g else "date" if day_g else None
    explicit = P.has(r"average|mean|mesatar|prosec|prosj|total|gjithsej|ukupn|\bsum\b|zbir|how many|number of|"
                     + HIGH + "|" + LOW) or agg_of(q) or direction
    if not explicit and date is None and hours is None:
        return None   # no question about a number: leave it to the cityqa engine
    a = agg_of(q)
    all_words = P.has(r"all junctions|every junction|each junction|any junction|all intersections|te gjitha kryqezim|"
                      r"cilindo kryqezim|svim raskrsnic|sve raskrsnic|bilo koj\w+ raskrsnic|\bacross\b|overall|ne total")
    which_j = group == "junction" or P.has(r"which (?:junction|intersection)|cili kryqezim|koja raskrsnic|koje raskrsnic|cili\b.*kryqezim")
    if jid is None and not all_words and not which_j and group is None and P.has(r"junction|intersection|kryqezim|raskrsn"):
        return None   # a junction is named but it is not one in the data: do not guess "all junctions"
    if jid is None and not all_words and not which_j and group is None and not P.has(
            HIGH + "|" + LOW + "|average|mean|mesatar|prosec|total|gjithsej|ukupn") and not agg_of(q) and not direction:
        return None
    mask = pd.Series(True, index=t.index)
    names = dict(zip(t.junction_id, t.junction_name))
    if jid:
        mask &= t.junction_id == jid
    if date_lo:
        mask &= (t.date >= date_lo) & (t.date <= date_hi)
    if hours is not None:
        mask &= t.hour_i.between(hours[0], hours[1])
    sub = t[mask]
    if sub.empty:
        return None
    cols = ["junction_id", "junction_name", "date", "hour", "vehicles", "avg_speed_kmh"]
    jname = _v(names[jid]) if jid else None
    if hours is None:
        h_en = h_sq = h_sr = None
    elif hours[0] == hours[1]:
        h_en, h_sq, h_sr = f"at hour {hours[0]}", f"në orën {hours[0]}", f"u {hours[0]} časova"
    else:
        h_en, h_sq, h_sr = (f"between hours {hours[0]} and {hours[1]}", f"nga ora {hours[0]} deri {hours[1]}",
                            f"od {hours[0]} do {hours[1]} časova")
    d_en = d_sq = d_sr = None
    if date:
        d_en, d_sq, d_sr = f"on {date}", f"më {date}", f"dana {date}"
    elif date_lo:
        d_en, d_sq, d_sr = (f"from {date_lo} to {date_hi}", f"nga {date_lo} deri {date_hi}", f"od {date_lo} do {date_hi}")
    what = {
        "en": ", ".join(x for x in [jname or "all junctions", d_en, h_en] if x),
        "sq": ", ".join(x for x in [jname or "të gjitha kryqëzimet", d_sq, h_sq] if x),
        "sr": ", ".join(x for x in [jname or "sve raskrsnice", d_sr, h_sr] if x)}
    plain = what["en"].replace("\x01", "").replace("\x02", "")
    unit = {"en": "km/h", "sq": "km/h", "sr": "km/h"} if measure == "speed" else \
        {"en": "vehicles", "sq": "automjete", "sr": "vozila"}
    if group:
        key = {"hour": "hour_i", "junction": "junction_id", "date": "date"}[group]
        agg_g = (a if a in ("mean", "sum") else ("mean" if group == "hour" else "sum")) if measure == "veh" else "mean"
        g = sub.groupby(key)[measure].agg(agg_g)
        ranked = _ranked(g, direction, top_n(q))
        hi_ = direction == "max"
        meas = _MEAS[(measure, agg_g)]
        picks = [k for k, _v_ in ranked]
        rows = sub[sub[key].isin(picks)]

        def lab(k, lang):
            if group == "hour":
                return {"en": f"hour {k}", "sq": f"ora {k}", "sr": f"{k} časova"}[lang]
            return names[k] if group == "junction" else k

        def fmt(v):
            return (_num(v, 1) if (measure == "speed" or agg_g == "mean") else str(int(round(v))))

        ev = _rows("traffic_counts.csv", t, rows.index, cols, note=f"{'highest' if hi_ else 'lowest'} "
                   f"{meas[0]} by {group} ({plain}): " + "; ".join(f"{lab(k, 'en')} = {_num(v, 1)}" for k, v in ranked))
        tail = {"en": "", "sq": "", "sr": ""}
        if group == "hour" and measure == "veh" and agg_g == "mean":
            tot, nd = int(sub[sub.hour_i == picks[0]].veh.sum()), sub.date.nunique()
            tail = {"en": f" (total over {nd} days: {tot})", "sq": f" (totali gjatë {nd} ditëve: {tot})",
                    "sr": f" (ukupno tokom {nd} dana: {tot})"}
        val = "; ".join(f"{_v(lab(k, 'en'))}: {fmt(v)} {unit['en']}" for k, v in ranked)
        val_sq = "; ".join(f"{_v(lab(k, 'sq'))}: {fmt(v)} {unit['sq']}" for k, v in ranked)
        val_sr = "; ".join((f"{k} časova" if group == "hour" else _v(lab(k, 'sr'))) + f": {fmt(v)} {unit['sr']}"
                           for k, v in ranked)
        return _result("traffic_extreme", P.say(
            f"The {'highest' if hi_ else 'lowest'} {meas[0]} ({what['en']}) is at {val}{tail['en']}.",
            f"Vlera më {'e lartë' if hi_ else 'e ulët'} e {meas[1]} ({what['sq']}) është te {val_sq}{tail['sq']}.",
            f"{'Najviša' if hi_ else 'Najniža'} vrednost: {meas[2]} ({what['sr']}) je kod {val_sr}{tail['sr']}."), ev)
    if a == "mean":
        agg = "mean"
    elif a == "sum" and not direction:
        agg = "sum"
    elif direction == "max":
        agg = "max"
    elif direction == "min":
        agg = "min"
    else:
        agg = "mean" if measure == "speed" else "sum"
    fn = {"mean": sub[measure].mean, "max": sub[measure].max, "min": sub[measure].min, "sum": sub[measure].sum}[agg]
    val = float(fn())
    if agg in ("max", "min"):
        idx = [sub[measure].idxmax() if agg == "max" else sub[measure].idxmin()]
    else:
        idx = list(sub.index)
    shown = _num(val, 1) if (measure == "speed" or agg == "mean") else str(int(round(val)))
    label = {"en": {"mean": "mean", "max": "highest", "min": "lowest", "sum": "total"}[agg],
             "sq": {"mean": "mesatare", "max": "maksimale", "min": "minimale", "sum": "totale"}[agg],
             "sr": {"mean": "prosečna", "max": "maksimalna", "min": "minimalna", "sum": "ukupna"}[agg]}
    ev = _rows("traffic_counts.csv", t, idx, cols,
               note=f"{agg} of {'avg_speed_kmh' if measure == 'speed' else 'vehicles'} over {len(sub)} hourly rows ({plain})")
    noun = {"en": "speed" if measure == "speed" else "vehicle count",
            "sq": "shpejtësia" if measure == "speed" else "numri i automjeteve",
            "sr": "brzina" if measure == "speed" else "broj vozila"}
    return _result(f"traffic_{measure}_{agg}", P.say(
        f"The {label['en']} {noun['en']} ({what['en']}) is {shown} {unit['en']} (over {len(sub)} hourly rows).",
        f"{noun['sq'].capitalize()} ({what['sq']}), vlera {label['sq']}: {shown} {unit['sq']} (mbi {len(sub)} rreshta orësh).",
        f"{noun['sr'].capitalize()} ({what['sr']}), {label['sr']} vrednost: {shown} {unit['sr']} (na osnovu {len(sub)} satnih redova)."), ev)


# ---------------------------------------------------------------- zones
def _zone_ev(D: Data, zs: list[dict], with_stop: bool = True) -> list[dict]:
    ev = []
    for z in zs:
        ev.append({"source_id": "new_zones.geojson", "locator": f"feature {z['feature'] + 1}",
                   "claim": f"zone_id={z['zone_id']}, name={z['name']}, population_estimate={z['population']}"})
        if with_stop:
            r = D.stops.loc[z["nearest_stop_row"]]
            ev.append({"source_id": "stops.txt", "locator": f"row {z['nearest_stop_row'] + 1}",
                       "claim": f"nearest stop {r.stop_id} {r.stop_name} at {z['nearest_m']:.0f} m from zone {z['zone_id']}"})
    return ev


def zones(P: Parsed) -> dict | None:
    D = P.D
    zid = P.zone()
    ids = {z["properties"]["zone_id"] for z in D.zones}
    if zid is None:
        nm = P.unmatched(ZONE_NOUN)
        if nm and not re.fullmatch(r"(?:Z\d+)?", nm):
            raise Abstain("abstain_unknown_zone", [{
                "source_id": "new_zones.geojson", "locator": f"features 1-{len(D.zones)}",
                "claim": f"Checked zone_id and name: zones are {', '.join(sorted(ids))}; none is called '{nm}'."}])
    if zid is not None and zid not in ids:
        raise Abstain("abstain_unknown_zone", [{
            "source_id": "new_zones.geojson", "locator": f"features 1-{len(D.zones)}",
            "claim": f"Checked zone_id: the data holds {', '.join(sorted(ids))}; {zid} is not one of them."}])
    radius = distance_m(P.q) or 400.0
    zd = zone_distances(D.path, {"zone_stop_distance_m": radius})
    by_id = {z["zone_id"]: z for z in zd}
    pop_q = P.has(r"popull|populac|populat|banor|stanovn|resident|inhabitant|people live|people in|ljudi|njerez")
    count_q = P.has(r"how many|number of|\bcount\b|sa zona|sa zonat|koliko zona|koliko novih")
    if zid is not None:
        z = by_id[zid]
        if P.has(r"nearest|closest|distance|afert|fshat|najbliz|udaljen|rastojanj|largesi"):
            return _result("zone_nearest_stop", P.say(
                f"The nearest stop to zone {_v(z['name'])} ({zid}) is {_v(z['nearest_stop_name'])}, {z['nearest_m']:.0f} m away.",
                f"Stacioni më i afërt me zonën {_v(z['name'])} ({zid}) është {_v(z['nearest_stop_name'])}, {z['nearest_m']:.0f} m larg.",
                f"Najbliža stanica zoni {_v(z['name'])} ({zid}) je {_v(z['nearest_stop_name'])}, na {z['nearest_m']:.0f} m."),
                _zone_ev(D, [z]))
        if pop_q:
            return _result("zone_population", P.say(
                f"The estimated population of zone {_v(z['name'])} ({zid}) is {z['population']}.",
                f"Popullsia e vlerësuar e zonës {_v(z['name'])} ({zid}) është {z['population']}.",
                f"Procenjena populacija zone {_v(z['name'])} ({zid}) je {z['population']}."), _zone_ev(D, [z], False))
        if P.has(r"within|brenda|krugu|u krugu|stops? (?:near|in)|has a stop|ka stacion|ima stanic"):
            n = z["stops_within"]
            return _result("zone_coverage", P.say(
                f"Zone {_v(z['name'])} has {n} stops within {radius:.0f} m.",
                f"Zona {_v(z['name'])} ka {n} stacione brenda {radius:.0f} m.",
                f"Zona {_v(z['name'])} ima {n} stanica u krugu od {radius:.0f} m."), _zone_ev(D, [z]))
        return None
    # zones selected by the distance to their nearest stop: farther than / within R metres, with or without negation
    old_nostop = P.has(r"no stop|without|do not have|don.t have|lack|not served|unserved|uncovered|not covered|"
                       r"\bnema\w*|nijedn\w*|\bbez\b|nuk ka\w*|asnje|\bpa\b|pa stacion|nuk jan[ae] e mbuluar|"
                       r"nuk mbulohen|not within")
    far = zone_far(P.q)
    if far is None:
        far = bool(old_nostop)
    served_words = P.has(r"within|brenda|krugu|\d+\s*m\b|meter|metr|covered|served|unserved|uncovered|mbulim|opsluz|pokriv")
    if (served_words or zone_far(P.q) is not None) and P.has(r"stop|stacion|stanic"):
        use = [z for z in zd if (z["nearest_m"] > radius) == far]
        names = _v("; ".join(sorted(z["name"] for z in use)))
        none = ("none", "asnjë", "nijedna")
        ev = _zone_ev(D, use)
        tag = "have no stop" if far else "have at least one stop"
        total = sum(z["population"] for z in use)
        pop_en = f" Total estimated population of these zones: {total}." if pop_q else ""
        pop_sq = f" Popullsia totale e vlerësuar e këtyre zonave: {total}." if pop_q else ""
        pop_sr = f" Ukupna procenjena populacija ovih zona: {total}." if pop_q else ""
        if count_q or pop_q:
            return _result("zones_count", P.say(
                f"{len(use)} new zones {tag} within {radius:.0f} m: {names if use else none[0]}.{pop_en}",
                f"{len(use)} zona të reja {'nuk kanë asnjë stacion' if far else 'kanë të paktën një stacion'} brenda {radius:.0f} m: "
                f"{names if use else none[1]}.{pop_sq}",
                f"{len(use)} novih zona {'nema nijednu stanicu' if far else 'ima bar jednu stanicu'} u krugu od {radius:.0f} m: "
                f"{names if use else none[2]}.{pop_sr}"), ev)
        return _result("zones_list", P.say(
            f"New zones that {tag} within {radius:.0f} m: {names if use else none[0]}.",
            f"Zonat e reja {'pa stacion' if far else 'me të paktën një stacion'} brenda {radius:.0f} m: {names if use else none[1]}.",
            f"Nove zone {'bez stanice' if far else 'sa bar jednom stanicom'} u krugu od {radius:.0f} m: {names if use else none[2]}."), ev)
    if pop_q:
        pops = {z["zone_id"]: z for z in zd}
        direction, _ = rank_direction(P.q)
        if direction is None and (P.has(HIGH) or P.has(LOW)):
            direction = "min" if P.has(LOW) and not P.has(HIGH) else "max"
        thr = re.search(r"(more than|above|over|at least|exceed\w*|below|under|less than|mbi|me shume se|nen|me pak se|"
                        r"iznad|preko|vise od|ispod|manje od)\s+(\d[\d.,]*)(?!\s*(?:m\b|km|met))", P.q)
        if thr and not P.has(r"which zone has|cila zone ka"):
            val = float(re.sub(r"[.,]", "", thr[2]))
            up = thr[1] in ("more than", "above", "over", "at least", "mbi", "me shume se", "iznad", "preko", "vise od") \
                or thr[1].startswith("exceed")
            use = [z for z in zd if (z["population"] >= val if thr[1] == "at least" else z["population"] > val) == up] \
                if up else [z for z in zd if z["population"] < val]
            names = _v("; ".join(sorted(z["name"] for z in use)))
            total = sum(z["population"] for z in use)
            word = ("above", "mbi", "iznad") if up else ("below", "nën", "ispod")
            return _result("zones_population_threshold", P.say(
                f"{len(use)} new zones have an estimated population {word[0]} {val:.0f}: {names if use else 'none'}; "
                f"total population {total}.",
                f"{len(use)} zona të reja kanë popullsi të vlerësuar {word[1]} {val:.0f}: {names if use else 'asnjë'}; "
                f"popullsia totale {total}.",
                f"{len(use)} novih zona ima procenjenu populaciju {word[2]} {val:.0f}: {names if use else 'nijedna'}; "
                f"ukupna populacija {total}."), _zone_ev(D, use, False))
        if direction:
            hi = direction == "max"
            pick = max(zd, key=lambda z: z["population"]) if hi else min(zd, key=lambda z: z["population"])
            return _result("zone_population_extreme", P.say(
                f"The {'most' if hi else 'least'} populated new zone is {_v(pick['name'])} ({pick['population']}).",
                f"Zona me {'më shumë' if hi else 'më pak'} banorë është {_v(pick['name'])} ({pick['population']}).",
                f"Zona sa {'najviše' if hi else 'najmanje'} stanovnika je {_v(pick['name'])} ({pick['population']})."),
                _zone_ev(D, [pick], False))
        if agg_of(P.q) == "mean" and not P.has(r"total|gjithsej|ukupn"):
            avg = sum(z["population"] for z in zd) / len(zd)
            return _result("zone_population_mean", P.say(
                f"The average estimated population of the {len(zd)} new zones is {avg:.0f}.",
                f"Popullsia mesatare e vlerësuar e {len(zd)} zonave të reja është {avg:.0f}.",
                f"Prosečna procenjena populacija {len(zd)} novih zona je {avg:.0f}."), _zone_ev(D, list(pops.values()), False))
        if P.has(r"total|gjithsej|ukupn|\ball\b|te gjitha|svih|\bsve\b|svim|together|\bsum\b|zbir|bashku|zajedno|combined|"
                 r"new zones|zonat e reja|zonave te reja|nove zone|novih zona|novim zona"):
            tot = sum(z["population"] for z in zd)
            return _result("zone_population_total", P.say(
                f"The total estimated population of all {len(zd)} new zones is {tot}.",
                f"Popullsia totale e vlerësuar e të gjitha {len(zd)} zonave të reja është {tot}.",
                f"Ukupna procenjena populacija svih {len(zd)} novih zona je {tot}."),
                _zone_ev(D, list(pops.values()), False))
    elif count_q and not P.has(r"stop|stacion|stanic|\bnear\b"):
        return _result("zones_total_count", P.say(
            f"The data holds {len(zd)} new zones: {_v('; '.join(z['name'] for z in zd))}.",
            f"Të dhënat kanë {len(zd)} zona të reja: {_v('; '.join(z['name'] for z in zd))}.",
            f"Podaci sadrže {len(zd)} novih zona: {_v('; '.join(z['name'] for z in zd))}."), _zone_ev(D, zd, False))
    return None


# ---------------------------------------------------------------- schedule
def schedule(P: Parsed) -> dict | None:
    D = P.D
    rid = _need_line(P)
    q = P.q
    cfg_cols = ["trip_id", "stop_id", "stop_sequence", "departure_time"]
    ontime = P.has(r"on[- ]time|ne kohe|na vreme|punctual|vones|kasnj|delay")
    direction = None
    m = re.search(r"(?:direction|smer\w*|drejtim\w*)\s*(?:id)?\s*[=:]?\s*(\d)", q)
    if m:
        direction = m[1]
    headway = P.has(r"headway|interval|razmak|frekuenc|frequen|every how many minutes|sa shpesh|koliko cesto")
    first_last = P.has(r"first|last|earliest|latest|prvi|prva|prvo|poslednj|zadnj|i pare|i pare|e pare|i fundit|e fundit") \
        and P.has(r"bus|depart|polaz|autobus|niset|nisj|leave|start|trip|vozn|udhetim|nisen")
    count_q = P.has(r"how many|number of|\bcount\b")
    stops_q = P.has(r"stop|stacion|stanic|stajal") and P.has(
        r"serv|sherben|opsluz|ndalon|zaustavl|calls? at|stops? at|passes|(?:stops?|stacione|stanica|stanice)\s+(?:ka|ima|has|have|are)\b|"
        r"(?:stops?|stacion\w*|stanic\w*)\s+(?:of|on|for|e|te|za|na)\s+(?:the\s+)?(?:line|linj|linij)")
    trips_q = P.has(r"trips?|departures?|polazak|polask|udhetim|nisje|vozn|runs?\b") and count_q and not stops_q
    win = time_window(q)
    rk, _imp = rank_direction(q)
    if win and not headway and not ontime and not stops_q and (count_q or rk or P.has(r"depart|polaz|nisj|niset|trips?")):
        return _departures_in_window(P, rid, win, direction, rk, stop=P.stop())
    if ontime and not headway:
        return None
    if headway:
        peak_off = P.has(r"off[- ]?peak|outside peak|jashte pik|van spic|izvan spic|ne ore te tjera|offpeak")
        key = "offpeak_min" if peak_off else "peak_min"
        heads = compute_headways(D.path)
        thr = None
        m2 = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:min|minut)", q)
        if m2:
            thr = float(m2[1].replace(",", "."))
        if rid is None:
            if thr is None:
                return None
            below = P.has(r"less than|below|under|shorter|nen\b|me pak se|manje od|ispod|kraci|me i shkurter")
            sel = {r: h for r, h in heads.items() if h[key] is not None and (h[key] < thr if below else h[key] > thr)}
            names = sorted((_line_no(r) for r in sel), key=int)
            ev = []
            for r, h in sorted(sel.items()):
                dirs = ", ".join(f"direction {k}: {v[key]:.1f}" for k, v in h["by_direction"].items() if v[key] is not None)
                ev.append({"source_id": "trips.txt", "locator": f"route_id={r}",
                           "claim": f"line {_line_no(r)} {key.replace('_min', '')} headway {h[key]:.1f} min ({dirs})"})
                deps = h["by_direction"][max(h["by_direction"], key=lambda k: h["by_direction"][k][key] or 0)]["peak_departures"]
                for dep in deps[:2]:
                    ev.append({"source_id": "stop_times.txt", "locator": f"row {int(dep[1]) + 1}",
                               "claim": f"trip_id={dep[2]}, stop_id={dep[4]}, stop_sequence={dep[5]}, departure_time={dep[3]}"})
            word = "below" if below else "above"
            return _result("headway_threshold", P.say(
                f"Lines with a mean scheduled {'off-peak' if peak_off else 'peak'} headway {word} {thr:g} minutes: "
                f"{'; '.join(names) if names else 'none'}.",
                f"Linjat me interval mesatar të planifikuar {'nën' if below else 'mbi'} {thr:g} minuta: {'; '.join(names) if names else 'asnjë'}.",
                f"Linije sa prosečnim planiranim razmakom {'ispod' if below else 'iznad'} {thr:g} minuta: {'; '.join(names) if names else 'nijedna'}."), ev)
        h = heads.get(rid)
        if not h or h[key] is None:
            return None
        dirs = {k: v[key] for k, v in h["by_direction"].items() if v[key] is not None}
        worst = max(dirs, key=dirs.get)
        ev = [{"source_id": "trips.txt", "locator": f"route_id={rid}",
               "claim": f"{h['by_direction'][worst]['n_trips']} trips in direction {worst}; mean gap between consecutive "
                        f"first-stop departures inside the peak windows 06:30-09:00 and 15:30-18:00"
                        f"{'' if not peak_off else ' (outside them for off-peak)'}: "
                        + ", ".join(f"direction {k} = {v:.1f} min" for k, v in dirs.items())}]
        for dep in h["by_direction"][worst]["peak_departures"][:6]:
            ev.append({"source_id": "stop_times.txt", "locator": f"row {int(dep[1]) + 1}",
                       "claim": f"trip_id={dep[2]}, stop_id={dep[4]}, stop_sequence={dep[5]}, departure_time={dep[3]}"})
        return _result("headway_line", P.say(
            f"The mean scheduled {'off-peak' if peak_off else 'peak'} headway of line {_line_no(rid)} is {h[key]:.1f} minutes "
            f"(longest direction; {', '.join(f'direction {k}: {v:.1f}' for k, v in dirs.items())}).",
            f"Intervali mesatar i planifikuar {'jashtë pikut' if peak_off else 'në orët e pikut'} për linjën {_line_no(rid)} është {h[key]:.1f} minuta "
            f"(drejtimi më i gjatë; {', '.join(f'drejtimi {k}: {v:.1f}' for k, v in dirs.items())}).",
            f"Prosečni planirani razmak {'van špica' if peak_off else 'u špicu'} za liniju {_line_no(rid)} je {h[key]:.1f} minuta "
            f"(duži smer; {', '.join(f'smer {k}: {v:.1f}' for k, v in dirs.items())})."), ev)
    if rid is None:
        return None
    trips = D.trips[D.trips.route_id == rid]
    if first_last and not stops_q:
        last = P.has(r"last|latest|poslednj|zadnj|i fundit|e fundit")
        dirs = [direction] if direction is not None else sorted(trips.direction_id.unique())
        parts, ev = [], []
        for dr in dirs:
            tids = set(trips[trips.direction_id == dr].trip_id)
            tm = D.times[D.times.trip_id.isin(tids)]
            first_stop = tm[tm.stop_sequence.astype(int) == 1]
            if first_stop.empty:
                continue
            pick = first_stop.departure_time.max() if last else first_stop.departure_time.min()
            i = first_stop[first_stop.departure_time == pick].index[0]
            parts.append((dr, pick))
            ev += _rows("stop_times.txt", D.times, [i], cfg_cols + ["arrival_time"],
                        note=f"{'last' if last else 'first'} departure at stop_sequence 1, direction {dr}, "
                             f"over {len(first_stop)} trips")
        if not parts:
            return None
        txt = "; ".join(f"direction {dr}: {t}" for dr, t in parts)
        txt_sq = "; ".join(f"drejtimi {dr}: {t}" for dr, t in parts)
        txt_sr = "; ".join(f"smer {dr}: {t}" for dr, t in parts)
        return _result("first_departure" if not last else "last_departure", P.say(
            f"The {'last' if last else 'first'} bus of line {_line_no(rid)} leaves its first stop at: {txt}.",
            f"Autobusi i {'fundit' if last else 'parë'} i linjës {_line_no(rid)} niset nga stacioni i parë: {txt_sq}.",
            f"{'Poslednji' if last else 'Prvi'} autobus linije {_line_no(rid)} polazi sa prve stanice: {txt_sr}."), ev)
    if stops_q:
        tids = set(trips[trips.direction_id == direction].trip_id) if direction is not None else set(trips.trip_id)
        tm = D.times[D.times.trip_id.isin(tids)]
        sids = sorted(tm.stop_id.unique())
        names = [D.stops.set_index("stop_id").stop_name[s] for s in sids]
        names_v = _v("; ".join(names))
        ev = [{"source_id": "trips.txt", "locator": f"route_id={rid}", "claim": f"{len(tids)} trips of line {_line_no(rid)}"
               + (f" in direction {direction}" if direction is not None else "")}]
        ev += _rows("stop_times.txt", D.times, tm.drop_duplicates("stop_id").index, cfg_cols,
                    note=f"{len(sids)} distinct stop_id over {len(tm)} stop_times rows of those trips", limit=6)
        ev += _rows("stops.txt", D.stops, D.stops[D.stops.stop_id.isin(sids)].index, ["stop_id", "stop_name"], limit=6)
        if count_q:
            return _result("line_stop_count", P.say(
                f"Line {_line_no(rid)} serves {len(sids)} different stops: {names_v}.",
                f"Linja {_line_no(rid)} shërben {len(sids)} stacione të ndryshme: {names_v}.",
                f"Linija {_line_no(rid)} opslužuje {len(sids)} različitih stanica: {names_v}."), ev)
        return _result("line_stops", P.say(
            f"Line {_line_no(rid)} serves these stops: {names_v}.",
            f"Linja {_line_no(rid)} shërben këto stacione: {names_v}.",
            f"Linija {_line_no(rid)} opslužuje ove stanice: {names_v}."), ev)
    if trips_q:
        sub = trips[trips.direction_id == direction] if direction is not None else trips
        by = sub.direction_id.value_counts().sort_index()
        ev = _rows("trips.txt", D.trips, sub.index, ["trip_id", "route_id", "direction_id", "trip_headsign"],
                   note=f"trips of line {_line_no(rid)}{'' if direction is None else f' in direction {direction}'}: {len(sub)}")
        extra = "" if direction is not None else " (" + ", ".join(f"direction {k}: {v}" for k, v in by.items()) + ")"
        d_en = f" in direction {direction}" if direction is not None else ""
        d_sq = f" në drejtimin {direction}" if direction is not None else ""
        d_sr = f" u smeru {direction}" if direction is not None else ""
        return _result("line_trip_count", P.say(
            f"Line {_line_no(rid)} runs {len(sub)} trips per day{d_en}{extra}.",
            f"Linja {_line_no(rid)} ka {len(sub)} udhëtime në ditë{d_sq}{extra}.",
            f"Linija {_line_no(rid)} ima {len(sub)} polazaka dnevno{d_sr}{extra}."), ev)
    return None


def hour_range(q: str) -> tuple[int, int] | None:
    """Inclusive hourly bins (lo, hi) of the question's clock window, or None. A window the hourly data cannot
    answer exactly (minutes, overnight, night) goes to the general engine."""
    try:
        c = clock(q)
        if c is None:
            return None
        bins = hour_bins(c)
    except ClockError:
        raise Skip()
    if len(bins) != 1:
        raise Skip()
    return bins[0]


def time_window(q: str) -> tuple[str, str] | None:
    """The departure window of the question as inclusive ('HH:MM:SS', 'HH:MM:SS'); lo > hi wraps past midnight.
    An impossible time is not guessed: the question goes to the general engine."""
    try:
        c = clock(q)
    except ClockError:
        return None
    if c is None:
        return None
    rs = departure_ranges(c)
    if not rs:
        return None
    if len(rs) == 2:            # overnight: (lo, 23:59:59) + (00:00:00, hi)
        return rs[0][0], rs[1][1]
    return rs[0]


def _departures_in_window(P: Parsed, rid: str | None, win: tuple[str, str], direction: str | None, rk: str | None,
                          stop: str | None) -> dict | None:
    """Departures of a line (or of all lines) inside a clock window, both ends inclusive. A departure is the first
    stop of a trip (stop_sequence 1), or the stop named in the question."""
    D = P.D
    lo, hi = win
    trips = D.trips if rid is None else D.trips[D.trips.route_id == rid]
    if direction is not None:
        trips = trips[trips.direction_id == direction]
    tm = D.times[D.times.trip_id.isin(trips.trip_id)]
    if stop:
        tm = tm[tm.stop_id == stop]
        sname = D.stops.set_index("stop_id").stop_name[stop]
        basis = (f"at stop {_v(sname)}", f"te stacioni {_v(sname)}", f"na stanici {_v(sname)}")
    else:
        tm = tm[tm.stop_sequence.astype(int) == 1]
        basis = ("from the first stop of each trip", "nga stacioni i parë i çdo udhëtimi", "sa prve stanice svake vožnje")
    if lo <= hi:
        sel = tm[(tm.departure_time >= lo) & (tm.departure_time <= hi)]
    else:                       # overnight window
        sel = tm[(tm.departure_time >= lo) | (tm.departure_time <= hi)]
    a, b = lo[:5], hi[:5]
    cols = ["trip_id", "stop_id", "stop_sequence", "departure_time"]
    route_of = dict(zip(D.trips.trip_id, D.trips.route_id))
    dir_of = dict(zip(D.trips.trip_id, D.trips.direction_id))
    ev = _rows("stop_times.txt", D.times, sel.index, cols,
               note=f"departures {basis[0].replace(chr(1), '').replace(chr(2), '')} with departure_time from {lo} to {hi}"
                    f"{'' if rid is None else f' on line {_line_no(rid)}'}: {len(sel)} rows")
    if rid is None and rk:
        by = sel.trip_id.map(route_of).value_counts()
        full = pd.Series({r: int(by.get(r, 0)) for r in D.routes.route_id})
        ranked = _ranked(full, rk, top_n(P.q))
        lo_ = rk == "min"
        txt = "; ".join(f"{_line_label(D, r)}: {v}" for r, v in ranked)
        return _result("departures_window_extreme", P.say(
            f"The line with the {'fewest' if lo_ else 'most'} departures between {a} and {b} ({basis[0]}): {txt}.",
            f"Linja me {'më pak' if lo_ else 'më shumë'} nisje midis {a} dhe {b} ({basis[1]}): {txt}.",
            f"Linija sa {'najmanje' if lo_ else 'najviše'} polazaka između {a} i {b} ({basis[2]}): {txt}."),
            ev + _route_ev(D, [r for r, _v_ in ranked]))
    n = len(sel)
    split = sel.trip_id.map(dir_of).value_counts().sort_index()
    extra = "" if direction is not None or split.empty else " (" + ", ".join(f"direction {k}: {v}" for k, v in split.items()) + ")"
    extra_sq = extra.replace("direction", "drejtimi")
    extra_sr = extra.replace("direction", "smer")
    who = ("all lines", "të gjitha linjat", "sve linije") if rid is None else \
        (f"line {_line_no(rid)}", f"linja {_line_no(rid)}", f"linija {_line_no(rid)}")
    d_en = f" in direction {direction}" if direction is not None else ""
    d_sq = f" në drejtimin {direction}" if direction is not None else ""
    d_sr = f" u smeru {direction}" if direction is not None else ""
    return _result("departures_in_window", P.say(
        f"There are {n} departures of {who[0]} between {a} and {b}{d_en} ({basis[0]}){extra}.",
        f"{who[1].capitalize()} ka {n} nisje midis {a} dhe {b}{d_sq} ({basis[1]}){extra_sq}.",
        f"{who[2].capitalize()} ima {n} polazaka između {a} i {b}{d_sr} ({basis[2]}){extra_sr}."), ev)


# ---------------------------------------------------------------- stop names
def stop_names(P: Parsed) -> dict | None:
    D = P.D
    sid = P.stop()
    if sid is None:
        nm = P.unmatched(STOP_NOUN)
        if nm:
            raise Abstain("abstain_unknown_stop", [{
                "source_id": "stops.txt", "locator": f"rows 1-{len(D.stops)}",
                "claim": f"Checked stop_name and stop_name_sr: no stop is called '{nm}'."}])
        return None
    idx = D.stops.index[D.stops.stop_id == sid][0]
    r = D.stops.loc[idx]
    ev = _rows("stops.txt", D.stops, [idx], ["stop_id", "stop_name", "stop_name_sr", "stop_lat", "stop_lon"])
    if SERBIAN_NAME.search(P.q):
        if not r.stop_name_sr:
            raise Abstain("abstain_no_serbian_name", [{
                "source_id": "stops.txt", "locator": f"row {idx + 1}",
                "claim": f"Checked stop_name_sr of {r.stop_id} {_v(r.stop_name)}: the cell is empty, so the data holds "
                         f"no separate Serbian name."}])
        return _result("stop_name_serbian", P.say(
            f"The Serbian name of the stop {_v(r.stop_name)} is {_v(r.stop_name_sr)}.",
            f"Stacioni {_v(r.stop_name)} quhet në serbisht {_v(r.stop_name_sr)}.",
            f"Na srpskom, stanica {_v(r.stop_name)} se zove {_v(r.stop_name_sr)}."), ev)
    if ALBANIAN_NAME.search(P.q):
        return _result("stop_name_albanian", P.say(
            f"The Albanian name of the stop {_v(r.stop_name_sr or r.stop_name)} is {_v(r.stop_name)}.",
            f"Emri shqip i stacionit {_v(r.stop_name_sr or r.stop_name)} është {_v(r.stop_name)}.",
            f"Na albanskom, stanica {_v(r.stop_name_sr or r.stop_name)} se zove {_v(r.stop_name)}."), ev)
    return None


# ---------------------------------------------------------------- entry point
def _dispatch(P: Parsed) -> dict | None:
    if (r := _unsupported(P)):
        return r
    q = P.q
    if re.search(r"compar|versus|\bvs\b|krahas|uporedi|poredi|sporedi|against each", q):
        return None   # comparisons are not an intent here
    if COMPLAINT.search(q):
        return complaints(P)
    if ZONE.search(q):
        return zones(P)
    if SERBIAN_NAME.search(q) or ALBANIAN_NAME.search(q):
        r = stop_names(P)
        if r:
            return r
    if (SCHED.search(q) or (P.lines and time_window(q))) and not TRAFFIC.search(q):
        r = schedule(P)
        if r:
            return r
    if TRAFFIC.search(q):
        return traffic(P)
    if PUNCT.search(q):
        return punctuality(P)
    return None


def answer_planner(question: str, data_dir: Path) -> dict | None:
    """Answer a planner question by rule, or None when no intent matches confidently."""
    if not question or not question.strip():
        return None
    try:
        D = load(Path(data_dir))
        P = Parsed(question, D)
        return _dispatch(P)
    except Abstain as a:
        return _abstain(a.route, a.checked)
    except Skip:
        return None
    except Exception:   # a planner bug must never break the ask path: the cityqa engine answers instead
        return None
