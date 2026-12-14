"""Vocabulary and small parsers for the planner intents (planner_tools.py).

Everything here works on FOLDED text: lower case, Cyrillic transliterated to Latin, accents removed
(ë -> e, ç -> c, š -> s, č/ć -> c, ž -> z, đ -> dj). One pattern therefore covers Albanian, Serbian Latin,
Serbian Cyrillic and English. No pattern names a data value or a question: the words describe a
direction (highest, worst, busiest ...), an aggregation (average, total ...), a percent request, a time
window, a distance direction or a quantity the data does not hold. Values (categories, language codes,
lines, junctions) come from the data files at run time.
"""
from __future__ import annotations

import re

# ---------------------------------------------------------------- direction of a ranking question
_HI = (r"highest|greatest|largest|biggest|maximum|\bmax\b|longest|\bmost\b|\btop\b|"
       r"(?<![a-z])me (?:i |e |te )?(?:larte|madh|shume|gjate)\w*(?!\s+se\b)|maksimal\w*|"
       r"najvis\w*|najvec\w*|najduz\w*|najbrojn\w*|najjac\w*")
_LO = (r"lowest|smallest|fewest|least\b|minimum|\bmin\b|shortest|\bbottom\b|"
       r"(?<![a-z])me (?:i |e |te )?(?:ulet|vogel|pak|shkurter)\w*(?!\s+se\b)|minimal\w*|"
       r"najmanj\w*(?!\s*\d)|najnis\w*|najkrac\w*|najmal\w*")
_GOOD = (r"\bbest\b|finest|most reliable|most punctual|"
         r"(?<![a-z])me (?:i |e |te )?(?:mir|pikt)\w*|najbolj\w*|najpouzdan\w*|najpunktual\w*|najtacnij\w*")
_BAD = (r"worst|poorest|least reliable|least punctual|"
        r"(?<![a-z])me (?:i |e |te )?(?:keq|dobet|ligj)\w*|najlos\w*|najgor\w*|najslab\w*")
_BUSY = (r"busiest|heaviest|most (?:busy|congested|crowded|heavily (?:used|loaded))|"
         r"(?<![a-z])me (?:i |e |te )?(?:ngarkuar|zene|populluar|trafikuar)\w*|"
         r"najprometnij\w*|najopterecen\w*|najzauzet\w*|najfrekventn\w*|najgusc\w*")
_QUIET = (r"quietest|calmest|least (?:busy|congested|crowded)|"
          r"(?<![a-z])me (?:i |e |te )?(?:qete|lire)\w*|najmirnij\w*|najtis\w*|najslobodn\w*")
_FAST = r"fastest|quickest|swiftest|(?<![a-z])me (?:i |e |te )?shpejt\w*|najbrz\w*"
_SLOW = r"slowest|(?<![a-z])me (?:i |e |te )?ngadal\w*|najspor\w*"
_DIR = {k: re.compile(v) for k, v in dict(hi=_HI, lo=_LO, good=_GOOD, bad=_BAD, busy=_BUSY, quiet=_QUIET,
                                          fast=_FAST, slow=_SLOW).items()}


def rank_direction(q: str, good_is_high: bool = True) -> tuple[str | None, str | None]:
    """('max' | 'min' | None, implied measure 'speed' | 'count' | None) for a superlative in the question.

    good_is_high: for the measure asked, is the best value the highest (on-time share, speed: True) or the
    lowest (delay: False)? 'worst on-time share' is then the minimum and 'worst delay' the maximum.
    """
    h = {k: bool(r.search(q)) for k, r in _DIR.items()}
    if h["fast"] and not h["slow"]:
        return "max", "speed"
    if h["slow"]:
        return "min", "speed"
    if h["busy"] and not h["quiet"]:
        return "max", "count"
    if h["quiet"]:
        return "min", "count"
    if h["bad"] and not h["good"]:
        return ("min" if good_is_high else "max"), None
    if h["good"] and not h["bad"]:
        return ("max" if good_is_high else "min"), None
    if h["lo"] and not h["hi"]:
        return "min", None
    if h["hi"] and not h["lo"]:
        return "max", None
    return None, None


def top_n(q: str) -> int:
    """'top 3', 'three worst lines', '3 busiest junctions', 'which 2 lines': how many ranked groups to list
    (default 1). 0 is returned for 'top 0' and the caller must not guess."""
    words = {"two": 2, "three": 3, "four": 4, "five": 5, "dy": 2, "tre": 3, "kater": 4, "pese": 5,
             "dve": 2, "tri": 3, "cetiri": 4, "pet": 5}
    sup = r"(?:worst|best|busiest|quietest|slowest|fastest|highest|lowest|most|least)"
    unit = r"(?:lines?|junctions?|zones?|stops?|hours?|days?|weeks?|categories|linj\w*|linij\w*|kryqezim\w*|raskrsnic\w*|zon\w*)"
    m = re.search(r"\btop\s+(\d+)\b|(?<![\d.:-])(\d+)\s+(?:\w+\s+)?" + sup + r"|(?<![a-z])(" + "|".join(words) + r")\s+(?:\w+\s+)?" + sup +
                  r"|(?<![a-z])(?:which|what|cilat|koje)\s+(\d+)\s+" + unit, q)
    if not m:
        return 1
    if m[3]:
        return words[m[3]]
    return int(m[1] or m[2] or m[4])


# ---------------------------------------------------------------- aggregation words
_AGG = {
    "mean": re.compile(r"averag\w*|\bmean\b|typical|mesatar\w*|prosec\w*|prosek\w*|prosjec\w*"),
    "sum": re.compile(r"\btotal\w*|\bsum\b|altogether|all together|combined|in all\b|gjithsej|ne total|"
                      r"totali\w*|ukup\w*|zbir\w*|bashku|zajedno|u svemu"),
}


def agg_of(q: str) -> str | None:
    """'mean' (average, averaged, on average, mesatarisht, prosecno, u proseku ...) or 'sum' (total ...)."""
    for k in ("mean", "sum"):
        if _AGG[k].search(q):
            return k
    return None


def wants_percent(q: str) -> bool:
    return re.search(r"%|per ?cent|percentage|perqind\w*|per qind|procen\w*|postot\w*|posto\b", q) is not None


def wants_share(q: str) -> bool:
    """A question about a part of a whole (percent of complaints, share, proportion, fraction)."""
    return re.search(r"%|per ?cent|percentage|\bshare\b|proportion|fraction|\bratio\b|perqind\w*|per qind|"
                     r"pjes\w* e|procen\w*|postot\w*|udeo|\bdeo\b|razmer\w*", q) is not None


# ---------------------------------------------------------------- nouns
WEEK_NOUN = r"(?<![a-z])(?:weeks?|jave\w*|java|nedelj\w*)(?![a-z])"
LINE_NOUN = r"(?<![a-z])(?:lines?|routes?|linj\w*|linij\w*)(?![a-z])"
HOUR_NOUN = r"(?<![a-z])(?:hours?|ora|ore|oren|ores|sat|sati|sata|casova|casovi|cas)(?![a-z])"
JUNCTION_WORD = r"junctions?|intersections?|kryqezim\w*|raskrsnic\w*|locations?|vendndodhj\w*|lokacij\w*"
DAY_NOUN = r"(?<![a-z])(?:days?|dates?|dit[aeu]\w*|dan|dana|dani|datum\w*)(?![a-z])"
WHICH = r"(?:which|what|cili|cila|cilat|cilet|cilin|cilen|koj\w+|koliko)"


# ---------------------------------------------------------------- dates, hours and time windows
MONTH_WORDS = (r"(?:janar\w*|januar\w*|january|shkurt\w*|februar\w*|february|mars\w*|march|mart\w*|prill\w*|april\w*|"
               r"maj\w{0,2}|may|qershor\w*|jun\w{0,2}|june|korrik\w*|jul\w{0,2}|july|gusht\w*|avgust\w*|august|"
               r"shtator\w*|septembar\w*|septembr\w*|september|tetor\w*|oktobar\w*|oktobr\w*|october|nentor\w*|"
               r"novembar\w*|novembr\w*|november|dhjetor(?!e\b)\w*|decembar\w*|decembr\w*|december)")
_DSEP = r"(?:-|to|and|until|till|do|deri|dhe|i)"
_DAY_MONTH = re.compile(r"(?<!\d)\d{1,2}\.?\s*(?:" + _DSEP + r"\s*\d{1,2}\.?\s*)?(?:of\s+)?" + MONTH_WORDS +
                        r"(?![a-z])(?:,?\s*\d{4}(?!\d))?")
_MONTH_DAY = re.compile(r"(?<![a-z])" + MONTH_WORDS + r"\s+\d{1,2}(?!\d)(?:\s*" + _DSEP + r"\s*\d{1,2}(?!\d))?(?:,?\s*\d{4}(?!\d))?")


def strip_dates(q: str) -> str:
    """The question without its dates (2026-11-17, 17.11.2026, 17 November 2026, 10 to 20 October, October 10-20),
    so that their numbers are never read as hours."""
    q = re.sub(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", " ", q)
    q = re.sub(r"(?<!\d)\d{1,2}[./]\d{1,2}[./]\d{4}(?!\d)", " ", q)
    q = _DAY_MONTH.sub(" ", q)
    return _MONTH_DAY.sub(" ", q)


def has_day_month(q: str) -> bool:
    """A day-of-month with a month name (with or without a year) occurs in the question."""
    return bool(_DAY_MONTH.search(q) or _MONTH_DAY.search(q))


class ClockError(Exception):
    """kind 'invalid': an impossible time (25 h, 9:75): abstain. 'unsure': a time the planner does not read (night,
    minutes in hourly data, an empty window): return None."""

    def __init__(self, kind: str, msg: str = ""):
        super().__init__(msg)
        self.kind, self.msg = kind, msg


_AP = r"(?:\s*(am|pm|a\.m\.|p\.m\.)(?![a-z]))?"
_T = r"(\d{1,2})(?:[:.h](\d{2}))?" + _AP
_PRE = r"(?<![a-z])(?:between|from|nga|midis|ndermjet|izmedju|od|since)\s+(?:the\s+)?(?:(?:hours?|ora|ores|sati|sat|hour)\s+)?"
_SEP = r"(?:\s+(?:and|to|until|till|deri(?:\s+ne)?|dhe|i|do)\s+|\s*-\s*)"
_WIN = re.compile(r"(?<![\d:.-])" + _PRE + _T + _SEP + r"(?:(?:ora|sati|sat|hour)\s+)?" + _T + r"(?![\d])")
_WIN_BARE = re.compile(r"(?<![\d:.a-z-])(\d{1,2}):(\d{2})" + _AP + r"\s*-\s*(\d{1,2}):(\d{2})" + _AP + r"(?![\d])")
_WIN_H = re.compile(r"(?<![\d:.-])(\d{1,2})()" + _AP + r"\s*-\s*(\d{1,2})()" + _AP +
                    r"\s*(?:h\b|hrs?\b|hours?\b|o'?clock|sati|sat\b|casova|ore\b)")
_ONE = re.compile(r"(?<![a-z])(after|before|until|till|since|from|by|past|prior to|pas|para|deri|nga|posle|pre|do|od|"
                  r"pocev od)\s+(?:ora\s+|ores\s+|hour\s+|sat\s+)?(\d{1,2})(?:[:.h](\d{2})\b)?" + _AP +
                  r"(?:\s*(?:h\b|hrs?\b|o'?clock|sati|sat\b|casova))?")
_UNIT = re.compile(r"\s*(?:h\b|hrs?\b|hours?\b|o'?clock|sati|sat\b|casova|ore\b)")
_STRICT_AFTER = {"after", "past", "pas", "posle"}
_STRICT_BEFORE = {"before", "prior to", "para", "pre"}
_FROM = {"after", "since", "from", "past", "pas", "nga", "posle", "od", "pocev od"}
PM_WORDS = re.compile(r"pasdite|mbremje|popodne|uvece|(?<![a-z])evening|afternoon|vecer\w*|(?<![a-z])pm(?![a-z])")
AM_WORDS = re.compile(r"paradite|ujutru|jutro|(?<![a-z])morning|mengjes\w*|(?<![a-z])am(?![a-z])")
NIGHT_WORDS = re.compile(r"(?<![a-z])night|(?<![a-z])nate\w*|(?<![a-z])noc\w*|mesnat\w*|midnight")
DAYPART = re.compile(r"rush hour|peak|(?<![a-z])morning|afternoon|evening|(?<![a-z])night|midday|noon|lunch|"
                     r"mengjes\w*|paradite|pasdite|mbremje|(?<![a-z])nate\w*|(?<![a-z])noc\w*|jutro|ujutru|popodne|uvece|"
                     r"spic\w*|(?<![a-z])ore te pikut|vece\w*(?<!najvece)|podne")
WEEKDAY = re.compile(r"(?<![a-z])(?:mon|tues|wednes|thurs|fri|satur|sun)days?(?![a-z])|weekends?|weekdays?|"
                     r"(?<![a-z])e (?:hene|marte|merkure|enjte|premte|shtune|diel)|fundjav\w*|ditet e jav\w*|"
                     r"ponedelj\w*|(?<![a-z])utork\w*|(?<![a-z])sred[aeu](?![a-z])|cetvrt\w*|(?<![a-z])petk\w*|"
                     r"(?<![a-z])petak|(?<![a-z])subot\w*|vikend\w*|radnim danima|radni dan\w*")


class Clock:
    """A clock expression of the question: kind 'range' (lo, hi), 'from' (lo) or 'to' (hi); (hour, minute) pairs."""

    def __init__(self, kind, lo=None, hi=None, strict=False):
        self.kind, self.lo, self.hi, self.strict = kind, lo, hi, strict

    @property
    def overnight(self) -> bool:
        return self.kind == "range" and self.lo > self.hi


def _shift(h: int, ap: str | None, pm_ctx: bool, am_ctx: bool) -> int:
    ap = (ap or "").replace(".", "")
    if ap == "pm" or (not ap and pm_ctx and not am_ctx):
        return h + 12 if h < 12 else h
    if ap == "am" and h == 12:
        return 0
    return h


def clock(q: str) -> Clock | None:
    """The clock expression of the question (dates removed), or None. Raises ClockError for an impossible time
    ('invalid') or a time that cannot be read safely ('unsure': night, midnight)."""
    q = strip_dates(q)
    for m in re.finditer(r"(?<![\d:.])(\d{1,2}):(\d{2})(?![\d])", q):
        if int(m[1]) > 24 or int(m[2]) > 59:
            raise ClockError("invalid", f"{m[0]} is not a time of day")
    pm_ctx, am_ctx = bool(PM_WORDS.search(q)), bool(AM_WORDS.search(q))
    found = None
    for rx, groups in ((_WIN, (1, 2, 3, 4, 5, 6)), (_WIN_BARE, (1, 2, 3, 4, 5, 6)), (_WIN_H, (1, 2, 3, 4, 5, 6))):
        for m in rx.finditer(q):
            h1, m1, a1, h2, m2, a2 = (m[i] for i in groups)
            h1, h2, m1, m2 = int(h1), int(h2), int(m1 or 0), int(m2 or 0)
            marked = ":" in m[0] or _UNIT.match(q, m.end())
            if (h1 > 24 or h2 > 24 or m1 > 59 or m2 > 59) and not marked and rx is _WIN:
                continue   # 'between 25 and 30 vehicles' is no time
            if h1 > 24 or h2 > 24 or m1 > 59 or m2 > 59 or (h1 == 24 and m1) or (h2 == 24 and m2):
                raise ClockError("invalid", f"'{m[0].strip()}' is not a time of day")
            if a2 and not a1 and (a2.startswith("p")) and h1 <= h2 <= 12:
                a1 = a2
            h1, h2 = _shift(h1, a1, pm_ctx, am_ctx), _shift(h2, a2, pm_ctx, am_ctx)
            found = Clock("range", (h1, m1), (h2, m2))
            break
        if found:
            break
    if found is None:
        for m in _ONE.finditer(q):
            h, mm, ap = int(m[2]), int(m[3] or 0), m[4]
            if not (m[3] or ap or re.search(r"(?:ora|ores|hour|sat)\s+\d|\d\s*(?:h\b|hrs?\b|o.?clock|sati|sat\b|casova)", m[0])):
                continue
            if h > 24 or mm > 59:
                raise ClockError("invalid", f"'{m[0].strip()}' is not a time of day")
            h = _shift(h, ap, pm_ctx, am_ctx)
            w = m[1]
            found = Clock("from", lo=(h, mm), strict=w in _STRICT_AFTER) if w in _FROM else \
                Clock("to", hi=(h, mm), strict=w in _STRICT_BEFORE)
            break
    if found is not None and NIGHT_WORDS.search(q):
        raise ClockError("unsure", "night is not a clock range")
    return found


def departure_ranges(c: Clock) -> list[tuple[str, str]]:
    """Inclusive 'HH:MM:SS' ranges of a clock expression (departure times): an overnight window is two ranges."""
    def t(x, sec=0):
        h, mm = x
        return "23:59:59" if h >= 24 else f"{h:02d}:{mm:02d}:{sec:02d}"
    if c.kind == "range":
        if c.lo <= c.hi:
            return [(t(c.lo), t(c.hi))]
        return [(t(c.lo), "23:59:59"), ("00:00:00", t(c.hi))]
    if c.kind == "from":
        return [(t(c.lo, 1 if c.strict else 0), "23:59:59")]
    h, mm = c.hi
    if c.strict:
        tot = h * 60 + mm - 1
        if tot < 0:
            return []
        return [("00:00:00", f"{tot // 60:02d}:{tot % 60:02d}:59")]
    return [("00:00:00", t(c.hi))]


def hour_bins(c: Clock) -> list[tuple[int, int]]:
    """Inclusive ranges of hourly bins named by the clock expression: 'between 8 and 9' is bins 8 and 9, as a
    planner reading an hourly table means it. Minutes other than :00 raise ClockError('unsure'): the data is hourly."""
    for x in (c.lo, c.hi):
        if x is not None and x[1]:
            raise ClockError("unsure", "traffic counts are hourly; minutes cannot be split")
    out: list[tuple[int, int]] = []
    if c.kind == "range":
        (h1, _), (h2, _) = c.lo, c.hi
        if h1 <= h2:
            out = [(h1, h2)]
        else:
            out = [(h1, 23), (0, h2)]
    elif c.kind == "from":
        out = [(c.lo[0], 23)]
    else:
        out = [(0, c.hi[0] - 1 if c.strict else c.hi[0])]
    out = [(a, min(b, 23)) for a, b in out if min(b, 23) >= a and a <= 23]
    if not out:
        raise ClockError("unsure", "the window covers no hourly bin")
    return out


# ---------------------------------------------------------------- complaints
CATEGORY_SYN = {
    "delay": r"vones\w*|kasnj\w*|kasn(?!ij)\w*|zakasn\w*|zadrsk\w*|delay\w*|(?<![a-z])late(?:ness)?(?![a-z])(?!\s+(?:night|evening|hours?|shift))|"
             r"behind schedule",
    "safety": r"(?<![a-z])safe\w*|secur\w*|danger\w*|unsafe|siguri\w*|sigurt\w*|rrezik\w*|bezbed\w*|bezbjed\w*|"
              r"opasn\w*|nesigur\w*",
    "cleanliness": r"clean\w*|dirt\w*|filth\w*|hygien\w*|litter\w*|trash|garbage|smell\w*|pastert\w*|pisllik\w*|"
                   r"ndot\w*|cistoc\w*|(?<![a-z])cist\w*|prljav\w*|higijen\w*|smec\w*|djubr\w*|neuredn\w*",
    "overcrowding": r"overcrowd\w*|crowd\w*|packed|crammed|full bus\w*|standing room|mbushj\w*|mbush\w*|"
                    r"tejmbush\w*|guzv\w*|gusv\w*|prepun\w*|pretrpan\w*|krcat\w*",
    "frequency": r"frequen\w*|infrequent|headway\w*|(?<![a-z])wait\w*|rrall\w*|pritj\w*|ucestal\w*|retk\w*|"
                 r"cekanj\w*|interval\w*|razmak\w*",
    "driver_behaviour": r"driver\w*|driving|chauffeur\w*|shofer\w*|vozac\w*|sjellj\w* e shofer\w*|ponasanj\w* vozac\w*",
    "coverage_gap": r"coverage\w*|no (?:bus )?(?:line|service|route)|unserved|not served|underserved|(?<![a-z])gaps?(?![a-z])|"
                    r"mbulim\w*|pa sherbim|pa linj\w*|pokriven\w*|nema linij\w*|nedostat\w* linij\w*|bez linij\w*",
    "stop_condition": r"stop.?condition\w*|condition of (?:the )?(?:bus )?(?:stops?|stations?|shelters?)|"
                      r"(?:stops?|stations?) (?:in|are in|is in) (?:poor|bad|terrible|broken|damaged) condition|"
                      r"state of (?:the )?(?:bus )?(?:stops?|stations?)|(?:poor|bad|terrible|broken|damaged|dilapidated) (?:condition|state)|shelter\w*|bench\w*|broken (?:bus )?stops?|"
                      r"damaged (?:bus )?stops?|gjendj\w* e (?:stacion\w*|strehim\w*)|kushtet? e stacion\w*|"
                      r"strehim\w*|strehe\w*|stanje (?:na )?stanic\w*|stanje (?:na )?stajalist\w*|"
                      r"stanicn\w* stanj\w*|nadstresnic\w*|klup\w*|ostecen\w* stanic\w*|uslov\w* (?:na )?stanic\w*",
}
_CAT_RX = {k: re.compile(v) for k, v in CATEGORY_SYN.items()}


def categories_in(q: str, have: list[str]) -> dict[str, int]:
    """Categories of the data that the question names (literal value or a synonym) -> position in the question."""
    out: dict[str, int] = {}
    text = q.replace("_", " ")
    for c in have:
        form = c.replace("_", " ")
        pos = []
        m = re.search(rf"(?<![a-z]){re.escape(form)}\w*", text)
        if m:
            pos.append(m.start())
        if c in _CAT_RX and (m2 := _CAT_RX[c].search(text)):
            pos.append(m2.start())
        if pos:
            out[c] = min(pos)
    return out


# Language names in sq / sr / en (folded). A script word narrows Serbian to one code.
_LANG_NAMES = [
    ("sq", re.compile(r"albanian|shqip\w*|albansk\w*|albanc\w*|shqiptar\w*")),
    ("sr", re.compile(r"serbian|serbisht\w*|serb\w*|srpsk\w*|srpski\w*")),
    ("en", re.compile(r"english|anglisht\w*|engles\w*|anglez\w*")),
]
_CYR_WORD = re.compile(r"cyril\w*|cirilic\w*|cirilica|kirilic\w*|kirilica")
FOREIGN_LANG = re.compile(r"(?<![a-z])(?:german|french|spanish|italian|turkish|russian|bosnian|romani|arabic|chinese|"
                          r"greek|macedonian|gjermanisht|francisht|spanjisht|italisht|turqisht|rusisht|boshnjakisht|"
                          r"nemack\w*|francusk\w*|turski\w*|rusk\w*|bosansk\w*|makedonsk\w*)(?![a-z])")


def languages_in(q: str, have: list[str]) -> list[str]:
    """Codes of the language column named by a language NAME (any of the three languages). Empty if none."""
    codes: list[str] = []
    for code, rx in _LANG_NAMES:
        if rx.search(q):
            codes.append(code)
    cyr, lat = bool(_CYR_WORD.search(q)), bool(re.search(r"(?<![a-z])latin\w*(?![a-z-])", q))
    out: list[str] = []
    for code in codes:
        if code == "sr":
            if cyr and not lat:
                out += ["sr-Cyrl"]
            elif lat and not cyr:
                out += ["sr-Latn"]
            else:
                out += ["sr-Latn", "sr-Cyrl"]
        else:
            out.append(code)
    if not codes and (cyr or lat):
        out += ["sr-Cyrl"] if cyr and not lat else ["sr-Latn"] if lat and not cyr else ["sr-Latn", "sr-Cyrl"]
    return [c for c in out if c in have]


# ---------------------------------------------------------------- zones
def distance_m(q: str) -> float | None:
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(km|kilomet\w*|m\b|met\w*)", q)
    if not m:
        return None
    v = float(m[1].replace(",", "."))
    return v * 1000 if m[2].startswith(("km", "kilo")) else v


_DIST = r"(?=\s*(?:a |an |the )?\d+(?:[.,]\d+)?\s*(?:km|m\b|met|kilomet))"   # a comparator counts only in front of 'N m'
_FAR = re.compile(r"farther|further|beyond|outside|me larg\w*|larg\w* se|jashte|dalje od|udaljen\w* (?:vise )?od|izvan|"
                  r"(?<![a-z])van\b|(?:more than|over|above|exceed\w*|mbi|me shume se|vise od|preko|iznad)" + _DIST)
_NEAR = re.compile(r"within|closer|nearer|brenda|me afer se|deri ne|u krugu|u blizini|bliz[ae]? od|ne afersi|"
                   r"(?:less than|under|below|up to|nen|me pak se|manje od|ispod|do)" + _DIST)
_NEG = re.compile(r"(?<![a-z])(?:no|not|without|none|lack\w*|neither|nuk|nuk jane|nema\w*|nijedn\w*|bez|asnje|pa|nisu|nije)(?![a-z])"
                  r"|do(?:es)? not|don.t|doesn.t")
_EXCLUDE = re.compile(r"(?<![a-z])(?:excluding|except|apart from|other than|not counting|do not include|don.t include|"
                      r"do not count|without counting|not including|perveç|pervec|osim|izuzev|krome|bez brojanja)(?![a-z])")


def zone_exclusion(q: str) -> bool:
    """'not counting Mati 3', 'excluding ...': an exclusion the planner does not apply."""
    return bool(_EXCLUDE.search(q))


def zone_far(q: str) -> bool | None:
    """True: the zones asked for are FARTHER from their nearest stop than the distance; False: within it.
    None when the question gives no direction word. A negation flips the direction only when it stands up to
    four words before the direction word, in the same clause: 'no stop within 400 m' is 'more than 400 m from
    the nearest stop'; 'not more than 500 m away' is 'within'; 'farther than 400 m, not counting X' keeps it."""
    q = re.sub(r"(?:no|not) more than|at most|(?<![a-z])ne vise od", " within ", q)
    q = re.sub(r"(?<![a-z])ne manje od|(?:no|not) less than", " farther than ", q)
    q = re.sub(r"(?:no|not) (?:farther|further) than", " within ", q)
    f, n = _FAR.search(q), _NEAR.search(q)
    if not f and not n:
        return None
    first = f if (f and (not n or f.start() < n.start())) else n
    far = first is f
    before = q[:first.start()]
    clause = re.split(r"[,;.?!]", before)[-1]
    words = clause.split()
    tail = " ".join(words[-6:])
    for m in _NEG.finditer(tail):
        gap = tail[m.end():].split()
        if len(gap) <= 4:
            far = not far
            break
    return far


# ---------------------------------------------------------------- quantities the data does not hold
# (regex on folded text, topic, why). Checked before every intent: an intent must only answer a measure that a
# column holds, so 'vehicle' in a fleet or age question never reaches the traffic counts.
ABSENT = [
    (r"passenger|ridership|(?<![a-z])riders?(?![a-z])|boarded|boarding|alighting|pasager|pasagjer|putnik|hipen|hipin|hipi|"
     r"ukrcal|ukrcav|usli u|usao u|ulaz\w* putnik|"
     r"(?:people|persons?|persona|njerez\w*|ljudi)\s+(?:use|ride|board|get on|take|hip\w*|perdor\w*|koristi\w*|ulaz\w*)",
     "passenger boardings", "no column counts passengers or boardings"),
    (r"(?:how many|number of|count of|total|headcount of|numri i|sa|koliko|broj)\s+"
     r"(?:drivers|employees|staff|workers|conductors|inspectors|personnel|shofer\w*|punonjes\w*|vozac\w*|zaposlen\w*|"
     r"radnik\w*|kontrolor\w*|inspektor\w*)|"
     r"(?:drivers?|shofer\w*|vozac\w*|employees|staff|workers)\s+(?:work|employ\w*|are there|hired|punon\w*|zaposl\w*|"
     r"radi|ima|are employed)|numri i (?:shofer|punonjes)\w*|broj (?:vozac|zaposlen|radnik)\w*|"
     r"(?:salary|salaries|wages?|paga|plata)\b",
     "drivers or staff", "no column counts drivers, staff or pay"),
    (r"fleet|rolling stock|vozni park|flot\w*|"
     r"(?:how many|number of|count of)\s+(?:buses|busses|vehicles|coaches)\s+(?:does|do|did)\s+(?:the\s+)?(?:\w+\s+){0,4}?"
     r"(?:have|own|operate|run with|use)\b|"
     r"(?:how many|number of|count of)\s+(?:buses|busses|vehicles|coaches)\s+(?:run|operate|serve|work|are (?:on|used|assigned|"
     r"running|operating))\b|"
     r"(?:buses|busses|vehicles|coaches)\s+(?:are\s+|is\s+)?(?:currently\s+)?(?:in service|operating|operational|owned|"
     r"in operation|available|operate)\b|"
     r"(?:sa|numri i)\s+(?:autobus\w*|automjet\w*)\s+(?:ka|zoteron|posedon|operon|disponon)\s+(?:\w+\s+){0,2}"
     r"(?:kompani\w*|flot\w*|operator\w*|ndermarrj\w*|linj\w*|qyteti)|"
     r"koliko\s+(?:autobus\w*|vozil\w*)\s+(?:ima|poseduje|raspolaze)\s+(?:\w+\s+){0,2}"
     r"(?:kompanij\w*|flot\w*|operater\w*|preduzec\w*|linij\w*|grad\w*)|"
     r"(?<![a-z])(?:own|owns|owned|operates?|operated)\s+(?:\w+\s+){0,3}(?:buses|vehicles|coaches)",
     "fleet size", "no column holds the number of buses or vehicles owned; traffic_counts.csv counts passing vehicles"),
    (r"(?:how old|(?<![a-z])age of|oldest|youngest|newest|average age|mean age|year of (?:manufacture|production)|model year|manufactur\w*|mosh\w*|vjec\w*|vjeter\w*|viti i prodhimit|starost\w*|najstar\w*|najnov\w*|(?<![a-z])star(?:i|a|o|e)\w*|godiste|proizvod\w*)(?:\s+\w+){0,3}?\s+(?:buses|busses|vehicles?|fleet|coach(?:es)?|(?:autobus\w*|automjet\w*|vozil\w*|bus)(?!\w*\s+(?:stop|stanic|stacion|stajal|linj|linij|line|station|route|lane))|flot\w*|vozni)|"
     r"(?:buses|busses|vehicles?|fleet|coach(?:es)?|(?:autobus\w*|automjet\w*|vozil\w*|bus)(?!\w*\s+(?:stop|stanic|stacion|stajal|linj|linij|line|station|route|lane))|flot\w*|vozni)(?:\s+\w+){0,3}?\s+(?:(?<![a-z])age(?![a-z])|(?<![a-z])old(?![a-z])|years old|manufactur\w*|model year|mosh\w*|vjet\w*|vjec\w*|starost\w*|(?<![a-z])star(?:i|a|o|e)\w*|najstar\w*|godiste|proizvod\w*)",
     "vehicle age", "no column holds the age or manufacture year of vehicles"),
    (r"(?<![a-z])fuel|diesel|petrol|gasoline|electric\w*|battery|charging|emission\w*|(?<![a-z])co2|carbon|pollut\w*|"
     r"(?<![a-z])energy|kwh|litres?|liters?|karburant\w*|(?<![a-z])naft\w*|benzin\w*|elektrik\w*|bateri\w*|emision\w*|"
     r"energji\w*|(?<![a-z])litra|gorivo|goriva|dizel\w*|struj\w*|elektri\w*|baterij\w*|emisij\w*|zagadj\w*|energij\w*|"
     r"litar\w*",
     "fuel, energy or emissions", "no column holds fuel, energy or emissions"),
    (r"capacity|(?<![a-z])seats?(?![a-z])|seating|standing room|load factor|occupancy|kapacit\w*|ulese\w*|"
     r"(?<![a-z])vende\w* (?:ulje|per ulje)|sediste|sedist\w*",
     "vehicle capacity", "no column holds seats or capacity"),
    (r"maintenance|repair\w*|(?<![a-z])breakdown(?!\s+(?:of|by|per|in))|(?<![a-z])costs?(?![a-z])|(?<![a-z])cost of|expens\w*|(?<![a-z])prices?(?![a-z])|"
     r"spend\w*|investment\w*|subsid\w*|mirembajtj\w*|riparim\w*|defekt\w*|kosto\w*|shpenz\w*|investim\w*|subvenc\w*|"
     r"odrzavanj\w*|popravk\w*|kvarov\w*|trosk\w*|(?<![a-z])cen[aeu](?![a-z])|investic\w*|kosta\w*|kushton\w*|kushtoj\w*",
     "costs or prices", "no cost, price or maintenance data"),
    (r"(?<![a-z])(?:accident\w*|crash\w*|collision\w*|injur\w*|fatal\w*|casualt\w*|aksident\w*|perplasj\w*|lendim\w*|vdekj\w*|"
     r"nesrec\w*|udes\w*|sudar\w*|povred\w*|poginul\w*)",
     "accidents", "no accident or injury data"),
    (r"wheelchair|accessib\w* (?:bus|vehicle|stop)|low.?floor|wi-?fi|air.?condition\w*|toilet|bike rack|cctv|"
     r"karrige me rrota|aksesibil\w*|(?<![a-z])klim\w*|tualet|invalidsk\w*|pristupacn\w*|toalet",
     "vehicle or stop amenities", "no column holds accessibility or amenities"),
    (r"(?<![a-z])(?:trucks?|lorries|cars?|automobiles?|bicycles?|bikes?|cyclists?|pedestrians?|motorcycles?|motorbikes?|"
     r"taxis?|kamion\w*|biciklet\w*|kembesor\w*|motocikl\w*|automobil\w*|bicikl\w*|pesac\w*|taksi\w*)"
     r"(?![a-z])",
     "vehicle types or pedestrians", "traffic_counts.csv holds one total vehicle count per hour, with no split by "
                                     "vehicle type and no pedestrian counts"),
    (r"(?:length|km|kilomet\w*|distance)\s+(?:of|per)\s+(?:the\s+)?(?:line|route|linj\w*|linij\w*)|"
     r"(?:line|route|linj\w*|linij\w*)\s+(?:length|kilomet\w*)|how long is (?:the )?(?:line|route)|"
     r"gjatesi\w* e (?:linj|rrug)\w*|duzin\w* (?:linij|rut)\w*",
     "line length", "no column holds the length of a line or route"),
    (r"facebook|twitter|instagram|tiktok|social media|rrjet\w* social|drustven\w* mrez|sentiment|raspolozenj|"
     r"opinion polls?|survey|anket\w*",
     "social media or sentiment", "no social media, survey or sentiment data"),
    (r"revenue|(?<![a-z])fares?(?![a-z])|ticket|bilet|cmim|prihod|(?<![a-z])budget|buxhet|profit|salar|paga\b|"
     r"(?<![a-z])karta?\b.{0,12}\bcen",
     "revenue or fares", "no revenue, fare or budget data"),
    (r"income|household|unemploy\w*|employment|children|elderly|gender|ethnic\w*|"
     r"(?:population )?density|age (?:group|distribution)|familj\w*|punesim\w*|papun\w*|femij\w*|dendesi\w*|"
     r"domacinstv\w*|zaposlenost|nezaposlen\w*|deca\b|djece|naseljenost|gustin\w* naselj\w*",
     "zone demographics", "new_zones.geojson holds only name, population estimate, status and year built"),
    (r"(?:resolved|unresolved|status of (?:the )?complaint|severity|priority|satisfaction|(?<![a-z])rating|compensation|refund|"
     r"response time|resolution time|zgjidhur\w*|prioritet\w*|kompens\w*|rimbur\w*|(?<![a-z])resen\w*|kompenzac\w*|povrac\w*)",
     "complaint handling", "complaints.csv holds date, line, stop, category, language and text only"),
]
ABSENT_RX = [(re.compile(p), t, w) for p, t, w in ABSENT]
# Topics a complaint may be ABOUT (its text can mention fares, drivers, fuel ...): skipped in complaint questions
# by absent_quantity and checked against the complaint texts instead.
COMPLAINT_SAFE = {"fuel, energy or emissions", "costs or prices", "accidents", "vehicle or stop amenities",
                  "vehicle types or pedestrians", "vehicle capacity", "fleet size", "vehicle age", "line length",
                  "revenue or fares", "social media or sentiment", "passenger boardings", "drivers or staff",
                  "zone demographics"}


def absent_quantity(q: str, complaint: bool) -> tuple[str, str, str] | None:
    """(topic, why, matched words) when the question asks for a quantity the data does not hold, else None.
    In a complaint question only the complaint-handling check applies here: the complaint text may be about
    anything, so the planner looks the topic up in the texts (see complaints())."""
    for rx, topic, why in ABSENT_RX:
        if complaint and topic in COMPLAINT_SAFE:
            continue
        m = rx.search(q)
        if m:
            return topic, why, m.group(0)
    return None
