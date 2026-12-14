"""Careful number parsing, unit conversion and formatting.

Small LLMs are unreliable at arithmetic and units, so all of it lives here.
Percent helpers (pct_change, share, cagr) return percentage points, e.g. 12.5
means 12.5 %.
"""
from __future__ import annotations

import math
import re
from typing import Any

# ---------------------------------------------------------------------------
# parse_number
# ---------------------------------------------------------------------------

_SPACES = "\u00a0\u202f\u2009\u2007\u2002\u2003\u2008\u200a\u2005\u2006\u2004\u3000"
_MINUS = "-\u2212\u2012\u2013\u2014"  # hyphen-minus, minus sign, dashes (as escapes)
_CUR = r"(?:[\u20ac$\u20b4\u00a3]|[A-Za-z]{3}\.?|\u0434\u0435\u043d\.?)"  # symbol, ISO code, ден

# a number token: grouped by single spaces ("1 234,5") or plain with . and ,
_TOKEN_RE = re.compile(r"\d{1,3}(?: \d{3})+(?:[.,]\d+)*(?![\d])|\d[\d.,]*|[.,]\d+")
_EXP_RE = re.compile(r"[eE][-+]?\d+(?![A-Za-z])")
_NEG_PREFIX_RE = re.compile(r"(?:^|[\s(\[:=\u20ac$\u20b4\u00a3])[" + _MINUS + r"]\s*" + _CUR + r"?\s*$")
_SUFFIXES: list[tuple[re.Pattern[str], float]] = [
    (re.compile(r"^\s*(?:bn|bln|billions?|mld|mrd|milliards?|miliard\w*|milijard\w*|"
                r"млрд|милијард\w*|милиард\w*|миллиард\w*|мільярд\w*)\b", re.I), 1e9),
    (re.compile(r"^\s*(?:mln|mn|mio|millions?|mil|milion\w*|"
                r"млн|мил|милион\w*|миллион\w*|мільйон\w*)\b", re.I), 1e6),
    (re.compile(r"^\s*(?:k|thousands?|tis|tys|mij[eë]|hilj\w*|"
                r"тис(?:яч\w*)?|тыс(?:яч\w*)?|хил|хиляд\w*|хиљ\w*)\b", re.I), 1e3),
    (re.compile(r"^(?:M)(?![A-Za-z])"), 1e6),  # glued "2.5M" only
]


def _interpret(tok: str, dot_thousands: bool) -> float | None:
    """Turn a numeric token (with . , separators) into a float."""
    tok = tok.replace(" ", "").rstrip(".,")
    if not tok or not any(c.isdigit() for c in tok):
        return None
    dots, commas = tok.count("."), tok.count(",")
    if dots and commas:
        dec = "." if tok.rfind(".") > tok.rfind(",") else ","
        thou = "," if dec == "." else "."
        return float(tok.replace(thou, "").replace(dec, "."))
    sep = "." if dots else ("," if commas else "")
    if not sep:
        return float(tok)
    n = tok.count(sep)
    if n > 1:  # "1,234,567" or "1.234.567" -> thousands
        if re.fullmatch(r"\d{1,3}(?:" + re.escape(sep) + r"\d{3})+", tok):
            return float(tok.replace(sep, ""))
        # odd grouping: treat the last separator as decimal, earlier ones as thousands
        head, _, tail = tok.rpartition(sep)
        return float(head.replace(sep, "") + "." + tail)
    head, tail = tok.split(sep)
    if re.fullmatch(r"[1-9]\d{0,2}", head) and len(tail) == 3:
        if sep == "," or dot_thousands:  # "1,234" -> 1234 ; "1.234" -> 1.234 unless told
            return float(head + tail)
    return float(head + "." + tail) if head else float("0." + tail)


def parse_number(s: Any, dot_thousands: bool = False) -> float | None:
    """Parse the first number in `s`; None if there is none.

    "12%" -> 12.0 (percent sign dropped), "(3.2)" -> -3.2, "1.5k" -> 1500,
    "1,234" -> 1234 but "1,5" -> 1.5. A lone "1.234" is a decimal unless
    dot_thousands=True. Currency and units around the number are ignored.
    """
    if s is None or isinstance(s, bool):
        return None
    if isinstance(s, (int, float)):
        return None if isinstance(s, float) and math.isnan(s) else float(s)
    text = str(s)
    for ch in _SPACES:
        text = text.replace(ch, " ")
    text = text.strip()
    m = _TOKEN_RE.search(text)
    if not m:
        return None
    try:
        val = _interpret(m.group(0), dot_thousands)
    except (ValueError, OverflowError):  # malformed token such as "21.40542.005": never raise
        return None
    if val is None:
        return None
    rest = text[m.end():]
    em = _EXP_RE.match(rest)
    if em:
        exp_txt = em.group(0)[1:]
        if len(exp_txt.lstrip("+-").lstrip("0")) > 3:   # also avoids int() on a huge digit string
            return None
        exp = int(exp_txt)
        if abs(exp) > 308:   # outside the float range: never build 10**n
            return None
        val *= 10.0 ** exp
        rest = rest[em.end():]
    for pat, mult in _SUFFIXES:
        if pat.match(rest):
            val *= mult
            break
    if not math.isfinite(val):   # "9" * 400, 1e308 mln: inf must not leak into sums
        return None
    prefix = text[: m.start()]
    neg = bool(_NEG_PREFIX_RE.search(prefix)) or bool(re.fullmatch(r"\(\s*[^()]*\)", text))
    return -val if neg else val


# ---------------------------------------------------------------------------
# unit conversion
# ---------------------------------------------------------------------------

# dimension -> {canonical: factor to base unit}; aliases map to canonical
_DIMS: dict[str, dict[str, float]] = {
    "area": {"m2": 1.0, "ha": 1e4, "km2": 1e6, "cm2": 1e-4, "sqft": 0.09290304,
             "acre": 4046.8564224, "sqmi": 2589988.110336, "sqyd": 0.83612736},
    "length": {"m": 1.0, "km": 1e3, "cm": 1e-2, "mm": 1e-3, "mi": 1609.344,
               "ft": 0.3048, "yd": 0.9144, "in": 0.0254},
    "energy": {"j": 1.0, "kj": 1e3, "mj": 1e6, "gj": 1e9, "tj": 1e12, "wh": 3600.0,
               "kwh": 3.6e6, "mwh": 3.6e9, "gwh": 3.6e12, "twh": 3.6e15,
               "toe": 41.868e9, "ktoe": 41.868e12, "kcal": 4184.0, "btu": 1055.05585262},
    "power": {"w": 1.0, "kw": 1e3, "mw": 1e6, "gw": 1e9},
    "mass": {"kg": 1.0, "g": 1e-3, "t": 1e3, "lb": 0.45359237},
    "co2": {"kgco2": 1.0, "gco2": 1e-3, "tco2": 1e3, "ktco2": 1e6, "mtco2": 1e9},
    "volume": {"m3": 1.0, "l": 1e-3, "ml": 1e-6, "hl": 0.1, "cm3": 1e-6, "ft3": 0.028316846592},
    "time": {"s": 1.0, "min": 60.0, "h": 3600.0, "day": 86400.0, "week": 604800.0,
             "month": 365.25 * 86400 / 12, "year": 365.25 * 86400},
    "fraction": {"fraction": 1.0, "percent": 0.01, "permille": 0.001},
}

_ALIASES: dict[str, str] = {
    "m2": "m2", "sqm": "m2", "sqmeter": "m2", "sqmeters": "m2", "sqmetre": "m2", "sqmetres": "m2",
    "squaremeter": "m2", "squaremeters": "m2", "squaremetre": "m2", "squaremetres": "m2", "msq": "m2",
    "ha": "ha", "hectare": "ha", "hectares": "ha",
    "km2": "km2", "sqkm": "km2", "squarekilometer": "km2", "squarekilometers": "km2",
    "squarekilometre": "km2", "squarekilometres": "km2",
    "cm2": "cm2", "sqcm": "cm2",
    "sqft": "sqft", "ft2": "sqft", "squarefeet": "sqft", "squarefoot": "sqft", "sf": "sqft",
    "acre": "acre", "acres": "acre", "sqmi": "sqmi", "mi2": "sqmi", "squaremile": "sqmi", "squaremiles": "sqmi",
    "sqyd": "sqyd", "yd2": "sqyd",
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "km": "km", "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "cm": "cm", "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "mi": "mi", "mile": "mi", "miles": "mi", "ft": "ft", "foot": "ft", "feet": "ft",
    "yd": "yd", "yard": "yd", "yards": "yd", "in": "in", "inch": "in", "inches": "in",
    "j": "j", "joule": "j", "joules": "j", "kj": "kj", "mj": "mj", "gj": "gj", "tj": "tj",
    "wh": "wh", "kwh": "kwh", "mwh": "mwh", "gwh": "gwh", "twh": "twh",
    "toe": "toe", "ktoe": "ktoe", "kcal": "kcal", "btu": "btu",
    "w": "w", "watt": "w", "watts": "w", "kw": "kw", "kilowatt": "kw", "kilowatts": "kw",
    "mw": "mw", "megawatt": "mw", "megawatts": "mw", "gw": "gw", "gigawatt": "gw",
    "kg": "kg", "kilogram": "kg", "kilograms": "kg", "kilo": "kg", "g": "g", "gram": "g", "grams": "g",
    "t": "t", "tonne": "t", "tonnes": "t", "ton": "t", "tons": "t", "mt": "t", "metricton": "t",
    "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
    "kgco2": "kgco2", "kgco2e": "kgco2", "kgco2eq": "kgco2", "gco2": "gco2", "gco2e": "gco2",
    "tco2": "tco2", "tco2e": "tco2", "tco2eq": "tco2", "ktco2": "ktco2", "ktco2e": "ktco2",
    "mtco2": "mtco2", "mtco2e": "mtco2",
    "m3": "m3", "cbm": "m3", "cubicmeter": "m3", "cubicmeters": "m3", "cubicmetre": "m3", "cubicmetres": "m3",
    "l": "l", "liter": "l", "liters": "l", "litre": "l", "litres": "l", "lt": "l",
    "ml": "ml", "milliliter": "ml", "millilitre": "ml", "hl": "hl", "cm3": "cm3", "ft3": "ft3",
    "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "min": "min", "mins": "min", "minute": "min", "minutes": "min",
    "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
    "day": "day", "days": "day", "d": "day", "week": "week", "weeks": "week",
    "month": "month", "months": "month", "year": "year", "years": "year", "yr": "year", "yrs": "year", "a": "year",
    "%": "percent", "pct": "percent", "percent": "percent", "percentage": "percent", "perc": "percent",
    "permille": "permille", "\u2030": "permille",
    "fraction": "fraction", "ratio": "fraction", "share": "fraction", "unit": "fraction", "1": "fraction",
    # Cyrillic spellings (Ukrainian кВт·год, Macedonian/Serbian кВч, кВх) after _norm_unit drops the dots.
    "втгод": "wh", "квтгод": "kwh",
    "мвтгод": "mwh", "гвтгод": "gwh",
    "квч": "kwh", "мвч": "mwh", "гвч": "gwh",
    "квх": "kwh", "мвх": "mwh", "гвх": "gwh",
    "квт": "kw", "мвт": "mw",
    "м2": "m2", "км2": "km2", "км": "km", "м": "m", "га": "ha",
    "т": "t", "кг": "kg", "м3": "m3", "л": "l",
}

_DISPLAY = {"wh": "Wh", "kwh": "kWh", "mwh": "MWh", "gwh": "GWh", "twh": "TWh", "kw": "kW", "mw": "MW",
            "gw": "GW", "w": "W", "j": "J", "kj": "kJ", "mj": "MJ", "gj": "GJ", "tj": "TJ"}

_UNIT_INDEX: dict[str, tuple[str, str]] = {}
for _dim, _units in _DIMS.items():
    for _u in _units:
        _UNIT_INDEX[_u] = (_dim, _u)
for _alias, _canon in _ALIASES.items():
    for _dim, _units in _DIMS.items():
        if _canon in _units:
            _UNIT_INDEX[_alias] = (_dim, _canon)


def _norm_unit(u: str) -> str:
    u = str(u).strip().lower()
    u = u.replace("\u00b2", "2").replace("\u00b3", "3").replace("\u00b2", "2").replace("co\u2082", "co2")
    u = u.replace("\u2082", "2").replace("\u00b5", "u")
    u = re.sub(r"[\s._^*()\-·∙⋅ꞏ•]+", "", u)
    return u


def is_unit(unit: str) -> bool:
    """True for a known unit or rate ('kWh/m2', 'km'); False for a word like 'Skopje'."""
    try:
        return all(_lookup(p) for p in str(unit).split("/")) and bool(str(unit).strip())
    except ValueError:
        return False


def english_unit(unit: str) -> str:
    """'МВт·год' -> 'MWh', 'м²' -> 'm2', 'kWh/m2' kept; an unknown unit is returned unchanged."""
    if not unit or not str(unit).strip():
        return ""
    parts = str(unit).split("/")
    out = []
    for p in parts:
        try:
            canon = _lookup(p)[1]
        except ValueError:
            return str(unit).strip()
        out.append(_DISPLAY.get(canon, canon))
    return "/".join(out)


def _lookup(unit: str) -> tuple[str, str]:
    key = _norm_unit(unit)
    if key in _UNIT_INDEX:
        return _UNIT_INDEX[key]
    raise ValueError(f"unknown unit: {unit!r}")


def _factor(frm: str, to: str) -> float:
    """Multiplier turning a value in `frm` into `to` (handles rates like kWh/m2)."""
    if "/" in str(frm) or "/" in str(to):
        fn, _, fd = str(frm).partition("/")
        tn, _, td = str(to).partition("/")
        if (not fd) != (not td):
            raise ValueError(f"incompatible units: {frm!r} -> {to!r}")
        num = _factor(fn, tn)
        return num / _factor(fd, td) if fd else num
    fdim, fcanon = _lookup(frm)
    tdim, tcanon = _lookup(to)
    if fdim != tdim:
        raise ValueError(f"incompatible units: {frm!r} ({fdim}) -> {to!r} ({tdim})")
    return _DIMS[fdim][fcanon] / _DIMS[tdim][tcanon]


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Convert `value` between units of the same dimension.

    Rates like "kWh/m2" -> "MWh/ha" are supported. Raises ValueError on unknown
    or incompatible units (e.g. m2 -> kWh). A year is 365.25 days.
    """
    return float(value) * _factor(from_unit, to_unit)


def unit_dimension(unit: str) -> str:
    """Dimension name of a unit ("area", "energy", ...), for diagnostics."""
    return _lookup(unit)[0]


# ---------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------

def _is_int(x: float) -> bool:
    return abs(x - round(x)) < 1e-9 * max(1.0, abs(x))


def _default_decimals(x: float) -> int:
    ax = abs(x)
    if ax >= 1 or ax == 0:
        return 2
    return max(2, 1 - math.floor(math.log10(ax)))


def _unit_suffix(unit: str) -> str:
    if not unit:
        return ""
    return unit if unit.startswith("%") else " " + unit


def fmt_number(x: float, decimals: int | None = None, unit: str = "") -> str:
    """Format with thousands commas. Integers stay integers.

    decimals=None: integer-valued -> no decimals, else 2 decimals (more for
    numbers below 1) with trailing zeros removed. An explicit `decimals` is
    always honoured exactly.
    """
    x = float(x)
    if math.isnan(x) or math.isinf(x):
        return str(x) + _unit_suffix(unit)
    if decimals is None:
        if _is_int(x):
            body = f"{round(x):,}"
        else:
            body = f"{x:,.{_default_decimals(x)}f}".rstrip("0").rstrip(".")
    else:
        body = f"{x:,.{max(0, int(decimals))}f}"
    if body.lstrip("-").replace(",", "").replace(".", "").strip("0") == "":
        body = body.lstrip("-")  # no "-0.00"
    return body + _unit_suffix(unit)


def _exact_str(x: float) -> str:
    dec = 6 if abs(x) >= 1e-2 else 10
    s = f"{x:,.{dec}f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-") else "0"


def fmt_with_exact(x: float, decimals: int | None = None, unit: str = "") -> str:
    """Rounded text plus the exact value when rounding changed it.

    fmt_with_exact(1234.567, 1, "m\u00b2") -> "1,234.6 m\u00b2 (exact 1,234.567)"
    """
    x = float(x)
    shown = fmt_number(x, decimals, unit)
    if math.isnan(x) or math.isinf(x):
        return shown
    d = decimals if decimals is not None else (0 if _is_int(x) else _default_decimals(x))
    if round(x, d) != x and abs(round(x, d) - x) > 1e-12:
        return f"{shown} (exact {_exact_str(x)})"
    return shown


# ---------------------------------------------------------------------------
# percent helpers (results in percentage points)
# ---------------------------------------------------------------------------

def pct_change(old: float, new: float) -> float:
    """(new - old) / |old| * 100. ValueError if old is 0."""
    if old == 0:
        raise ValueError("pct_change: old value is 0")
    return (new - old) / abs(old) * 100.0


def share(part: float, total: float) -> float:
    """part / total * 100. ValueError if total is 0."""
    if total == 0:
        raise ValueError("share: total is 0")
    return part / total * 100.0


def cagr(start: float, end: float, years: float) -> float:
    """Compound annual growth rate in percent."""
    if years <= 0:
        raise ValueError("cagr: years must be > 0")
    if start <= 0 or end < 0:
        raise ValueError("cagr: start must be > 0 and end >= 0")
    return ((end / start) ** (1.0 / years) - 1.0) * 100.0
