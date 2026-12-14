"""Safe, JSON-driven query engine over a pandas DataFrame (no eval/exec).

Spec example:
  {"filters": [{"column": "Type", "op": "==", "value": "Bus"}],
   "group_by": ["Operator"],
   "agg": {"column": "Length (km)", "func": "sum"},
   "sort": {"column": "sum_Length (km)", "desc": true}, "limit": 5,
   "select": ["Name", "Type"]}
"""
from __future__ import annotations

import difflib
import re
from datetime import date, datetime
import unicodedata
from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np
import pandas as pd

from cityqa.numbers import parse_number

LOCATOR_COL = "__locator__"
OPS = ("==", "!=", ">", ">=", "<", "<=", "contains", "in", "not_null", "is_null")
FUNCS = ("count", "sum", "mean", "median", "min", "max", "nunique", "list")
MAX_ROWS_USED = 500
DEFAULT_LIST_LIMIT = 50
_NUMERIC_LIKE = 0.6  # share of parseable cells for a text column to count as numeric


class QueryError(ValueError):
    """Bad spec or unknown column."""


@dataclass
class QueryResult:
    value: Any
    rows_used: list[Any] = field(default_factory=list)
    explanation: str = ""
    warnings: list[str] = field(default_factory=list)
    n_rows: int = 0  # rows that passed the filters

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# normalisation and fuzzy matching
# ---------------------------------------------------------------------------

_SPECIAL = {"\u0111": "d", "\u0142": "l", "\u00f8": "o", "\u0131": "i", "\u00df": "ss", "\u00e6": "ae"}


def norm_text(s: Any) -> str:
    """Casefold, strip Latin accents (Cyrillic kept as is), punctuation/underscores -> one space."""
    chars: list[str] = []
    for ch in str(s):
        if ord(ch) < 0x250 or 0x1E00 <= ord(ch) <= 0x1EFF:
            d = unicodedata.normalize("NFKD", ch)
            chars.append("".join(c for c in d if not unicodedata.combining(c)))
        else:
            chars.append(ch)
    text = "".join(chars).casefold()
    for k, v in _SPECIAL.items():
        text = text.replace(k, v)
    text = re.sub(r"[\W_]+", " ", text)
    return " ".join(text.split())


def _match_name(name: str, names: list[str], what: str, warnings: list[str]) -> str:
    """Resolve `name` to one of `names` (exact, normalised, whole-word, difflib)."""
    if name in names:
        return name
    n = norm_text(name)
    norms = {c: norm_text(c) for c in names}
    for c, cn in norms.items():
        if cn == n:
            return c
    squashed = n.replace(" ", "")
    for c, cn in norms.items():
        if cn.replace(" ", "") == squashed:
            return c
    words = [c for c, cn in norms.items() if n and re.search(rf"(?:^| ){re.escape(n)}(?: |$)", cn)]
    if len(words) == 1:
        warnings.append(f"{what} {name!r} matched to {words[0]!r} (partial)")
        return words[0]
    close = difflib.get_close_matches(n, list(norms.values()), n=1, cutoff=0.75)
    if close:
        c = next(k for k, v in norms.items() if v == close[0])
        warnings.append(f"{what} {name!r} fuzzy-matched to {c!r}")
        return c
    raise QueryError(f"unknown {what} {name!r}; available: {names}")


# ---------------------------------------------------------------------------
# value coercion
# ---------------------------------------------------------------------------

def _is_blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip())


def _numeric(s: pd.Series) -> tuple[pd.Series, int]:
    """Coerce to float. Returns (floats, number of non-blank cells that failed to parse)."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype(float), 0
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float), 0
    vals = [np.nan if _is_blank(v) else (parse_number(v) if parse_number(v) is not None else np.nan)
            for v in s.tolist()]
    out = pd.Series(vals, index=s.index, dtype=float)
    failed = int((out.isna() & ~s.map(_is_blank)).sum())
    return out, failed


_ISO_DATE = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\.?(?:[ T]\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?$")
_DMY_DATE = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\.?(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?$")


def _parse_date(v: Any) -> float | None:
    """A date as a day number (ordinal), or None. Reads 2023-05-01, 15.03.2022, 15/03/2022 (day first)
    and date objects; plain numbers and other text give None."""
    if isinstance(v, datetime):
        return float(v.toordinal())
    if isinstance(v, date):
        return float(v.toordinal())
    if not isinstance(v, str):
        return None
    t = v.strip()
    m = _ISO_DATE.match(t)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m = _DMY_DATE.match(t)
        if not m:
            return None
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if mo > 12 >= d:   # 03/15/2022: month first
            d, mo = mo, d
    try:
        return float(date(y, mo, d).toordinal())
    except ValueError:
        return None


def _date_like(s: pd.Series) -> bool:
    """A text column whose non-blank cells are mostly dates (so it is not a number column)."""
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
        return False
    nonblank = s[~s.map(_is_blank)].head(500)
    if nonblank.empty:
        return False
    return sum(_parse_date(v) is not None for v in nonblank.tolist()) / len(nonblank) >= _NUMERIC_LIKE


def _date_numbers(s: pd.Series) -> pd.Series:
    days = [None if _is_blank(v) else _parse_date(v) for v in s.tolist()]
    return pd.Series([np.nan if d is None else d for d in days], index=s.index, dtype=float)


def _numeric_like(s: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return True
    if pd.api.types.is_datetime64_any_dtype(s):
        return False
    if _date_like(s):   # "2023-05-01", "15.03.2022": parse_number would read only the first number
        return False
    nonblank = s[~s.map(_is_blank)]
    if nonblank.empty:
        return False
    nums, failed = _numeric(nonblank)
    # A cell only counts as a number if little text surrounds it: "120 m2" yes, "School No. 5" no.
    looks = sum(1 for v, n in zip(nonblank.tolist(), nums.tolist())
                if not np.isnan(n) and _mostly_number(v))
    return looks / len(nonblank) >= _NUMERIC_LIKE


_NON_NUMBER = re.compile(r"[\d\s.,%()+\-−  ]")


def _mostly_number(v: object) -> bool:
    if not isinstance(v, str):
        return True
    rest = _NON_NUMBER.sub("", v)
    return len(rest) <= 6 and len(rest) <= max(1, len(v.strip())) * 0.5


def _as_number(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    if isinstance(v, str):
        return parse_number(v)
    return None


def _py(v: Any) -> Any:
    """numpy / pandas scalar -> plain Python."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        v = float(v)
    if isinstance(v, float):
        return None if np.isnan(v) else v
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if v is pd.NaT or v is pd.NA:
        return None
    return v


def _tidy(x: float) -> Any:
    """Integer-valued floats become int (counts, sums of whole numbers)."""
    if isinstance(x, float) and np.isfinite(x) and x == int(x) and abs(x) < 1e15:
        return int(x)
    return x


# ---------------------------------------------------------------------------
# filters
# ---------------------------------------------------------------------------

def _str_norm_series(s: pd.Series) -> pd.Series:
    return s.map(lambda v: "" if _is_blank(v) else norm_text(v))


# A comma only separates items when a space follows: "12,5" is a decimal comma, "1, 7, 12" a list.
_LIST_SEP = re.compile(r"\s*(?:[;|]|,\s)\s*")


def _list_valued(s: pd.Series) -> bool:
    """Cells like '1, 7, 12' or 'A;B': a column of delimited lists (bus lines serving a stop)."""
    vals = [v for v in s.tolist() if isinstance(v, str) and v.strip()]
    if len(vals) < 2:
        return False
    split = [[p for p in _LIST_SEP.split(v.strip()) if p] for v in vals]
    multi = [ps for ps in split if len(ps) > 1]
    if len(multi) / len(vals) < 0.2:
        return False
    # Items are short codes ('4', 'N1', 'A'), not 'Smith, John' or 'Partizanska, 12'.
    parts = [p for ps in multi for p in ps]
    return sum(1 for p in parts if len(p) <= 4) / len(parts) >= 0.8


def _eq_mask(s: pd.Series, value: Any, col: str, warnings: list[str]) -> pd.Series:
    if not isinstance(value, (list, tuple, set, dict)) and not _is_blank(value) and _list_valued(s):
        target = norm_text(value)
        mask = s.map(lambda v: not _is_blank(v) and target in {norm_text(p) for p in _LIST_SEP.split(str(v)) if p})
        if mask.any():
            return mask.astype(bool)
    if _date_like(s) and _parse_date(value) is not None:
        return pd.Series(_date_numbers(s).to_numpy() == _parse_date(value), index=s.index)
    num = _as_number(value)
    if num is not None and _numeric_like(s):
        nums, _ = _numeric(s)
        return pd.Series(np.isclose(nums.to_numpy(), num, rtol=1e-9, atol=1e-9), index=s.index)
    if pd.api.types.is_datetime64_any_dtype(s):
        try:
            return s == pd.to_datetime(value)
        except Exception:
            return pd.Series(False, index=s.index)
    ns = _str_norm_series(s)
    target = norm_text(value)
    mask = ns == target
    if mask.any() or not target:
        return mask
    uniq = [u for u in ns.unique() if u]
    close = difflib.get_close_matches(target, uniq, n=1, cutoff=0.85)
    if close:
        shown = s[ns == close[0]].iloc[0]
        warnings.append(f"value {value!r} fuzzy-matched to {shown!r} in column {col!r}")
        return ns == close[0]
    warnings.append(f"no value in column {col!r} matches {value!r}")
    return mask


def _filter_mask(df: pd.DataFrame, f: dict[str, Any], warnings: list[str]) -> tuple[pd.Series, str]:
    if not isinstance(f, dict) or "column" not in f or "op" not in f:
        raise QueryError(f"filter needs 'column' and 'op': {f!r}")
    col = _match_name(str(f["column"]), list(map(str, df.columns)), "column", warnings)
    op = str(f["op"]).strip()
    op = {"=": "==", "eq": "==", "ne": "!=", "gt": ">", "gte": ">=", "lt": "<", "lte": "<=",
          "isin": "in", "notnull": "not_null", "isnull": "is_null"}.get(op.lower(), op)
    if op not in OPS:
        raise QueryError(f"unknown op {op!r}; allowed: {list(OPS)}")
    s = df[col]
    value = f.get("value")
    idx = df.index
    if op == "not_null":
        return ~s.map(_is_blank), f"{col} is not null"
    if op == "is_null":
        return s.map(_is_blank), f"{col} is null"
    if op in (">", ">=", "<", "<="):
        if pd.api.types.is_datetime64_any_dtype(s):
            ref = pd.to_datetime(value)
            vals = s
        elif _date_like(s) and _parse_date(value) is not None:
            ref, vals, failed = _parse_date(value), _date_numbers(s), 0
        else:
            ref = _as_number(value)
            if ref is None:
                raise QueryError(f"{op} needs a numeric value, got {value!r}")
            vals, failed = _numeric(s)
            if failed:
                warnings.append(f"{failed} non-numeric value(s) in {col!r} skipped")
        mask = {">": vals > ref, ">=": vals >= ref, "<": vals < ref, "<=": vals <= ref}[op]
        return mask.fillna(False), f"{col} {op} {value!r}"
    if op == "contains":
        target = norm_text(value)
        mask = _str_norm_series(s).map(lambda x: target in x)
        return mask, f"{col} contains {value!r}"
    if op == "in":
        values = value if isinstance(value, (list, tuple, set)) else [value]
        mask = pd.Series(False, index=idx)
        for v in values:
            mask = mask | _eq_mask(s, v, col, warnings)
        return mask, f"{col} in {list(values)!r}"
    mask = _eq_mask(s, value, col, warnings)
    if op == "==":
        return mask, f"{col} == {value!r}"
    return ~mask, f"{col} != {value!r}"


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def _agg_series(s: pd.Series, func: str, warnings: list[str], col: str, note: bool = True) -> Any:
    if func == "count":
        return int((~s.map(_is_blank)).sum())
    if func == "nunique":
        return int(s[~s.map(_is_blank)].map(norm_text).nunique())
    if func == "list":
        seen: list[Any] = []
        for v in s.tolist():
            if not _is_blank(v) and _py(v) not in seen:
                seen.append(_py(v))
        return seen
    if func in ("min", "max", "sum", "mean", "median") and _date_like(s):
        if func in ("sum", "mean", "median"):
            warnings.append(f"column {col!r} holds dates, {func} is not meaningful")
            return None
        vals = s[~s.map(_is_blank)]
        days = _date_numbers(vals).dropna()
        if days.empty:
            return None
        return _py(vals.loc[days.idxmin() if func == "min" else days.idxmax()])   # the original text
    if func in ("min", "max") and not _numeric_like(s):
        vals = s[~s.map(_is_blank)]
        if vals.empty:
            return None
        return _py(vals.min() if func == "min" else vals.max())
    nums, failed = _numeric(s)
    if failed and note:
        warnings.append(f"{failed} non-numeric value(s) in {col!r} skipped")
    nums = nums.dropna()
    if nums.empty:
        return None
    r = float(getattr(nums, func)())
    return _tidy(r) if func in ("sum", "min", "max") else r


def _sort_df(df: pd.DataFrame, col: str, desc: bool) -> pd.DataFrame:
    s = df[col]
    if _numeric_like(s):
        key, _ = _numeric(s)
        order = key.sort_values(ascending=not desc, na_position="last").index
        return df.loc[order]
    if _date_like(s):
        order = _date_numbers(s).sort_values(ascending=not desc, na_position="last", kind="stable").index
        return df.loc[order]
    return df.sort_values(col, ascending=not desc, na_position="last", kind="stable")


def _locators(df: pd.DataFrame) -> list[Any]:
    base = df[LOCATOR_COL].tolist() if LOCATOR_COL in df.columns else df.index.tolist()
    return [_py(v) for v in base][:MAX_ROWS_USED]


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------

def run_query(df: pd.DataFrame, spec: dict[str, Any]) -> QueryResult:
    """Execute a JSON spec on `df`. Raises QueryError (a ValueError) on bad specs."""
    if not isinstance(spec, dict):
        raise QueryError("spec must be a JSON object")
    warnings: list[str] = []
    cols = list(map(str, df.columns))
    if cols != list(df.columns):
        df = df.copy()
        df.columns = cols
    work = df

    conds: list[str] = []
    mask = pd.Series(True, index=work.index)
    for f in spec.get("filters") or []:
        m, text = _filter_mask(work, f, warnings)
        mask &= m.reindex(work.index, fill_value=False)
        conds.append(text)
    work = work[mask]
    n_rows = len(work)
    where = f" where {' and '.join(conds)}" if conds else ""

    group_by = [_match_name(str(g), cols, "column", warnings) for g in (spec.get("group_by") or [])]
    agg = spec.get("agg") or ({"func": "count"} if group_by else None)
    sort = spec.get("sort")
    limit = spec.get("limit")
    if limit is not None:
        limit = int(limit)
        if limit < 0:
            raise QueryError("limit must be >= 0")
    select = [_match_name(str(c), cols, "column", warnings) for c in (spec.get("select") or [])]

    if agg:
        func = str(agg.get("func", "count")).lower()
        if func not in FUNCS:
            raise QueryError(f"unknown agg func {func!r}; allowed: {list(FUNCS)}")
        acol = agg.get("column")
        if acol in (None, "", "*"):
            if func != "count":
                raise QueryError(f"agg func {func!r} needs a column")
            acol = None
        else:
            acol = _match_name(str(acol), cols, "column", warnings)
        label = f"{func}_{acol}" if acol else "count"
        what = f"{func} of {acol!r}" if acol else "count of rows"

        if not group_by:
            if acol is None:
                value: Any = n_rows
            else:
                value = _agg_series(work[acol], func, warnings, acol)
            rows_used_df = work
            if func in ("min", "max") and value is not None and acol and _numeric_like(work[acol]):
                nums, _ = _numeric(work[acol])
                rows_used_df = work[np.isclose(nums.to_numpy(), float(value))]
            elif func in ("min", "max") and value is not None and acol and _date_like(work[acol]):
                rows_used_df = work[_date_numbers(work[acol]).to_numpy() == _parse_date(value)]
            expl = f"{what} over {n_rows} rows{where}"
            return QueryResult(value, _locators(rows_used_df), expl, warnings, n_rows)

        records: list[dict[str, Any]] = []
        for key, part in work.groupby(group_by, dropna=True, sort=True):
            key = key if isinstance(key, tuple) else (key,)
            rec = {g: _py(k) for g, k in zip(group_by, key)}
            if acol is None:
                rec[label] = len(part)
            else:
                rec[label] = _agg_series(part[acol], func, warnings, acol, note=False)
            records.append(rec)
        if acol is not None and func not in ("count", "nunique", "list"):
            _, failed = _numeric(work[acol])
            if failed:
                warnings.append(f"{failed} non-numeric value(s) in {acol!r} skipped")
        out = pd.DataFrame(records, columns=group_by + [label])
        expl = f"{what} over {n_rows} rows{where}, grouped by {', '.join(map(repr, group_by))}"
        if sort:
            names = list(out.columns)
            raw = str(sort.get("column", label))
            scol = label if raw.lower() in ("agg", "value", label.lower()) else _match_name(raw, names, "sort column", warnings)
            out = _sort_df(out, scol, bool(sort.get("desc", False)))
            expl += f", sorted by {scol!r} {'descending' if sort.get('desc') else 'ascending'}"
        if limit is not None:
            out = out.head(limit)
            expl += f", first {limit}"
        used = work[work[group_by].apply(tuple, axis=1).isin(out[group_by].apply(tuple, axis=1))] if len(out) else work.iloc[0:0]
        value = [{k: _py(v) for k, v in r.items()} for r in out.to_dict("records")]
        return QueryResult(value, _locators(used), expl, warnings, n_rows)

    # plain row listing (optionally sorted / limited / projected)
    expl = f"rows{where}"
    if sort:
        scol = _match_name(str(sort.get("column", "")), cols, "sort column", warnings)
        work = _sort_df(work, scol, bool(sort.get("desc", False)))
        expl += f", sorted by {scol!r} {'descending' if sort.get('desc') else 'ascending'}"
    if limit is None and len(work) > DEFAULT_LIST_LIMIT:
        warnings.append(f"result truncated to {DEFAULT_LIST_LIMIT} of {len(work)} rows")
        limit = DEFAULT_LIST_LIMIT
    if limit is not None:
        work = work.head(limit)
        expl += f", first {limit}"
    show = select or [c for c in cols if c != LOCATOR_COL]
    value = [{c: _py(v) for c, v in r.items()} for r in work[show].to_dict("records")]
    return QueryResult(value, _locators(work), f"{expl} ({n_rows} matched)", warnings, n_rows)


# ---------------------------------------------------------------------------
# schema text for prompts
# ---------------------------------------------------------------------------

def _short(v: Any, n: int = 40) -> str:
    t = str(v)
    return t if len(t) <= n else t[: n - 1] + "..."


def describe_df(df: pd.DataFrame, max_values: int = 8) -> str:
    """Compact schema for an LLM prompt: columns, kinds, examples, distinct counts."""
    lines = [f"{len(df)} rows, {len(df.columns)} columns"]
    for c in df.columns:
        if c == LOCATOR_COL:
            continue
        s = df[c]
        nonblank = s[~s.map(_is_blank)]
        n_null = len(s) - len(nonblank)
        if pd.api.types.is_bool_dtype(s):
            kind = "bool"
        elif pd.api.types.is_datetime64_any_dtype(s):
            kind = "date"
        elif pd.api.types.is_integer_dtype(s):
            kind = "integer"
        elif pd.api.types.is_numeric_dtype(s):
            kind = "number"
        elif _numeric_like(s):
            kind = "number stored as text"
        elif _date_like(s):
            kind = "date stored as text"
        else:
            kind = "text"
        info = f"- {c!r} ({kind})"
        if nonblank.empty:
            info += ": all empty"
        elif kind.startswith("number") or kind in ("integer",):
            nums, _ = _numeric(nonblank)
            nums = nums.dropna()
            ex = ", ".join(_short(v, 20) for v in nonblank.head(3).tolist())
            info += f": range {_fmt_num(nums.min())} to {_fmt_num(nums.max())}; e.g. {ex}"
        else:
            nuniq = int(nonblank.astype(str).nunique())
            if nuniq <= max(max_values, 1) * 2 and nuniq < len(nonblank):
                vc = nonblank.astype(str).value_counts().head(max_values)
                vals = ", ".join(f"{_short(k)} ({v})" for k, v in vc.items())
                info += f": {nuniq} distinct: {vals}"
            else:
                ex = ", ".join(_short(v) for v in nonblank.astype(str).drop_duplicates().head(min(max_values, 4)))
                info += f": {nuniq} distinct; e.g. {ex}"
        if n_null:
            info += f" [{n_null} empty]"
        lines.append(info)
    return "\n".join(lines)


def _fmt_num(x: float) -> str:
    return str(int(x)) if float(x) == int(x) else f"{x:.6g}"
