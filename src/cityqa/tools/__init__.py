"""Tool registry: the LLM emits {"tool": name, "args": {...}}; Python does the work.

TOOLS maps name -> Tool (callable, with .name/.description/.parameters).
Data-bearing arguments (tables, features) are given by name and resolved from
the registries filled with register_table / register_features.
"""
from __future__ import annotations

import ast
import json
import math
import operator
from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from cityqa import numbers as nb
from cityqa.tools import spatial
from cityqa.tools.table_ops import QueryResult, describe_df, run_query

TABLES: dict[str, pd.DataFrame] = {}
FEATURES: dict[str, list[dict[str, Any]]] = {}


def register_table(name: str, df: pd.DataFrame) -> None:
    TABLES[name] = df


def register_features(name: str, features: list[dict[str, Any]]) -> None:
    FEATURES[name] = features


# ---------------------------------------------------------------------------
# safe arithmetic
# ---------------------------------------------------------------------------

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MAX_EXPR_LEN = 300


def safe_eval(expression: str) -> float:
    """Evaluate + - * / ** and parentheses on plain numbers. Anything else raises ValueError."""
    if not isinstance(expression, str) or len(expression) > _MAX_EXPR_LEN:
        raise ValueError("expression must be a string of at most 300 characters")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"invalid expression: {e.msg}") from None

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(b) > 1000:
                raise ValueError("exponent too large")
            try:
                r = _BIN[type(node.op)](a, b)
            except ZeroDivisionError:
                raise ValueError("division by zero") from None
            except OverflowError:
                raise ValueError("number too large") from None
            if isinstance(r, complex):
                raise ValueError("complex result")
            return r
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
            return _UN[type(node.op)](ev(node.operand))
        raise ValueError(f"not allowed in expression: {type(node).__name__}")

    r = ev(tree)
    if math.isnan(r) or math.isinf(r):
        raise ValueError("result is not finite")
    return r


# ---------------------------------------------------------------------------
# tool wrappers (JSON in, JSON-friendly out)
# ---------------------------------------------------------------------------

def _table(table: Any) -> pd.DataFrame:
    if isinstance(table, pd.DataFrame):
        return table
    if table in TABLES:
        return TABLES[table]
    raise ValueError(f"unknown table {table!r}; available: {sorted(TABLES)}")


def _feats(features: Any) -> list[Any]:
    if isinstance(features, str):
        if features in FEATURES:
            return FEATURES[features]
        raise ValueError(f"unknown feature set {features!r}; available: {sorted(FEATURES)}")
    return list(features)


def _num(x: Any) -> float:
    v = nb.parse_number(x)
    if v is None:
        raise ValueError(f"not a number: {x!r}")
    return v


def table_query(table: Any, spec: dict[str, Any]) -> dict[str, Any]:
    if isinstance(spec, str):
        spec = json.loads(spec)
    res: QueryResult = run_query(_table(table), spec)
    return res.to_dict()


def convert_units(value: Any, from_unit: str, to_unit: str) -> dict[str, Any]:
    v = nb.convert(_num(value), from_unit, to_unit)
    return {"value": v, "unit": to_unit, "text": nb.fmt_with_exact(v, None, to_unit)}


def pct_change(old: Any, new: Any) -> dict[str, Any]:
    v = nb.pct_change(_num(old), _num(new))
    return {"value": v, "unit": "%", "text": nb.fmt_with_exact(v, 2, "%")}


def share(part: Any, total: Any) -> dict[str, Any]:
    v = nb.share(_num(part), _num(total))
    return {"value": v, "unit": "%", "text": nb.fmt_with_exact(v, 2, "%")}


def arithmetic(expression: str) -> dict[str, Any]:
    v = safe_eval(expression)
    return {"value": v, "text": nb.fmt_with_exact(v)}


def area(geometry: Any, crs: Any = None) -> dict[str, Any]:
    v = spatial.area_m2(geometry, crs)
    return {"value": v, "unit": "m2", "text": nb.fmt_with_exact(v, 1, "m\u00b2")}


def length(geometry: Any, crs: Any = None) -> dict[str, Any]:
    v = spatial.length_m(geometry, crs)
    return {"value": v, "unit": "m", "text": nb.fmt_with_exact(v, 1, "m")}


def distance(a: Any, b: Any, crs: Any = None) -> dict[str, Any]:
    v = spatial.distance_m(a, b, crs)
    return {"value": v, "unit": "m", "text": nb.fmt_with_exact(v, 1, "m")}


def count_within(features: Any, center: Any, radius_m: Any, crs: Any = None) -> dict[str, Any]:
    hits = spatial.within_buffer(_feats(features), center, _num(radius_m), crs)
    return {"value": len(hits), "locators": [h["locator"] for h in hits],
            "ids": [h["id"] for h in hits]}


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON-schema-like: {"type": "object", "properties": {...}, "required": [...]}
    fn: Callable[..., Any]

    def __call__(self, **kwargs: Any) -> Any:
        return self.fn(**kwargs)

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def _params(props: dict[str, tuple[str, str]], required: list[str]) -> dict[str, Any]:
    return {"type": "object",
            "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
            "required": required}


_GEOM = ("object", "GeoJSON geometry or [lon, lat]")
_CRS = ("string", "optional CRS hint, e.g. EPSG:28992")

TOOLS: dict[str, Callable[..., Any]] = {t.name: t for t in [
    Tool("table_query",
         "Filter/group/aggregate a table. spec: {filters:[{column,op,value}], group_by:[col], "
         "agg:{column,func}, sort:{column,desc}, limit, select:[col]}. "
         "ops: == != > >= < <= contains in not_null is_null. funcs: count sum mean median min max nunique list.",
         _params({"table": ("string", "table name"), "spec": ("object", "query spec")}, ["table", "spec"]),
         table_query),
    Tool("convert_units", "Convert a value between units (m2, ha, km, kWh, MWh, toe, tCO2, %, ...).",
         _params({"value": ("number", "amount"), "from_unit": ("string", "unit"), "to_unit": ("string", "unit")},
                 ["value", "from_unit", "to_unit"]), convert_units),
    Tool("pct_change", "Percent change from old to new: (new-old)/old*100.",
         _params({"old": ("number", "old value"), "new": ("number", "new value")}, ["old", "new"]), pct_change),
    Tool("share", "Percentage share: part/total*100.",
         _params({"part": ("number", "part"), "total": ("number", "total")}, ["part", "total"]), share),
    Tool("arithmetic", "Evaluate numbers with + - * / ** and parentheses, e.g. (120+80)/4.",
         _params({"expression": ("string", "numeric expression")}, ["expression"]), arithmetic),
    Tool("area", "Area of a geometry in square metres.",
         _params({"geometry": _GEOM, "crs": _CRS}, ["geometry"]), area),
    Tool("length", "Length of a line (perimeter of a polygon) in metres.",
         _params({"geometry": _GEOM, "crs": _CRS}, ["geometry"]), length),
    Tool("distance", "Distance in metres between two geometries.",
         _params({"a": _GEOM, "b": _GEOM, "crs": _CRS}, ["a", "b"]), distance),
    Tool("count_within", "Count features within radius_m metres of a centre point; returns locators.",
         _params({"features": ("string", "feature set name"), "center": _GEOM,
                  "radius_m": ("number", "radius in metres"), "crs": _CRS}, ["features", "center", "radius_m"]),
         count_within),
]}


def call_tool(name: str, args: dict[str, Any]) -> Any:
    """Run a tool by name with a JSON args dict."""
    if name not in TOOLS:
        raise ValueError(f"unknown tool {name!r}; available: {sorted(TOOLS)}")
    return TOOLS[name](**(args or {}))


def tools_prompt() -> str:
    """Compact tool list for a small model's prompt."""
    lines = []
    for t in TOOLS.values():
        assert isinstance(t, Tool)
        sig = ", ".join(t.parameters["properties"])
        lines.append(f"- {t.name}({sig}): {t.description}")
    return "\n".join(lines)


__all__ = ["TOOLS", "Tool", "call_tool", "tools_prompt", "register_table", "register_features",
           "safe_eval", "describe_df"]
