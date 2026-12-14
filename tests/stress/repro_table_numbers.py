"""Table-engine and number-parsing edge cases (no model). python tests/stress/repro_table_numbers.py"""
from __future__ import annotations

import tempfile
from pathlib import Path

import stress_common  # noqa: F401  (adds src to sys.path)
from cityqa.ingest import load_table
from cityqa.numbers import convert, parse_number
from cityqa.tools.table_ops import run_query

tmp = Path(tempfile.mkdtemp(prefix="cq_tn_"))


def csv(name: str, text: str, enc="utf-8") -> Path:
    p = tmp / name
    p.write_bytes(text.encode(enc))
    return p


print("--- parse_number")
for s in ["1.234", "1.234,5", "1,234", "1,5", "-5", "−5", "(3.2)", "12%", "1 234,5 kWh", "2.5M", "0,5", "1.000.000", "1.000 MWh", "3.14.15", "5-", "10-20", "2023-05-01", "0.5e3", "1e400", "١٢"]:
    try:
        print(f"{s!r:18} -> {parse_number(s)!r}")
    except Exception as e:  # parse_number is documented to never raise
        print(f"{s!r:18} -> RAISED {type(e).__name__}: {e}")
for a, b, c in [(1, "m2", "ha"), (1, "kWh", "MWh"), (1, "ha", "m2"), (5, "kWh/m2", "MWh/ha"), (1, "t", "kg"), (1, "mt", "t"), (1, "a", "m2")]:
    try:
        print(f"convert({a} {b} -> {c}) = {convert(a, b, c)}")
    except Exception as e:
        print(f"convert({a} {b} -> {c}) raised {e}")

print("--- dates stored as text in CSV")
p = csv("dates.csv", "Name;Date;Value\nA;2023-05-01;10\nB;2021-01-15;20\nC;2024-12-31;30\nD;15.03.2022;40\n")
df = load_table(p)
print(df.dtypes.to_dict())
for spec in [{"agg": {"column": "Date", "func": "max"}},
             {"agg": {"column": "Date", "func": "min"}},
             {"filters": [{"column": "Date", "op": "==", "value": "2023-05-01"}], "agg": {"func": "count"}},
             {"filters": [{"column": "Date", "op": ">", "value": "2023-06-01"}], "agg": {"func": "count"}},
             {"filters": [{"column": "Date", "op": "<", "value": "2022-01-01"}], "agg": {"func": "count"}}]:
    try:
        r = run_query(df, spec); print(spec, "->", r.value, "|", r.explanation)
    except Exception as e:
        print(spec, "raised", type(e).__name__, e)

print("--- dotted thousands / decimal commas in text numeric columns")
p = csv("eu.csv", "Name;Use\nA;1.234\nB;2.500\nC;10.000\nD;999\n")
df = load_table(p); print(df.dtypes.to_dict(), df["Use"].tolist())
r = run_query(df, {"agg": {"column": "Use", "func": "sum"}}); print("sum (expected 14733 if dot=thousands):", r.value, r.warnings)
p = csv("dc.csv", "Name;Area\nA;1234,5\nB;2,5\nC;10,25\n")
df = load_table(p); r = run_query(df, {"agg": {"column": "Area", "func": "sum"}}); print("decimal comma sum (expect 1247.25):", r.value)
p = csv("neg.csv", "Name;Delta\nA;-5\nB;−3\nC;(2)\nD;4\n")
df = load_table(p); r = run_query(df, {"agg": {"column": "Delta", "func": "sum"}}); print("negative sum (expect -6):", r.value)
r = run_query(df, {"agg": {"column": "Delta", "func": "min"}}); print("min (expect -5):", r.value, r.rows_used)

print("--- ties in max")
p = csv("ties.csv", "Name;Trees\nPark A;100\nPark B;100\nPark C;100\nPark D;100\nPark E;7\n")
df = load_table(p); r = run_query(df, {"agg": {"column": "Trees", "func": "max"}}); print(r.value, r.rows_used)
from cityqa.pipeline import Answerer
print("row label:", Answerer._row_label(df, [str(x) for x in r.rows_used[:3]], "Trees"), " <- only first 3 of 4 tied winners")

print("--- empty result / nulls")
for spec in [{"filters": [{"column": "Name", "op": "==", "value": "Nope"}], "agg": {"column": "Trees", "func": "max"}},
             {"filters": [{"column": "Name", "op": "==", "value": "Nope"}], "agg": {"column": "Trees", "func": "mean"}},
             {"filters": [{"column": "Name", "op": "==", "value": "Nope"}], "agg": {"func": "count"}}]:
    r = run_query(df, spec); print(spec["agg"], "->", repr(r.value), r.warnings)

print("--- percent / unit columns")
p = csv("pct.csv", "Name;Share (%);Area\nA;12,5%;1 200 m2\nB;7%;3 400 m2\n")
df = load_table(p); print(df.dtypes.to_dict()); r = run_query(df, {"agg": {"column": "Share (%)", "func": "sum"}}); print(r.value)
r = run_query(df, {"agg": {"column": "Area", "func": "sum"}}); print(r.value)
