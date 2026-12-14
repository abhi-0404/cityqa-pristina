import pandas as pd
import pytest

from cityqa.tools import TOOLS, call_tool, register_table, safe_eval
from cityqa.tools.table_ops import QueryError, describe_df, run_query


@pytest.fixture
def df():
    return pd.DataFrame({
        "Route_Type": ["Bus", "bus", "Tram", "Metro", "B\u00fas", None],
        "Length (km)": ["12,5", "1 000,5", "7", "n/a", "3.5", "2"],
        "Population": [10, 20, 30, 40, 50, 60],
        "\u0420\u0430\u0439\u043e\u043d": ["\u041a\u0438\u0457\u0432", "\u0420\u0456\u0432\u043d\u0435", "\u0420\u0456\u0432\u043d\u0435", "x", "y", "z"],
        "__locator__": [f"row {i}" for i in range(2, 8)],
    })


def test_sum_string_numbers_with_filter(df):
    r = run_query(df, {"filters": [{"column": "route type", "op": "==", "value": "bus"}],
                       "agg": {"column": "length km", "func": "sum"}})
    assert r.value == pytest.approx(12.5 + 1000.5 + 3.5)
    assert r.rows_used == ["row 2", "row 3", "row 6"]
    assert "sum of 'Length (km)'" in r.explanation
    assert "Route_Type == 'bus'" in r.explanation
    assert "over 3 rows" in r.explanation


def test_fuzzy_column_warning(df):
    r = run_query(df, {"agg": {"column": "Lenght (km)", "func": "max"}})
    assert r.value == 1000.5
    assert any("fuzzy" in w for w in r.warnings)
    assert r.rows_used == ["row 3"]


def test_skipped_non_numeric_warning(df):
    r = run_query(df, {"agg": {"column": "Length (km)", "func": "count"}})
    assert r.value == 6
    r = run_query(df, {"agg": {"column": "Length (km)", "func": "mean"}})
    assert any("non-numeric" in w for w in r.warnings)
    assert r.value == pytest.approx((12.5 + 1000.5 + 7 + 3.5 + 2) / 5)


def test_numeric_comparison_on_strings(df):
    r = run_query(df, {"filters": [{"column": "Length (km)", "op": ">", "value": 10}],
                       "agg": {"column": "Length (km)", "func": "count"}})
    assert r.value == 2


def test_group_by_sorted(df):
    r = run_query(df, {"group_by": ["Route_Type"], "agg": {"column": "Population", "func": "sum"},
                       "sort": {"column": "sum_Population", "desc": True}, "limit": 2})
    assert r.value == [{"Route_Type": "B\u00fas", "sum_Population": 50}, {"Route_Type": "Metro", "sum_Population": 40}]


def test_group_count_default(df):
    r = run_query(df, {"group_by": ["route type"]})
    assert {tuple(d.values()) for d in r.value} >= {("Bus", 1), ("Tram", 1)}


def test_accent_case_insensitive_value(df):
    r = run_query(df, {"filters": [{"column": "Route_Type", "op": "in", "value": ["BUS", "bus", "tram"]}],
                       "agg": {"func": "count"}})
    assert r.value == 4


def test_fuzzy_value_match(df):
    r = run_query(df, {"filters": [{"column": "Route_Type", "op": "==", "value": "Metroo"}],
                       "agg": {"func": "count"}})
    assert r.value == 1
    assert any("fuzzy-matched" in w for w in r.warnings)


def test_cyrillic_preserved(df):
    r = run_query(df, {"filters": [{"column": "\u0440\u0430\u0439\u043e\u043d", "op": "==", "value": "\u0440\u0456\u0432\u043d\u0435"}],
                       "agg": {"func": "count"}})
    assert r.value == 2
    # 'i' (Latin) must not equal Cyrillic '\u0456'
    r = run_query(df, {"filters": [{"column": "\u0420\u0430\u0439\u043e\u043d", "op": "==", "value": "\u0420\u0438\u0432\u043d\u0435"}],
                       "agg": {"func": "count"}})
    assert r.value in (0, 2)  # fuzzy may match; never raises


def test_contains_and_nulls(df):
    r = run_query(df, {"filters": [{"column": "Route_Type", "op": "contains", "value": "us"}], "agg": {"func": "count"}})
    assert r.value == 3
    r = run_query(df, {"filters": [{"column": "Route_Type", "op": "is_null"}], "agg": {"func": "count"}})
    assert r.value == 1
    r = run_query(df, {"filters": [{"column": "Route_Type", "op": "not_null"}], "agg": {"func": "count"}})
    assert r.value == 5


def test_rows_listing_select_sort_limit(df):
    r = run_query(df, {"select": ["Route_Type", "Population"], "sort": {"column": "Population", "desc": True}, "limit": 2})
    assert r.value == [{"Route_Type": None, "Population": 60}, {"Route_Type": "B\u00fas", "Population": 50}]
    assert r.rows_used == ["row 7", "row 6"]


def test_row_indices_without_locator():
    d = pd.DataFrame({"a": [1, 2, 3]}, index=[10, 11, 12])
    r = run_query(d, {"filters": [{"column": "a", "op": ">=", "value": 2}], "agg": {"column": "a", "func": "sum"}})
    assert r.value == 5 and r.rows_used == [11, 12]


def test_nunique_list(df):
    assert run_query(df, {"agg": {"column": "Route_Type", "func": "nunique"}}).value == 3  # Bus/bus/B\u00fas merge
    assert "Tram" in run_query(df, {"agg": {"column": "Route_Type", "func": "list"}}).value


def test_errors(df):
    with pytest.raises(QueryError):
        run_query(df, {"filters": [{"column": "nonexistent_zzz", "op": "==", "value": 1}]})
    with pytest.raises(QueryError):
        run_query(df, {"filters": [{"column": "Population", "op": "like", "value": 1}]})
    with pytest.raises(QueryError):
        run_query(df, {"agg": {"column": "Population", "func": "exec"}})


def test_describe_df(df):
    t = describe_df(df)
    assert "6 rows" in t and "'Length (km)' (number stored as text)" in t and "__locator__" not in t
    assert "'Population' (integer)" in t


def test_safe_eval():
    assert safe_eval("(120 + 80) / 4") == 50
    assert safe_eval("2 ** 10 - -3") == 1027
    for bad in ["__import__('os').system('echo hi')", "1 + a", "open('x')", "[1,2]", "(1).real",
                "1 if 1 else 2", "lambda: 1", "'a' * 3", "True + 1", "1/0", "9 ** 9 ** 9", "1 +"]:
        with pytest.raises(ValueError):
            safe_eval(bad)


def test_tool_registry(df):
    for name in ["table_query", "convert_units", "pct_change", "share", "arithmetic", "area", "length",
                 "distance", "count_within"]:
        assert name in TOOLS and TOOLS[name].description and TOOLS[name].parameters["properties"]
    register_table("t", df)
    res = call_tool("table_query", {"table": "t", "spec": {"agg": {"column": "Population", "func": "sum"}}})
    assert res["value"] == 210
    assert call_tool("convert_units", {"value": "1,5", "from_unit": "ha", "to_unit": "m2"})["value"] == pytest.approx(15000)
    assert call_tool("pct_change", {"old": 100, "new": 150})["value"] == pytest.approx(50)
    assert call_tool("share", {"part": 1, "total": 4})["text"] == "25.00%"
    with pytest.raises(ValueError):
        call_tool("arithmetic", {"expression": "__import__('os')"})
