"""Rule layer around the table route: aggregation choice, measure column, filter grounding and
pruning, measure mismatch (traps), compose splitting, list-valued cells and unit display."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from cityqa.llm import LLM, MockBackend
from cityqa.numbers import convert, english_unit
from cityqa.pipeline import (Answerer, Question, agg_from_question, ground_filters, measure_column,
                             measure_mismatch, measure_words, pick_source, prune_filters, source_phrase,
                             split_compose)
from cityqa.retrieval import Store
from cityqa.tools.table_ops import run_query
from cityqa.types import Chunk

GREEN = pd.DataFrame({
    "feature_id": ["P1", "P2", "F1", "S1", "S2"],
    "name": ["Park A", "Park B", "Forest C", "Row D", "Row E"],
    "type": ["park", "park", "forest", "street_row", "street_row"],
    "district": ["Centar", "Karposh", "Centar", "Centar", "Aerodrom"],
    "trees": [800, 600, 3000, 120, 90],
    "area_m2": [5000.0, 3000.0, 90000.0, None, None],
})


@pytest.mark.parametrize("q,agg", [
    ("What is the average number of trees per park?", "mean"),
    ("Which bus drove the most kilometres in 2023, and how many?", "max"),
    ("How many trees are recorded in total across all parks?", "count"),
    ("How many buildings have at most 4 storeys?", "count"),
    ("Which line has the shortest headway?", "min"),
    ("What is the total cost of all window replacements?", "sum"),
])
def test_agg_rule_order(q, agg):
    assert agg_from_question(q) == agg


@pytest.mark.parametrize("q,share,col", [
    ("How many trees are recorded in total across all features of type park?", False, "trees"),
    ("What is the total number of recorded trees in each district?", False, "trees"),
    ("How many street-tree rows have more than 100 trees?", False, None),
    ("How many Line 4 buses are there?", False, None),
    ("What percentage of all trees recorded are in forests?", True, "trees"),
    ("What percentage of the total area belongs to parks?", True, "area_m2"),
])
def test_measure_column_uses_head_noun(q, share, col):
    assert measure_column(GREEN, measure_words(q, share), quantity_ok=share) == col


def test_ground_filters_drops_copied_numbers_and_duplicate_years():
    spec = {"agg": {"func": "sum", "column": "Km 2023"}, "filters": [
        {"column": "Propulsion", "op": "==", "value": "Diesel"},
        {"column": "Year", "op": "==", "value": "2023"},
        {"column": "Seats", "op": ">", "value": 38}]}
    out, dropped = ground_filters(spec, "Total km driven in 2023 by diesel buses?")
    assert out["filters"] == [{"column": "Propulsion", "op": "==", "value": "Diesel"}]
    assert len(dropped) == 2
    kept, _ = ground_filters({"agg": {"func": "count"}, "filters": [{"column": "trees", "op": ">", "value": 100}]},
                             "How many rows have more than 100 trees?")
    assert kept["filters"] == [{"column": "trees", "op": ">", "value": 100}]
    mx, _ = ground_filters({"agg": {"func": "min", "column": "H"}, "filters": [{"column": "H", "op": ">", "value": 5}]},
                           "lowest H in the table")
    assert mx["filters"] == []   # a bound the question never states is dropped


def test_prune_filters_drops_unmatched_and_adds_category_word():
    spec = {"agg": {"func": "mean", "column": "trees"},
            "filters": [{"column": "district", "op": "==", "value": "Green cadastre"}]}
    out = prune_filters(GREEN, spec, "What is the average number of trees per park in the green cadastre?", False,
                        "SRC_sk07gc__skopje_green_cadastre.geojson")
    assert out["filters"] == [{"column": "type", "op": "==", "value": "park"}]
    assert run_query(GREEN, out).value == 700
    share = prune_filters(GREEN, {"filters": []}, "What share of trees are in parks?", True)
    assert share["filters"] == []   # share questions: the category may describe the part or the whole


def test_prune_filters_never_widens_to_all_rows():
    cyr = pd.DataFrame({"Општина": ["Центар", "Аеродром", "Карпош"], "trees": [10, 20, 30]})
    spec = {"agg": {"func": "sum", "column": "trees"}, "filters": [{"column": "Општина", "op": "==", "value": "Centar"}]}
    out = prune_filters(cyr, spec, "How many trees are in Centar?", False, "trees.csv")
    assert out["filters"] == [{"column": "Општина", "op": "==", "value": "Центар"}]   # transliterated
    assert run_query(cyr, out).value == 10
    bad = {"agg": {"func": "sum", "column": "trees"}, "filters": [{"column": "Општина", "op": "==", "value": "Butel"}]}
    assert prune_filters(cyr, bad, "How many trees are in Butel?", False, "trees.csv") is None


def test_prune_filters_respects_negation_and_strict_words():
    proj = pd.DataFrame({"Status": ["Completed", "Planned", "Ongoing"], "Land use": ["Residential", "Park", "Park"],
                         "Budget": [1, 2, 3]})
    out = prune_filters(proj, {"filters": []}, "What is the total budget of projects not yet completed?", False)
    assert out["filters"] == []
    out = prune_filters(proj, {"filters": []}, "What is the total area of land used by residents?", False)
    assert out["filters"] == []


@pytest.mark.parametrize("q,agg", [
    ("According to the latest report, how many trees were planted in Centar?", "count"),
    ("In the most recent year, how many buses were in service?", "count"),
    ("What was the total energy consumption in the latest year?", "sum"),
])
def test_temporal_words_are_not_aggregations(q, agg):
    assert agg_from_question(q) == agg


def test_measure_column_ignores_quantities_of_the_counted_thing():
    df = pd.DataFrame({"Building area (m2)": [1.0, 2.0], "Tree height (m)": [3.0, 4.0], "Number of trees": [5, 6]})
    assert measure_column(df, measure_words("How many buildings are in Aerodrom?")) is None
    assert measure_column(df, measure_words("How many trees are oaks?")) == "Number of trees"


def test_ground_filters_accepts_converted_thresholds():
    for q, val in [("Streets longer than 1 km?", 1000), ("Projects costing more than 1 million EUR?", 1000000),
                   ("Parks larger than ten hectares?", 10), ("Shares above 20%?", 0.2)]:
        out, _ = ground_filters({"agg": {"func": "count"}, "filters": [{"column": "x", "op": ">", "value": val}]}, q)
        assert out["filters"], q
    out, _ = ground_filters({"agg": {"func": "max", "column": "Area (ha)"},
                             "filters": [{"column": "Area (ha)", "op": "<", "value": 5}]},
                            "What is the largest park smaller than 5 ha?")
    assert out["filters"]


def test_measure_mismatch_spares_foreign_and_abbreviated_headers():
    assert measure_mismatch("What is the total energy consumption of schools?",
                            pd.DataFrame({"Потрошувачка": [1]}), "Потрошувачка") is None
    assert measure_mismatch("What is the highest temperature recorded?", pd.DataFrame({"Temp (C)": [1]}), "Temp (C)") is None
    assert measure_mismatch("In the most recent year, what was the average km per bus?",
                            pd.DataFrame({"Km 2023": [1]}), "Km 2023") is None


def test_split_compose_split_point_and_rejections():
    a, b, _ = split_compose("Using the heat and electricity use of School X from the audit and its floor area "
                            "from the register, what is the intensity in kWh/m2?")
    assert a == "the heat and electricity use of School X from the audit"
    assert b == "the floor area of School X from the register"
    assert split_compose("With 20 new buses and the tram line, how many seats are there?") is None


def test_list_cells_exclude_names_and_addresses():
    people = pd.DataFrame({"who": ["Smith, John", "Doe, Jane", "Partizanska, 12"]})
    assert run_query(people, {"filters": [{"column": "who", "op": "==", "value": "John"}],
                              "agg": {"func": "count"}}).value == 0


def test_measure_mismatch_flags_attribute_the_table_lacks():
    assert measure_mismatch("What is the average age in years of the trees?", GREEN, "trees") == "age"
    assert measure_mismatch("What is the average number of trees per park?", GREEN, "trees") is None
    fleet = pd.DataFrame({"Bus ID": ["B1"], "Km 2023": [10.0]})
    assert measure_mismatch("What is the total distance driven in 2023?", fleet, "Km 2023") is None
    assert measure_mismatch("Which building is the tallest, and what is its height?", GREEN, "trees") is None


def test_list_valued_cells_match_by_membership():
    stops = pd.DataFrame({"lines": ["1, 7, 12", "7", "4, 7", "4", "14"], "v": ["12,5", "3", "4", "5", "1"]})
    assert run_query(stops, {"filters": [{"column": "lines", "op": "==", "value": "4"}], "agg": {"func": "count"}}).value == 2
    # A decimal comma is not a list separator.
    assert run_query(stops, {"filters": [{"column": "v", "op": "==", "value": "5"}], "agg": {"func": "count"}}).value == 1


def test_split_compose_resolves_its():
    a, b, rest = split_compose("Using the annual heat use of Kindergarten No. 12 from the audit and its heated area "
                               "from the register, what is its heat use per square metre in kWh/m2?")
    assert a == "the annual heat use of Kindergarten No. 12 from the audit"
    assert b == "the heated area of Kindergarten No. 12 from the register"
    assert rest.startswith("what is")
    assert split_compose("What is the total length of line 4?") is None


def test_cyrillic_units_convert_and_display():
    assert convert(191.2, "МВт·год", "kWh") == pytest.approx(191200)
    assert english_unit("МВтꞏгод") == "MWh" and english_unit("кВт·год/м2") == "kWh/m2"
    assert english_unit("passengers") == "passengers"


def test_compose_route_divides_verified_operands():
    chunks = [Chunk("SRC_t", "p. 3", "Line 4 carries 6,300 weekday passengers."),
              Chunk("SRC_f", "row 2", "Bus B-1 serves line 4. The line 4 fleet has 12 buses.")]
    replies = iter([{"value": 6300, "unit": "passengers", "passage": 1, "found": True},
                    {"value": 12, "unit": "buses", "passage": 1, "found": True}])
    llm = LLM(MockBackend(lambda m, s: json.dumps(next(replies))))
    q = Question("Q1", "Using the weekday passengers on Line 4 from the review and the number of Line 4 buses "
                       "from the fleet text, how many weekday passengers is that per bus?", ["SRC_t", "SRC_f"])
    ans = Answerer(Store(chunks), llm).answer(q)
    assert ans.route == "compose"
    assert ans.text.startswith("About 525 ")
    assert {e.source_id for e in ans.evidence} == {"SRC_t", "SRC_f"}


def test_compose_refuses_an_operand_not_in_its_passage():
    chunks = [Chunk("SRC_t", "p. 3", "Line 4 carries 6,300 weekday passengers."),
              Chunk("SRC_f", "row 2", "The line 4 fleet has 12 buses.")]
    replies = iter([{"value": 6300, "unit": "passengers", "passage": 1, "found": True},
                    {"value": 15, "unit": "buses", "passage": 1, "found": True},
                    {"answer": "not stated", "passages": [], "found": False}])
    llm = LLM(MockBackend(lambda m, s: json.dumps(next(replies, {"answer": "not stated", "passages": [],
                                                                   "found": False}))))
    q = Question("Q1", "Using the weekday passengers on Line 4 from the review and the number of Line 4 buses "
                       "from the fleet text, how many weekday passengers is that per bus?", ["SRC_t", "SRC_f"])
    ans = Answerer(Store(chunks), llm).answer(q)
    assert ans.route != "compose" and "525" not in ans.text and "420" not in ans.text


def _src(sid: str, file: str, text: str) -> list[Chunk]:
    return [Chunk(sid, "p. 1", text, file=f"SourceMaterials/{sid}__{file}")]


SOURCES = {
    "SRC_a": _src("SRC_a", "pristina_transport_review.pdf", "Pristina Public Transport Review 2023. Summary."),
    "SRC_b": _src("SRC_b", "pristina_fleet_register.xlsx", "Sheet: fleet | Bus ID: B-1 | Line: 4"),
    "SRC_c": _src("SRC_c", "audit.pdf", "Енергетичний аудит будівлі дитячого садка № 12"),
}


def test_source_phrase_takes_last_reference():
    assert source_phrase("the number of Line 4 buses in the fleet register") == "fleet register"
    assert source_phrase("the weekday passengers on Line 4 from the transport review") == "transport review"
    assert source_phrase("the weekday passengers") == ""


def test_pick_source_by_file_name_and_language():
    ids = ["SRC_a", "SRC_b", "SRC_c"]
    assert pick_source("transport review", ids, SOURCES) == "SRC_a"
    assert pick_source("fleet register", ids, SOURCES) == "SRC_b"
    assert pick_source("Ukrainian energy audit", ids, SOURCES) == "SRC_c"


def test_pick_source_declines_when_unclear():
    ids = ["SRC_a", "SRC_b"]
    assert pick_source("the official statistics", ids, SOURCES) is None   # names neither
    assert pick_source("Pristina documents", ids, SOURCES) is None        # ties: both are Pristina
    assert pick_source("fleet register", ["SRC_b"], SOURCES) is None      # one source: nothing to choose


def test_prune_drops_filter_the_question_never_states():
    spec = {"filters": [{"column": "district", "op": "==", "value": "Centar"}], "agg": {"func": "mean", "column": "trees"}}
    out = prune_filters(GREEN, spec, "What is the average number of trees per park?", share_q=False)
    assert {"column": "district", "op": "==", "value": "Centar"} not in out["filters"]
    assert {"column": "type", "op": "==", "value": "park"} in out["filters"]   # 'per park' still filters
    # stated by value, or by column name: kept
    for q in ("How many trees are in Centar?", "How many trees are in the central district?"):
        assert prune_filters(GREEN, spec, q, share_q=False)["filters"][0]["value"] == "Centar"


def test_prune_never_judges_cyrillic_values():
    df = pd.DataFrame({"Тип": ["Дитячий садок", "Ліцей", "Ліцей"], "kwh": [1.0, 2.0, 3.0]})
    spec = {"filters": [{"column": "Тип", "op": "==", "value": "Ліцей"}], "agg": {"func": "sum", "column": "kwh"}}
    assert prune_filters(df, spec, "What is the total heat use of the lyceums?", share_q=False)["filters"]
