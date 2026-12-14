"""Pipeline routing and the text calculation path, with a scripted mock model."""
from __future__ import annotations

import json

from cityqa.llm import LLM, MockBackend
from cityqa.pipeline import ABSTAIN, Answerer, Question, numbers_in
from cityqa.retrieval import Store
from cityqa.types import Chunk

CHUNKS = [
    Chunk("SRC_f", "p. 4", "Fleet register: 120 buses in total. Average fleet age is 11.2 years."),
    Chunk("SRC_f", "p. 5", "Of the fleet, 18 buses are battery-electric and 6 are hybrid."),
    Chunk("SRC_e", "p. 2", "Heat use fell from 1 250 MWh in 2019 to 1.000 MWh in 2023."),
]


def scripted(*replies: dict):
    it = iter(replies)
    return LLM(MockBackend(lambda m, s: json.dumps(next(it))))


def ask(llm, text, srcs):
    return Answerer(Store(CHUNKS), llm).answer(Question("Q1", text, srcs))


def test_numbers_in_handles_spaces_and_european_format():
    assert 1250 in numbers_in("from 1 250 MWh")
    assert 18 in numbers_in("18 buses")


def test_share_is_computed_in_python():
    llm = scripted({"operation": "share",
                    "a": {"label": "electric buses", "value": 18, "unit": "buses", "passage": 0},
                    "b": {"label": "total buses", "value": 120, "unit": "buses", "passage": 0},
                    "found": True})
    # passage ids are resolved after retrieval, so find them the way the model would
    store = Store(CHUNKS)
    hits = store.search("What share of the bus fleet is electric?", ["SRC_f"], k=6)
    idx = {c.locator: i + 1 for i, (c, _) in enumerate(hits)}
    llm = scripted({"operation": "share",
                    "a": {"label": "electric buses", "value": 18, "unit": "buses", "passage": idx["p. 5"]},
                    "b": {"label": "total buses", "value": 120, "unit": "buses", "passage": idx["p. 4"]},
                    "found": True})
    a = ask(llm, "What share of the bus fleet is electric?", ["SRC_f"])
    assert a.text.startswith("15%"), a.text
    assert {e.locator for e in a.evidence} == {"p. 4", "p. 5"}
    assert a.calls == 1


def test_invented_operand_falls_back_to_extraction():
    store = Store(CHUNKS)
    hits = store.search("What share of the bus fleet is electric?", ["SRC_f"], k=6)
    p5 = next(i + 1 for i, (c, _) in enumerate(hits) if c.locator == "p. 5")
    llm = scripted(
        {"operation": "share",
         "a": {"label": "electric", "value": 18, "unit": "", "passage": p5},
         "b": {"label": "total", "value": 150, "unit": "", "passage": p5},  # 150 is not in the passage
         "found": True},
        {"answer": "18 of the buses are battery-electric.", "passages": [p5], "found": True},
    )
    a = ask(llm, "What share of the bus fleet is electric?", ["SRC_f"])
    assert "15%" not in a.text and "12%" not in a.text
    assert a.text.startswith("18 of the buses")
    assert a.calls == 2


def test_pct_change_with_european_numbers():
    store = Store(CHUNKS)
    hits = store.search("By what percentage did heat use change between 2019 and 2023?", ["SRC_e"], k=6)
    p = next(i + 1 for i, (c, _) in enumerate(hits) if c.locator == "p. 2")
    llm = scripted({"operation": "pct_change",
                    "a": {"label": "2019", "value": 1250, "unit": "MWh", "passage": p},
                    "b": {"label": "2023", "value": 1000, "unit": "MWh", "passage": p},
                    "found": True})
    a = ask(llm, "By what percentage did heat use change between 2019 and 2023?", ["SRC_e"])
    assert a.text.startswith("A decrease of 20%"), a.text


def test_not_found_abstains_with_citation():
    llm = scripted({"answer": "not stated", "passages": [], "found": False})
    a = ask(llm, "Who is the mayor?", ["SRC_f"])
    assert a.text.startswith(ABSTAIN)
    assert a.evidence and a.evidence[0].source_id == "SRC_f"


import pytest
import pandas as pd

from cityqa.pipeline import load_questions, op_from_question


@pytest.mark.parametrize("q,op", [
    ("What share of the bus fleet is battery-electric?", "share"),
    ("What percentage of buildings are schools?", "share"),
    ("By what percentage did heat use change between 2019 and 2023?", "pct_change"),
    ("What was the percentage reduction in energy use after the retrofit?", "pct_change"),
    ("How much more energy did City Hall use than Kindergarten No. 12?", "difference"),
    ("How many times larger is park A than park B?", "ratio"),
    ("What is the length of route 4?", None),
])
def test_op_rules(q, op):
    assert op_from_question(q) == op


def test_magnitude_disambiguation_live_case():
    """Live failure: the model read '1.000 MWh' as 1, giving a 99.92% decrease instead of 20%."""
    store = Store(CHUNKS)
    q = "By what percentage did heat use change between 2019 and 2023?"
    hits = store.search(q, ["SRC_e"], k=6)
    p = next(i + 1 for i, (c, _) in enumerate(hits) if c.locator == "p. 2")
    llm = scripted({"a": {"label": "2019", "value": 1250, "unit": "MWh", "passage": p},
                    "b": {"label": "2023", "value": 1.0, "unit": "MWh", "passage": p}, "found": True})
    a = ask(llm, q, ["SRC_e"])
    assert a.text.startswith("A decrease of 20%"), a.text


def test_unit_mismatch_is_converted():
    chunks = [Chunk("SRC_u", "p. 1", "School A used 1.5 GWh in 2019; in 2023 it used 1200 MWh.")]
    st = Store(chunks)
    llm = scripted({"a": {"label": "2019", "value": 1.5, "unit": "GWh", "passage": 1},
                    "b": {"label": "2023", "value": 1200, "unit": "MWh", "passage": 1}, "found": True})
    a = Answerer(st, llm).answer(Question("Q", "By what percentage did use change from 2019 to 2023?", ["SRC_u"]))
    assert a.text.startswith("A decrease of 20%"), a.text


@pytest.mark.parametrize("header,idc,qc", [
    (["Question_ID", "Question_Text", "Source_IDs"], "Question_ID", "Question_Text"),
    (["Case", "Question", "Source_IDs", "ID"], "ID", "Question"),
    (["ID", "Domain", "Question", "Source_IDs"], "ID", "Question"),
])
def test_load_questions_columns(tmp_path, header, idc, qc):
    p = tmp_path / "t.csv"
    rows = []
    for i in range(3):
        r = {h: f"{h}-{i}" for h in header}
        r[idc] = f"Q_{i:03d}"
        r[qc] = f"What is the value number {i} for this case?"
        r[[h for h in header if "Source" in h][0]] = "SRC_a1, SRC_b2"
        if "Case" in r:
            r["Case"] = "case-1"
        rows.append(r)
    pd.DataFrame(rows, columns=header).to_csv(p, index=False)
    qs = load_questions(p)
    assert [q.qid for q in qs] == ["Q_000", "Q_001", "Q_002"]
    assert qs[0].text.startswith("What is the value") and qs[0].source_ids == ["SRC_a1", "SRC_b2"]


def test_table_share_and_error_isolation(tmp_path):
    reg = tmp_path / "SRC_t__fleet.csv"
    pd.DataFrame({"Bus ID": [f"B{i}" for i in range(10)],
                  "Propulsion": ["Electric"] * 3 + ["Diesel"] * 7}).to_csv(reg, index=False)
    chunks = [Chunk("SRC_t", "row 2", "Bus ID: B0 | Propulsion: Electric", kind="table_row")]
    llm = scripted({"relevant": True, "filters": [{"column": "Propulsion", "op": "==", "value": "Electric"}],
                    "agg": {"column": "Bus ID", "func": "count"}, "share": True, "total_filters": []})
    a = Answerer(Store(chunks), llm, {"SRC_t": [reg]}).answer(
        Question("Q", "What percentage of buses are electric?", ["SRC_t"]))
    assert a.text.startswith("30%"), a.text
    assert a.route == "table"
    # a spec naming a non-existent column must not kill the text route
    bad = {"relevant": True, "filters": [{"column": "Nonexistent zzz", "op": "==", "value": 1}],
           "agg": {"func": "count"}}
    llm2 = scripted(bad, bad,  # first try and the one retry both fail
                    {"answer": "3 buses are electric.", "passages": [1], "found": True})
    a2 = Answerer(Store(chunks), llm2, {"SRC_t": [reg]}).answer(
        Question("Q2", "How many buses are electric?", ["SRC_t"]))
    assert a2.text.strip() and "fallback" not in a2.route, a2.route


def test_table_route_runs_without_source_ids(tmp_path):
    """No Source_IDs column (or a blank cell): the table route uses the top retrieved table sources."""
    reg = tmp_path / "SRC_t__fleet.csv"
    pd.DataFrame({"Bus ID": [f"B{i}" for i in range(10)],
                  "Propulsion": ["Electric"] * 3 + ["Diesel"] * 7}).to_csv(reg, index=False)
    chunks = [Chunk("SRC_t", "row 2", "Bus ID: B0 | Propulsion: Electric", kind="table_row"),
              Chunk("SRC_f", "p. 4", "Fleet register: 120 buses in total.")]
    llm = scripted({"relevant": True, "filters": [{"column": "Propulsion", "op": "==", "value": "Electric"}],
                    "agg": {"column": "Bus ID", "func": "count"}, "share": True, "total_filters": []})
    ans = Answerer(Store(chunks), llm, {"SRC_t": [reg]})
    q = Question("Q", "What percentage of buses are electric?", [])
    assert ans.route(q) == "table"
    a = ans.answer(q)
    assert a.route == "table" and a.text.startswith("30%"), (a.route, a.text)
    assert a.evidence and a.evidence[0].source_id == "SRC_t"
    # no table sources at all: still the text route
    assert Answerer(Store(chunks), scripted()).route(q) == "text"


def test_load_questions_without_source_ids_column(tmp_path):
    p = tmp_path / "Test.csv"
    p.write_text("ID,Question\nQ_1,What is the heat use in SRC_e2?\nQ_2,How many buses are electric?\n", encoding="utf-8")
    qs = load_questions(p)
    assert [q.source_ids for q in qs] == [["SRC_e2"], []]


def test_numbers_in_never_raises_on_coordinate_pairs():
    """Live failure: 'centroid lon/lat: 21.405, 42.005' crashed parse_number and the whole question."""
    from cityqa.numbers import parse_number
    parse_number("21.40542.005")  # must not raise
    vals = numbers_in("Feature P1 | centroid lon/lat: 21.405, 42.005 | area_m2: 919468.84")
    assert 21.405 in vals and 42.005 in vals and 919468.84 in vals


def test_evidence_sentence_keeps_abbreviations():
    from cityqa.pipeline import best_sentence
    t = "Background text. Heat use at School No. 5 fell from 1 250 MWh to 1.000 MWh. Other text."
    assert best_sentence(t, "a decrease of 20% from 1,250 MWh").startswith("Heat use at School No. 5 fell")


def test_model_failure_never_leaves_blank():
    class Down(MockBackend):
        def chat(self, *a, **k):
            raise ConnectionError("server down")
    a = Answerer(Store(CHUNKS), LLM(Down())).answer(Question("Q9", "How many buses are hybrid?", ["SRC_f"]))
    assert a.text.strip() and a.evidence
    assert "fallback" in a.route
