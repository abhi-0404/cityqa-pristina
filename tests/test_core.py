"""Tests for the budget guard, the submission writer/validator and retrieval."""
from __future__ import annotations

import json

import pytest

from cityqa.llm import LLM, Budget, BudgetExceeded, MockBackend, parse_json_loose, HARD_MAX_CALLS
from cityqa.retrieval import Store, char_ngrams, word_tokens
from cityqa.submission import DEFAULT_LAYOUT, learn_layout, render, validate, write
from cityqa.types import Answer, Chunk, Evidence, source_id_from_filename


# ---------- types ----------

def test_source_id_from_filename():
    assert source_id_from_filename("SRC_535ab8cab643__3dbag_page_a.json") == "SRC_535ab8cab643"
    assert source_id_from_filename("folder/SRC_abc__x.pdf") == "SRC_abc"
    assert source_id_from_filename("report.pdf") is None


# ---------- budget ----------

def test_budget_never_exceeds_hard_limits():
    b = Budget("Q1", max_calls=99, max_gen_tokens=99_999)
    assert b.max_calls == HARD_MAX_CALLS and b.max_gen_tokens == 12_000
    llm = LLM(MockBackend(lambda m, s: "x" * 4000))  # ~1000 tokens per call
    with pytest.raises(BudgetExceeded):
        for _ in range(50):
            llm.chat(b, "t", "sys", "user", max_tokens=1000)
    assert b.calls <= HARD_MAX_CALLS
    assert b.gen_tokens <= 12_000


def test_budget_logs_every_call(tmp_path):
    log = tmp_path / "calls.jsonl"
    llm = LLM(MockBackend(lambda m, s: '{"a": 1}'), log_path=log)
    b = Budget("Q2")
    r = llm.chat(b, "extract", "sys", "user", schema={"type": "object"})
    assert r.data == {"a": 1}
    rows = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["qid"] == "Q2" and rows[0]["purpose"] == "extract"


def test_failed_call_still_counts():
    class Boom(MockBackend):
        def chat(self, *a, **k):
            raise ConnectionError("down")
    b = Budget("Q3")
    with pytest.raises(ConnectionError):
        LLM(Boom()).chat(b, "t", "s", "u")
    assert b.calls == 1


@pytest.mark.parametrize("text,expected", [
    ('{"x": 2}', {"x": 2}),
    ('```json\n{"x": 2}\n```', {"x": 2}),
    ('<think>hmm</think> Sure: {"x": 2} done', {"x": 2}),
    ("no json here", None),
])
def test_parse_json_loose(text, expected):
    assert parse_json_loose(text) == expected


# ---------- submission ----------

def _answers():
    return [
        Answer("ID_001", "The route is 12.4 km long.", [Evidence("SRC_a", "p. 3", "Route 4 length 12.4 km")]),
        Answer("ID_002", "", []),  # blank answer must become an explicit abstention, never empty
    ]


def test_render_and_validate_ok(tmp_path):
    p = tmp_path / "sub.md"
    write(p, _answers())
    assert validate(p, ["ID_001", "ID_002"]) == []
    raw = p.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r\n" not in raw


def test_validate_catches_missing_duplicate_and_bom(tmp_path):
    p = tmp_path / "sub.md"
    text = render(_answers()) + render([_answers()[0]])
    p.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    probs = validate(p, ["ID_001", "ID_002", "ID_003"])
    joined = " ".join(probs)
    assert "BOM" in joined and "missing" in joined and "duplicated" in joined


def test_answer_cannot_inject_headings(tmp_path):
    p = tmp_path / "sub.md"
    write(p, [Answer("ID_001", "## ID_999\nbad", [Evidence("S", "p. 1", "c")])])
    assert validate(p, ["ID_001"]) == []


def test_learn_layout_from_sample():
    sample = ("# Submission\n\nSome intro.\n\n## Q_TR_0001\n\n**Answer:** ...\n\n### Evidence\n\n- SRC_x | p. 1 | ...\n\n"
              "## Q_TR_0002\n\n**Answer:** ...\n\n### Evidence\n\n- SRC_y | p. 2 | ...\n")
    lay = learn_layout(sample, ["Q_TR_0001", "Q_TR_0002"])
    assert lay.id_heading == "## {qid}"
    assert lay.evidence_heading == "### Evidence"
    assert lay.preamble.startswith("# Submission")


# ---------- retrieval ----------

def test_tokenisers_keep_ids_and_cyrillic():
    toks = word_tokens("Route B-1023 in Рівне, 2019 total 1.234,5 kWh")
    assert "b-1023" in toks and "рівне" in toks and "2019" in toks
    assert char_ngrams("Shkupi")[:2] == ["#shk", "shku"]


def test_store_scopes_to_sources():
    chunks = [
        Chunk("SRC_a", "p. 1", "Bus line 4 runs every 12 minutes in Pristina"),
        Chunk("SRC_a", "p. 2", "Tram depot maintenance schedule"),
        Chunk("SRC_b", "p. 1", "Bus line 4 Skopje frequency 30 minutes"),
        Chunk("SRC_b", "p. 9", "", kind="ocr_needed"),
    ]
    st = Store(chunks)
    hits = st.search("how often does bus line 4 run", ["SRC_a"], k=3)
    assert hits[0][0].locator == "p. 1" and all(c.source_id == "SRC_a" for c, _ in hits)
    hits_all = st.search("bus line 4 frequency", None, k=5)
    assert {c.source_id for c, _ in hits_all} == {"SRC_a", "SRC_b"}
    assert all(c.kind != "ocr_needed" for c, _ in hits_all)
