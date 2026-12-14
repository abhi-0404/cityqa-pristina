"""Route Evidence Assistant (src/pristina/app.py): flags, decisions, memo, ask without a model, health."""
import json

import pytest
from fastapi.testclient import TestClient

from pristina import app as A
from pristina import make_data
import csv
from pathlib import Path

from cityqa.pipeline import agg_from_question
from pristina.engine import normalise_query, pick_sources


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    return make_data.main(tmp_path_factory.mktemp("pack"))


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("work")   # index built once per module; decisions state is per test


@pytest.fixture()
def client(pack, work, tmp_path, monkeypatch):
    monkeypatch.setenv("PRISTINA_DATA", str(pack))
    monkeypatch.setenv("PRISTINA_STATE", str(tmp_path / "state"))
    monkeypatch.setenv("PRISTINA_WORK", str(work))
    monkeypatch.setenv("PRISTINA_NO_DENSE", "1")
    monkeypatch.setenv("CITYQA_LLM_URL", "http://127.0.0.1:9")   # nothing listens here: the model is offline
    monkeypatch.delenv("CITYQA_BACKEND", raising=False)
    return TestClient(A.app)


def test_index_page_is_served_and_labelled_synthetic(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "SYNTHETIC DEMO DATA" in r.text
    assert "http://" not in r.text.replace("http://www.w3.org/2000/svg", "")   # offline: no CDN, no external calls


def test_flags_endpoint(client):
    j = client.get("/api/flags").json()
    ids = {f["id"] for f in j["flags"]}
    assert {"low_punctuality:L2", "long_peak_headway:L4", "complaint_density_stop:S019", "uncovered_zone:Z1"} <= ids
    assert j["synthetic"] is True and j["counts"]["total"] == len(j["flags"]) == j["counts"]["pending"]
    assert all(f["decision"] == "pending" and f["summary"].startswith("Review suggested") for f in j["flags"])
    ranks = [{"high": 0, "medium": 1, "low": 2}[f["severity"]] for f in j["flags"]]
    assert ranks == sorted(ranks)


def test_decision_is_persisted_and_survives_reload(client, tmp_path):
    r = client.post("/api/flags/low_punctuality:L2/decision", json={"decision": "accept", "note": "Check Line 2 with GPS"})
    assert r.status_code == 200
    stored = json.loads((tmp_path / "state" / "decisions.json").read_text(encoding="utf-8"))
    assert stored["low_punctuality:L2"]["decision"] == "accept"
    assert stored["low_punctuality:L2"]["note"] == "Check Line 2 with GPS"
    assert not list((tmp_path / "state").glob("*.tmp"))   # atomic write leaves no temp file behind
    client.post("/api/flags/uncovered_zone:Z1/decision", json={"decision": "dismiss", "note": ""})
    j = client.get("/api/flags").json()
    by_id = {f["id"]: f for f in j["flags"]}
    assert by_id["low_punctuality:L2"]["decision"] == "accept" and by_id["low_punctuality:L2"]["note"] == "Check Line 2 with GPS"
    assert by_id["uncovered_zone:Z1"]["decision"] == "dismiss"
    assert j["counts"]["accept"] == 1 and j["counts"]["dismiss"] == 1
    client.post("/api/flags/low_punctuality:L2/decision", json={"decision": "pending"})   # undo
    assert "low_punctuality:L2" not in json.loads((tmp_path / "state" / "decisions.json").read_text(encoding="utf-8"))


def test_decision_rejects_unknown_flag_and_bad_value(client):
    assert client.post("/api/flags/nope:X/decision", json={"decision": "accept"}).status_code == 404
    assert client.post("/api/flags/low_punctuality:L2/decision", json={"decision": "approve"}).status_code == 422


def test_memo_includes_decisions_and_is_a_download(client):
    client.post("/api/flags/complaint_density_stop:S019/decision", json={"decision": "accept", "note": "Visit the stop"})
    client.post("/api/flags/uncovered_zone:Z2/decision", json={"decision": "dismiss", "note": "Planned for 2027"})
    r = client.get("/api/memo")
    assert r.status_code == 200 and "review-memo.md" in r.headers["content-disposition"]
    memo = r.text
    assert memo.startswith("# Route review memo") and "SYNTHETIC DATA" in memo
    assert "**Planner decision:** accept" in memo and "Visit the stop" in memo
    assert "**Planner decision:** dismiss" in memo and "Planned for 2027" in memo
    assert "1 accepted for review, 1 dismissed" in memo


def test_ask_without_model_is_evidence_only_and_never_fails(client):
    r = client.post("/api/ask", json={"question": "Show the complaints recorded for line 5"})
    assert r.status_code == 200
    j = r.json()
    assert j["mode"] == "evidence-only" and "offline" in j["answer"].lower()
    assert j["evidence"] and all({"source_id", "locator", "claim"} <= set(e) for e in j["evidence"])
    assert j["evidence"][0]["source_id"] == "complaints.csv"
    assert isinstance(j["seconds"], float) and j["route"]


@pytest.mark.parametrize("question,expected", [
    ("Ankesat e regjistruara për linjën 5", "complaints.csv"),                                      # Albanian
    ("Procenat vožnji na vreme na liniji 7", "punctuality.csv"),                                      # Serbian Latin
    ("Кашњење на линији 1", "punctuality.csv"),                                                      # Serbian Cyrillic
    ("Vehicle counts at the junction Rrethi i Veternikut", "traffic_counts.csv"),
])
def test_ask_finds_the_right_file_in_every_language(client, question, expected):
    j = client.post("/api/ask", json={"question": question}).json()
    assert j["mode"] == "evidence-only"
    assert j["evidence"][0]["source_id"] == expected


def test_ask_rejects_an_empty_question(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "   "}).status_code == 422


def test_health(client):
    j = client.get("/api/health").json()
    assert j["model_reachable"] is False and j["synthetic"] is True
    client.post("/api/ask", json={"question": "complaints for line 5"})   # waits for the index
    j = client.get("/api/health").json()
    assert j["engine_ready"] is True and j["chunks"] > 0


def test_map_marks_flagged_items(client):
    m = client.get("/api/map").json()
    assert {z["id"] for z in m["zones"] if z["flagged"]} == {"Z1", "Z2", "Z3"}
    assert {s["id"] for s in m["stops"] if s["flagged"]} == {"S019"}
    assert len(m["stops"]) == 32 and all(len(z["ring"]) >= 4 for z in m["zones"])


def test_normalise_query_handles_cyrillic_and_accents():
    assert normalise_query("Čaglavica Ђурђево Gërmia") == "caglavica djurdjevo germia"
    assert pick_sources.__doc__


def test_engine_has_no_english_cue_shim():
    """The core gloss (cityqa.lang) replaced the engine's own '(English cue: ...)' suffix."""
    import pristina.engine as E
    assert not hasattr(E, "with_cue") and not hasattr(E, "CUE_RULES")


@pytest.mark.parametrize("qid,agg", [
    ("PQ04", "mean"), ("PQ09", "count"), ("PQ14", "count"), ("PQ27", "max"), ("PQ29", "mean"),
    ("PQ10", "count"), ("PQ28", "max"),
])
def test_core_gloss_gives_the_table_route_its_aggregate(qid, agg):
    """sq and sr operation words reach the cityqa rule layer through cityqa.lang.gloss, not an engine shim."""
    from cityqa.lang import gloss
    eval_csv = Path(__file__).resolve().parents[1] / "demo" / "pristina" / "eval.csv"
    q = {r["id"]: r["question"] for r in csv.DictReader(eval_csv.open(encoding="utf-8"))}[qid]
    assert agg_from_question(gloss(q)) == agg


def test_ask_answers_planner_questions_by_rule_even_when_the_model_is_offline(client):
    j = client.post("/api/ask", json={"question": "Sa ankesa janë regjistruar gjithsej për linjën 5?"}).json()
    assert j["mode"] == "planner" and j["route"].startswith("planner:")
    assert "22" in j["answer"] and j["evidence"][0]["source_id"] == "complaints.csv"
