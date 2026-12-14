"""Tests for the synthetic Pristina data pack, the flag engine and the evaluation set."""
import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

from pristina import flags as F
from pristina import make_data, make_eval

ROOT = Path(__file__).resolve().parents[1]
CSV_FILES = ["routes.txt", "stops.txt", "trips.txt", "stop_times.txt", "punctuality.csv", "traffic_counts.csv",
             "complaints.csv"]
ALL_FILES = CSV_FILES + ["new_zones.geojson", "README.md"]
EXPECTED_IDS = {
    "low_punctuality:L2", "low_punctuality:L7", "long_peak_headway:L4", "complaint_density_line:L5",
    "complaint_density_stop:S019", "uncovered_zone:Z1", "uncovered_zone:Z2", "uncovered_zone:Z3",
}


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _digest(folder: Path) -> dict:
    return {n: hashlib.sha256((folder / n).read_bytes()).hexdigest() for n in ALL_FILES}


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    return make_data.main(tmp_path_factory.mktemp("pristina"))


@pytest.fixture(scope="module")
def flags(data):
    return F.compute_flags(data)


def _by_id(flags):
    return {f["id"]: f for f in flags}


# ---------------------------------------------------------------- generator
def test_generator_is_deterministic(data, tmp_path):
    second = make_data.main(tmp_path / "again")
    assert _digest(data) == _digest(second)


def test_committed_demo_data_is_current(data):
    committed = ROOT / "demo" / "pristina" / "data"
    if not committed.exists():
        pytest.skip("demo data not generated yet")
    assert _digest(data) == _digest(committed), "run: python -m pristina.make_data"


def test_everything_is_labelled_synthetic(data):
    assert "synthetic" in (data / "README.md").read_text(encoding="utf-8").lower()
    for name in CSV_FILES:
        rows = _rows(data / name)
        assert rows and {r["synthetic"] for r in rows} == {"true"}, name
    gj = json.loads((data / "new_zones.geojson").read_text(encoding="utf-8"))
    assert gj["synthetic"] is True
    assert all(f["properties"]["synthetic"] is True for f in gj["features"])


def test_data_shape(data):
    stops = _rows(data / "stops.txt")
    assert len(_rows(data / "routes.txt")) == 8
    assert all(42.55 < float(s["stop_lat"]) < 42.72 and 21.05 < float(s["stop_lon"]) < 21.25 for s in stops)
    assert 3 <= sum(1 for s in stops if s["stop_name_sr"]) <= 10
    complaints = _rows(data / "complaints.csv")
    assert {c["language"] for c in complaints} == {"sq", "sr-Latn", "sr-Cyrl", "en"}
    cyr = [c for c in complaints if c["language"] == "sr-Cyrl"]
    assert cyr and all(re.search("[Ѐ-ӿ]", c["text"]) for c in cyr)
    assert all(c["line_id"] or c["stop_id"] for c in complaints)
    stop_ids = {s["stop_id"] for s in stops}
    assert all(c["stop_id"] in stop_ids for c in complaints if c["stop_id"])
    assert len(_rows(data / "punctuality.csv")) == 8 * make_data.N_WEEKS
    assert len(json.loads((data / "new_zones.geojson").read_text(encoding="utf-8"))["features"]) >= 3


def test_planted_pattern_numbers(data):
    heads = F.compute_headways(data)
    assert heads["L4"]["peak_min"] == 25 and heads["L8"]["peak_min"] == 15
    assert all(heads[r]["peak_min"] <= 15 for r in heads if r != "L4")
    zones = {z["zone_id"]: z for z in F.zone_distances(data)}
    assert all(zones[z]["nearest_m"] > 400 for z in ("Z1", "Z2", "Z3"))
    assert zones["Z6"]["nearest_m"] <= 400 and zones["Z4"]["stops_within"] >= 1 and zones["Z5"]["stops_within"] >= 2


# ---------------------------------------------------------------- flags
def test_each_planted_pattern_gives_exactly_the_expected_flag(flags):
    assert {f["id"] for f in flags} == EXPECTED_IDS
    assert len(flags) == len(EXPECTED_IDS)
    f = _by_id(flags)
    assert f["low_punctuality:L2"]["severity"] == "high" and f["low_punctuality:L2"]["metrics"]["on_time_share"] < 0.70
    assert f["low_punctuality:L7"]["severity"] == "low"
    assert f["long_peak_headway:L4"]["metrics"]["peak_headway_min"] == 25
    assert f["complaint_density_line:L5"]["metrics"]["complaints_in_window"] == 16
    assert f["complaint_density_stop:S019"]["metrics"]["complaints_in_window"] == 8
    assert f["complaint_density_stop:S019"]["target"]["name"] == "Dragodan Veri"
    assert [f[f"uncovered_zone:{z}"]["severity"] for z in ("Z1", "Z2", "Z3")] == ["high", "medium", "low"]
    for near_miss in ("low_punctuality:L6", "long_peak_headway:L8", "uncovered_zone:Z6", "uncovered_zone:Z4",
                      "uncovered_zone:Z5"):
        assert near_miss not in f


def test_flag_structure_and_stable_ids(data, flags):
    again = F.compute_flags(data)
    assert again == flags
    json.dumps(flags)  # plain data only
    keys = {"id", "kind", "target", "severity", "summary", "evidence", "metrics", "thresholds"}
    for f in flags:
        assert keys <= set(f)
        assert f["severity"] in ("low", "medium", "high")
        assert {"type", "id", "name"} <= set(f["target"])
        assert f["evidence"] and f["thresholds"] and f["metrics"]
        assert f["id"].endswith(":" + f["target"]["id"])
    sev = [{"high": 0, "medium": 1, "low": 2}[f["severity"]] for f in flags]
    assert sev == sorted(sev)


def test_evidence_references_real_rows(data, flags):
    cache = {}
    for f in flags:
        for e in f["evidence"]:
            name = e["source_file"]
            if name.endswith(".geojson"):
                feats = json.loads((data / name).read_text(encoding="utf-8"))["features"]
                props = feats[e["row"] - 1]["properties"]
                assert props["zone_id"] == e["id"]
                for k, v in e["quoted"].items():
                    assert str(props[k]) == v
                continue
            rows = cache.setdefault(name, _rows(data / name))
            row = rows[e["row"] - 1]
            assert e["quoted"], e
            for k, v in e["quoted"].items():
                assert row[k] == v, (f["id"], e["row"], k)
    # complaint evidence belongs to the flagged target and the review window
    for f in flags:
        if f["kind"].startswith("complaint_density"):
            col = "line_id" if f["kind"].endswith("line") else "stop_id"
            for e in f["evidence"]:
                assert e["quoted"][col] == f["target"]["id"]
                assert f["metrics"]["window_start"] <= e["quoted"]["date"] <= f["metrics"]["window_end"]
            assert len(f["evidence"]) == min(f["metrics"]["complaints_in_window"], 6)


def test_punctuality_evidence_covers_the_averaged_weeks(flags):
    f = _by_id(flags)["low_punctuality:L2"]
    assert [e["quoted"]["week_start"] for e in f["evidence"]] == f["metrics"]["weeks"]
    assert all(e["quoted"]["route_id"] == "L2" for e in f["evidence"])


def test_wording_is_review_suggested_never_change(flags):
    banned = re.compile(r"change|re-?route|modify|alter", re.I)
    for f in flags:
        assert f["summary"].startswith("Review suggested")
        assert not banned.search(f["summary"])
        assert not banned.search(json.dumps(f, ensure_ascii=False)), f["id"]
    memo = F.flags_to_markdown(flags, {})
    assert not banned.search(memo)


def test_thresholds_are_configurable(data, flags):
    base = {f["id"] for f in flags}
    f = {x["id"] for x in F.compute_flags(data, {"punctuality_threshold": 0.80})}
    assert "low_punctuality:L6" in f and "low_punctuality:L5" in f and base <= f
    f = {x["id"] for x in F.compute_flags(data, {"peak_headway_min": 30})}
    assert "long_peak_headway:L4" not in f
    f = {x["id"] for x in F.compute_flags(data, {"peak_headway_min": 14})}
    assert "long_peak_headway:L8" in f
    f = {x["id"] for x in F.compute_flags(data, {"zone_stop_distance_m": 2000})}
    assert not any(i.startswith("uncovered_zone") for i in f)
    f = {x["id"] for x in F.compute_flags(data, {"zone_stop_distance_m": 100})}
    assert "uncovered_zone:Z6" in f
    f = {x["id"] for x in F.compute_flags(data, {"complaints_per_stop": 10})}
    assert "complaint_density_stop:S019" not in f
    f = {x["id"] for x in F.compute_flags(data, {"as_of": "2026-10-15"})}
    assert "complaint_density_line:L5" not in f


def test_flags_to_markdown(flags):
    decisions = {"complaint_density_stop:S019": {"decision": "accept", "note": "Visit the stop shelter."},
                 "low_punctuality:L7": {"decision": "dismiss", "note": "Known roadworks."},
                 "uncovered_zone:Z3": "accept"}
    memo = F.flags_to_markdown(flags, decisions)
    assert memo.startswith("# Route review memo")
    assert "SYNTHETIC" in memo
    assert "2 accepted for review, 1 dismissed, 5 pending" in memo
    assert "Visit the stop shelter." in memo and "Known roadworks." in memo
    assert memo.count("**Planner decision:**") == len(flags)
    assert "**Planner decision:** accept" in memo and "**Planner decision:** dismiss" in memo
    for f in flags:
        assert f["id"] in memo and f["summary"] in memo
    assert "`complaints.csv` row" in memo
    assert "—" not in memo and "–" not in memo


# ---------------------------------------------------------------- evaluation set
@pytest.fixture(scope="module")
def eval_rows(data, tmp_path_factory):
    out = make_eval.main(data, tmp_path_factory.mktemp("eval") / "eval.csv")
    return out, _rows(out)


def test_eval_set_shape(eval_rows):
    out, rows = eval_rows
    assert list(rows[0]) == ["id", "lang", "question", "expected_answer", "answer_type", "source_files"]
    assert len(rows) == 50 and len({r["id"] for r in rows}) == 50
    langs = {r["lang"] for r in rows}
    assert langs == {"sq", "sr-Latn", "sr-Cyrl", "en"}
    assert all(sum(1 for r in rows if r["lang"] == l) >= 8 for l in langs)
    assert {r["answer_type"] for r in rows} == {"number", "text", "list", "insufficient"}
    traps = [r for r in rows if r["answer_type"] == "insufficient"]
    assert 3 <= len(traps) <= 8 and all(r["expected_answer"] == make_eval.INSUFFICIENT for r in traps)
    assert all(r["expected_answer"] and r["question"] for r in rows)
    for r in rows:
        if r["answer_type"] == "number":
            float(r["expected_answer"])
    assert all(re.search("[Ѐ-ӿ]", r["question"]) for r in rows if r["lang"] == "sr-Cyrl")


def test_eval_answers_come_from_the_data(data, flags, eval_rows):
    _, rows = eval_rows
    cm = _rows(data / "complaints.csv")
    by_q = {r["id"]: r for r in rows}
    l5 = sum(1 for c in cm if c["line_id"] == "L5")
    assert by_q["PQ09"]["expected_answer"] == str(l5) and l5 == 22
    zones = sorted(f["target"]["name"] for f in flags if f["kind"] == "uncovered_zone")
    assert by_q["PQ34"]["expected_answer"] == "; ".join(zones) == by_q["PQ35"]["expected_answer"]
    assert by_q["PQ40"]["expected_answer"] == "4"
    assert by_q["PQ37"]["expected_answer"] == "25.0" and by_q["PQ38"]["expected_answer"] == "15.0"
    assert by_q["PQ41"]["expected_answer"] == "Čaglavica"
    cat = sum(1 for c in cm if c["category"] == "delay")
    assert by_q["PQ12"]["expected_answer"] == str(cat)
    # every source file named exists in the data folder
    for r in rows:
        for name in r["source_files"].split(";"):
            assert (data / name).exists(), name


def test_eval_is_deterministic_and_committed_copy_is_current(data, eval_rows, tmp_path):
    out, _ = eval_rows
    again = make_eval.main(data, tmp_path / "eval2.csv")
    assert out.read_bytes() == again.read_bytes()
    committed = ROOT / "demo" / "pristina" / "eval.csv"
    if committed.exists():
        assert committed.read_bytes() == out.read_bytes(), "run: python -m pristina.make_eval"


def test_no_long_dashes_in_pristina_files():
    files = list((ROOT / "src" / "pristina").glob("*.py")) + [ROOT / "tests" / "test_pristina.py"]
    files += list((ROOT / "demo" / "pristina").rglob("*.*"))
    for p in files:
        if p.suffix in (".py", ".md", ".csv", ".txt", ".geojson"):
            text = p.read_text(encoding="utf-8")
            if p.name == "test_pristina.py":  # this file spells the characters as escapes
                continue
            assert "—" not in text and "–" not in text, p
