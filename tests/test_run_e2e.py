"""End-to-end run on the synthetic fixture with the mock model (no GPU, no server)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import make_fixture  # noqa: E402
from cityqa import run  # noqa: E402


def test_e2e_mock_never_indexes_question_files(tmp_path, monkeypatch):
    data = tmp_path / "raw"
    make_fixture.main(data)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "sub.md"
    rc = run.main(["--data", str(data), "--questions", str(data / "Test.csv"), "--work", str(tmp_path / "work"),
                   "--out", str(out), "--backend", "mock"])
    assert rc == 0  # validator passed
    chunks = [json.loads(l) for l in (tmp_path / "work" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    files = {Path(c["file"]).name for c in chunks}
    assert not files & run.COMPETITION_FILES, "question or answer files leaked into the index"
    assert {c["source_id"] for c in chunks} >= {"SRC_aa11pdf", "SRC_bb22reg", "SRC_cc33xls", "SRC_dd44geo"}
    text = out.read_text(encoding="utf-8")
    assert text.count("### Evidence") == len(make_fixture.QUESTIONS)


def test_e2e_unpacked_sources_without_zip(tmp_path, monkeypatch):
    """Sources lying next to the CSVs (no zip) must also be indexed without the question files."""
    data = tmp_path / "raw"
    make_fixture.main(data)
    zipped = data / "SRC_ffff__3dbag_page_a.json"
    import zipfile
    with zipfile.ZipFile(zipped) as z:
        z.extractall(data)
    zipped.unlink()
    monkeypatch.chdir(tmp_path)
    rc = run.main(["--data", str(data), "--work", str(tmp_path / "work"), "--out", str(tmp_path / "s.md"),
                   "--backend", "mock"])
    assert rc == 0
    chunks = (tmp_path / "work" / "chunks.jsonl").read_text(encoding="utf-8")
    assert "Train.csv" not in chunks and "Test.csv" not in chunks


# ---------- robustness ----------

def _run(tmp_path, data, *extra, work="work", out="sub.md"):
    return run.main(["--data", str(data), "--questions", str(data / "Test.csv"), "--work", str(tmp_path / work),
                     "--out", str(tmp_path / out), "--backend", "mock", *extra])


def test_competition_files_matched_case_insensitively():
    for name in ["test.csv", "TRAIN.CSV", "samplesubmission.MD", "Sample_Submission_v2.md", "starternotebook.IPYNB",
                 "anything.ipynb", "sourcemanifest.csv", "ALLOWEDDATASETS.CSV"]:
        assert run.is_competition_file(name), name
    for name in ["SRC_a__report.pdf", "sample_data.csv", "submission_rules.txt"]:
        assert not run.is_competition_file(name), name


def test_e2e_uppercase_question_files_not_indexed(tmp_path, monkeypatch):
    data = tmp_path / "raw"
    make_fixture.main(data)
    zipped = data / "SRC_ffff__3dbag_page_a.json"
    import zipfile
    with zipfile.ZipFile(zipped) as z:
        z.extractall(data)
    zipped.unlink()
    (data / "Train.csv").rename(data / "TRAIN.CSV")
    (data / "Notes.ipynb").write_text("{}", encoding="utf-8")
    (data / "sample_submission_old.md").write_text("## Q_X_1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert _run(tmp_path, data) == 0
    files = {Path(json.loads(l)["file"]).name.lower()
             for l in (tmp_path / "work" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()}
    assert not files & {"train.csv", "notes.ipynb", "sample_submission_old.md", "test.csv"}


def test_exception_isolation_and_error_log(tmp_path, monkeypatch):
    from cityqa.pipeline import Answerer
    data = tmp_path / "raw"
    make_fixture.main(data)
    monkeypatch.chdir(tmp_path)
    orig = Answerer.answer

    def flaky(self, q):
        if q.qid in ("Q_TR_002", "Q_GR_001"):
            raise RuntimeError("boom " + q.qid)
        return orig(self, q)

    monkeypatch.setattr(Answerer, "answer", flaky)
    assert _run(tmp_path, data, "--workers", "3") == 0
    text = (tmp_path / "sub.md").read_text(encoding="utf-8")
    assert text.count("### Evidence") == len(make_fixture.QUESTIONS)
    assert text.count("do not contain enough information") >= 2
    errlog = (tmp_path / "logs" / "errors.log").read_text(encoding="utf-8")
    assert "boom Q_TR_002" in errlog and "Traceback" in errlog and "boom Q_GR_001" in errlog
    # abstention cites the question's first source id
    assert "SRC_bb22reg | whole source" in text and "SRC_dd44geo | whole source" in text


def test_resume_skips_done_ids_and_reuses_answers(tmp_path, monkeypatch, capsys):
    from cityqa.pipeline import Answerer
    data = tmp_path / "raw"
    make_fixture.main(data)
    monkeypatch.chdir(tmp_path)
    assert _run(tmp_path, data, out="first.md") == 0
    ckpt = tmp_path / "work" / "answers_Test.jsonl"
    recs = [json.loads(l) for l in ckpt.read_text(encoding="utf-8").splitlines()]
    assert {r["qid"] for r in recs} == {q[0] for q in make_fixture.QUESTIONS}
    assert set(recs[0]) >= {"qid", "text", "evidence", "route", "calls", "gen_tokens"}

    # Keep only two answers (plus a truncated last line), as after a crash.
    keep = recs[:2]
    ckpt.write_text("\n".join(json.dumps(r) for r in keep) + "\n" + '{"qid": "Q_BAD", "te', encoding="utf-8")
    calls: list[str] = []
    orig = Answerer.answer

    def spy(self, q):
        calls.append(q.qid)
        return orig(self, q)

    monkeypatch.setattr(Answerer, "answer", spy)
    assert _run(tmp_path, data, "--resume", out="second.md") == 0
    assert sorted(calls) == sorted({q[0] for q in make_fixture.QUESTIONS} - {r["qid"] for r in keep})
    assert (tmp_path / "second.md").read_text(encoding="utf-8") == (tmp_path / "first.md").read_text(encoding="utf-8")
    assert "resume: 2 answers reused" in capsys.readouterr().out


def test_without_resume_checkpoint_restarts(tmp_path, monkeypatch):
    data = tmp_path / "raw"
    make_fixture.main(data)
    monkeypatch.chdir(tmp_path)
    assert _run(tmp_path, data) == 0
    assert _run(tmp_path, data) == 0
    lines = (tmp_path / "work" / "answers_Test.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(make_fixture.QUESTIONS)


def test_table_sample_layout_error_exits_nonzero_unless_forced(tmp_path, monkeypatch, capsys):
    data = tmp_path / "raw"
    make_fixture.main(data)
    (data / "SampleSubmission.md").write_text(
        "| ID | Answer |\n|---|---|\n| Q_TR_001 | x |\n| Q_TR_002 | y |\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert _run(tmp_path, data) != 0
    assert "LAYOUT ERROR" in capsys.readouterr().err
    assert _run(tmp_path, data, "--force-default-layout") == 0


def test_startup_layout_and_route_summary_printed(tmp_path, monkeypatch, capsys):
    data = tmp_path / "raw"
    make_fixture.main(data)
    monkeypatch.chdir(tmp_path)
    assert _run(tmp_path, data) == 0
    out = capsys.readouterr().out
    assert "layout: id line: '## {qid}'" in out and "evidence heading: '### Evidence'" in out
    assert "routes:" in out and "fallbacks:" in out and "abstentions:" in out


def test_half_finished_caches_are_rebuilt(tmp_path, monkeypatch):
    data = tmp_path / "raw"
    make_fixture.main(data)
    monkeypatch.chdir(tmp_path)
    work = tmp_path / "work"
    (work / "sources").mkdir(parents=True)
    (work / "sources" / "stale.txt").write_text("half extracted", encoding="utf-8")   # no .done marker
    (work / "sources.tmp").mkdir()
    (work / "chunks.jsonl").write_text('{"source_id": "stale"', encoding="utf-8")      # truncated
    assert _run(tmp_path, data) == 0
    assert (work / "sources" / ".done").exists() and not (work / "sources.tmp").exists()
    assert not (work / "sources" / "stale.txt").exists() and not (work / "chunks.jsonl.tmp").exists()
    assert "stale" not in (work / "chunks.jsonl").read_text(encoding="utf-8")


def test_cache_from_other_data_folder_is_rebuilt(tmp_path):
    a, b, work = tmp_path / "a", tmp_path / "b", tmp_path / "work"
    for d, text in ((a, "alpha source"), (b, "beta source")):
        d.mkdir()
        (d / "SRC_x1__note.txt").write_text(text, encoding="utf-8")
    src = run.prepare_sources(a, work)
    (work / "answers_Test.jsonl").write_text('{"qid": "Q1", "text": "old"}\n', encoding="utf-8")
    assert run.prepare_sources(a, work) == src                      # same data: cache reused
    assert (work / "answers_Test.jsonl").exists()
    run.prepare_sources(b, work)                                    # other data: rebuilt, checkpoint dropped
    assert (src / "SRC_x1__note.txt").read_text(encoding="utf-8") == "beta source"
    assert not (work / "answers_Test.jsonl").exists()


def test_table_files_use_ingest_source_id_resolution(tmp_path):
    src = tmp_path / "src"
    (src / "SRC_folder1" / "nested").mkdir(parents=True)
    (src / "SRC_folder1" / "nested" / "t.csv").write_text("a\n1\n", encoding="utf-8")
    (src / "SRC_name1__x.xlsx").write_bytes(b"")
    (src / "plain.csv").write_text("a\n1\n", encoding="utf-8")
    (src / "unmapped.csv").write_text("a\n1\n", encoding="utf-8")
    man = tmp_path / "SourceManifest.csv"
    man.write_text("Source_ID,File_Name\nSRC_man1,plain.csv\n", encoding="utf-8")
    t = run.table_files(src, man)
    assert set(t) == {"SRC_folder1", "SRC_name1", "SRC_man1"}
    assert t["SRC_man1"][0].name == "plain.csv"


def test_dead_model_server_fails_fast(tmp_path, monkeypatch, capsys):
    data = tmp_path / "raw"
    make_fixture.main(data)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CITYQA_LLM_URL", "http://127.0.0.1:9")   # nothing listens here
    monkeypatch.setenv("CITYQA_HEALTH_WAIT", "0")
    monkeypatch.delenv("CITYQA_ALLOW_MOCK", raising=False)
    rc = run.main(["--data", str(data), "--questions", str(data / "Test.csv"), "--work", str(tmp_path / "work"),
                   "--out", str(tmp_path / "sub.md"), "--backend", "llama", "--no-dense"])
    assert rc == 1
    assert "MODEL SERVER ERROR" in capsys.readouterr().err
