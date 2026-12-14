"""Run-level robustness cases (mock backend). Usage: python tests/stress/repro_run_robustness.py [case ...]"""
from __future__ import annotations

import csv
import shutil
import sys
import zipfile
from pathlib import Path

from stress_common import make_mini, run_cli, scratch, tail

CASES = {}


def case(f):
    CASES[f.__name__] = f
    return f


def fresh(name):
    base = scratch(name)
    data = make_mini(base / "raw")
    return base, data


def go(base, data, *extra, q=None, out="sub.md"):
    return run_cli(base, "--data", str(data), "--questions", str(q or data / "Test.csv"), "--work", str(base / "work"),
                   "--out", str(base / out), "--backend", "mock", *extra)


def show(name, res):
    rc, out, secs = res
    print(f"=== {name}: rc={rc} {secs:.1f}s\n{tail(out, 6)}\n")


@case
def baseline():
    b, d = fresh("baseline"); show("baseline", go(b, d))


@case
def empty_data_dir():
    b = scratch("empty"); d = b / "raw"; d.mkdir()
    (d / "Test.csv").write_text("ID,Question,Source_IDs\nQ1,What?,SRC_x\n", encoding="utf-8")
    show("empty data dir (only Test.csv)", go(b, d))


@case
def missing_data_dir():
    b = scratch("missing"); d = b / "nope"
    (b / "Test.csv").write_text("ID,Question,Source_IDs\nQ1,What?,SRC_x\n", encoding="utf-8")
    show("data dir missing", go(b, d, q=b / "Test.csv"))


@case
def missing_test_csv():
    b, d = fresh("notest"); (d / "Test.csv").unlink(); show("Test.csv missing", go(b, d))


@case
def empty_test_csv():
    b, d = fresh("emptytest"); (d / "Test.csv").write_text("", encoding="utf-8"); show("Test.csv 0 bytes", go(b, d))


@case
def header_only_test_csv():
    b, d = fresh("hdronly"); (d / "Test.csv").write_text("ID,Question,Source_IDs\n", encoding="utf-8")
    show("Test.csv header only", go(b, d))


@case
def no_manifest():
    b, d = fresh("nomanifest"); (d / "SourceManifest.csv").unlink(); show("no SourceManifest.csv", go(b, d))


@case
def no_source_ids_column():
    b, d = fresh("nosrc")
    (d / "Test.csv").write_text("ID,Question\nQ_TR_001,What is the total length of bus route 4?\nQ_X,How many buses are electric?\n", encoding="utf-8")
    show("no Source_IDs column", go(b, d))
    print(Path(b / "sub.md").read_text(encoding="utf-8")[:900])


@case
def unknown_source_ids():
    b, d = fresh("unksrc")
    (d / "Test.csv").write_text("ID,Question,Source_IDs\nQ1,What is the total length of bus route 4?,SRC_nonexistent\nQ2,Hi,\n", encoding="utf-8")
    show("unknown / empty source ids", go(b, d))
    print(Path(b / "sub.md").read_text(encoding="utf-8")[:1200])


@case
def duplicate_ids():
    b, d = fresh("dupid")
    (d / "Test.csv").write_text("ID,Question,Source_IDs\nQ1,What is route 4 length?,SRC_aa11pdf\nQ1,Again?,SRC_aa11pdf\n", encoding="utf-8")
    show("duplicate question ids", go(b, d))


@case
def blank_id():
    b, d = fresh("blankid")
    (d / "Test.csv").write_text("ID,Question,Source_IDs\nQ1,What is route 4 length?,SRC_aa11pdf\n,Again?,SRC_aa11pdf\n", encoding="utf-8")
    show("blank question id", go(b, d))


@case
def bom_crlf_semicolon():
    b, d = fresh("bomcrlf")
    (d / "Test.csv").write_bytes("\ufeffID;Question;Source_IDs\r\nQ1;What is the total length of bus route 4?;SRC_aa11pdf\r\n".encode("utf-8"))
    show("BOM + CRLF + semicolon delimiter", go(b, d))
    print(Path(b / "sub.md").read_text(encoding="utf-8")[:500])


@case
def cp1251_test_csv():
    b, d = fresh("cp1251")
    (d / "Test.csv").write_bytes("ID,Question,Source_IDs\nQ1,Яка загальна довжина маршруту 4?,SRC_aa11pdf\n".encode("cp1251"))
    show("Test.csv in cp1251", go(b, d))


@case
def utf16_test_csv():
    b, d = fresh("utf16")
    (d / "Test.csv").write_bytes("ID,Question,Source_IDs\nQ1,Route 4 length?,SRC_aa11pdf\n".encode("utf-16"))
    show("Test.csv in UTF-16 (Excel Unicode text)", go(b, d))


@case
def empty_and_huge_question():
    b, d = fresh("hugeq")
    with (d / "Test.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["ID", "Question", "Source_IDs"])
        w.writerow(["Q1", "", "SRC_aa11pdf"]); w.writerow(["Q2", "   ", "SRC_aa11pdf"])
        w.writerow(["Q3", "route 4 length " * 20000, "SRC_aa11pdf"])
        w.writerow(["Q4", "multi\nline ### Evidence\n## Q1\n- x | y | z", "SRC_aa11pdf"])
    show("empty, huge (300k chars), injection-looking questions", go(b, d))
    print(Path(b / "sub.md").read_text(encoding="utf-8")[:1500])


@case
def odd_ids():
    b, d = fresh("oddids")
    ids = ["1", "2", "Q 3", "a/b", "Q_1", "Q_10", "ünï-4", "## x", "5|6"]
    with (d / "Test.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["ID", "Question", "Source_IDs"])
        for i in ids:
            w.writerow([i, "What is the total length of bus route 4?", "SRC_aa11pdf"])
    show("odd ids", go(b, d))
    print(Path(b / "sub.md").read_text(encoding="utf-8")[:700])


@case
def corrupt_files():
    b, d = fresh("corrupt")
    z = d / "SRC_ffff__3dbag_page_a.json"
    # replace the zip with a zip containing a corrupt pdf, corrupt xlsx, truncated zip, no-extension file, zip-in-zip
    import io
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as iz:
        iz.writestr("SRC_in11__inner.txt", "Inner text: tram line 3 is 8.1 km long.")
    inner2 = io.BytesIO()
    with zipfile.ZipFile(inner2, "w") as iz:
        iz.writestr("SRC_in22__inner2.zip", inner.getvalue())
    with zipfile.ZipFile(z, "a") as zf:
        zf.writestr("SourceMaterials/SRC_bad1__broken.pdf", b"%PDF-1.4 garbage" * 10)
        zf.writestr("SourceMaterials/SRC_bad2__broken.xlsx", b"PK\x03\x04notreallyxlsx")
        zf.writestr("SourceMaterials/SRC_bad3__trunc.zip", inner.getvalue()[:40])
        zf.writestr("SourceMaterials/SRC_bad4__noext", "plain text without extension: kiosk count 42")
        zf.writestr("SourceMaterials/SRC_bad5__nested.zip", inner2.getvalue())
        zf.writestr("SourceMaterials/SRC_bad6__empty.pdf", b"")
        zf.writestr("SourceMaterials/SRC_bad7__latin.csv", "a;b\n1;2\n".encode("utf-16"))
    show("corrupt PDF/xlsx/zip, nested zip, no extension", go(b, d))
    import json
    p = b / "work" / "ingest_stats.json"
    if p.exists():
        st = json.loads(p.read_text(encoding="utf-8")); print({k: st[k] for k in ("files", "chunks", "errors", "skipped")})


@case
def zip_colon_name():
    b, d = fresh("zipcolon")
    z = d / "SRC_ffff__3dbag_page_a.json"
    with zipfile.ZipFile(z, "a") as zf:
        zf.writestr("SourceMaterials/SRC_cl11__report 2023-05-01 10:30:00: final.txt", "text with colon name")
    show("zip member name containing ':' (valid on Linux)", go(b, d))


@case
def zip_dotdot_substring():
    b, d = fresh("zipdots")
    z = d / "SRC_ffff__3dbag_page_a.json"
    with zipfile.ZipFile(z, "a") as zf:
        zf.writestr("SourceMaterials/SRC_dd55__notes...txt", "dots in name")
    show("zip member 'notes...txt' (dots ok?)", go(b, d))


@case
def unzipped_big_folder_with_non_utf8_names():
    b, d = fresh("nonutf8")
    show("baseline for nonutf8", go(b, d))


@case
def resume_after_interrupt():
    b, d = fresh("resume")
    rc, out, s = go(b, d, "--limit", "2")
    print("first run limit 2:", rc, tail(out, 3))
    ck = list((b / "work").glob("answers_*.jsonl"))
    print("checkpoints:", ck)
    # corrupt the last checkpoint line (killed mid-write)
    p = ck[0]; txt = p.read_text(encoding="utf-8"); p.write_text(txt + '{"qid": "Q_EN_001", "text": "par', encoding="utf-8")
    rc, out, s = go(b, d, "--resume")
    show("resume with truncated last line", (rc, out, s))


@case
def resume_with_changed_questions():
    b, d = fresh("resume2")
    go(b, d, "--limit", "2")
    # same file stem 'Test' but different question text
    t = (d / "Test.csv").read_text(encoding="utf-8").replace("total length of bus route 4", "number of stops on route 4")
    (d / "Test.csv").write_text(t, encoding="utf-8")
    rc, out, s = go(b, d, "--resume")
    print(tail(out, 3))
    sub = (b / "sub.md").read_text(encoding="utf-8")
    print("answers reused from checkpoint despite changed question text? ->", "resume:" in out)


@case
def work_dir_inside_data():
    b, d = fresh("workindata")
    show("work dir inside data dir", run_cli(b, "--data", str(d), "--questions", str(d / "Test.csv"), "--work", str(d / "work"), "--out", str(b / "s.md"), "--backend", "mock"))
    show("second run", run_cli(b, "--data", str(d), "--questions", str(d / "Test.csv"), "--work", str(d / "work"), "--out", str(b / "s.md"), "--backend", "mock"))


@case
def server_down_no_mock():
    b, d = fresh("serverdown")
    show("llama backend, server down, 5 questions", run_cli(b, "--data", str(d), "--questions", str(d / "Test.csv"), "--work", str(b / "work"), "--out", str(b / "s.md"),
                                                          extra_env={"CITYQA_LLM_URL": "http://127.0.0.1:9"}))
    print((b / "s.md").read_text(encoding="utf-8")[:1500] if (b / "s.md").exists() else "no file")


if __name__ == "__main__":
    names = sys.argv[1:] or list(CASES)
    for n in names:
        try:
            CASES[n]()
        except Exception as e:
            print(f"!!! {n} raised in harness: {type(e).__name__}: {e}")
