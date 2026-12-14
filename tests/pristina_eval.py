"""Score the cityqa engine on the Pristina eval set (demo/pristina/eval.csv), per language.

Packs demo/pristina/data the way the competition ships data (SourceMaterials.zip, SourceManifest.csv,
Train.csv), runs the real engine (llama-server on :8080), then scores each answer:
number = the expected value appears (0.05 absolute or 0.5% relative), text = the expected text
appears, list = every item appears, insufficient = the engine abstained.
    python tests/pristina_eval.py [--out data/pristina_eval] [--limit N] [--planner] [--reuse]
--planner also scores planner mode (answer_planner first, cityqa answer as fallback); --reuse skips the model run
when the answers file of an earlier run exists.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cityqa.pipeline import ABSTAIN, numbers_in  # noqa: E402
from cityqa.run import main as run_main  # noqa: E402

DATA = ROOT / "demo" / "pristina" / "data"
EVAL = ROOT / "demo" / "pristina" / "eval.csv"


def source_files() -> dict[str, str]:
    """data file name -> source id (GTFS .txt files are CSV and are shipped as .csv)."""
    files = sorted(p.name for p in DATA.iterdir() if p.suffix in (".txt", ".csv", ".geojson"))
    return {f: f"SRC_pq{i:02d}" for i, f in enumerate(files, 1)}


def pack(out: Path) -> Path:
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    ids = source_files()
    names = {f: f"{sid}__{Path(f).stem}{'.csv' if f.endswith('.txt') else Path(f).suffix}" for f, sid in ids.items()}
    with zipfile.ZipFile(data / "SourceMaterials.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f, n in names.items():
            z.write(DATA / f, f"SourceMaterials/{n}")
    with (data / "SourceManifest.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Source_ID", "File_Name", "Publisher", "Licence"])
        for f, sid in ids.items():
            w.writerow([sid, names[f], "synthetic", "Apache-2.0"])
    with EVAL.open(encoding="utf-8") as fh, (data / "Train.csv").open("w", encoding="utf-8", newline="") as oh:
        w = csv.writer(oh)
        w.writerow(["ID", "Domain", "Question", "Source_IDs", "Answer", "Evidence"])
        for r in csv.DictReader(fh):
            sids = ";".join(ids[f.strip()] for f in r["source_files"].split(";") if f.strip() in ids)
            w.writerow([r["id"], "transport", r["question"], sids, r["expected_answer"], ""])
    return data


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def score(row: dict, pred: str) -> float:
    kind, exp = row["answer_type"], row["expected_answer"].strip()
    abstained = pred.strip().startswith(ABSTAIN[:40])
    if kind == "insufficient":
        return 1.0 if abstained else 0.0
    if abstained:
        return 0.0
    if kind == "number":
        want = numbers_in(exp)
        if not want:
            return 0.0
        return 1.0 if any(abs(v - want[0]) <= max(0.051, 0.005 * abs(want[0])) for v in numbers_in(pred)) else 0.0
    if kind == "list":
        items = [_norm(x.strip()) for x in exp.split(";") if x.strip()]
        return sum(1 for x in items if x in _norm(pred)) / len(items) if items else 0.0
    return 1.0 if _norm(exp) in _norm(pred) else 0.0


def _print_scores(title: str, rows: list[dict], answers: dict[str, str]) -> dict[str, list[float]]:
    by_lang: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["id"] in answers:
            s = score(r, answers[r["id"]])
            by_lang[r["lang"]].append(s)
            by_lang["all"].append(s)
    print(f"-- {title}")
    for lang in sorted(by_lang, key=lambda k: (k != "all", k)):
        v = by_lang[lang]
        print(f"{lang:8s} {sum(v) / len(v):.3f} over {len(v)}")
    return by_lang


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "pristina_eval")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--planner", action="store_true",
                    help="also score planner mode: answer_planner first, the cityqa answer when it returns None")
    ap.add_argument("--reuse", action="store_true",
                    help="skip the cityqa run when its answers file already exists in --out/work")
    args = ap.parse_args()
    data = pack(args.out)
    work = args.out / "work"
    ck = work / "answers_Train.jsonl"
    rc = 0
    if not (args.reuse and ck.exists()):
        argv = ["--data", str(data), "--questions", str(data / "Train.csv"), "--out", str(args.out / "pred.md"),
                "--work", str(work), "--force-default-layout", "--workers", str(args.workers)]
        if args.limit:
            argv += ["--limit", str(args.limit)]
        rc = run_main(argv)
    preds = {}
    for line in ck.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        preds[d.get("qid")] = d.get("text", "")
    rows = list(csv.DictReader(EVAL.open(encoding="utf-8")))
    planned: dict[str, str] = {}
    if args.planner:
        from pristina.planner_tools import answer_planner
        for r in rows:
            res = answer_planner(r["question"], DATA)
            if res is not None:
                planned[r["id"]] = res["answer"]
    final = {**preds, **planned}
    report = []
    for r in rows:
        if r["id"] not in final:
            continue
        s = score(r, final[r["id"]])
        tag = "planner" if r["id"] in planned else "cityqa"
        report.append(f"[{s:.2f}] {r['id']} {r['lang']} {r['answer_type']} ({tag}): {r['question'][:90]}\n"
                      f"   want: {r['expected_answer']}\n   got : {' '.join(final[r['id']].split())[:200]}")
    (args.out / "report.txt").write_text("\n".join(sorted(report)), encoding="utf-8")
    _print_scores("cityqa only", rows, preds)
    if args.planner:
        _print_scores(f"planner mode (planner answered {len(planned)} of {len(rows)} questions)", rows, final)
    print(f"report: {args.out / 'report.txt'} (run exit {rc})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
