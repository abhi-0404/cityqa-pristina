"""One command from raw data to a validated submission.

    python -m cityqa.run --data data/raw --questions data/raw/Test.csv --out submissions/sub.md

Steps: extract source materials (once) -> ingest to chunks.jsonl (once) ->
answer every question -> write Markdown -> validate. Per-question routes,
calls and tokens go to logs/answers.jsonl, every model call to logs/calls.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .llm import make_llm
from .pipeline import Answerer, Question, load_questions
from .retrieval import Store
from .submission import ABSTAIN_TEXT, DEFAULT_LAYOUT, UNKNOWN_SOURCE, Layout, LayoutError, learn_layout, validate, write
from .types import Answer, Chunk, Evidence

TABLE_EXT = {".csv", ".tsv", ".xlsx", ".xlsm", ".xls"}
# Question, answer and housekeeping files: never indexed as sources (Train.csv holds reference answers).
COMPETITION_FILES = {"Train.csv", "Test.csv", "SampleSubmission.md", "SourceManifest.csv",
                     "AllowedDatasets.csv", "StarterNotebook.ipynb"}
_COMPETITION_LOWER = {n.lower() for n in COMPETITION_FILES}
_SAMPLE_SUBMISSION = re.compile(r"sample.*submission", re.I)


def is_competition_file(name: str) -> bool:
    """Case-insensitive: question/answer/housekeeping files, notebooks, sample submissions."""
    low = Path(name).name.lower()
    return low in _COMPETITION_LOWER or low.endswith(".ipynb") or bool(_SAMPLE_SUBMISSION.search(low))


def _rmtree(p: Path) -> None:
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)


def prepare_sources(data: Path, work: Path) -> Path:
    """Find or extract the source materials folder. The 437 MB 'json' on the Data page
    is really SourceMaterials.zip (forum), so any zip-signature file is treated as a zip.

    Built in work/sources.tmp, finished with a .done marker, then renamed to work/sources, so a
    crash can never leave a half-finished cache that looks complete.
    """
    src_dir, tmp = work / "sources", work / "sources.tmp"
    stamp = _data_fingerprint(data, work)
    done = src_dir / ".done"
    stamp_old = done.read_text(encoding="utf-8", errors="replace").strip() if done.exists() else None
    if stamp_old == stamp:
        return src_dir
    if stamp_old == "ok":
        stamp_old = None   # cache from before fingerprints: rebuild once, keep checkpoints
    if stamp_old is not None:
        print(f"note: {work} was built from other data, rebuilding it for {data}", flush=True)
    _rmtree(src_dir)   # incomplete, legacy or other-data cache: rebuild
    _rmtree(tmp)
    if src_dir.exists() or tmp.exists():   # Windows: a file held open by another process
        raise RuntimeError(f"cannot clear {src_dir}: close programs using it or delete it, then rerun")
    (work / "chunks.jsonl").unlink(missing_ok=True)   # chunks of an old cache no longer match
    if stamp_old is not None:
        for ck in work.glob("answers_*.jsonl"):       # answers from other data must not be resumed,
            os.replace(ck, ck.with_suffix(".jsonl.stale"))   # but are kept, renamed, not deleted
    tmp.mkdir(parents=True)
    from .ingest import extract_zip_safely
    extracted = False
    for p in sorted(data.iterdir()):
        if not p.is_file() or is_competition_file(p.name):
            continue
        with p.open("rb") as f:
            is_zip = f.read(4) == b"PK\x03\x04"
        if is_zip and zipfile.is_zipfile(p):
            print(f"extracting {p.name} -> {src_dir}", flush=True)
            extract_zip_safely(p, tmp)
            extracted = True
    if not extracted:
        # Sources already unpacked next to the CSVs: link only source files, never the question/answer files.
        for p in data.rglob("*"):
            if p.is_file() and not is_competition_file(p.name) and not p.resolve().is_relative_to(work.resolve()):
                dest = tmp / p.relative_to(data)
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(p, dest)  # hard link: no extra disk space
                except OSError:
                    shutil.copy2(p, dest)
    (tmp / ".done").write_text(stamp, encoding="utf-8")
    os.replace(tmp, src_dir)
    return src_dir


def _data_fingerprint(data: Path, work: Path) -> str:
    """Which data the cache was built from: folder plus name, size and mtime of every source file.
    Without it, a run on data/raw after a fixture run would answer from the fixture's sources."""
    import hashlib
    h = hashlib.sha1(str(data.resolve()).lower().encode("utf-8"))
    wr = work.resolve()
    # Only what prepare_sources reads: the zip(s) when there are any, else the unpacked source files.
    # A dev questions CSV or notes added next to them do not invalidate the cache.
    zips = []
    for p in sorted(data.iterdir()) if data.is_dir() else []:
        try:
            if p.is_file() and not is_competition_file(p.name):
                with p.open("rb") as fh:
                    if fh.read(4) == b"PK\x03\x04":
                        zips.append(p)
        except OSError:
            continue
    files = zips or [p for p in sorted(data.rglob("*"))
                     if p.suffix.lower() not in (".csv", ".md") or p.parent != data]
    for p in files:
        try:
            if not p.is_file() or is_competition_file(p.name) or p.resolve().is_relative_to(wr):
                continue
            st = p.stat()
        except OSError:
            continue
        h.update(f"{p.relative_to(data).as_posix()}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8"))
    return "v2:" + h.hexdigest()


def build_chunks(src_dir: Path, work: Path, manifest: Path | None) -> list[Chunk]:
    out = work / "chunks.jsonl"
    if not out.exists():
        from .ingest import ingest_dir
        tmp = work / "chunks.jsonl.tmp"
        stats = ingest_dir(src_dir, tmp, manifest)
        os.replace(tmp, out)   # atomic: chunks.jsonl is either complete or absent
        (work / "ingest_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False, default=str),
                                                encoding="utf-8")
    chunks: list[Chunk] = []
    bad = 0
    with out.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                chunks.append(Chunk.from_dict(json.loads(line)))
            except (ValueError, TypeError):
                bad += 1
    if bad:
        print(f"warning: skipped {bad} unreadable lines in {out}", flush=True)
    return chunks


def table_files(src_dir: Path, manifest: Path | None = None) -> dict[str, list[Path]]:
    """source_id -> table files, with the same id resolution as ingest (manifest, SRC_ name, SRC_ folder)."""
    from .frames import sniff_kind
    from .ingest import load_manifest, source_id_for_file
    mapping = load_manifest(manifest)
    tables: dict[str, list[Path]] = {}
    for p in sorted(src_dir.rglob("*")):
        if p.is_file() and sniff_kind(p) is not None:  # spreadsheets, GeoJSON layers, CityJSON
            sid = source_id_for_file(p, src_dir, mapping)
            if sid:
                tables.setdefault(sid, []).append(p)
    return tables


# --------------------------------------------------------------------------- answering and checkpoints

def abstention(q: Question) -> Answer:
    sid = q.source_ids[0] if q.source_ids else UNKNOWN_SOURCE
    return Answer(q.qid, ABSTAIN_TEXT,
                  [Evidence(sid, "whole source", "No answer could be produced from this source.")], route="error")


class SafeAnswerer:
    """Wraps Answerer.answer so one bad question can never stop the run."""

    def __init__(self, answerer: Answerer, error_log: Path) -> None:
        self.answerer = answerer
        self.error_log = error_log
        self._lock = threading.Lock()

    def __call__(self, q: Question) -> Answer:
        try:
            a = self.answerer.answer(q)
            if not isinstance(a, Answer):
                raise TypeError(f"answer() returned {type(a).__name__}")
            a.qid = q.qid
            return a
        except Exception:
            tb = traceback.format_exc()
            try:
                with self._lock, self.error_log.open("a", encoding="utf-8") as f:
                    f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {q.qid}\n{tb}\n")
            except OSError:
                pass   # logging must not take the run down either
            return abstention(q)


def question_hash(q: Question) -> str:
    """Short hash of the whitespace- and case-normalised question text. Stored in each checkpoint
    record so an answer is only reused for the same question, not just the same ID."""
    norm = " ".join(q.text.split()).casefold()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def answer_to_record(a: Answer, qhash: str | None = None) -> dict:
    rec = {"qid": a.qid, "text": a.text,
           "evidence": [{"source_id": e.source_id, "locator": e.locator, "claim": e.claim} for e in a.evidence],
           "route": a.route, "calls": a.calls, "gen_tokens": a.gen_tokens}
    if qhash is not None:
        rec["qhash"] = qhash
    return rec


def answer_from_record(d: dict) -> Answer:
    return Answer(str(d["qid"]), str(d.get("text", "")),
                  [Evidence(str(e["source_id"]), str(e["locator"]), str(e["claim"])) for e in d.get("evidence", [])],
                  str(d.get("route", "")), int(d.get("calls", 0)), int(d.get("gen_tokens", 0)))


def load_checkpoint(path: Path, hashes: dict[str, str] | None = None) -> dict[str, Answer]:
    """Answers saved by an earlier run; a truncated or corrupt line is ignored.

    With `hashes` (question id -> question_hash), a record is kept only when its stored hash equals
    the hash of the current question with that ID. Records without a hash (older runs) are dropped."""
    done: dict[str, Answer] = {}
    dropped = 0
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                a = answer_from_record(d)
            except (ValueError, KeyError, TypeError):
                continue
            if hashes is not None and (a.qid not in hashes or d.get("qhash") != hashes[a.qid]):
                done.pop(a.qid, None)   # a later record for the same ID supersedes an earlier one
                dropped += 1
                continue
            done[a.qid] = a
    if dropped:
        print(f"resume: {dropped} saved answer(s) not reused (question text changed, or saved by an older version)",
              file=sys.stderr)
    return done


def summarise(answers: list[Answer]) -> str:
    routes = Counter(a.route or "?" for a in answers)
    fallbacks = sum(1 for a in answers if "fallback" in a.route)
    errors = sum(1 for a in answers if a.route.startswith("error"))
    abst = sum(1 for a in answers if a.text.strip().startswith(ABSTAIN_TEXT[:40]))
    lines = ["routes: " + ", ".join(f"{r}={n}" for r, n in sorted(routes.items(), key=lambda kv: (-kv[1], kv[0])))]
    share = 100.0 * abst / len(answers) if answers else 0.0
    lines.append(f"fallbacks: {fallbacks}, abstentions: {abst} ({share:.1f}%), errors isolated: {errors}")
    if answers:
        calls = [a.calls for a in answers]
        toks = [a.gen_tokens for a in answers]
        lines.append(f"budget per question: calls max {max(calls)} mean {sum(calls) / len(calls):.1f} (limit 15), "
                     f"generated tokens max {max(toks)} mean {sum(toks) / len(toks):.0f} (limit 12000)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/raw"))
    ap.add_argument("--questions", type=Path, default=None, help="Test.csv or Train.csv")
    ap.add_argument("--out", type=Path, default=Path("submissions/sub.md"))
    ap.add_argument("--work", type=Path, default=Path("data/work"))
    ap.add_argument("--sample", type=Path, default=None, help="SampleSubmission.md (layout)")
    ap.add_argument("--limit", type=int, default=0, help="answer only the first N questions (debug)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--backend", default=None, help="llama | mock")
    ap.add_argument("--resume", action="store_true", help="skip questions already in the checkpoint file")
    ap.add_argument("--no-dense", action="store_true", help="BM25 only (skip the multilingual encoder)")
    ap.add_argument("--require-dense", action="store_true",
                    help="exit with code 3 if the multilingual encoder cannot be loaded (organiser rerun)")
    ap.add_argument("--force-default-layout", action="store_true",
                    help="use the built-in layout when SampleSubmission.md cannot be understood")
    args = ap.parse_args(argv)

    data, work = args.data, args.work
    work.mkdir(parents=True, exist_ok=True)
    qpath = args.questions or data / "Test.csv"
    sample = args.sample or data / "SampleSubmission.md"
    manifest = data / "SourceManifest.csv"

    questions = load_questions(qpath)
    all_ids = [q.qid for q in questions]
    if args.limit:
        questions = questions[: args.limit]

    layout: Layout = DEFAULT_LAYOUT
    if sample.exists() and not args.force_default_layout:
        try:
            layout = learn_layout(sample.read_text(encoding="utf-8-sig"), all_ids)
        except LayoutError as exc:
            print(f"LAYOUT ERROR: {exc}", file=sys.stderr, flush=True)
            return 2
    elif not sample.exists():
        print(f"note: {sample} not found, using the default layout", flush=True)
    print(f"layout: {layout.describe()}", flush=True)

    t0 = time.time()
    from .ocr import enable as enable_ocr, languages as ocr_langs
    print("ocr: " + (f"tesseract ({ocr_langs()})" if enable_ocr() else "not available, scanned pages stay unread"),
          flush=True)
    src_dir = prepare_sources(data, work)
    chunks = build_chunks(src_dir, work, manifest if manifest.exists() else None)
    store = Store(chunks)
    print(f"{len(chunks)} chunks from {len(store.by_source)} sources in {time.time() - t0:.0f}s", flush=True)
    if not args.no_dense and os.environ.get("CITYQA_NO_DENSE") != "1":
        try:
            from .dense import DenseIndex
            t1 = time.time()
            store.dense = DenseIndex(chunks, cache_path=work / "dense.npy")
            print(f"dense index: {store.dense.vec.shape[0]} prose chunks in {time.time() - t1:.0f}s", flush=True)
        except Exception as exc:  # optional: BM25 alone still works
            print(f"note: dense retrieval disabled ({type(exc).__name__}: {exc})", flush=True)
            if args.require_dense:
                print("DENSE ERROR: --require-dense is set; set CITYQA_NO_DENSE=1 to run BM25 only", file=sys.stderr,
                      flush=True)
                return 3

    logs = Path("logs")
    logs.mkdir(exist_ok=True)
    llm = make_llm(args.backend, logs / "calls.jsonl")
    healthy = getattr(llm.backend, "healthy", None)
    if healthy is not None:   # llama-server: never grind through every question against a dead server
        wait = float(os.environ.get("CITYQA_HEALTH_WAIT", "60"))
        t1 = time.time()
        while not healthy():
            if time.time() - t1 > wait:
                print(f"MODEL SERVER ERROR: {llm.backend.base_url}/health did not answer within {wait:.0f}s; "
                      "start llama-server (scripts/serve.ps1 or run_all.sh) and rerun with --resume",
                      file=sys.stderr, flush=True)
                return 1
            time.sleep(2)
    safe = SafeAnswerer(Answerer(store, llm, table_files(src_dir, manifest if manifest.exists() else None)),
                        logs / "errors.log")

    ckpt = work / f"answers_{qpath.stem}.jsonl"
    qhash = {q.qid: question_hash(q) for q in questions}
    done = load_checkpoint(ckpt, qhash) if args.resume else {}
    if not args.resume:
        ckpt.unlink(missing_ok=True)
    results: dict[str, Answer] = {q.qid: done[q.qid] for q in questions if q.qid in done}
    todo = [q for q in questions if q.qid not in results]
    if results:
        print(f"resume: {len(results)} answers reused from {ckpt.name}, {len(todo)} to do", flush=True)

    total = len(questions)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex, \
            ckpt.open("a", encoding="utf-8", newline="\n") as cp, \
            (logs / "answers.jsonl").open("a", encoding="utf-8") as alog:
        futures = {ex.submit(safe, q): q for q in todo}
        for fut in as_completed(futures):
            q = futures[fut]
            try:
                a = fut.result()
            except Exception:   # SafeAnswerer should make this impossible; stay alive anyway
                a = abstention(q)
            results[q.qid] = a
            cp.write(json.dumps(answer_to_record(a, qhash[q.qid]), ensure_ascii=False) + "\n")
            cp.flush()
            alog.write(json.dumps({"qid": a.qid, "route": a.route, "calls": a.calls, "gen_tokens": a.gen_tokens,
                                   "answer": a.text[:300]}, ensure_ascii=False) + "\n")
            n = len(results)
            if n % 10 == 0 or n == total:
                print(f"[{n}/{total}] {time.time() - t0:.0f}s", flush=True)

    answers = [results[q.qid] for q in questions]
    fallback = {q.qid: q.source_ids[0] for q in questions if q.source_ids}
    write(args.out, answers, layout, fallback)
    expected = [a.qid for a in answers] if args.limit else all_ids
    problems = validate(args.out, expected, layout)
    print(summarise(answers), flush=True)
    print(f"wrote {args.out}: {len(answers)} answers; " + ("VALID" if not problems else f"{len(problems)} PROBLEMS"))
    for p in problems[:20]:
        print("  -", p)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
