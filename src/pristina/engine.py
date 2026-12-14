"""Question answering for the Pristina demo: the cityqa engine over the synthetic data pack.

    engine = Engine(data_dir, work_dir); engine.start(); engine.ask("How many complaints ...")

The pack is staged into `work_dir/sources` (GTFS .txt files become .csv so the table route can read
them; the manifest keeps the original file names as source ids), chunked and indexed once in a background
thread. Dense (multilingual) retrieval is attached afterwards when the encoder is available.

`ask` first tries the deterministic planner tools (planner_tools.py), then the cityqa Answerer.
It never raises. When the model server is unreachable or fails, it answers in mode "evidence-only":
the top retrieved passages with their source and locator, and a plain statement that the model is offline.
Evidence lines always come from the data (source file and row), never from the model.
"""
from __future__ import annotations

import csv
import hashlib
import os
import re
import shutil
import threading
import time
import unicodedata
from pathlib import Path

from cityqa.llm import LlamaServerBackend, make_llm
from cityqa.pipeline import Answerer, Question, translit
from cityqa.retrieval import Store
from cityqa.run import build_chunks, table_files

from .planner_tools import answer_planner

DATA_EXT = {".txt", ".csv", ".geojson"}
OFFLINE_NOTE = ("The language model is offline, so no generated answer is shown. These are the most relevant "
                "passages found in the data, with their source file and row. Check them directly.")
NO_HITS_NOTE = ("The language model is offline and no passage in the data matched the question, so there is "
                "nothing to show. Try rewording it.")
# Exceptions from the model server (requests) that turn a model answer into an evidence-only answer.
NET_ERRORS = re.compile(r"!(ConnectionError|Timeout|ReadTimeout|ConnectTimeout|HTTPError|RequestException|"
                        r"ChunkedEncodingError|ProxyError|SSLError|JSONDecodeError)")

# Keyword stems per source file (after lower-casing, Cyrillic to Latin, diacritics removed).
SOURCE_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("punctuality.csv", re.compile(r"punctual|on[- ]time|delay|late\b|ne kohe|vones|na vreme|kasnj|kashnj|tacnost|"
                                   r"pikt|prekasn")),
    ("complaints.csv", re.compile(r"complain|feedback|ankes|pritu|prigovor|kategori|categor|language|gjuh|jezik|"
                                  r"jezika")),
    ("traffic_counts.csv", re.compile(r"traffic|trafik|saobrac|junction|kryqez|raskrsn|speed|shpejt|brzin|vehicle|"
                                      r"automjet|vozil|congest|guzv")),
    ("new_zones.geojson", re.compile(r"\bzon|residential|population|popull|banim|stamben|naselj|stanovn|"
                                     r"neighbo")),
    ("stops.txt", re.compile(r"\bstops?\b|stacion|stanic|stajal|bus stop|serbian name|serbisht|srpsk")),
    ("stop_times.txt", re.compile(r"headway|departure|depart|schedul|timetable|interval|polaz|polask|razmak|"
                                  r"orar|nisj|first bus|frequen")),
    ("trips.txt", re.compile(r"headway|departure|depart|schedul|timetable|interval|polaz|polask|razmak|orar|"
                             r"nisj|first bus|frequen|direction|smer|drejtim")),
    ("routes.txt", re.compile(r"\broutes?\b|which lines|all lines|line names?|emri i linj|naziv linij")),
]
SCHEDULE = {"stop_times.txt", "trips.txt"}


def normalise_query(text: str) -> str:
    """Lower case, Cyrillic to Latin, accents and the Serbian dj removed: one form for the keyword rules."""
    s = translit(text).replace("đ", "dj").replace("ђ", "dj")
    s = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def pick_sources(question: str, store: Store, known: set[str]) -> list[str]:
    """Which data files to look in. Keyword rules first (sq, sr, en); retrieval over everything when none fire.

    At most two files, and a stop question that also names complaints keeps both (the table route joins
    them by stop id). Returns [] when nothing is known, meaning "search everything".
    """
    q = normalise_query(question)
    hits = [sid for sid, rx in SOURCE_RULES if sid in known and rx.search(q)]
    if "complaints.csv" in hits and "stops.txt" in hits:
        hits = ["complaints.csv", "stops.txt"]
    elif "punctuality.csv" in hits and "complaints.csv" in hits and not re.search(r"complain|ankes|pritu", q):
        hits.remove("complaints.csv")
    elif len(hits) > 1 and any(h in SCHEDULE for h in hits):
        sched = [h for h in hits if h in SCHEDULE]
        others = [h for h in hits if h not in SCHEDULE and h != "routes.txt"]
        hits = sched + others[:1]
    if hits:
        return hits[:3]
    ranked = store.search(question, None, k=8)
    votes: dict[str, float] = {}
    for rank, (chunk, _) in enumerate(ranked):
        votes[chunk.source_id] = votes.get(chunk.source_id, 0.0) + 1.0 / (rank + 1)
    return [s for s, _ in sorted(votes.items(), key=lambda kv: -kv[1])[:1]]


def _claim(text: str, n: int = 240) -> str:
    t = " ".join(text.split())
    return t if len(t) <= n else t[: n - 3].rstrip() + "..."


def _fingerprint(data: Path) -> str:
    h = hashlib.sha1(b"pristina-engine-v1")
    for p in sorted(data.iterdir()):
        if p.is_file() and p.suffix.lower() in DATA_EXT:
            st = p.stat()
            h.update(f"{p.name}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8"))
    return h.hexdigest()


def stage_sources(data: Path, work: Path) -> tuple[Path, Path]:
    """Copy the pack into work/sources (.txt -> .csv) and write work/SourceManifest.csv. Cached by fingerprint."""
    src, manifest, stamp = work / "sources", work / "SourceManifest.csv", work / "sources.stamp"
    fp = _fingerprint(data)
    if stamp.exists() and stamp.read_text(encoding="utf-8").strip() == fp and src.is_dir() and manifest.exists():
        return src, manifest
    shutil.rmtree(src, ignore_errors=True)
    for stale in list(work.glob("chunks.jsonl*")) + list(work.glob("dense*.npy")):
        stale.unlink(missing_ok=True)
    src.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(data.iterdir()):
        if not p.is_file() or p.suffix.lower() not in DATA_EXT:
            continue
        staged = p.with_suffix(".csv").name if p.suffix.lower() == ".txt" else p.name
        shutil.copy2(p, src / staged)
        rows.append((p.name, staged))
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["source_id", "file_name"])
        w.writerows(rows)
    stamp.write_text(fp, encoding="utf-8")
    return src, manifest


class Engine:
    def __init__(self, data_dir: Path, work_dir: Path, dense: bool | None = None) -> None:
        self.data, self.work = Path(data_dir), Path(work_dir)
        if dense is None:
            dense = os.environ.get("PRISTINA_NO_DENSE") != "1" and os.environ.get("CITYQA_NO_DENSE") != "1"
        self.want_dense = dense
        self.status = "idle"            # idle | building | ready | error
        self.error = ""
        self.n_chunks = 0
        self.dense_on = False
        self.store: Store | None = None
        self.tables: dict[str, list[Path]] = {}
        self.sources: set[str] = set()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._ready = threading.Event()

    # ------------------------------------------------------------ startup
    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                return
            self.status = "building"
            self._thread = threading.Thread(target=self._build, name="pristina-engine", daemon=True)
            self._thread.start()

    def wait(self, timeout: float | None = None) -> bool:
        self.start()
        self._ready.wait(timeout)
        return self.status == "ready"

    def _build(self) -> None:
        try:
            self.work.mkdir(parents=True, exist_ok=True)
            src, manifest = stage_sources(self.data, self.work)
            chunks = build_chunks(src, self.work, manifest)
            self.tables = table_files(src, manifest)
            store = Store(chunks)
            self.n_chunks = len(chunks)
            self.sources = set(store.by_source)
            self.store = store
            self.status = "ready"
            self._ready.set()
            if self.want_dense:
                try:
                    from cityqa.dense import DenseIndex
                    store.dense = DenseIndex(chunks, cache_path=self.work / "dense.npy")
                    self.dense_on = True
                except Exception:   # optional: BM25 alone still works
                    self.dense_on = False
        except Exception as exc:
            self.status, self.error = "error", f"{type(exc).__name__}: {exc}"
            self._ready.set()

    # ------------------------------------------------------------ model server
    @staticmethod
    def model_reachable(timeout: float = 2.0) -> bool:
        """True when a llama-server answers /health (URL from CITYQA_LLM_URL, default 127.0.0.1:8080)."""
        if os.environ.get("CITYQA_BACKEND", "llama") != "llama":
            return False
        try:
            import requests
            base = LlamaServerBackend().base_url
            return requests.get(f"{base}/health", timeout=timeout).status_code == 200
        except Exception:
            return False

    # ------------------------------------------------------------ answering
    def ask(self, question: str) -> dict:
        t0 = time.time()
        question = " ".join(question.split())
        # Planner questions (joins, single cells, schedule metrics) are answered by fixed code over the data
        # files, with the rows cited. It needs neither the model nor the search index.
        planned = answer_planner(question, self.data)
        if planned is not None:
            return self._result(t0, planned["answer"], planned["evidence"], planned["route"], "planner")
        if not self.wait(timeout=120) or self.store is None:
            return self._result(t0, "The search index could not be built: " + (self.error or "still starting"),
                                [], "error", "unavailable")
        sources = pick_sources(question, self.store, self.sources)
        if self.model_reachable():
            try:
                ans = Answerer(self.store, make_llm("llama", self.work / "calls.jsonl"), self.tables).answer(
                    Question("ask", question, sources))
                if not NET_ERRORS.search(ans.route) and ans.text.strip():
                    ev = [{"source_id": e.source_id, "locator": e.locator, "claim": e.claim} for e in ans.evidence]
                    return self._result(t0, ans.text.strip(), ev, ans.route, "model")
            except Exception:
                pass   # fall through to the evidence-only answer
        return self._evidence_only(t0, question, sources)

    def _evidence_only(self, t0: float, question: str, sources: list[str]) -> dict:
        hits: list = []
        try:
            assert self.store is not None
            hits = self.store.search(question, sources or None, k=5)
        except Exception:
            pass
        ev = [{"source_id": c.source_id, "locator": c.locator, "claim": _claim(c.text)} for c, _ in hits]
        return self._result(t0, OFFLINE_NOTE if ev else NO_HITS_NOTE, ev, "retrieval", "evidence-only")

    @staticmethod
    def _result(t0: float, answer: str, evidence: list[dict], route: str, mode: str) -> dict:
        return {"answer": answer, "evidence": evidence, "route": route, "mode": mode,
                "seconds": round(time.time() - t0, 2)}
