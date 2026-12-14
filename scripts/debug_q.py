"""Answer chosen questions and print every model call's output (debugging aid).

    PYTHONPATH=src python scripts/debug_q.py tests/fixtures/hard Q_EN_004 Q_TR_006
Needs llama-server on 127.0.0.1:8080 and a run that already extracted sources into data/work.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


from cityqa.llm import make_llm
from cityqa.pipeline import Answerer, load_questions
from cityqa.retrieval import Store
from cityqa.run import build_chunks, prepare_sources, table_files


def main() -> None:
    data, ids = Path(sys.argv[1]), set(sys.argv[2:])
    work = Path(os.environ.get("CITYQA_WORK", "data/work"))
    manifest = data / "SourceManifest.csv"
    src = prepare_sources(data, work)
    store = Store(build_chunks(src, work, manifest))
    llm = make_llm(None, Path("logs/calls_debug.jsonl"))
    orig = llm.chat

    def chat(budget, purpose, system, user, **kw):
        res = orig(budget, purpose, system, user, **kw)
        print(f"  [{purpose}] {json.dumps(res.data, ensure_ascii=False)[:600]}")
        return res

    llm.chat = chat
    ans = Answerer(store, llm, table_files(src, manifest))
    for q in load_questions(data / "Train.csv"):
        if not ids or q.qid in ids:
            print(f"{q.qid}: {q.text}")
            a = ans.answer(q)
            print(f"  -> [{a.route}] {a.text}\n")


if __name__ == "__main__":
    main()
