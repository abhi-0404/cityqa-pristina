"""Retrieval: per-source indexes, RRF merge across sources, thread safety."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from cityqa import retrieval
from cityqa.retrieval import Index, Store
from cityqa.types import Chunk


def _chunks():
    return [
        Chunk("SRC_a", "p. 1", "Bus line 4 runs every 12 minutes in Pristina"),
        Chunk("SRC_a", "p. 2", "Tram depot maintenance schedule"),
        Chunk("SRC_b", "p. 1", "Bus line 4 Skopje frequency 30 minutes"),
        Chunk("SRC_b", "p. 9", "bus line 4 hidden scan", kind="ocr_needed"),
        Chunk("SRC_c", "p. 1", "Park area register green cadastre"),
    ]


def test_multi_source_scope_merges_per_source_indexes():
    st = Store(_chunks())
    hits = st.search("bus line 4 frequency", ["SRC_a", "SRC_b"], k=4)
    assert {c.source_id for c, _ in hits} == {"SRC_a", "SRC_b"}
    assert set(st._cache) == {"SRC_a", "SRC_b"}          # one index per source, no union index
    assert all(c.kind != "ocr_needed" for c, _ in hits)


def test_ocr_chunks_dropped_before_indexing():
    ix = Index(_chunks())
    assert all(c.kind != "ocr_needed" for c in ix.chunks) and len(ix.chunks) == 4
    st = Store(_chunks())
    assert all(c.kind != "ocr_needed" for c, _ in st.search("hidden scan", ["SRC_b"], k=8))


def test_no_scope_searches_all_sources_and_unknown_ids_ignored():
    st = Store(_chunks())
    all_hits = st.search("bus line 4 frequency", None, k=5)
    assert {c.source_id for c, _ in all_hits} >= {"SRC_a", "SRC_b"}
    assert st.search("bus line 4 frequency", ["SRC_nope"], k=5) == all_hits   # unknown id -> whole corpus


def test_results_are_deterministic():
    runs = [Store(_chunks()).search("bus line 4", None, k=5) for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]


def test_single_source_scores_match_index_search():
    st = Store(_chunks())
    assert st.search("bus line 4", ["SRC_a"], k=3) == st.source_index("SRC_a").search("bus line 4", k=3)


def test_big_source_skips_char_view(monkeypatch):
    monkeypatch.setattr(retrieval, "CHAR_VIEW_MAX_CHUNKS", 3)
    chunks = [Chunk("SRC_big", f"row {i}", f"item number {i} about trams") for i in range(10)]
    ix = Index(chunks)
    assert ix.chars is None
    hits = ix.search("item number 7", k=2)
    assert hits and hits[0][0].locator == "row 7"


def test_thread_safety_smoke_8_threads():
    chunks = [Chunk(f"SRC_{s}", f"row {i}", f"municipal record {s} {i} water supply network pipe {i % 7}")
              for s in range(6) for i in range(60)]
    st = Store(chunks)
    queries = [(f"record {s} {i}", [f"SRC_{s}"]) for s in range(6) for i in range(0, 60, 7)] + \
              [("water supply pipe 3", None), ("water supply", ["SRC_1", "SRC_2", "SRC_3"])]

    def run(args):
        q, scope = args
        return [(c.source_id, c.locator) for c, _ in st.search(q, scope, k=5)]

    expected = [run(a) for a in queries]
    st2 = Store(chunks)   # fresh store: all 8 threads race to build the same indexes
    def run2(args):
        q, scope = args
        return [(c.source_id, c.locator) for c, _ in st2.search(q, scope, k=5)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        got = list(ex.map(run2, queries * 4))
    assert got == expected * 4
    assert len(st2._cache) == 6   # each source indexed exactly once
