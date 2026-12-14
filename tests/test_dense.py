"""Dense retrieval: cross-lingual recall and fusion with BM25 inside Store.search."""
from __future__ import annotations

from pathlib import Path

import pytest

from cityqa.retrieval import Store
from cityqa.types import Chunk

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "embed").exists(), reason="embedding model not downloaded")

CHUNKS = [
    Chunk("S1", "p. 1", "Школа № 5: питоме теплоспоживання до термомодернізації 182 кВт·год/м²."),
    Chunk("S1", "p. 2", "Бюджет міста на 2024 рік затверджено міською радою."),
    Chunk("S2", "p. 3", "Linja 4 e autobusit ka gjatësi totale prej 12.4 km dhe 23 stacione."),
    Chunk("S2", "p. 4", "Komuna ka blerë 40 autobusë të rinj në vitin 2023."),
    Chunk("S2", "row 7", "Bus ID: B-1007 | Propulsion: Diesel", kind="table_row"),
]


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    from cityqa.dense import DenseIndex
    st = Store(CHUNKS)
    st.dense = DenseIndex(CHUNKS, cache_path=tmp_path_factory.mktemp("d") / "dense.npy")
    return st


def test_cross_lingual_top1(store):
    assert store.search("specific heat consumption of school 5 before the retrofit", ["S1"], k=1)[0][0].locator == "p. 1"
    assert store.search("total length of bus route 4", ["S2"], k=1)[0][0].locator == "p. 3"


def test_dense_respects_scope_and_keeps_rows_via_bm25(store):
    hits = store.search("bus B-1007 propulsion", ["S2"], k=3)
    assert all(c.source_id == "S2" for c, _ in hits)
    assert any(c.locator == "row 7" for c, _ in hits)  # rows are not embedded but BM25 still finds them


def test_embedding_cache_is_reused(tmp_path):
    from cityqa.dense import DenseIndex
    p = tmp_path / "dense.npy"
    DenseIndex(CHUNKS, cache_path=p)
    files = list(tmp_path.glob("dense.*.npy"))
    assert len(files) == 1
    d2 = DenseIndex(CHUNKS, cache_path=p)
    assert d2.vec.shape[0] == 4
