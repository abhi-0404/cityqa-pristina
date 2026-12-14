"""Sparse hybrid retrieval scoped to the sources a question names.

Two BM25 views over the same chunks:
  * word tokens (IDs and numbers are kept whole, e.g. "B-1023", "2019")
  * character 4-grams, which helps with inflected Albanian / Ukrainian /
    Macedonian words and OCR noise
fused with reciprocal rank fusion. Pure Python plus numpy: no model, no
network, deterministic, which keeps the organisers' rerun simple.

Postings are stored compactly (CSR layout in numpy arrays). One Index is built
lazily per source and cached; a multi-source scope searches each source index
and merges the ranked lists with RRF instead of building a union index.
"""
from __future__ import annotations

import re
import threading
import unicodedata
from array import array
from collections import Counter, defaultdict
from typing import Iterable, Iterator

import numpy as np

from .types import Chunk

_WORD = re.compile(r"[0-9]+(?:[.,][0-9]+)*|[^\W_]+(?:[-/][^\W_]+)*", re.UNICODE)

# Small multilingual stopword list (en + common sq/uk/mk/sr function words).
STOP = set("""
a an and are as at be by for from has have in is it its of on or that the this to was were which with what how
many much does did do there their these those than then into per each any all not no
e i në nga për me që një të në si se
і й та в у на з до що як це не за від по
и во на со од за да се што како не
""".split())


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return text


def word_tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(normalise(text)) if t not in STOP]


def char_ngrams(text: str, n: int = 4) -> list[str]:
    out: list[str] = []
    for w in word_tokens(text):
        if len(w) <= n:
            out.append(w)
            continue
        w2 = f"#{w}#"
        out.extend(w2[i:i + n] for i in range(len(w2) - n + 1))
    return out


CHAR_VIEW_MAX_CHUNKS = 20_000   # above this many chunks in one source, skip the char-4-gram view
RANK_DEPTH = 200                # ranked list depth per view before fusion


class BM25:
    """Okapi BM25 over tokenised docs with numpy CSR postings (term -> doc ids + term freqs)."""

    def __init__(self, docs: Iterable[list[str]], k1: float = 1.4, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        vocab: dict[str, int] = {}
        t_ids, d_ids, tfs = array("I"), array("I"), array("H")
        lens = array("I")
        for i, d in enumerate(docs):
            lens.append(len(d))
            for t, c in Counter(d).items():
                t_ids.append(vocab.setdefault(t, len(vocab)))
                d_ids.append(i)
                tfs.append(min(c, 65535))
        self.n = len(lens)
        self.len = np.frombuffer(lens, dtype=np.uint32).astype(np.float64) if self.n else np.zeros(0)
        self.avg = float(self.len.mean()) if self.n else 0.0
        self.vocab = vocab
        if len(t_ids):
            tid = np.frombuffer(t_ids, dtype=np.uint32)
            order = np.argsort(tid, kind="stable")      # stable: doc ids stay ascending inside a term
            self.docs = np.frombuffer(d_ids, dtype=np.uint32)[order].copy()
            self.tf = np.frombuffer(tfs, dtype=np.uint16)[order].copy()
            counts = np.bincount(tid, minlength=len(vocab))
            del tid, order
        else:
            self.docs, self.tf = np.zeros(0, np.uint32), np.zeros(0, np.uint16)
            counts = np.zeros(len(vocab), dtype=np.int64)
        self.offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        # per-doc length normalisation, reused for every query
        self._norm = self.k1 * (1 - self.b + self.b * self.len / (self.avg or 1.0))

    def scores(self, query: Iterable[str]) -> np.ndarray:
        """Dense score array (one float per doc); 0 means no query term matched."""
        acc = np.zeros(self.n, dtype=np.float64)
        for t in sorted(set(query)):
            tid = self.vocab.get(t)
            if tid is None:
                continue
            lo, hi = self.offsets[tid], self.offsets[tid + 1]
            ids, c = self.docs[lo:hi], self.tf[lo:hi].astype(np.float64)
            df = hi - lo
            idf = float(np.log(1 + (self.n - df + 0.5) / (df + 0.5)))
            acc[ids] += idf * c * (self.k1 + 1) / (c + self._norm[ids])
        return acc

    def ranked(self, query: Iterable[str], depth: int = RANK_DEPTH) -> list[tuple[int, float]]:
        """Top docs as (index, score), best first, ties broken by the lower index."""
        sc = self.scores(query)
        idx = np.nonzero(sc > 0)[0]
        if not len(idx):
            return []
        order = np.lexsort((idx, -sc[idx]))[:depth]
        return [(int(idx[j]), float(sc[idx[j]])) for j in order]


def _rrf(lists: list[list[int]], k: int, rrf_k: int = 60) -> list[tuple[int, float]]:
    fused: dict[int, float] = defaultdict(float)
    for ranked in lists:
        for r, i in enumerate(ranked):
            fused[i] += 1.0 / (rrf_k + r + 1)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


class Index:
    """BM25 word + char index over a list of chunks (ocr_needed chunks are dropped here)."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = [c for c in chunks if c.kind != "ocr_needed"]
        # Document titles are NOT prepended: indexes are per source, so a title repeated on every chunk
        # gets a near-zero IDF and only blurs ranking inside the source (review of 12 Dec 2026).
        texts = [f"{c.source_id} {c.locator} {c.text}" for c in self.chunks]
        self.words = BM25(word_tokens(t) for t in texts)
        self.chars: BM25 | None = None
        if len(self.chunks) <= CHAR_VIEW_MAX_CHUNKS:
            self.chars = BM25(char_ngrams(t) for t in texts)

    def views(self, query: str) -> list[list[tuple[int, float]]]:
        """Ranked (chunk index, raw BM25 score) list per view."""
        out = [self.words.ranked(word_tokens(query))]
        if self.chars is not None:
            out.append(self.chars.ranked(char_ngrams(query)))
        return out

    def search(self, query: str, k: int = 8, rrf_k: int = 60) -> list[tuple[Chunk, float]]:
        lists = [[i for i, _ in v] for v in self.views(query)]
        return [(self.chunks[i], s) for i, s in _rrf(lists, k, rrf_k)]


class Store:
    """All chunks grouped by source; one Index per source built lazily, cached, thread-safe."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.by_source: dict[str, list[Chunk]] = defaultdict(list)
        for c in chunks:
            self.by_source[c.source_id].append(c)
        self._cache: dict[str, Index] = {}
        self._lock = threading.Lock()

    def source_index(self, sid: str) -> Index:
        """The cached index of one source (built on first use, under the lock)."""
        with self._lock:
            idx = self._cache.get(sid)
            if idx is None:
                idx = Index(self.by_source[sid])
                self._cache[sid] = idx
            return idx

    def _scope(self, source_ids: Iterable[str] | None) -> list[str]:
        ids = sorted({s for s in (source_ids or []) if s in self.by_source})
        return ids or sorted(self.by_source)

    dense = None  # optional cityqa.dense.DenseIndex over the same chunk objects (cross-lingual recall)
    dense_depth = 30

    def search(self, query: str, source_ids: Iterable[str] | None = None, k: int = 8,
               rrf_k: int = 60) -> list[tuple[Chunk, float]]:
        if self.dense is None:
            return self._sparse(query, source_ids, k, rrf_k)
        sparse = self._sparse(query, source_ids, max(k * 4, self.dense_depth), rrf_k)
        scope = [s for s in (source_ids or []) if s in self.by_source]
        try:
            dhits = [(self.dense.chunks[i], s) for i, s in self.dense.search(query, scope or None, self.dense_depth)]
        except Exception:  # the encoder is an optional extra: never let it break retrieval
            dhits = []
        if not dhits:
            return sparse[:k]
        objs: dict[int, Chunk] = {}
        lists: list[list[int]] = []
        for hits in (sparse, dhits):
            lists.append([id(c) for c, _ in hits])
            objs.update({id(c): c for c, _ in hits})
        fused: dict[int, float] = defaultdict(float)
        for ranked in lists:
            for r, key in enumerate(ranked):
                fused[key] += 1.0 / (rrf_k + r + 1)
        order = {key: n for n, key in enumerate(lists[0] + lists[1])}  # deterministic tie-break
        best = sorted(fused.items(), key=lambda kv: (-kv[1], order[kv[0]]))[:k]
        return [(objs[key], s) for key, s in best]

    def _sparse(self, query: str, source_ids: Iterable[str] | None = None, k: int = 8,
                rrf_k: int = 60) -> list[tuple[Chunk, float]]:
        scope = self._scope(source_ids)
        if len(scope) == 1:
            return self.source_index(scope[0]).search(query, k=k, rrf_k=rrf_k)
        # Several sources: merge the raw per-view rankings across sources, then fuse the views.
        per_view: dict[int, list[tuple[float, int, int]]] = defaultdict(list)   # view -> (score, src, idx)
        indexes = [self.source_index(s) for s in scope]
        for si, ix in enumerate(indexes):
            for v, ranked in enumerate(ix.views(query)):
                per_view[v].extend((sc, si, i) for i, sc in ranked)
        fused: dict[tuple[int, int], float] = defaultdict(float)
        for v in sorted(per_view):
            top = sorted(per_view[v], key=lambda t: (-t[0], t[1], t[2]))[:RANK_DEPTH]
            for r, (_, si, i) in enumerate(top):
                fused[(si, i)] += 1.0 / (rrf_k + r + 1)
        best = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [(indexes[si].chunks[i], s) for (si, i), s in best]
