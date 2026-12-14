"""Multilingual dense retrieval (non-generative), for cross-lingual matching.

BM25 cannot match an English question to a Ukrainian, Macedonian or Albanian
passage. A small multilingual sentence encoder (ONNX, CPU, via fastembed) can.
Only prose-like chunks are embedded (text, table summaries, OCR); register rows
and spatial features are served by BM25 and the table/spatial tools.

Embeddings are cached next to chunks.jsonl, keyed by a hash of the chunk texts,
so a rerun does not re-encode.
"""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Iterable

import numpy as np

from .types import Chunk

MODEL_NAME = os.environ.get("CITYQA_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
DENSE_KINDS = {"text", "table", "ocr", "meta"}
MAX_CHARS = 1000


def _cache_dir() -> str:
    root = Path(__file__).resolve().parents[2]
    return os.environ.get("CITYQA_EMBED_CACHE", str(root / "models" / "embed"))


class DenseIndex:
    def __init__(self, chunks: list[Chunk], cache_path: Path | None = None, batch_size: int = 64) -> None:
        from fastembed import TextEmbedding  # imported lazily: optional at runtime
        self.model = TextEmbedding(model_name=MODEL_NAME, cache_dir=_cache_dir(), threads=os.cpu_count() or 4)
        self.lock = threading.Lock()
        self.ids = [i for i, c in enumerate(chunks) if c.kind in DENSE_KINDS and c.text.strip()]
        self.chunks = chunks
        texts = [" ".join(chunks[i].text.split())[:MAX_CHARS] for i in self.ids]
        key = hashlib.sha1((MODEL_NAME + "\n" + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
        vec = None
        if cache_path is not None:
            f = cache_path.with_name(f"{cache_path.stem}.{key}.npy")
            if f.exists():
                vec = np.load(f)
        if vec is None:
            vec = np.asarray(list(self.model.embed(texts, batch_size=batch_size)), dtype=np.float32) \
                if texts else np.zeros((0, 384), dtype=np.float32)
            vec /= np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9
            if cache_path is not None:
                np.save(cache_path.with_name(f"{cache_path.stem}.{key}.npy"), vec)
        self.vec = vec
        self.by_source: dict[str, np.ndarray] = {}
        src = np.array([chunks[i].source_id for i in self.ids], dtype=object)
        for s in set(src.tolist()):
            self.by_source[s] = np.nonzero(src == s)[0]

    def encode_query(self, query: str) -> np.ndarray:
        with self.lock:  # the ONNX session is shared between worker threads
            q = np.asarray(next(iter(self.model.query_embed([query]))), dtype=np.float32)
        return q / (np.linalg.norm(q) + 1e-9)

    def search(self, query: str, source_ids: Iterable[str] | None = None, k: int = 20) -> list[tuple[int, float]]:
        """Return (chunk index into the original list, cosine) pairs, best first."""
        if self.vec.shape[0] == 0:
            return []
        rows = None
        ids = [s for s in (source_ids or []) if s in self.by_source]
        if ids:
            rows = np.concatenate([self.by_source[s] for s in ids])
        elif source_ids:
            return []  # the named sources have no prose chunks
        q = self.encode_query(query)
        sub = self.vec if rows is None else self.vec[rows]
        sims = sub @ q
        top = np.argsort(-sims, kind="stable")[:k]
        pos = top if rows is None else rows[top]
        return [(self.ids[int(p)], float(sims[int(t)])) for p, t in zip(pos, top)]
