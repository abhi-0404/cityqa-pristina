"""Test defaults: the end-to-end tests run BM25-only (fast, offline); test_dense.py covers the encoder."""
import os

os.environ.setdefault("CITYQA_NO_DENSE", "1")
