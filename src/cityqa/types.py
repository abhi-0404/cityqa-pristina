"""Shared data types for the cityqa pipeline.

Every piece of source content becomes a Chunk. A chunk always knows where it
came from (source_id + locator), so evidence lines can be built by code and do
not depend on the language model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Any

# Source files in the competition data look like "SRC_535ab8cab643__3dbag_page_a.json".
_SRC_RE = re.compile(r"^(SRC_[0-9A-Za-z]+)")


def source_id_from_filename(name: str) -> str | None:
    """Return the SRC_xxx id encoded at the start of a file name, if any."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    m = _SRC_RE.match(base)
    return m.group(1) if m else None


@dataclass
class Chunk:
    source_id: str          # e.g. "SRC_535ab8cab643"
    locator: str            # human-verifiable location: "p. 12", "Sheet1!C4", "row 17", "feature id=123"
    text: str               # the content used for retrieval and shown to the model
    kind: str = "text"      # text | table | table_row | feature | ocr | meta
    file: str = ""          # relative path of the file inside the source materials
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Chunk":
        return Chunk(**d)


@dataclass
class Evidence:
    source_id: str
    locator: str
    claim: str

    def render(self) -> str:
        claim = " ".join(self.claim.split())
        return f"- {self.source_id} | {self.locator} | {claim}"


@dataclass
class Answer:
    qid: str
    text: str
    evidence: list[Evidence] = field(default_factory=list)
    route: str = ""
    calls: int = 0
    gen_tokens: int = 0
