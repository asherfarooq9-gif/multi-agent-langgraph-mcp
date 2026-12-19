"""Tiny local knowledge base: markdown files + TF-IDF-style keyword scoring.

Deliberately dependency-free: the point of this project is orchestration, and a vector store would
add an embedding provider we cannot call offline. Retrieved text is still untrusted.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

MAX_FILE_BYTES = 200_000
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "is",
        "are",
        "for",
        "on",
        "with",
        "be",
        "by",
        "as",
        "at",
        "it",
        "this",
        "that",
    }
)


@dataclass(frozen=True)
class Hit:
    doc_id: str
    score: float
    snippet: str


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class KnowledgeBase:
    def __init__(self, directory: Path) -> None:
        self._docs: dict[str, str] = {}
        for path in sorted(directory.glob("*.md")):
            if path.is_symlink() or path.stat().st_size > MAX_FILE_BYTES:
                continue  # never follow links out of the KB dir; skip oversized files
            self._docs[path.stem] = path.read_text(encoding="utf-8")
        self._counts = {k: Counter(_tokens(v)) for k, v in self._docs.items()}

    def __len__(self) -> int:
        return len(self._docs)

    def search(self, query: str, k: int = 3) -> list[Hit]:
        q = _tokens(query[:500])
        if not q or not self._docs:
            return []
        n = len(self._docs)
        idf = {t: math.log((n + 1) / (sum(1 for c in self._counts.values() if t in c) + 0.5)) + 1 for t in set(q)}
        hits: list[Hit] = []
        for doc_id, counts in self._counts.items():
            score = 0.0
            for term in q:
                if counts[term]:
                    score += (1 + math.log(counts[term])) * idf[term]
            if score > 0:
                hits.append(Hit(doc_id, round(score, 3), self._snippet(self._docs[doc_id], q)))
        return sorted(hits, key=lambda h: (-h.score, h.doc_id))[: max(1, min(k, 5))]

    @staticmethod
    def _snippet(text: str, terms: list[str]) -> str:
        """First paragraph that mentions a query term (paragraph-level retrieval keeps context)."""
        body = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
        for para in body.split("\n\n"):
            if any(t in para.lower() for t in terms):
                return para.strip()[:600]
        return body.strip()[:600]
