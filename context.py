"""Rank X-Ray chunks for a query and assemble the LLM context block.

Pure standard library: a compact BM25 (Okapi) ranker over the chunk text,
followed by a context assembler that pairs the document-level summary with
the top-scoring chunks. Small local models such as phi3:mini have modest
context windows, so the block is kept deliberately tight.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Sequence, Tuple

from xray import XRayChunk, XRayDocument

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

# Minimal English stopword list - enough to stop glue words from dominating
# short questions, small enough to never hide a real content word.
_STOPWORDS = frozenset(
    """a an and are as at be but by can did do does for from had has have how
    i if in into is it its of on or our so that the their them then there
    these they this to was we were what when where which who why will with
    would you your""".split()
)

# BM25 hyperparameters (standard defaults).
_K1 = 1.5
_B = 0.75


def tokenize(text: str) -> List[str]:
    """Lowercase word/number tokens with stopwords removed."""
    return [
        token
        for token in _TOKEN_RE.findall(text.lower())
        if token not in _STOPWORDS and len(token) > 1
    ]


class BM25Index:
    """A tiny in-memory BM25 index over one document's chunks."""

    def __init__(self, corpus: Sequence[Sequence[str]]) -> None:
        self.doc_count = len(corpus)
        self.term_freqs: List[Dict[str, int]] = []
        self.doc_lengths: List[int] = []
        doc_freq: Dict[str, int] = {}

        for tokens in corpus:
            freqs: Dict[str, int] = {}
            for token in tokens:
                freqs[token] = freqs.get(token, 0) + 1
            self.term_freqs.append(freqs)
            self.doc_lengths.append(len(tokens))
            for token in freqs:
                doc_freq[token] = doc_freq.get(token, 0) + 1

        self.avg_doc_length = (
            sum(self.doc_lengths) / self.doc_count if self.doc_count else 0.0
        )
        # Okapi BM25 idf with +1 smoothing so scores stay non-negative.
        self.idf: Dict[str, float] = {
            token: math.log(1.0 + (self.doc_count - df + 0.5) / (df + 0.5))
            for token, df in doc_freq.items()
        }

    def score(self, query_tokens: Sequence[str], index: int) -> float:
        freqs = self.term_freqs[index]
        length = self.doc_lengths[index] or 1
        norm = _K1 * (1.0 - _B + _B * length / (self.avg_doc_length or 1.0))
        score = 0.0
        for token in query_tokens:
            tf = freqs.get(token, 0)
            if not tf:
                continue
            score += self.idf.get(token, 0.0) * (tf * (_K1 + 1.0)) / (tf + norm)
        return score


def rank_chunks(
    query: str, document: XRayDocument, top_k: int = 4
) -> List[Tuple[XRayChunk, float]]:
    """Return the ``top_k`` chunks most relevant to ``query`` with scores.

    If nothing matches (score 0 across the board), fall back to document
    order so the answerer always has something to work with.
    """
    if not document.chunks:
        return []

    corpus = [tokenize(chunk.searchable_text()) for chunk in document.chunks]
    bm25 = BM25Index(corpus)
    query_tokens = tokenize(query)

    scored = [
        (chunk, bm25.score(query_tokens, i))
        for i, chunk in enumerate(document.chunks)
    ]
    scored.sort(key=lambda pair: (-pair[1], pair[0].chunk_id))

    top = scored[: max(1, top_k)]
    if all(score <= 0.0 for _, score in top):
        top = [(chunk, 0.0) for chunk in document.chunks[: max(1, top_k)]]
    return top


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def build_context(
    query: str,
    document: XRayDocument,
    top_k: int = 4,
    max_chunk_chars: int = 1200,
    max_total_chars: int = 6000,
) -> Tuple[str, List[Tuple[XRayChunk, float]]]:
    """Assemble the context block handed to the LLM (or the fallback).

    Layout: document identity and X-Ray file summary first (global grounding),
    then the top-ranked chunks, each labelled with its id, pages, and content
    type so answers can cite where facts came from.
    """
    ranked = rank_chunks(query, document, top_k=top_k)

    lines: List[str] = []
    if document.file_name:
        lines.append(f"Document: {document.file_name}")
    if document.file_summary:
        lines.append(f"Document summary: {_clip(document.file_summary, 900)}")
    if document.file_keywords:
        lines.append("Document keywords: " + ", ".join(document.file_keywords[:15]))

    for chunk, score in ranked:
        content_type = "/".join(chunk.content_types) or "text"
        header = (
            f"[Chunk {chunk.chunk_id} | pages {chunk.pages_label()} | "
            f"type {content_type} | relevance {score:.2f}]"
        )
        body = _clip(chunk.best_text(), max_chunk_chars)
        if chunk.section_summary:
            header += f"\nSection: {_clip(chunk.section_summary, 200)}"
        lines.append(f"{header}\n{body}")

    context = "\n\n".join(lines)
    if len(context) > max_total_chars:
        context = context[:max_total_chars].rstrip() + "\n[context truncated]"
    return context, ranked
