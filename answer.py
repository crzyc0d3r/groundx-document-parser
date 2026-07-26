"""Answer generation: local LLM via Ollama, with an extractive fallback.

The primary path POSTs to the Ollama HTTP API (default
``http://localhost:11434``) and asks a small local model (default
``phi3:mini``) to answer strictly from the context block built in
``context.py`` - the document never leaves the machine. When Ollama is not
reachable (or errors mid-request), a deterministic extractive fallback
quotes the top-ranked chunks instead, so the pipeline always produces a
useful, grounded answer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from config import Settings, load_settings
from context import build_context
from xray import XRayChunk, XRayDocument

PROMPT_TEMPLATE = """You are a precise assistant answering questions about one document.
Use ONLY the context below, which was extracted from the document by a parsing
engine. If the context does not contain the answer, say so plainly. Quote
numbers and names exactly as written. Cite chunk ids like [Chunk 2] when useful.

--- CONTEXT START ---
{context}
--- CONTEXT END ---

Question: {question}
Answer:"""


@dataclass
class Answer:
    """The result of one question."""

    text: str
    source: str                       # e.g. "ollama:phi3:mini" or "extractive-fallback"
    context: str
    chunks: List[Tuple[XRayChunk, float]] = field(default_factory=list)


# --------------------------------------------------------------------------
# Minimal HTTP helpers (requests when installed, stdlib urllib otherwise)
# --------------------------------------------------------------------------


def _http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    """GET (payload=None) or POST JSON and decode the JSON response."""
    try:
        import requests  # type: ignore

        if payload is None:
            response = requests.get(url, timeout=timeout)
        else:
            response = requests.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except ImportError:
        import urllib.request

        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers)
        with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
            return json.loads(response.read().decode("utf-8"))


# --------------------------------------------------------------------------
# Ollama path
# --------------------------------------------------------------------------


def ollama_available(settings: Optional[Settings] = None, timeout: float = 2.0) -> bool:
    """True when an Ollama server responds at the configured host."""
    settings = settings or load_settings()
    try:
        _http_json(f"{settings.ollama_host}/api/tags", timeout=timeout)
        return True
    except Exception:
        return False


def generate_with_ollama(prompt: str, settings: Optional[Settings] = None) -> str:
    """One-shot completion against Ollama's /api/generate endpoint."""
    settings = settings or load_settings()
    payload = {
        "model": settings.ollama_model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 4096},
    }
    result = _http_json(f"{settings.ollama_host}/api/generate", payload, timeout=300.0)
    text = (result.get("response") or "").strip()
    if not text:
        raise RuntimeError(f"Ollama returned an empty response: {result!r}")
    return text


# --------------------------------------------------------------------------
# Extractive fallback
# --------------------------------------------------------------------------


def extractive_answer(
    question: str,
    document: XRayDocument,
    ranked: List[Tuple[XRayChunk, float]],
    max_quote_chars: int = 400,
) -> str:
    """Deterministic, no-LLM answer: quote the most relevant parsed chunks."""
    lines: List[str] = []
    title = document.file_name or "the document"
    lines.append(f'Most relevant passages in "{title}" for: {question}')
    lines.append("")

    for rank, (chunk, score) in enumerate(ranked, start=1):
        quote = " ".join(chunk.best_text().split())
        if len(quote) > max_quote_chars:
            quote = quote[: max_quote_chars - 3].rstrip() + "..."
        label = f"{rank}. [Chunk {chunk.chunk_id}, pages {chunk.pages_label()}"
        if chunk.section_summary:
            label += f" - {chunk.section_summary.rstrip('.')}"
        label += "]"
        lines.append(label)
        lines.append(f'   "{quote}"')
        lines.append("")

    if document.file_summary:
        lines.append(f"Document summary: {document.file_summary}")
        lines.append("")
    lines.append(
        "(Extractive answer: no local LLM was reachable, so the passages above "
        "are quoted directly from the GroundX X-Ray parse.)"
    )
    return "\n".join(lines).strip()


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------


def answer_question(
    question: str,
    document: XRayDocument,
    settings: Optional[Settings] = None,
    use_llm: bool = True,
    top_k: Optional[int] = None,
) -> Answer:
    """Full answer path: rank chunks, build context, generate the answer.

    ``use_llm=False`` forces the extractive fallback (handy for tests and
    fully offline runs).
    """
    settings = settings or load_settings()
    context, ranked = build_context(
        question, document, top_k=top_k or settings.top_k
    )

    if use_llm and ollama_available(settings):
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)
        try:
            text = generate_with_ollama(prompt, settings)
            return Answer(
                text=text,
                source=f"ollama:{settings.ollama_model}",
                context=context,
                chunks=ranked,
            )
        except Exception:
            pass  # fall through to the extractive path

    return Answer(
        text=extractive_answer(question, document, ranked),
        source="extractive-fallback",
        context=context,
        chunks=ranked,
    )
