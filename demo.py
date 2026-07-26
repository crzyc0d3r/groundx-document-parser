"""Offline demo: the full X-Ray -> context -> answer path, no API required.

Runs against ``sample_xray.json`` - a small, canned GroundX X-Ray response
for a fictional invoice - so you can see the whole pipeline (parsing, chunk
ranking, context assembly, answering) before creating a GroundX account or
installing anything beyond the standard library.

If an Ollama server is running locally the answers come from the configured
model (default phi3:mini); otherwise the extractive fallback quotes the top
chunks. Either way this script prints real answers.

Run it::

    python demo.py
    python demo.py "What is the late fee policy?"
"""

from __future__ import annotations

import sys

from answer import answer_question, ollama_available
from config import load_settings
from context import rank_chunks
from xray import load_xray_file

DEFAULT_QUESTIONS = [
    "What is the total amount due, and when is it due?",
    "Which line items are on the invoice and how much does each cost?",
]

RULE = "=" * 72


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    settings = load_settings()

    # 1) Parse the canned X-Ray output (this is what fetch_xray would return).
    document = load_xray_file(settings.sample_xray_path)
    print(RULE)
    print("GroundX X-Ray parse (offline sample)")
    print(RULE)
    print(f"File:     {document.file_name} ({document.file_type}, {document.language})")
    print(f"Chunks:   {len(document)}")
    print(f"Keywords: {', '.join(document.file_keywords[:8])}")
    print(f"Summary:  {document.file_summary[:220]}...")
    print()
    for chunk in document.chunks:
        kinds = "/".join(chunk.content_types) or "text"
        preview = " ".join(chunk.best_text().split())[:80]
        print(f"  chunk {chunk.chunk_id} [{kinds:>16}] pages {chunk.pages_label()}: {preview}...")

    llm_up = ollama_available(settings)
    print()
    print(
        f"Ollama at {settings.ollama_host}: "
        + (f"reachable, using {settings.ollama_model}" if llm_up else "not reachable, using extractive fallback")
    )

    # 2) Answer questions through the exact same path the app and CLI use.
    questions = argv if argv else DEFAULT_QUESTIONS
    for question in questions:
        print()
        print(RULE)
        print(f"Q: {question}")
        print(RULE)

        ranked = rank_chunks(question, document, top_k=settings.top_k)
        ranking = ", ".join(f"chunk {c.chunk_id} ({s:.2f})" for c, s in ranked)
        print(f"Retrieved: {ranking}")
        print()

        result = answer_question(question, document, settings=settings)
        print(result.text)
        print()
        print(f"[answered by: {result.source}]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
