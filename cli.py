"""Command-line interface: ingest documents and ask questions.

Examples
--------
Ingest a document (requires GROUNDX_API_KEY)::

    python cli.py ingest reports/q3_findings.pdf --bucket my-docs
    python cli.py ingest invoice.pdf --save-xray invoice.xray.json

Ask a question about an ingested document::

    python cli.py ask "What is the total due?" --document-id <uuid>

Ask fully offline against a saved X-Ray JSON (no API key, no network)::

    python cli.py ask "What is the total due?" --xray-file sample_xray.json
"""

from __future__ import annotations

import argparse
import sys

from config import load_settings


def _cmd_ingest(args: argparse.Namespace) -> int:
    from ingest import ensure_bucket, get_client, ingest_file
    from xray import fetch_xray, save_xray

    settings = load_settings()
    client = get_client(settings)
    bucket_id = ensure_bucket(args.bucket, client=client, settings=settings)
    print(f"Using bucket {args.bucket or settings.bucket_name!r} (id {bucket_id})")

    result = ingest_file(
        args.file, bucket_id=bucket_id, client=client, settings=settings
    )
    print(f"process_id:  {result['process_id']}")
    print(f"status:      {result['status']}")
    print(f"document_id: {result['document_id']}")

    if args.save_xray and result["document_id"]:
        document = fetch_xray(result["document_id"], settings=settings, client=client)
        save_xray(document, args.save_xray)
        print(f"X-Ray saved to {args.save_xray} ({len(document)} chunks)")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    from answer import answer_question
    from xray import fetch_xray, load_xray_file

    settings = load_settings()
    if args.xray_file:
        document = load_xray_file(args.xray_file)
    elif args.document_id:
        document = fetch_xray(args.document_id, settings=settings)
    else:
        print(
            "error: provide --document-id (API) or --xray-file (offline)",
            file=sys.stderr,
        )
        return 2

    result = answer_question(
        args.question,
        document,
        settings=settings,
        use_llm=not args.no_llm,
        top_k=args.top_k,
    )
    if args.show_context:
        print("--- context ---")
        print(result.context)
        print("--- end context ---\n")
    print(result.text)
    print(f"\n[answered by: {result.source}]")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="Document Q&A over GroundX X-Ray parses with a local LLM.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="upload a document to GroundX and wait")
    p_ingest.add_argument("file", help="local path or http(s) URL of the document")
    p_ingest.add_argument("--bucket", help="bucket name (default: GROUNDX_BUCKET_NAME)")
    p_ingest.add_argument(
        "--save-xray", metavar="PATH", help="also fetch X-Ray and save the JSON here"
    )
    p_ingest.set_defaults(func=_cmd_ingest)

    p_ask = sub.add_parser("ask", help="answer a question about a parsed document")
    p_ask.add_argument("question", help="the question to answer")
    p_ask.add_argument("--document-id", help="GroundX document id (fetch X-Ray via API)")
    p_ask.add_argument("--xray-file", help="path to a saved X-Ray JSON (offline)")
    p_ask.add_argument("--top-k", type=int, default=None, help="chunks in context")
    p_ask.add_argument(
        "--no-llm", action="store_true", help="skip Ollama, use extractive fallback"
    )
    p_ask.add_argument(
        "--show-context", action="store_true", help="print the assembled context block"
    )
    p_ask.set_defaults(func=_cmd_ask)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (RuntimeError, ValueError, FileNotFoundError, TimeoutError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
