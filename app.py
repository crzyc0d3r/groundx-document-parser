"""Streamlit chat UI for document Q&A over GroundX X-Ray parses.

Run with::

    streamlit run app.py

Three ways to load a document, from zero-setup to full pipeline:

1. "Load offline sample" - the bundled fictional invoice, no API key needed.
2. Fetch by GroundX document id - for documents you already ingested.
3. Upload a file - creates/reuses a bucket, ingests, waits, fetches X-Ray.

Questions are answered by a local Ollama model when one is running,
otherwise by the extractive fallback. Sources are shown under each answer.
"""

from __future__ import annotations

import os
import tempfile

import streamlit as st

from answer import answer_question, ollama_available
from config import load_settings
from xray import fetch_xray, load_xray_file

st.set_page_config(page_title="GroundX Document Q&A", layout="wide")

settings = load_settings()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "xray_doc" not in st.session_state:
    st.session_state.xray_doc = None


def _set_document(document, label: str) -> None:
    st.session_state.xray_doc = document
    st.session_state.messages = []
    st.toast(f"Loaded {label} ({len(document)} chunks)")


# ---------------------------------------------------------------- sidebar --
with st.sidebar:
    st.title("GroundX Document Q&A")

    api_key_set = bool(settings.groundx_api_key)
    st.markdown(
        f"- GroundX API key: {'configured' if api_key_set else 'missing (.env)'}\n"
        f"- Ollama ({settings.ollama_model}): "
        f"{'reachable' if ollama_available(settings) else 'not running - extractive fallback'}"
    )
    use_llm = st.toggle("Answer with local LLM when available", value=True)
    top_k = st.slider("Chunks in context", min_value=1, max_value=8,
                      value=settings.top_k)

    st.divider()
    st.subheader("1. Offline sample")
    if st.button("Load offline sample", use_container_width=True):
        document = load_xray_file(settings.sample_xray_path)
        _set_document(document, document.file_name or "sample")

    st.subheader("2. Fetch parsed document")
    document_id = st.text_input("GroundX document id")
    if st.button("Fetch X-Ray", use_container_width=True, disabled=not document_id):
        try:
            with st.spinner("Fetching X-Ray output..."):
                document = fetch_xray(document_id.strip(), settings=settings)
            _set_document(document, document.file_name or document_id)
        except Exception as exc:
            st.error(str(exc))

    st.subheader("3. Upload and ingest")
    uploaded = st.file_uploader(
        "Document (PDF, Word, PowerPoint, Excel, image, ...)",
        type=["pdf", "docx", "pptx", "xlsx", "csv", "txt", "png", "jpg", "jpeg",
              "tiff", "bmp", "webp"],
    )
    bucket_name = st.text_input("Bucket name", value=settings.bucket_name)
    if st.button("Ingest with GroundX", use_container_width=True,
                 disabled=uploaded is None):
        if not api_key_set:
            st.error("Set GROUNDX_API_KEY in .env first (see .env.example).")
        else:
            from ingest import ensure_bucket, get_client, ingest_file

            tmp_path = None
            try:
                suffix = os.path.splitext(uploaded.name)[1]
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=suffix
                ) as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name

                client = get_client(settings)
                with st.spinner("Ingesting (X-Ray parsing can take a few minutes)..."):
                    bucket_id = ensure_bucket(bucket_name, client=client,
                                              settings=settings)
                    result = ingest_file(
                        tmp_path, bucket_id=bucket_id, client=client,
                        settings=settings, verbose=False,
                    )
                    if not result["document_id"]:
                        raise RuntimeError("Ingest finished but no document id found.")
                    document = fetch_xray(result["document_id"],
                                          settings=settings, client=client)
                document.file_name = document.file_name or uploaded.name
                _set_document(document, uploaded.name)
            except Exception as exc:
                st.error(str(exc))
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.unlink(tmp_path)

# ------------------------------------------------------------------ main ---
document = st.session_state.xray_doc

if document is None:
    st.header("Chat with complex documents")
    st.markdown(
        "GroundX X-Ray turns PDFs, Word files, and scans - tables, figures, "
        "dense text - into clean, summarized chunks. A local LLM (Ollama) "
        "answers questions from those chunks, so document content stays on "
        "your machine.\n\n"
        "Load a document from the sidebar to start. No account yet? "
        "Use **Load offline sample**."
    )
else:
    st.subheader(document.file_name or "Untitled document")
    st.caption(
        f"{len(document)} chunks | type: {document.file_type or 'n/a'} | "
        f"language: {document.language or 'n/a'}"
    )
    if document.file_summary:
        with st.expander("Document summary (from X-Ray)"):
            st.write(document.file_summary)
            if document.file_keywords:
                st.caption("Keywords: " + ", ".join(document.file_keywords))

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("source"):
                st.caption(f"answered by: {message['source']}")

    if question := st.chat_input("Ask about this document..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = answer_question(
                    question, document, settings=settings,
                    use_llm=use_llm, top_k=top_k,
                )
            st.markdown(result.text)
            st.caption(f"answered by: {result.source}")
            with st.expander("Sources (retrieved chunks)"):
                for chunk, score in result.chunks:
                    st.markdown(
                        f"**Chunk {chunk.chunk_id}** | pages {chunk.pages_label()} "
                        f"| {'/'.join(chunk.content_types) or 'text'} "
                        f"| relevance {score:.2f}"
                    )
                    if chunk.section_summary:
                        st.caption(chunk.section_summary)
                    st.text(chunk.best_text()[:600])

        st.session_state.messages.append(
            {"role": "assistant", "content": result.text, "source": result.source}
        )
