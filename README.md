# GroundX Document Parser

Chat with complex documents — dense reports, invoices, scanned forms, slide decks — using [GroundX](https://www.eyelevel.ai/) for parsing and a small local LLM (via [Ollama](https://ollama.com/)) for answering.

## What it does and why

Most RAG pipelines fall apart at step one: parsing. Generic text extractors and vision-LLM parsing routinely mangle the hard parts of real-world documents — multi-column layouts, nested tables, figures, headers that carry meaning. GroundX's **X-Ray** engine is built specifically for this: it detects the semantic regions of a page and returns, for every chunk, the extracted text, an LLM-ready "suggested text" rendition, a narrative rewrite, a section summary, content types (paragraph / table / figure), page locations, and keywords — plus a file-level summary of the whole document. Tables come back as structured JSON, not smeared text.

This project wires that parse into a private Q&A loop:

1. **Ingest** a document (PDF, Word, image, ...) into a GroundX bucket.
2. **Fetch the X-Ray output** — one JSON artifact with summaries, suggested text, extracted text, and keywords per chunk.
3. **Rank chunks** against the user's question with a dependency-free BM25 scorer and assemble a compact context block (document summary + top chunks).
4. **Generate the answer with a local LLM** — `phi3:mini` served by Ollama on `localhost:11434`. Only the parsing step touches the GroundX API; question answering runs entirely on your machine, so document content and conversations stay private. GroundX itself can also be self-hosted via [groundx-on-prem](https://github.com/eyelevelai/groundx-on-prem) for a fully in-house pipeline.
5. If Ollama isn't running, a deterministic **extractive fallback** answers by quoting the top-ranked chunks — the pipeline always returns something grounded.

An **offline demo** (`python demo.py`) runs the entire ranking-and-answering path against a bundled sample X-Ray parse of a fictional invoice — no API key, no network, no third-party packages needed.

## Code map

| File | Responsibility | Connects to |
|------|----------------|-------------|
| `config.py` | Environment-driven settings (`GROUNDX_API_KEY`, Ollama host/model, bucket name, top-k, timeouts), loaded from `.env` | Imported by every other module via `load_settings()` |
| `ingest.py` | GroundX SDK client, bucket create/reuse, document upload, poll ingest status until `complete` | Uses `config`; produces the `document_id` that `xray.py` consumes |
| `xray.py` | Fetch X-Ray output (SDK `get_xray`, `xrayUrl` download fallback) and parse the JSON into `XRayDocument` / `XRayChunk` dataclasses | Uses `config`, `ingest`; feeds `context.py`; `load_xray_file()` is the offline entry |
| `context.py` | Standard-library BM25 ranking of chunks for a query, plus assembly of the context block (file summary + top chunks with labels) | Consumes `xray` dataclasses; called by `answer.py` |
| `answer.py` | Answer generation: Ollama HTTP API (`/api/generate`, model `phi3:mini`) when reachable, extractive quote-the-chunks fallback otherwise | Uses `config`, `context`; called by `app.py`, `cli.py`, `demo.py` |
| `app.py` | Streamlit chat UI: load the sample, fetch by document id, or upload-and-ingest; chat with sources shown per answer | Orchestrates `ingest` → `xray` → `answer` |
| `cli.py` | Command line: `ingest <file>` and `ask <question>` (online via `--document-id`, offline via `--xray-file`) | Same pipeline as `app.py`, headless |
| `demo.py` | Offline demo: parses `sample_xray.json`, ranks chunks, prints answers end-to-end without the API | Uses `xray`, `context`, `answer` only |
| `sample_xray.json` | Small canned X-Ray response (fictional invoice, 3 chunks: header, line-item table, totals) mirroring the real output schema | Input for `demo.py` and the app's "Load offline sample" |
| `requirements.txt` | `groundx`, `streamlit`, `python-dotenv`, `requests` | — |
| `.env.example` | Template for secrets/settings; copy to `.env` | Read by `config.py` |
| `.gitignore` | Keeps `.env`, caches, venvs, and data artifacts out of git | — |

## Pipeline

```mermaid
flowchart TD
    subgraph CLOUD["GroundX API (cloud or on-prem)"]
        B["Bucket create / reuse<br/>ingest.py"]
        P["X-Ray parsing<br/>OCR, tables, figures, summaries"]
    end

    D["Document<br/>PDF / Word / image"] --> B
    B --> P
    P --> X["X-Ray JSON<br/>file summary + chunks:<br/>text, suggested text,<br/>narrative, keywords"]

    S["sample_xray.json<br/>(offline demo path)"] -. "bypasses the API" .-> PR

    X --> PR["Parse into chunk objects<br/>xray.py"]
    PR --> C["BM25 chunk ranking +<br/>context block<br/>context.py"]
    Q["User question<br/>app.py / cli.py / demo.py"] --> C
    C --> L{"Ollama reachable?<br/>localhost:11434"}
    L -- "yes" --> LLM["Local LLM answer<br/>phi3:mini<br/>answer.py"]
    L -- "no" --> F["Extractive fallback<br/>quotes top chunks<br/>answer.py"]
    LLM --> A["Answer + cited chunks"]
    F --> A
```

## Setup

```bash
git clone <this-repo>
cd groundx-document-parser

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**GroundX API key** (needed only for ingesting real documents): sign up at [eyelevel.ai](https://www.eyelevel.ai/), create an API key, then:

```bash
cp .env.example .env             # then paste your key into .env
```

Prefer to keep parsing in-house too? Deploy [groundx-on-prem](https://github.com/eyelevelai/groundx-on-prem) and point `GROUNDX_BASE_URL` at it.

**Local LLM** (optional but recommended): install [Ollama](https://ollama.com/) and pull the model:

```bash
ollama pull phi3:mini
```

Without Ollama everything still runs — answers come from the extractive fallback.

## Run

### 1. Offline demo (no API key, no network)

```bash
python demo.py
python demo.py "What is the late fee policy?"
```

Parses `sample_xray.json`, shows the ranked chunks, and prints answers for a couple of questions about the fictional invoice.

### 2. Command line

```bash
# Ingest a document and wait for X-Ray parsing to finish
python cli.py ingest path/to/report.pdf --bucket my-docs --save-xray report.xray.json

# Ask via the API using the printed document id
python cli.py ask "What was the Q3 revenue?" --document-id <uuid>

# Ask offline against a saved X-Ray file (add --no-llm to force the fallback)
python cli.py ask "What is the total due?" --xray-file report.xray.json --show-context
```

### 3. Streamlit chat app

```bash
streamlit run app.py
```

In the sidebar: load the offline sample, fetch a previously ingested document by id, or upload a file to ingest. Then chat — every answer shows which model produced it and which chunks it was grounded in.

## Configuration

All settings are environment variables (see `.env.example`): `GROUNDX_API_KEY`, `GROUNDX_BASE_URL` (on-prem), `GROUNDX_BUCKET_NAME`, `OLLAMA_HOST`, `OLLAMA_MODEL`, `TOP_K`, `INGEST_POLL_SECONDS`, `INGEST_TIMEOUT_SECONDS`.

## Notes

- Supported ingest types include `pdf`, `docx`, `pptx`, `xlsx`, `csv`, `txt`, and common image formats (`png`, `jpg`, `tiff`, ...).
- X-Ray parsing of large or scan-heavy documents can take a few minutes; `ingest.py` polls until the process reports `complete`.
- `phi3:mini` is small on purpose — the heavy lifting (layout understanding, table extraction, summarization) already happened at parse time, so a compact local model is enough to compose grounded answers.
