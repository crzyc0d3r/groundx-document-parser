"""Fetch GroundX X-Ray output and parse it into plain chunk objects.

X-Ray is GroundX's rich parsing artifact: one JSON document containing a
file-level summary and keywords plus, for every chunk, the extracted text,
LLM-ready "suggested text", a narrative rewrite, a section summary, content
types (paragraph / table / figure), and page locations. This module turns
that JSON into small dataclasses the rest of the pipeline consumes.

Two entry points:

* ``fetch_xray(document_id)``  - pull X-Ray from the GroundX API (SDK first,
  raw ``xrayUrl`` download as fallback).
* ``load_xray_file(path)``     - parse a saved X-Ray JSON file (used by the
  offline demo, no API key or network needed).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from config import Settings, load_settings

# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------


@dataclass
class XRayChunk:
    """One parsed chunk of a document, as produced by GroundX X-Ray."""

    chunk_id: int
    text: str = ""                          # raw extracted text
    suggested_text: str = ""                # LLM-ready rendition of the chunk
    section_summary: str = ""               # summary of the surrounding section
    narrative: List[str] = field(default_factory=list)   # prose rewrite
    keywords: List[str] = field(default_factory=list)    # chunk-level keywords
    content_types: List[str] = field(default_factory=list)  # paragraph/table/...
    page_numbers: List[int] = field(default_factory=list)
    json_data: Any = None                   # structured rows for table chunks
    multimodal_url: str = ""                # image crop of the chunk, if any

    def best_text(self) -> str:
        """The single best representation of this chunk for an LLM prompt."""
        for candidate in (self.suggested_text, self.text, " ".join(self.narrative)):
            candidate = (candidate or "").strip()
            if candidate:
                return candidate
        return ""

    def searchable_text(self) -> str:
        """Everything worth matching a query against, concatenated."""
        parts = [
            self.text,
            self.suggested_text,
            self.section_summary,
            " ".join(self.narrative),
            " ".join(self.keywords),
        ]
        if self.json_data is not None:
            try:
                parts.append(json.dumps(self.json_data))
            except (TypeError, ValueError):
                pass
        return " ".join(p for p in parts if p)

    def pages_label(self) -> str:
        return ", ".join(str(p) for p in self.page_numbers) if self.page_numbers else "?"


@dataclass
class XRayDocument:
    """A whole document as seen through GroundX X-Ray."""

    file_name: str = ""
    file_type: str = ""
    language: str = ""
    file_summary: str = ""                  # narrative summary of the file
    file_keywords: List[str] = field(default_factory=list)
    chunks: List[XRayChunk] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.chunks)


# --------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------


def _as_list(value: Any) -> List[str]:
    """Normalize a string / list / None field into a clean list of strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple)):
        out: List[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif item is not None and not isinstance(item, str):
                out.append(str(item))
        return out
    return [str(value)]


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "\n".join(_as_text(v) for v in value if v is not None)
    return str(value)


def _first(mapping: Dict[str, Any], *keys: str) -> Any:
    """Return the first present, non-None key (schema variants differ)."""
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _parse_chunk(raw_chunk: Dict[str, Any], fallback_id: int) -> XRayChunk:
    chunk_id = _first(raw_chunk, "chunk", "chunkId", "id")
    try:
        chunk_id = int(chunk_id)
    except (TypeError, ValueError):
        chunk_id = fallback_id

    pages_raw = _first(raw_chunk, "pageNumbers", "pages") or []
    page_numbers: List[int] = []
    for page in pages_raw if isinstance(pages_raw, (list, tuple)) else [pages_raw]:
        try:
            page_numbers.append(int(page))
        except (TypeError, ValueError):
            continue

    return XRayChunk(
        chunk_id=chunk_id,
        text=_as_text(_first(raw_chunk, "text")),
        suggested_text=_as_text(_first(raw_chunk, "suggestedText", "suggested_text")),
        section_summary=_as_text(
            _first(raw_chunk, "sectionSummary", "section_summary", "summary")
        ),
        narrative=_as_list(_first(raw_chunk, "narrative")),
        keywords=_as_list(
            _first(raw_chunk, "keywords", "sectionKeywords", "chunkKeywords")
        ),
        content_types=_as_list(_first(raw_chunk, "contentType", "contentTypes")),
        page_numbers=page_numbers,
        json_data=_first(raw_chunk, "json"),
        multimodal_url=_as_text(_first(raw_chunk, "multimodalUrl")),
    )


def parse_xray(raw: Dict[str, Any]) -> XRayDocument:
    """Convert a raw X-Ray JSON dict into an :class:`XRayDocument`.

    Handles both the flat top-level ``chunks`` array and (as a fallback)
    chunks nested under ``documentPages``.
    """
    if not isinstance(raw, dict):
        raise ValueError("X-Ray payload must be a JSON object")

    raw_chunks = raw.get("chunks")
    if not raw_chunks:
        raw_chunks = []
        for page in raw.get("documentPages") or []:
            if isinstance(page, dict):
                raw_chunks.extend(page.get("chunks") or [])

    chunks = [
        _parse_chunk(chunk, index)
        for index, chunk in enumerate(raw_chunks)
        if isinstance(chunk, dict)
    ]
    chunks.sort(key=lambda c: c.chunk_id)

    return XRayDocument(
        file_name=_as_text(_first(raw, "fileName", "file_name")),
        file_type=_as_text(_first(raw, "fileType", "file_type")),
        language=_as_text(_first(raw, "language")),
        file_summary=_as_text(_first(raw, "fileSummary", "file_summary")),
        file_keywords=_as_list(_first(raw, "fileKeywords", "file_keywords")),
        chunks=chunks,
        raw=raw,
    )


def load_xray_file(path: str) -> XRayDocument:
    """Parse a saved X-Ray JSON file (the offline demo path)."""
    with open(path, "r", encoding="utf-8") as handle:
        return parse_xray(json.load(handle))


# --------------------------------------------------------------------------
# Fetching from the GroundX API
# --------------------------------------------------------------------------


def _http_get_json(url: str, timeout: float = 60.0) -> Dict[str, Any]:
    """GET a JSON URL using requests when installed, urllib otherwise."""
    try:
        import requests  # type: ignore

        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except ImportError:
        import urllib.request

        with urllib.request.urlopen(url, timeout=timeout) as response:  # nosec B310
            return json.loads(response.read().decode("utf-8"))


def _model_to_dict(model: Any) -> Dict[str, Any]:
    """Dump a groundx SDK pydantic model to a plain dict, aliases intact."""
    for dump in ("model_dump", "dict"):
        method = getattr(model, dump, None)
        if callable(method):
            try:
                return method(by_alias=True, exclude_none=True)
            except TypeError:
                return method()
    raise TypeError(f"Cannot convert {type(model)!r} to dict")


def fetch_xray(
    document_id: str,
    settings: Optional[Settings] = None,
    client: Any = None,
) -> XRayDocument:
    """Fetch and parse the X-Ray output for an ingested document.

    Strategy: use the SDK's ``documents.get_xray`` endpoint; if it errors or
    comes back empty, fall back to downloading the document's ``xrayUrl``
    directly. Requires a completed ingest (see ``ingest.py``).
    """
    settings = settings or load_settings()
    if client is None:
        from ingest import get_client  # local import: keeps demo SDK-free

        client = get_client(settings)

    raw: Dict[str, Any] = {}
    try:
        raw = _model_to_dict(client.documents.get_xray(document_id))
    except Exception:
        raw = {}

    if not raw.get("chunks") and not raw.get("documentPages"):
        # Fallback: the document record carries a direct link to the X-Ray JSON.
        detail = _model_to_dict(client.documents.get(document_id))
        document = detail.get("document") or {}
        xray_url = document.get("xrayUrl") or document.get("xray_url")
        if not xray_url:
            raise RuntimeError(
                f"No X-Ray output available for document {document_id!r}. "
                "Confirm the ingest completed successfully (status 'complete')."
            )
        raw = _http_get_json(xray_url)

    parsed = parse_xray(raw)
    if not parsed.chunks:
        raise RuntimeError(
            f"X-Ray for document {document_id!r} contained no chunks."
        )
    return parsed


def save_xray(document: XRayDocument, path: str) -> None:
    """Persist the raw X-Ray JSON for later offline querying."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document.raw, handle, indent=2, ensure_ascii=False)
