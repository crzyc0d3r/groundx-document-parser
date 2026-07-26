"""GroundX ingestion: create/reuse a bucket, upload a document, wait for parse.

Uses the official ``groundx`` Python SDK (v3):

* ``client.buckets.list()`` / ``client.buckets.create(name=...)``
* ``client.ingest(documents=[Document(...)])`` for local or remote files
* ``client.documents.get_processing_status_by_id(process_id)`` to poll
* ``client.documents.lookup(id=bucket_id)`` to enumerate ingested documents

The same code works against the hosted API and a self-hosted deployment
(https://github.com/eyelevelai/groundx-on-prem) via ``GROUNDX_BASE_URL``.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

from config import Settings, load_settings, require_api_key

# File types GroundX ingests (SDK ``DocumentType`` literal, v3.8).
SUPPORTED_TYPES = {
    "bmp", "csv", "docx", "gif", "heif", "hwp", "ico", "jpg", "json",
    "pdf", "png", "pptx", "svg", "tiff", "tsv", "txt", "xlsx", "webp",
}
_EXTENSION_ALIASES = {"jpeg": "jpg", "htm": "txt", "md": "txt", "tif": "tiff"}
_TERMINAL_OK = {"complete"}
_TERMINAL_BAD = {"error", "cancelled"}


def get_client(settings: Optional[Settings] = None) -> Any:
    """Build an authenticated GroundX SDK client."""
    settings = settings or load_settings()
    require_api_key(settings)
    try:
        from groundx import GroundX  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "The 'groundx' package is not installed. Run: pip install -r requirements.txt"
        ) from exc

    kwargs: Dict[str, Any] = {"api_key": settings.groundx_api_key}
    if settings.groundx_base_url:
        kwargs["base_url"] = settings.groundx_base_url  # on-prem / custom host
    return GroundX(**kwargs)


def ensure_bucket(
    name: Optional[str] = None,
    client: Any = None,
    settings: Optional[Settings] = None,
) -> int:
    """Return the id of the bucket named ``name``, creating it if needed."""
    settings = settings or load_settings()
    name = name or settings.bucket_name
    client = client or get_client(settings)

    listing = client.buckets.list()
    for bucket in getattr(listing, "buckets", None) or []:
        if bucket.name == name:
            return int(bucket.bucket_id)

    created = client.buckets.create(name=name)
    return int(created.bucket.bucket_id)


def infer_file_type(file_path: str) -> str:
    """Map a filename to a GroundX ``fileType``, failing fast when unsupported."""
    extension = os.path.splitext(file_path)[1].lstrip(".").lower()
    extension = _EXTENSION_ALIASES.get(extension, extension)
    if extension not in SUPPORTED_TYPES:
        supported = ", ".join(sorted(SUPPORTED_TYPES))
        raise ValueError(
            f"Unsupported file type '.{extension}' for {file_path!r}. "
            f"GroundX supports: {supported}"
        )
    return extension


def wait_for_completion(
    process_id: str,
    client: Any = None,
    settings: Optional[Settings] = None,
    verbose: bool = True,
) -> Any:
    """Poll an ingest process until it finishes; return the final status.

    Raises ``RuntimeError`` on 'error'/'cancelled' and ``TimeoutError`` when
    ``INGEST_TIMEOUT_SECONDS`` elapses. Complex documents take a while -
    X-Ray runs OCR, table extraction, and summarization per chunk.
    """
    settings = settings or load_settings()
    client = client or get_client(settings)

    deadline = time.monotonic() + settings.ingest_timeout_seconds
    while True:
        response = client.documents.get_processing_status_by_id(process_id)
        status = str(response.ingest.status).lower()
        if verbose:
            print(f"  ingest {process_id}: {status}")
        if status in _TERMINAL_OK:
            return response
        if status in _TERMINAL_BAD:
            message = getattr(response.ingest, "status_message", None) or status
            raise RuntimeError(f"Ingest {process_id} failed: {message}")
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"Ingest {process_id} still '{status}' after "
                f"{settings.ingest_timeout_seconds:.0f}s; raise INGEST_TIMEOUT_SECONDS "
                "or check the GroundX dashboard."
            )
        time.sleep(settings.ingest_poll_seconds)


def _completed_document_ids(status_response: Any) -> List[str]:
    """Pull document ids out of a completed ingest status, defensively."""
    ids: List[str] = []
    progress = getattr(status_response.ingest, "progress", None)
    complete = getattr(progress, "complete", None) if progress else None
    for doc in getattr(complete, "documents", None) or []:
        doc_id = getattr(doc, "document_id", None)
        if doc_id:
            ids.append(str(doc_id))
    return ids


def ingest_file(
    file_path: str,
    bucket_id: Optional[int] = None,
    bucket_name: Optional[str] = None,
    client: Any = None,
    settings: Optional[Settings] = None,
    wait: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Upload one document (PDF, Word, image, ...) and wait for parsing.

    Returns ``{"process_id", "status", "bucket_id", "document_id"}`` where
    ``document_id`` is what ``xray.fetch_xray`` needs next.
    """
    settings = settings or load_settings()
    client = client or get_client(settings)

    is_remote = file_path.lower().startswith(("http://", "https://"))
    if not is_remote and not os.path.isfile(file_path):
        raise FileNotFoundError(f"No such file: {file_path}")

    if bucket_id is None:
        bucket_id = ensure_bucket(bucket_name, client=client, settings=settings)

    from groundx import Document  # type: ignore

    file_name = os.path.basename(file_path.rstrip("/")) or "document"
    document = Document(
        bucket_id=int(bucket_id),
        file_name=file_name,
        file_path=file_path,
        file_type=infer_file_type(file_name),
    )

    if verbose:
        print(f"Uploading {file_name!r} to bucket {bucket_id}...")
    response = client.ingest(documents=[document])
    process_id = response.ingest.process_id
    result: Dict[str, Any] = {
        "process_id": process_id,
        "status": str(response.ingest.status),
        "bucket_id": int(bucket_id),
        "document_id": None,
    }
    if not wait:
        return result

    final = wait_for_completion(process_id, client=client, settings=settings, verbose=verbose)
    result["status"] = str(final.ingest.status)

    document_ids = _completed_document_ids(final)
    if not document_ids:
        # Fallback: find the newest bucket document matching our file name.
        lookup = client.documents.lookup(id=int(bucket_id))
        for doc in getattr(lookup, "documents", None) or []:
            if getattr(doc, "file_name", None) == file_name:
                document_ids.append(str(doc.document_id))
                break
    result["document_id"] = document_ids[0] if document_ids else None

    if verbose:
        print(f"Done. document_id={result['document_id']}")
    return result


def list_documents(
    bucket_id: int,
    client: Any = None,
    settings: Optional[Settings] = None,
) -> List[Dict[str, Any]]:
    """List ingested documents in a bucket (id, name, status, X-Ray link)."""
    settings = settings or load_settings()
    client = client or get_client(settings)
    lookup = client.documents.lookup(id=int(bucket_id))
    out: List[Dict[str, Any]] = []
    for doc in getattr(lookup, "documents", None) or []:
        out.append(
            {
                "document_id": str(getattr(doc, "document_id", "")),
                "file_name": getattr(doc, "file_name", None),
                "status": getattr(doc, "status", None),
                "xray_url": getattr(doc, "xray_url", None),
            }
        )
    return out
