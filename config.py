"""Environment-driven configuration for the GroundX document Q&A pipeline.

Every knob is read from environment variables (optionally loaded from a local
``.env`` file), so nothing secret ever lives in code. Import ``load_settings``
anywhere you need configuration:

    from config import load_settings
    settings = load_settings()
"""

from __future__ import annotations

import os
from dataclasses import dataclass

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _load_dotenv() -> None:
    """Load ``.env`` using python-dotenv when installed, else a tiny fallback.

    The fallback keeps the offline demo runnable on a bare Python install.
    Existing environment variables always win over ``.env`` values.
    """
    env_path = os.path.join(PROJECT_ROOT, ".env")
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(env_path)
        return
    except ImportError:
        pass

    if not os.path.isfile(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip("'").strip('"')
                if key and key not in os.environ:
                    os.environ[key] = value
    except OSError:
        pass


def _normalize_host(host: str) -> str:
    """Accept both ``127.0.0.1:11434`` and ``http://127.0.0.1:11434`` forms."""
    host = host.strip().rstrip("/")
    if host and not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of all runtime configuration."""

    groundx_api_key: str          # GROUNDX_API_KEY - required for API calls
    groundx_base_url: str         # GROUNDX_BASE_URL - set for on-prem deployments
    bucket_name: str              # GROUNDX_BUCKET_NAME - default ingest bucket
    ollama_host: str              # OLLAMA_HOST - Ollama HTTP endpoint
    ollama_model: str             # OLLAMA_MODEL - local model used for answers
    top_k: int                    # TOP_K - chunks placed into the LLM context
    ingest_poll_seconds: float    # INGEST_POLL_SECONDS - status poll interval
    ingest_timeout_seconds: float  # INGEST_TIMEOUT_SECONDS - max wait for ingest
    sample_xray_path: str         # bundled canned X-Ray output for the demo


def load_settings() -> Settings:
    """Read configuration from the environment (and ``.env`` if present)."""
    _load_dotenv()
    return Settings(
        groundx_api_key=os.getenv("GROUNDX_API_KEY", "").strip(),
        groundx_base_url=os.getenv("GROUNDX_BASE_URL", "").strip(),
        bucket_name=os.getenv("GROUNDX_BUCKET_NAME", "document-qa").strip(),
        ollama_host=_normalize_host(os.getenv("OLLAMA_HOST", "http://localhost:11434")),
        ollama_model=os.getenv("OLLAMA_MODEL", "phi3:mini").strip(),
        top_k=max(1, int(os.getenv("TOP_K", "4"))),
        ingest_poll_seconds=max(1.0, float(os.getenv("INGEST_POLL_SECONDS", "3"))),
        ingest_timeout_seconds=float(os.getenv("INGEST_TIMEOUT_SECONDS", "600")),
        sample_xray_path=os.path.join(PROJECT_ROOT, "sample_xray.json"),
    )


def require_api_key(settings: Settings) -> str:
    """Return the GroundX API key or fail with an actionable message."""
    if not settings.groundx_api_key:
        raise RuntimeError(
            "GROUNDX_API_KEY is not set. Copy .env.example to .env and paste "
            "your key from the GroundX dashboard (https://www.eyelevel.ai/), "
            "or export GROUNDX_API_KEY in your shell. The offline demo "
            "(python demo.py) works without a key."
        )
    return settings.groundx_api_key
