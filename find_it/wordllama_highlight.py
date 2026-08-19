"""Client for the offline WordLlama semantic-highlighter service.

The service lives in the sibling directory
``word_level_semantic_highlight/`` (see its ``WORD_LEVEL_SEMANTIC_HIGHLIGHT_API.md``).
It is fully optional: if it is down, unreachable, or slow, callers still get
their data — every document simply maps to ``None`` (no highlight chunks).

The service's ``POST /highlight`` returns the document split into ``normal`` /
``highlight`` chunks, with the guarantee that concatenating every ``chunk``
reproduces the document exactly. We keep that raw ``chunks`` array untouched so
the frontend can walk it and wrap ``type == "highlight"`` spans in its own
markup.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests

from ai_clients import Config, get_ai_config

log = logging.getLogger("video_upload")

# Truncate each document so a single page of highlights stays a small payload.
_MAX_DOC_CHARS = 2000


def _highlight_one(
    url: str,
    query: str,
    document: str,
    top_n: int,
    timeout: float,
    min_score: float,
) -> list[dict[str, Any]] | None:
    """Highlight one document against the query; return the ``chunks`` array
    or ``None`` on any failure (connection error, non-200, bad JSON)."""
    if not document.strip():
        return None
    try:
        resp = requests.post(
            f"{url}/highlight",
            json={
                "query": query,
                "document": document,
                "top_n": top_n,
                "min_score": min_score,
            },
            timeout=timeout,
        )
        if resp.status_code != 200:
            log.warning(
                "wordllama highlight: service returned %s for %r chars", resp.status_code, len(document)
            )
            return None
        return resp.json().get("chunks")
    except requests.RequestException as exc:  # includes Timeout
        log.debug("wordllama highlight unavailable: %s", exc)
        return None
    except ValueError as exc:  # bad JSON
        log.warning("wordllama highlight: bad response JSON: %s", exc)
        return None


def highlight_texts(
    query: str,
    texts: list[str],
    config: Config | None = None,
    top_n: int | None = None,
    min_score: float | None = None,
    max_workers: int = 8,
) -> list[list[dict[str, Any]] | None]:
    """Highlight every document in ``texts`` against ``query``.

    Returns a list aligned with ``texts``: each entry is the service ``chunks``
    array (or ``None`` if the service is unavailable). Never raises — the
    highlight service is best-effort decoration, not a search dependency.

    ``min_score`` is forwarded to the service's ``POST /highlight``; sub-threshold
    n-grams are not marked as highlights (they stay ``type="normal"``).
    """
    cfg = config or get_ai_config()
    url = (cfg.wordllama_highlight_url or "").rstrip("/")
    if not url:
        return [None] * len(texts)

    n = int(top_n if top_n is not None else cfg.wordllama_highlight_top_n)
    n = max(1, min(10, n))
    timeout = float(cfg.wordllama_highlight_timeout)
    ms = float(min_score if min_score is not None else cfg.wordllama_highlight_min_score)
    ms = max(0.0, min(1.0, ms))

    docs = [t[: _MAX_DOC_CHARS] for t in texts]
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = [
            pool.submit(_highlight_one, url, query, doc, n, timeout, ms) for doc in docs
        ]
        return [f.result() for f in futures]
