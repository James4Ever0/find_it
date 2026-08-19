"""Embedding + semantic-search helpers for Find it.

This module wires together one external service:

  - Ollama ``POST /api/embed`` — text embeddings for frame descriptions and
    audio transcription segments.

ChromaDB stores the vector types in separate collections because each
model may emit a different dimension.
"""

from __future__ import annotations

import logging
import math
import random
from typing import Any

import requests

from ai_clients import Config, get_ai_config

log = logging.getLogger("video_upload")

try:
    import chromadb
except ImportError:  # pragma: no cover
    chromadb = None


# Dimension used for deterministic mock embeddings (Ollama default is 1024).
EMBEDDING_DIM = 1024


# --------------------------------------------------------------------------- #
# Ollama text embed client
# --------------------------------------------------------------------------- #


def ollama_embed_text(texts: list[str], config: Config | None = None) -> list[list[float]]:
    """Return one embedding vector for every input string via Ollama /api/embed."""
    cfg = config or get_ai_config()
    if cfg.mock_mode:
        return [_mock_embed(t) for t in texts]

    url = cfg.ollama_api_url
    if not url:
        raise RuntimeError("OLLAMA_API_URL is not configured")

    model = cfg.ollama_embed_model or "qwen3-embedding:0.6b"
    payload_texts = [t if t.strip() else " " for t in texts]

    resp = requests.post(
        f"{url}/api/embed",
        json={"model": model, "input": payload_texts},
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    embeddings = data.get("embeddings")
    if embeddings is None:
        single = data.get("embedding")
        if single is not None:
            embeddings = [single]
        else:
            raise RuntimeError(f"unexpected Ollama embed response: {list(data.keys())}")
    return embeddings


def embed_text(text: str, config: Config | None = None) -> list[float]:
    """Return a single text embedding via Ollama."""
    return ollama_embed_text([text], config=config)[0]


# --------------------------------------------------------------------------- #
# ChromaDB helpers
# --------------------------------------------------------------------------- #

_CHROMA_COLLECTIONS: dict[str, Any] = {}


def _get_collection(name: str, config: Config | None = None):
    """Return a named ChromaDB collection, creating it on first use."""
    global _CHROMA_COLLECTIONS
    if name in _CHROMA_COLLECTIONS:
        return _CHROMA_COLLECTIONS[name]
    cfg = config or get_ai_config()
    if chromadb is None:
        raise RuntimeError("chromadb is not installed")
    client = chromadb.PersistentClient(path=cfg.chroma_persist_dir)
    coll = client.get_or_create_collection(
        name,
        metadata={"hnsw:space": "cosine"},
    )
    _CHROMA_COLLECTIONS[name] = coll
    return coll


def get_chroma_collection(config: Config | None = None):
    """The Ollama text-embedding collection."""
    return _get_collection("text_embeddings", config=config)


def reset_chroma_collection(config: Config | None = None) -> None:
    """Force the next call to create fresh collection handles (useful in tests)."""
    global _CHROMA_COLLECTIONS
    _CHROMA_COLLECTIONS = {}


def delete_video_embeddings(video_id: str, config: Config | None = None) -> None:
    """Remove every embedding tied to a video from the text collection."""
    try:
        coll = get_chroma_collection(config)
        coll.delete(where={"video_id": video_id})
    except Exception as exc:
        log.warning("[chroma] failed to delete embeddings for %s: %s", video_id, exc)


# --------------------------------------------------------------------------- #
# Add embeddings
# --------------------------------------------------------------------------- #


def add_text_embeddings_batch(
    video_id: str,
    items: list[dict[str, Any]],
    embeddings: list[list[float]],
    config: Config | None = None,
) -> None:
    """Store embeddings for frame descriptions or audio STT segments."""
    if len(items) != len(embeddings):
        raise ValueError("items and embeddings must have the same length")
    if not items:
        return
    ids = []
    metas = []
    for it in items:
        src = it["source"]
        row_id = it["row_id"]
        line_id = it.get("line_id")
        if line_id is not None:
            ids.append(f"{video_id}_{src}_{row_id}_{line_id}")
        else:
            ids.append(f"{video_id}_{src}_{row_id}")
        metas.append(
            {
                "video_id": video_id,
                "source": src,
                "row_id": int(row_id),
                "timestamp": float(it["timestamp"]),
                "end_timestamp": float(it.get("end_timestamp") or it["timestamp"]),
                "text": str(it["text"])[:2000],
            }
        )
    coll = get_chroma_collection(config)
    coll.add(ids=ids, embeddings=embeddings, metadatas=metas)


# --------------------------------------------------------------------------- #
# Search embeddings
# --------------------------------------------------------------------------- #


def search_embeddings(
    query_embedding: list[float],
    source: str | None = None,
    limit: int = 20,
    config: Config | None = None,
) -> list[dict[str, Any]]:
    """Query the Ollama text-embedding collection and return cosine-similarity hits."""
    coll = get_chroma_collection(config)
    where = None
    if source == "frame":
        where = {"source": "frame_text"}
    elif source == "audio":
        where = {"source": "audio_text"}

    results = coll.query(
        query_embeddings=[query_embedding],
        n_results=limit,
        where=where,
        include=["metadatas", "distances"],
    )
    return _hits_from_results(results)


def _hits_from_results(results: dict[str, Any]) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    metas = results.get("metadatas") or [[]]
    distances = results.get("distances") or [[]]
    for meta, dist in zip(metas[0], distances[0]):
        similarity = 1.0 - float(dist or 0.0)
        hits.append({"metadata": meta, "similarity": similarity})
    return hits


# --------------------------------------------------------------------------- #
# Mock helpers
# --------------------------------------------------------------------------- #


def _mock_embed(seed: Any) -> list[float]:
    rng = random.Random(seed)
    vec = [rng.uniform(-1.0, 1.0) for _ in range(EMBEDDING_DIM)]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]
