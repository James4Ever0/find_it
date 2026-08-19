"""
wordllama_query_highlight_api.py — FastAPI server for word-level semantic highlighting.

Given a `query` and a `document`, the server:
  1. segments the document into words with jieba (English & Chinese, char offsets)
  2. builds n-grams (default n = 1, 2, 3) of those words
  3. scores each n-gram against the query with WordLlama embeddings
  4. picks the top-N non-overlapping, most-relevant n-grams
  5. returns the document as a sequence of normal / highlight chunks

Runs standalone:
    python wordllama_query_highlight_api.py --host 127.0.0.1 --port 8000

See WORD_LEVEL_SEMANTIC_HIGHLIGHT_API.md for request/response docs.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Callable, Literal, Optional, Union

import jieba
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pydantic import field_validator
from wordllama import WordLlama

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("wordllama_api")

# ---------------------------------------------------------------------------
# Tokenization / n-gram helpers (punctuation-aware, Chinese-aware)
# ---------------------------------------------------------------------------

# Keep letters, digits, underscores (and CJK, which \w matches in unicode mode);
# remove everything else (ASCII & Chinese punctuation).
_PUNCT_RE = re.compile(r"[^\w\s]|_")

# A jieba token is a "word" only if it is made entirely of word characters.
# This drops whitespace tokens (" ") and punctuation tokens (",", "，", "。", "！").
_WORD_RE = re.compile(r"^\w+$")


def strip_punct(text: str) -> str:
    """Remove punctuation while preserving word characters and spaces."""
    return _PUNCT_RE.sub("", text)


def tokenize_words(text: str) -> list[tuple[str, int, int]]:
    """
    Segment `text` into words with Unicode character offsets.

    Uses jieba.tokenize so every token carries its (start, end) into the original
    string. Punctuation and whitespace become separate jieba tokens and are
    filtered out here; they are still preserved in the document for rendering,
    because n-gram spans stretch from the first to the last word character.
    """
    return [
        (word, start, end)
        for word, start, end in jieba.tokenize(text)
        if _WORD_RE.match(word)
    ]


def overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    """True if the two half-open character spans [a_start, a_end) overlap."""
    return not (a_end <= b_start or b_end <= a_start)


# ---------------------------------------------------------------------------
# Model layer (self-contained — no external imports)
# ---------------------------------------------------------------------------

class WordLlamaModel:
    """
    Thin wrapper around a WordLlama embedding model.

    Loads the weights + tokenizer once and exposes similarity scoring.
    All weights come from a local cache dir (no downloads by default).

    Args:
        config: WordLlama config name, e.g. "l2_supercat".
        dim: embedding dimension (must be one of the model's available dims).
        binary: load the binarized weights variant if available.
        cache_dir: local directory holding `weights/` and `tokenizers/`
            subdirectories. Defaults to ~/.cache/wordllama.
        disable_download: fail instead of downloading missing files from HF.
    """

    def __init__(
        self,
        config: str = "l2_supercat",
        dim: int = 64,
        binary: bool = False,
        cache_dir: Optional[Union[str, object]] = None,
        disable_download: bool = True,
    ) -> None:
        self.config = config
        self.dim = dim
        self.binary = binary

        self._wl = WordLlama.load(
            config=config,
            cache_dir=cache_dir,
            binary=binary,
            dim=dim,
            disable_download=disable_download,
        )

    # -------------------------------------------------------------- scoring
    def score(self, query: str, text: str) -> float:
        """Cosine similarity between `query` and `text` (one-shot)."""
        return float(self._wl.similarity(query, text))

    def score_fn(self, query: str) -> Callable[[str], float]:
        """
        Return a reusable callable that scores any text against `query`.

        Builds the query embedding once, then each call is a cheap dot-product
        against a candidate text embedding — the fast path for scoring many
        n-grams against a single query.
        """
        key = self._wl.key(query)
        return lambda text: float(key(text))


# ---------------------------------------------------------------------------
# Highlight engine
# ---------------------------------------------------------------------------

class HighlightEngine:
    """
    Turns a (query, document) pair into ranked highlight spans and display chunks.

    Owns all n-gram / segmentation logic; the embedding model is injected so the
    two concerns stay decoupled.
    """

    def __init__(self, model: WordLlamaModel, n_gram_sizes: tuple[int, ...] = (1, 2, 3)):
        self.model = model
        self.n_gram_sizes = tuple(sorted(n_gram_sizes))

    def grams(self, document: str) -> list[dict]:
        """
        Build every n-gram (for n in n_gram_sizes) of the document's words.

        Each gram: {start, end, raw, clean} where
          start/end = char span in the original document (includes spaces and
                      punctuation between the words of the n-gram)
          raw   = exact document substring at [start, end)
          clean = raw with punctuation stripped, used for embedding / scoring
        """
        words = tokenize_words(document)
        grams: list[dict] = []
        for n in self.n_gram_sizes:
            for i in range(len(words) - n + 1):
                start = words[i][1]
                end = words[i + n - 1][2]
                raw = document[start:end]
                grams.append({"start": start, "end": end, "raw": raw, "clean": strip_punct(raw)})
        return grams

    def highlight(self, query: str, document: str, top_n: int, min_score: float = 0.0) -> list[dict]:
        """
        Return up to `top_n` non-overlapping highlight spans, ranked by relevance
        to `query`. Greedy selection: best-scoring gram wins, then the next best
        that does not overlap any already-chosen span.

        `min_score` filters grams *before* greedy selection, so a below-threshold
        gram can never win a slot (and cannot block a non-overlapping alternative).
        Grams are skipped, not dropped from the document — rendering them as plain
        normal text keeps the document perfectly reconstructible.
        """
        score_fn = self.model.score_fn(strip_punct(query))

        scored = [
            (score, g)
            for score, g in (
                (score_fn(g["clean"]), g) for g in self.grams(document)
            )
            if score >= min_score
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        picks: list[dict] = []
        for score, g in scored:
            if all(not overlaps(g["start"], g["end"], p["start"], p["end"]) for p in picks):
                picks.append(
                    {
                        "rank": len(picks) + 1,
                        "score": float(score),
                        "start": g["start"],
                        "end": g["end"],
                        "chunk": g["raw"],
                    }
                )
            if len(picks) == top_n:
                break
        return picks

    def to_chunks(self, document: str, picks: list[dict]) -> list[dict]:
        """
        Split the document into a positional sequence of display chunks:
          {"chunk": "...", "type": "normal",    "start": .., "end": ..}
          {"chunk": "...", "type": "highlight", "start": .., "end": .., "rank": .., "score": ..}

        Concatenating every chunk's "chunk" field reproduces `document` exactly.
        """
        chunks: list[dict] = []
        pos = 0
        for p in sorted(picks, key=lambda x: x["start"]):
            if p["start"] < pos:
                continue  # defensive: skip an overlapping span
            if p["start"] > pos:
                chunks.append(
                    {"chunk": document[pos : p["start"]], "type": "normal",
                     "start": pos, "end": p["start"]}
                )
            chunks.append(
                {"chunk": document[p["start"] : p["end"]], "type": "highlight",
                 "start": p["start"], "end": p["end"], "rank": p["rank"], "score": p["score"]}
            )
            pos = p["end"]
        if pos < len(document):
            chunks.append(
                {"chunk": document[pos:], "type": "normal",
                 "start": pos, "end": len(document)}
            )
        return chunks

    def rank_grams(self, query: str, document: str, limit: int) -> list[dict]:
        """Full relevance ranking of every n-gram, capped at `limit` rows."""
        if limit <= 0:
            return []
        score_fn = self.model.score_fn(strip_punct(query))
        scored = sorted(
            ((score_fn(g["clean"]), g) for g in self.grams(document)),
            key=lambda x: x[0],
            reverse=True,
        )
        return [
            {"rank": i + 1, "text": g["clean"], "score": float(score)}
            for i, (score, g) in enumerate(scored[:limit])
        ]


# ---------------------------------------------------------------------------
# API models
# ---------------------------------------------------------------------------

class HighlightRequest(BaseModel):
    query: str = Field(..., description="The semantic target to match against.")
    document: str = Field(..., description="The text to highlight.")
    top_n: int = Field(2, ge=1, le=10, description="Number of non-overlapping highlights.")
    min_score: float = Field(
        0.0, ge=0.0, le=1.0,
        description="Only highlight n-grams with similarity score >= this (0 = keep all).",
    )
    n_gram_sizes: list[int] = Field(
        default=[1, 2, 3],
        description="Which n-gram sizes to consider (e.g. [1,2,3]).",
    )
    max_rankings: int = Field(
        20, ge=0, le=1000,
        description="How many ranked n-grams to include in the response (0 = none).",
    )

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v: str) -> str:
        if not strip_punct(v).strip():
            raise ValueError("query must contain at least one word character")
        return v

    @field_validator("n_gram_sizes")
    @classmethod
    def valid_gram_sizes(cls, v: list[int]) -> list[int]:
        if not v or any(n < 1 or n > 8 for n in v):
            raise ValueError("n_gram_sizes must be non-empty and each 1..8")
        return v


class Highlight(BaseModel):
    rank: int
    chunk: str
    start: int
    end: int
    score: float


class Chunk(BaseModel):
    chunk: str
    type: Literal["normal", "highlight"]
    start: int
    end: int
    rank: Optional[int] = None
    score: Optional[float] = None


class Ranking(BaseModel):
    rank: int
    text: str
    score: float


class HighlightResponse(BaseModel):
    query: str
    document: str
    top_n: int
    highlights: list[Highlight]
    chunks: list[Chunk]
    rankings: list[Ranking]


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

def build_app(model: WordLlamaModel, n_gram_sizes: tuple[int, ...]) -> FastAPI:
    engine = HighlightEngine(model=model, n_gram_sizes=n_gram_sizes)

    app = FastAPI(
        title="WordLlama Semantic Highlight API",
        description=(
            "Segment a document into words, score n-grams against a query, and "
            "return the document as normal/highlight chunks. Fully local, no downloads."
        ),
        version="0.1.0",
    )

    @app.get("/")
    def root() -> dict:
        return {
            "name": "WordLlama Semantic Highlight API",
            "endpoints": {"/health": "GET", "/highlight": "POST"},
            "model": {"config": model.config, "dim": model.dim, "binary": model.binary},
            "n_gram_sizes": list(engine.n_gram_sizes),
        }

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": model.config, "dim": model.dim}

    @app.post("/highlight", response_model=HighlightResponse)
    def highlight(req: HighlightRequest) -> HighlightResponse:
        picks = engine.highlight(req.query, req.document, req.top_n, min_score=req.min_score)
        chunks = engine.to_chunks(req.document, picks)
        rankings = engine.rank_grams(req.query, req.document, req.max_rankings)

        # Rebuild the document from chunks as a sanity check.
        rebuilt = "".join(c["chunk"] for c in chunks)
        if rebuilt != req.document:
            logger.warning("chunk reconstruction mismatch (document len=%d rebuilt=%d)",
                           len(req.document), len(rebuilt))
            raise HTTPException(status_code=500, detail="internal chunking error")

        return HighlightResponse(
            query=req.query,
            document=req.document,
            top_n=req.top_n,
            highlights=picks,
            chunks=chunks,
            rankings=rankings,
        )

    return app


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="WordLlama semantic highlight API server (local, no downloads)."
    )
    p.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="bind port (default 8000)")
    p.add_argument("--config", default="l2_supercat", help="WordLlama config name")
    p.add_argument("--dim", type=int, default=64, help="embedding dimension (default 64)")
    p.add_argument("--binary", action="store_true", help="load binarized weights")
    p.add_argument(
        "--cache-dir",
        default=str(Path(__file__).resolve().parent / "models"),
        help="local dir with weights/ and tokenizers/ subdirs (default ./models)",
    )
    p.add_argument(
        "--n-grams",
        type=lambda s: tuple(int(x) for x in s.split(",")),
        default=(1, 2, 3),
        help="comma-separated n-gram sizes to consider (default 1,2,3)",
    )
    p.add_argument("--reload", action="store_true", help="uvicorn auto-reload (dev)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    import uvicorn

    args = parse_args(argv)
    logger.info("Loading WordLlama model config=%s dim=%d binary=%s from %s",
                args.config, args.dim, args.binary, args.cache_dir)
    model = WordLlamaModel(
        config=args.config,
        dim=args.dim,
        binary=args.binary,
        cache_dir=args.cache_dir,
        disable_download=True,
    )
    app = build_app(model=model, n_gram_sizes=args.n_grams)
    logger.info("Starting server on %s:%s", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
