"""
Retrieval-augmented generation (RAG) for the voice bot.

Purpose: ground the LLM's replies in the bank's actual product/policy text
instead of letting it improvise numbers, fees, and eligibility rules from
its own training data. Every user turn's transcript is embedded and matched
against a local knowledge base; the best-matching chunks are injected into
the LLM's system prompt as reference material.

Design constraints (deliberate, given how this project runs):
  - No vector DB service, no Docker, no extra native deps (FAISS/etc) — this
    is a single-process app that a bank engineer runs with `python main.py`
    on Windows per the README, so the retrieval store is just a flat numpy
    array of embeddings, persisted to a local JSON+NPY cache next to the KB
    files. If you already run Qdrant elsewhere (e.g. NexSales OS), you can
    swap the store in `_load_or_build_index` / `retrieve` for a Qdrant
    client without touching main.py's call sites.
  - Embeddings go through OpenAI (same provider/account as the LLM already
    in use here) rather than adding a second API key to manage.
  - The index is rebuilt ONLY when the knowledge base files actually change
    (tracked via a content hash), so restarting the server on an unchanged
    KB costs zero embedding calls.
"""

import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

logger = logging.getLogger("voicebot.rag")

BASE_DIR = Path(__file__).resolve().parent
KB_DIR = BASE_DIR / "knowledge_base"
CACHE_DIR = BASE_DIR / "kb_cache"
CACHE_META_PATH = CACHE_DIR / "index_meta.json"
CACHE_EMB_PATH = CACHE_DIR / "index_embeddings.npy"

EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small")
RAG_ENABLED = os.getenv("RAG_ENABLED", "True").strip().lower() not in ("false", "0", "no")
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))
# Cosine similarity floor below which a chunk is considered irrelevant —
# keeps the bot from stuffing unrelated KB text into context (and from
# "grounding" small talk like "hello" in random bank policy paragraphs).
RAG_MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.28"))

CHUNK_SIZE = 900       # characters per chunk, not tokens — good enough for short KB docs
CHUNK_OVERLAP = 150    # keeps a sentence that straddles a chunk boundary readable in both

_embed_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# In-memory index, populated once by init_rag() at startup.
_chunks: list[dict] = []          # [{"text": str, "source": str}, ...]
_embeddings: np.ndarray | None = None  # shape (n_chunks, embedding_dim), L2-normalized


class RagError(Exception):
    """Raised for RAG-specific failures (embedding call failed, etc.).
    Callers should treat this the same as "no context available" — RAG is
    an enhancement, never something that should break a live call."""


# ── Loading + chunking ───────────────────────────────────────────────────────

def _read_kb_files() -> list[tuple[str, str]]:
    """Returns [(filename, full_text), ...] for every .md/.txt file in
    knowledge_base/, sorted for deterministic ordering/hashing."""
    if not KB_DIR.exists():
        return []
    paths = sorted(
        p for p in KB_DIR.iterdir()
        if p.suffix.lower() in (".md", ".txt")
        and p.is_file()
        and p.name.lower() != "readme.md"  # docs about the KB folder, not bank content
    )
    return [(p.name, p.read_text(encoding="utf-8")) for p in paths]


def _chunk_text(text: str, source: str) -> list[dict]:
    """Paragraph-aware chunking: split on blank lines first (so headings
    stay with their section where possible), then hard-wrap any paragraph
    still longer than CHUNK_SIZE with overlap."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[dict] = []
    buf = ""

    def flush():
        nonlocal buf
        if buf.strip():
            chunks.append({"text": buf.strip(), "source": source})
        buf = ""

    for para in paragraphs:
        if len(para) > CHUNK_SIZE:
            flush()
            start = 0
            while start < len(para):
                end = start + CHUNK_SIZE
                chunks.append({"text": para[start:end].strip(), "source": source})
                start = end - CHUNK_OVERLAP
            continue
        if len(buf) + len(para) + 2 > CHUNK_SIZE:
            flush()
        buf = f"{buf}\n\n{para}" if buf else para
    flush()
    return chunks


def _content_hash(files: list[tuple[str, str]]) -> str:
    h = hashlib.sha256()
    h.update(EMBEDDING_MODEL.encode())
    for name, text in files:
        h.update(name.encode())
        h.update(text.encode("utf-8"))
    return h.hexdigest()


# ── Embedding ────────────────────────────────────────────────────────────────

async def _embed_batch(texts: list[str]) -> np.ndarray:
    """Embeds a list of strings in batches (OpenAI accepts many inputs per
    call). Returns an L2-normalized (n, dim) array so cosine similarity
    reduces to a plain dot product at query time."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    vectors: list[list[float]] = []
    batch_size = 96  # comfortably under OpenAI's per-request input limits
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        try:
            resp = await _embed_client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        except Exception as e:
            raise RagError(f"embedding call failed: {e}") from e
        vectors.extend(item.embedding for item in resp.data)

    arr = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


# ── Index build / load / cache ──────────────────────────────────────────────

async def init_rag() -> None:
    """Loads the KB index into memory, rebuilding (re-embedding) only if the
    knowledge base content changed since the last cached build. Safe to call
    even if RAG_ENABLED is False or the knowledge_base/ dir is empty/missing
    — the bot just runs without KB context in that case."""
    global _chunks, _embeddings

    if not RAG_ENABLED:
        logger.info("[RAG][INIT] disabled via RAG_ENABLED=False")
        return

    files = _read_kb_files()
    if not files:
        logger.warning(
            "[RAG][INIT] no .md/.txt files found in %s — RAG will return no "
            "context until documents are added (see knowledge_base/README.md)",
            KB_DIR,
        )
        _chunks, _embeddings = [], None
        return

    current_hash = _content_hash(files)
    CACHE_DIR.mkdir(exist_ok=True)

    if CACHE_META_PATH.exists() and CACHE_EMB_PATH.exists():
        try:
            meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            meta = {}
        if meta.get("hash") == current_hash:
            _chunks = meta.get("chunks", [])
            _embeddings = np.load(CACHE_EMB_PATH)
            logger.info(
                "[RAG][INIT] loaded cached index: %d chunks from %d file(s) (unchanged)",
                len(_chunks), len(files),
            )
            return

    # KB changed (or no cache yet) — chunk everything and re-embed.
    new_chunks: list[dict] = []
    for name, text in files:
        new_chunks.extend(_chunk_text(text, name))

    if not new_chunks:
        logger.warning("[RAG][INIT] KB files present but produced zero chunks")
        _chunks, _embeddings = [], None
        return

    try:
        new_embeddings = await _embed_batch([c["text"] for c in new_chunks])
    except RagError as e:
        logger.error(
            "[RAG][INIT] failed to build index (%s) — falling back to any "
            "existing cache, or no RAG context if there isn't one", e,
        )
        if CACHE_META_PATH.exists() and CACHE_EMB_PATH.exists():
            try:
                meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
                _chunks = meta.get("chunks", [])
                _embeddings = np.load(CACHE_EMB_PATH)
                return
            except Exception:
                pass
        _chunks, _embeddings = [], None
        return

    _chunks, _embeddings = new_chunks, new_embeddings
    np.save(CACHE_EMB_PATH, new_embeddings)
    CACHE_META_PATH.write_text(
        json.dumps({"hash": current_hash, "chunks": new_chunks}, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(
        "[RAG][INIT] built new index: %d chunks from %d file(s), model=%s",
        len(new_chunks), len(files), EMBEDDING_MODEL,
    )


# ── Retrieval ────────────────────────────────────────────────────────────────

async def retrieve_context(query: str, k: int | None = None) -> list[dict]:
    """Returns up to k chunks [{"text", "source", "score"}, ...] relevant to
    query, best first, filtered by RAG_MIN_SCORE. Returns [] on any failure
    or when there's no index yet — callers should treat that as "no KB
    context this turn" and proceed with the normal reply, never block the
    call on this."""
    if not RAG_ENABLED or _embeddings is None or len(_chunks) == 0:
        return []
    if not query or not query.strip():
        return []

    k = k or RAG_TOP_K
    try:
        q_vec = (await _embed_batch([query]))[0]
    except RagError as e:
        logger.error("[RAG][QUERY] query embedding failed, skipping context this turn: %s", e)
        return []

    scores = _embeddings @ q_vec  # cosine similarity, both sides are L2-normalized
    top_idx = np.argsort(-scores)[:k]

    results = []
    for i in top_idx:
        score = float(scores[i])
        if score < RAG_MIN_SCORE:
            continue
        chunk = _chunks[int(i)]
        results.append({"text": chunk["text"], "source": chunk["source"], "score": score})
    return results


def format_context_block(chunks: list[dict]) -> str:
    """Renders retrieved chunks into a block to append to the system prompt.
    Kept short/plain since it's injected right before a low-max_tokens,
    spoken-reply LLM call — no markdown headers or bullet decoration that
    would just burn tokens the model has to also not read aloud."""
    if not chunks:
        return ""
    lines = ["Reference information (use this to answer if relevant; do not read it verbatim, do not mention it's from a document, and do not state facts about products/rates/fees that aren't supported by it):"]
    for c in chunks:
        lines.append(f"- {c['text']}")
    return "\n".join(lines)
