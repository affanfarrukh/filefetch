"""Zero-dependency local vector embeddings helper (stdlib array('f') + cosine similarity)."""

from __future__ import annotations

import math
from array import array
from typing import Any

from src.database import IndexDatabase

SEMANTIC_MIN_SIMILARITY = 0.35
EMBED_BATCH_SIZE = 24


def pack_normalized_vector(values: list[float]) -> tuple[int, bytes]:
    """L2-normalize a float vector and pack as little-endian float32 bytes."""
    norm = math.sqrt(sum(v * v for v in values))
    if norm > 0.0:
        inv = 1.0 / norm
        arr = array("f", (v * inv for v in values))
    else:
        arr = array("f", values)
    return len(arr), arr.tobytes()


def unpack_vector(blob: bytes) -> array:
    arr = array("f")
    arr.frombytes(blob)
    return arr


def dot_product(a: array, b: array) -> float:
    if len(a) != len(b):
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


def index_workspace_embeddings(
    db: IndexDatabase,
    workspace_id: int,
    ollama_client: Any,
    embed_model: str | None = None,
) -> int:
    """Compute and store embeddings for any unembedded passages in workspace_id.

    Returns the number of passages newly embedded. Silently returns 0 if no
    local embedding model is available.
    """
    if ollama_client is None:
        return 0

    detect_fn = getattr(ollama_client, "detect_embedding_model", None)
    embed_fn = getattr(ollama_client, "embed_texts", None)
    if embed_fn is None:
        return 0

    model = (embed_model or "").strip() or (detect_fn() if detect_fn else None)
    if not model:
        return 0

    missing = db.list_passages_missing_embeddings(workspace_id, model)
    if not missing:
        return 0

    embedded_count = 0
    for start in range(0, len(missing), EMBED_BATCH_SIZE):
        batch = missing[start : start + EMBED_BATCH_SIZE]
        texts = [
            f"File: {row['filename']} | {row['location']}\n{row['content'][:1600]}"
            for row in batch
        ]
        try:
            vectors = embed_fn(model, texts)
        except Exception:
            break
        if len(vectors) != len(batch):
            break

        to_store: list[tuple[int, int, int, bytes]] = []
        for row, vec in zip(batch, vectors):
            if not vec:
                continue
            dim, blob = pack_normalized_vector(vec)
            to_store.append((int(row["passage_id"]), int(row["file_id"]), dim, blob))

        db.upsert_passage_embeddings(workspace_id, model, to_store)
        embedded_count += len(to_store)

    return embedded_count


def semantic_search_passages(
    db: IndexDatabase,
    workspace_id: int,
    query: str,
    ollama_client: Any,
    *,
    embed_model: str | None = None,
    limit: int = 30,
    min_similarity: float = SEMANTIC_MIN_SIMILARITY,
) -> tuple[dict[int, float], str | None]:
    """Return ({passage_id: cosine_similarity}, used_model) strictly within workspace_id."""
    if ollama_client is None or not query.strip():
        return {}, None

    detect_fn = getattr(ollama_client, "detect_embedding_model", None)
    embed_fn = getattr(ollama_client, "embed_texts", None)
    if embed_fn is None:
        return {}, None

    model = (embed_model or "").strip() or (detect_fn() if detect_fn else None)
    if not model:
        return {}, None

    # Lazily embed any newly indexed passages if embeddings exist or can be generated
    stored = db.get_workspace_embeddings(workspace_id, model)
    if not stored:
        if db.get_passage_count(workspace_id) > 0:
            index_workspace_embeddings(db, workspace_id, ollama_client, embed_model=model)
            stored = db.get_workspace_embeddings(workspace_id, model)
    if not stored:
        return {}, None

    try:
        q_vecs = embed_fn(model, [query.strip()])
    except Exception:
        return {}, None
    if not q_vecs or not q_vecs[0]:
        return {}, None

    q_dim, q_blob = pack_normalized_vector(q_vecs[0])
    q_arr = unpack_vector(q_blob)

    scored: list[tuple[float, int]] = []
    for pid, dim, blob in stored:
        if dim != q_dim:
            continue
        sim = dot_product(q_arr, unpack_vector(blob))
        if sim >= min_similarity:
            scored.append((sim, pid))

    scored.sort(key=lambda pair: -pair[0])
    top_map = {pid: sim for sim, pid in scored[:limit]}
    return top_map, model
