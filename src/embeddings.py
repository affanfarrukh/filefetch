"""Scalable local vector embeddings (NumPy memory-mapped float16 store + SQLite fallback)."""

from __future__ import annotations

import math
import threading
from array import array
from typing import Any, Callable

from src.config import FULL_EMBEDDING_PASSAGE_LIMIT
from src.database import IndexDatabase
from src.vector_store import MMapVectorStore

SEMANTIC_MIN_SIMILARITY = 0.35
EMBED_BATCH_SIZE = 32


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


def get_vector_store_stats(
    db: IndexDatabase, workspace_id: int, model_name: str | None
) -> dict[str, Any]:
    """Return vector index coverage and disk size for workspace_id and model_name."""
    total_passages = db.get_passage_count(workspace_id)
    if not model_name:
        return {
            "model_name": None,
            "total_passages": total_passages,
            "embedded_passages": 0,
            "missing_passages": total_passages,
            "coverage_percent": 0.0,
            "ready": False,
            "backend": "none",
            "disk_mb": 0.0,
            "dim": 0,
        }

    embedded = db.get_embedding_count(workspace_id, model_name)
    store = MMapVectorStore(db.db_path, workspace_id, model_name)
    stats = store.get_stats()
    pct = round((min(embedded, total_passages) / total_passages) * 100.0, 1) if total_passages > 0 else 0.0
    return {
        "model_name": model_name,
        "total_passages": total_passages,
        "embedded_passages": embedded,
        "missing_passages": max(0, total_passages - embedded),
        "coverage_percent": pct,
        "ready": bool(stats["ready"] or embedded > 0),
        "backend": stats["backend"] if stats["ready"] else ("sqlite_blob" if embedded > 0 else "none"),
        "disk_mb": stats["disk_mb"],
        "dim": stats["dim"],
    }


def index_workspace_embeddings(
    db: IndexDatabase,
    workspace_id: int,
    ollama_client: Any,
    embed_model: str | None = None,
    *,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> int:
    """Compute and store embeddings for unembedded passages in workspace_id (resumable).

    Writes compact float16 vectors to the memory-mapped MMapVectorStore (20 GB scale,
    bounded RAM) and tracks embedded passage IDs in SQLite so pausing/cancelling resumes
    seamlessly from the remaining unembedded passages.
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
    total_missing = len(missing)
    if total_missing == 0:
        # Ensure memmap store exists if legacy SQLite BLOBs were already present
        store = MMapVectorStore(db.db_path, workspace_id, model)
        if not store.get_stats()["ready"]:
            existing_rows = db.get_workspace_embeddings(workspace_id, model)
            if existing_rows:
                store.rebuild_from_sqlite_rows(existing_rows)
        if on_progress is not None:
            on_progress(
                {
                    "workspace_id": workspace_id,
                    "phase": "done",
                    "embedded": 0,
                    "total_missing": 0,
                    "percent": 100.0,
                    "detail": "All passages are already embedded.",
                    "cancelled": False,
                }
            )
        return 0

    total_passages = db.get_passage_count(workspace_id)
    keep_sqlite_blobs = total_passages <= FULL_EMBEDDING_PASSAGE_LIMIT
    store = MMapVectorStore(db.db_path, workspace_id, model)

    embedded_count = 0
    for start in range(0, total_missing, EMBED_BATCH_SIZE):
        if cancel_event is not None and cancel_event.is_set():
            if on_progress is not None:
                on_progress(
                    {
                        "workspace_id": workspace_id,
                        "phase": "cancelled",
                        "embedded": embedded_count,
                        "total_missing": total_missing,
                        "percent": round((embedded_count / total_missing) * 100.0, 1),
                        "detail": f"Paused vector indexing ({embedded_count:,} / {total_missing:,} saved).",
                        "cancelled": True,
                    }
                )
            break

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

        to_store_sqlite: list[tuple[int, int, int, bytes]] = []
        to_store_mmap: list[tuple[int, list[float]]] = []
        for row, vec in zip(batch, vectors):
            if not vec:
                continue
            pid = int(row["passage_id"])
            fid = int(row["file_id"])
            if keep_sqlite_blobs:
                dim, blob = pack_normalized_vector(vec)
            else:
                # For huge 20 GB workspaces, keep full float16 matrix in MMapVectorStore
                # and store only a 0-byte tracking marker in SQLite to avoid bloating index.db!
                dim, blob = len(vec), b""
            to_store_sqlite.append((pid, fid, dim, blob))
            to_store_mmap.append((pid, vec))

        if to_store_sqlite:
            db.upsert_passage_embeddings(workspace_id, model, to_store_sqlite)
            embedded_count += len(to_store_sqlite)
        if to_store_mmap:
            store.append_vectors(to_store_mmap)

        if on_progress is not None:
            last_fname = batch[-1].get("filename", "")
            pct = round((embedded_count / total_missing) * 100.0, 1)
            on_progress(
                {
                    "workspace_id": workspace_id,
                    "phase": "running",
                    "embedded": embedded_count,
                    "total_missing": total_missing,
                    "percent": min(100.0, pct),
                    "detail": f"Embedding {embedded_count:,} / {total_missing:,} passages ({last_fname})...",
                    "cancelled": False,
                }
            )

    if on_progress is not None and not (cancel_event is not None and cancel_event.is_set()):
        on_progress(
            {
                "workspace_id": workspace_id,
                "phase": "done",
                "embedded": embedded_count,
                "total_missing": total_missing,
                "percent": 100.0,
                "detail": f"Vector index ready ({embedded_count:,} new passage(s) embedded via {model}).",
                "cancelled": False,
            }
        )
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
    allowed_passage_ids: set[int] | None = None,
) -> tuple[dict[int, float], str | None]:
    """Return ({passage_id: cosine_similarity}, used_model) strictly within workspace_id.

    Uses the memory-mapped float16 MMapVectorStore whenever available (20 GB scale,
    O(ms) SIMD BLAS), with seamless fallback to SQLite BLOBs for legacy indexes.
    """
    if ollama_client is None or not query.strip():
        return {}, None

    detect_fn = getattr(ollama_client, "detect_embedding_model", None)
    embed_fn = getattr(ollama_client, "embed_texts", None)
    if embed_fn is None:
        return {}, None

    model = (embed_model or "").strip() or (detect_fn() if detect_fn else None)
    if not model:
        return {}, None

    store = MMapVectorStore(db.db_path, workspace_id, model)
    store_ready = store.get_stats()["ready"]

    # Upgrade legacy SQLite BLOB embeddings to MMapVectorStore automatically if needed
    if not store_ready:
        emb_count = db.get_embedding_count(workspace_id, model)
        if emb_count > 0:
            legacy_rows = [
                row for row in db.get_workspace_embeddings(workspace_id, model) if row[2]
            ]
            if legacy_rows:
                store.rebuild_from_sqlite_rows(legacy_rows)
                store_ready = store.get_stats()["ready"]
        else:
            # Lazily embed tiny workspaces (<= 200 passages) on first semantic query
            p_count = db.get_passage_count(workspace_id)
            if 0 < p_count <= 200:
                index_workspace_embeddings(db, workspace_id, ollama_client, embed_model=model)
                store_ready = store.get_stats()["ready"]

    if not store_ready:
        # Final fallback if store still not ready (e.g., read-only directory)
        stored = [r for r in db.get_workspace_embeddings(workspace_id, model) if r[2]]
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
            if allowed_passage_ids is not None and pid not in allowed_passage_ids:
                continue
            if dim != q_dim:
                continue
            sim = dot_product(q_arr, unpack_vector(blob))
            if sim >= min_similarity:
                scored.append((sim, pid))
        scored.sort(key=lambda pair: -pair[0])
        return {pid: sim for sim, pid in scored[:limit]}, model

    try:
        q_vecs = embed_fn(model, [query.strip()])
    except Exception:
        return {}, None
    if not q_vecs or not q_vecs[0]:
        return {}, None

    top_map = store.search(
        q_vecs[0],
        limit=limit,
        min_similarity=min_similarity,
        allowed_passage_ids=allowed_passage_ids,
    )
    return top_map, model


def rerank_candidates_semantically(
    query: str,
    candidates: list[dict[str, Any]],
    ollama_client: Any,
    *,
    embed_model: str | None = None,
    min_similarity: float = SEMANTIC_MIN_SIMILARITY,
) -> tuple[dict[int, float], str | None]:
    """Two-stage semantic reranking for unembedded large workspaces.

    Embeds only the query + top FTS5 candidate passages in a single fast local batch
    call (~0.3-0.5s), requiring zero upfront corpus embedding time or vector RAM.
    """
    if ollama_client is None or not query.strip() or not candidates:
        return {}, None

    detect_fn = getattr(ollama_client, "detect_embedding_model", None)
    embed_fn = getattr(ollama_client, "embed_texts", None)
    if embed_fn is None:
        return {}, None

    model = (embed_model or "").strip() or (detect_fn() if detect_fn else None)
    if not model:
        return {}, None

    texts = [query.strip()] + [
        f"File: {c['filename']} | {c['location']}\n{c['content'][:700]}"
        for c in candidates
    ]
    try:
        vectors = embed_fn(model, texts)
    except Exception:
        return {}, None

    if len(vectors) != len(texts) or not vectors[0]:
        return {}, None

    q_dim, q_blob = pack_normalized_vector(vectors[0])
    q_arr = unpack_vector(q_blob)

    scores: dict[int, float] = {}
    for cand, vec in zip(candidates, vectors[1:]):
        if not vec:
            continue
        c_dim, c_blob = pack_normalized_vector(vec)
        if c_dim != q_dim:
            continue
        sim = dot_product(q_arr, unpack_vector(c_blob))
        if sim >= min_similarity:
            scores[int(cand["passage_id"])] = sim

    return scores, model
