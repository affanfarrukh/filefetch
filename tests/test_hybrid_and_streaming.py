"""Tests for hybrid FTS5 + local embeddings search, SSE streaming Q&A, and desktop helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from fastapi.testclient import TestClient

from api.server import create_app
from src.database import IndexDatabase
from src.indexer import refresh_workspace
from src.ollama_client import OllamaStatus
from src.search import search_passages
from src.windows_utils import list_subfolders, list_windows_drives, normalize_folder_input


class FakeHybridOllamaClient:
    """Deterministic fake Ollama client supporting embeddings + token-by-token streaming."""

    def __init__(self, *, answer_tokens: list[str] | None = None, available: bool = True) -> None:
        self._available = available
        self._tokens = answer_tokens if answer_tokens is not None else ["The ", "app ", "is ", "CelebrateX ", "[S1]."]

    def is_available(self) -> bool:
        return self._available

    def list_models(self) -> list[str]:
        return ["phi3:mini", "nomic-embed-text"] if self._available else []

    def check_status(self) -> OllamaStatus:
        return OllamaStatus(
            available=self._available,
            models=self.list_models(),
            model_details=[
                {"name": "nomic-embed-text", "size_gb": 0.27, "parameter_size": "137M", "family": "nomic-bert"},
                {"name": "phi3:mini", "size_gb": 2.03, "parameter_size": "3.8B", "family": "phi3"},
            ] if self._available else [],
        )

    def detect_embedding_model(self) -> str | None:
        return "nomic-embed-text" if self._available else None

    def embed_texts(self, model: str, texts: list[str]) -> list[list[float]]:
        """Map semantic concepts into 3D vectors so synonym queries match without shared keywords."""
        vecs: list[list[float]] = []
        for txt in texts:
            low = txt.lower()
            # Concept 0: app identity ("celebratex", "name of the application", "product title")
            c0 = 1.0 if any(k in low for k in ("celebratex", "product title", "name of the application")) else 0.05
            # Concept 1: architecture ("next.js", "layers", "database")
            c1 = 1.0 if any(k in low for k in ("next.js", "layers", "database")) else 0.05
            # Concept 2: handover schedule ("handover", "15 june", "cutover")
            c2 = 1.0 if any(k in low for k in ("handover", "15 june", "cutover")) else 0.05
            vecs.append([c0, c1, c2])
        return vecs

    def generate(self, model: str, system_prompt: str, user_prompt: str) -> str:
        return "".join(self._tokens)

    def generate_stream(self, model: str, system_prompt: str, user_prompt: str) -> Iterator[str]:
        for tok in self._tokens:
            yield tok


def test_hybrid_search_retrieves_semantic_match_without_shared_keywords(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    docs = tmp_path / "hybrid_docs"
    docs.mkdir()
    # Notice: neither "name" nor "application" appears in brand.txt!
    (docs / "brand.txt").write_text("CelebrateX connects event planners with caterers.\n", encoding="utf-8")
    (docs / "tech.txt").write_text("Built with Next.js layers and PostgreSQL database.\n", encoding="utf-8")
    (docs / "spec.txt").write_text("Exact identifier DOC-104 is finalized.\n", encoding="utf-8")

    fake_ollama = FakeHybridOllamaClient()
    ws = temp_db.create_workspace("HybridWS", str(docs))
    refresh_workspace(temp_db, ws.id, ollama_client=fake_ollama)

    assert temp_db.get_embedding_count(ws.id, "nomic-embed-text") == 3

    # Query shares ZERO literal keywords with brand.txt, yet hybrid embeddings rank brand.txt #1!
    hits = search_passages(
        temp_db,
        ws.id,
        "What is the name of the application?",
        ollama_client=fake_ollama,
    )
    assert hits
    assert hits[0].filename == "brand.txt"
    assert "CelebrateX" in hits[0].content

    # Exact identifier search still strictly ranks spec.txt #1
    id_hits = search_passages(temp_db, ws.id, "DOC-104", ollama_client=fake_ollama)
    assert id_hits
    assert id_hits[0].filename == "spec.txt"

    # Deleting brand.txt and refreshing removes its stale embeddings too
    (docs / "brand.txt").unlink()
    refresh_workspace(temp_db, ws.id, ollama_client=fake_ollama)
    assert temp_db.get_embedding_count(ws.id, "nomic-embed-text") == 2


def test_sse_streaming_query_emits_sources_tokens_and_verified_final(tmp_path: Path) -> None:
    docs = tmp_path / "stream_docs"
    docs.mkdir()
    (docs / "brand.txt").write_text("CelebrateX is an event planning platform.\n", encoding="utf-8")

    fake_ollama = FakeHybridOllamaClient(
        answer_tokens=["The ", "application ", "is ", "CelebrateX ", "[S1]."]
    )
    app = create_app(db_path=tmp_path / "_idx" / "index.db", ollama_client=fake_ollama)  # type: ignore[arg-type]
    client = TestClient(app)

    ws = client.post("/api/workspaces", json={"name": "StreamWS", "folder_path": str(docs)}).json()["workspace"]

    # Setup status separates chat models from embedding models cleanly
    st = client.get("/api/setup/status").json()
    assert st["hybrid_search_ready"] is True
    assert st["embedding_model"] == "nomic-embed-text"
    assert "phi3:mini" in st["installed_models"]
    assert "nomic-embed-text" not in st["installed_models"]

    # Stream Ask query
    r_stream = client.post(
        "/api/query/stream",
        json={
            "workspace_id": ws["id"],
            "query": "What is the name of the application?",
            "mode": "ask",
            "model_name": "phi3:mini",
            "top_k": 6,
        },
    )
    assert r_stream.status_code == 200
    events = [
        json.loads(line[5:].strip())
        for line in r_stream.text.splitlines()
        if line.startswith("data:")
    ]
    types = [e["type"] for e in events]
    status_msgs = [e.get("message", "") for e in events if e["type"] == "status"]
    assert types[0] == "status"
    assert "sources" in types
    assert "token" in types
    assert types.index("sources") < types.index("token")
    assert types[-1] == "final"
    assert any("streamws" in m.lower() and "indexed file" in m.lower() for m in status_msgs)
    assert any("reading" in m.lower() and "brand.txt" in m.lower() and "phi3:mini" in m.lower() for m in status_msgs)
    assert any("writing cited answer from brand.txt" in m.lower() for m in status_msgs)

    final_res = events[-1]["result"]
    assert final_res["status"] == "answered"
    assert final_res["hybrid_used"] is True
    assert final_res["citations_valid"] is True
    assert final_res["cited_source_ids"] == ["S1"]
    assert "CelebrateX" in final_res["answer"]


def test_sse_streaming_suppresses_answer_when_citation_validation_fails(tmp_path: Path) -> None:
    docs = tmp_path / "bad_stream_docs"
    docs.mkdir()
    (docs / "brief.txt").write_text("The handover is on 15 June.\n", encoding="utf-8")

    bad_ollama = FakeHybridOllamaClient(answer_tokens=["The handover is 15 June ", "[S99]."])
    app = create_app(db_path=tmp_path / "_idx2" / "index.db", ollama_client=bad_ollama)  # type: ignore[arg-type]
    client = TestClient(app)

    ws = client.post("/api/workspaces", json={"name": "BadStream", "folder_path": str(docs)}).json()["workspace"]
    r_stream = client.post(
        "/api/query/stream",
        json={
            "workspace_id": ws["id"],
            "query": "When is the handover?",
            "mode": "ask",
            "model_name": "phi3:mini",
            "top_k": 6,
        },
    )
    assert r_stream.status_code == 200
    events = [
        json.loads(line[5:].strip())
        for line in r_stream.text.splitlines()
        if line.startswith("data:")
    ]
    final_res = events[-1]["result"]
    assert final_res["status"] == "citation_failed"
    assert final_res["answer"] is None
    assert final_res["citations_valid"] is False
    assert len(final_res["results"]) == 1


def test_folder_browser_helpers_handle_quoted_windows_paths(tmp_path: Path) -> None:
    sub = tmp_path / "Client Folder"
    sub.mkdir()
    (sub / "brief.txt").write_text("hello", encoding="utf-8")

    assert normalize_folder_input(f'"{sub}"') == sub.resolve()

    subs, doc_count, err = list_subfolders(tmp_path)
    assert err is None
    assert doc_count == 0
    assert any(p.name == "Client Folder" for p in subs)

    child_subs, child_doc_count, child_err = list_subfolders(sub)
    assert child_err is None
    assert child_subs == []
    assert child_doc_count == 1
    assert len(list_windows_drives()) >= 1


def test_stat_first_refresh_skips_hashing_older_unchanged_files(
    temp_db: IndexDatabase, tmp_path: Path, monkeypatch
) -> None:
    import os
    import time
    from src import indexer

    docs = tmp_path / "stat_fast"
    docs.mkdir()
    old_file = docs / "old_report.txt"
    old_file.write_text("Stable document content ALPHA-1.\n", encoding="utf-8")
    # Set mtime 10 seconds in the past (outside the 2-second racy window)
    past = time.time() - 10.0
    os.utime(old_file, (past, past))

    ws = temp_db.create_workspace("StatFast", str(docs))
    s1 = refresh_workspace(temp_db, ws.id)
    assert s1.indexed == 1

    # On second refresh, _sha256_file should NOT be called for old_file!
    hash_calls: list[Path] = []
    real_sha = indexer._sha256_file

    def tracked_sha(p: Path) -> str:
        hash_calls.append(p)
        return real_sha(p)

    monkeypatch.setattr(indexer, "_sha256_file", tracked_sha)
    s2 = refresh_workspace(temp_db, ws.id)
    assert s2.unchanged == 1
    assert hash_calls == []

    # With force_full=True, hashing & re-extraction DOES run
    s3 = refresh_workspace(temp_db, ws.id, force_full=True)
    assert s3.indexed == 1
    assert len(hash_calls) == 1


def test_background_indexing_api_reports_progress_and_completes(tmp_path: Path) -> None:
    import time

    docs = tmp_path / "bg_docs"
    docs.mkdir()
    for i in range(6):
        (docs / f"doc_{i}.txt").write_text(f"Document {i} discusses handover milestone {i}.\n", encoding="utf-8")

    fake_ollama = FakeHybridOllamaClient(available=False)
    app = create_app(db_path=tmp_path / "_bg_idx" / "index.db", ollama_client=fake_ollama)  # type: ignore[arg-type]
    client = TestClient(app)

    r_create = client.post("/api/workspaces/create-async", json={"name": "BgWS", "folder_path": str(docs)})
    assert r_create.status_code == 200
    ws_id = r_create.json()["workspace"]["id"]

    # Poll until done
    final_status = None
    for _ in range(50):
        st = client.get(f"/api/workspaces/{ws_id}/index-status").json()
        if not st["job"]["running"] and st["job"]["phase"] == "done":
            final_status = st
            break
        time.sleep(0.05)

    assert final_status is not None
    assert final_status["workspace"]["counts"]["indexed"] == 6
    assert final_status["job"]["percent"] == 100.0


def test_large_workspace_auto_switches_to_two_stage_semantic_reranking(
    temp_db: IndexDatabase, tmp_path: Path, monkeypatch
) -> None:
    from src import indexer, qa, search

    # Temporarily lower FULL_EMBEDDING_PASSAGE_LIMIT to 2 to simulate a 10 GB / 5,000+ passage workspace
    monkeypatch.setattr(indexer, "FULL_EMBEDDING_PASSAGE_LIMIT", 2)
    monkeypatch.setattr(search, "FULL_EMBEDDING_PASSAGE_LIMIT", 2)
    monkeypatch.setattr(qa, "FULL_EMBEDDING_PASSAGE_LIMIT", 2)

    docs = tmp_path / "large_ws"
    docs.mkdir()
    (docs / "a.txt").write_text("Application layers use Next.js and database tables.\n", encoding="utf-8")
    (docs / "b.txt").write_text("Application overview: CelebrateX product title for events.\n", encoding="utf-8")
    (docs / "c.txt").write_text("Application handover is scheduled for 15 June.\n", encoding="utf-8")

    fake_ollama = FakeHybridOllamaClient()
    ws = temp_db.create_workspace("LargeWS", str(docs))
    refresh_workspace(temp_db, ws.id, ollama_client=fake_ollama)

    # Because 3 passages > limit(2), upfront full-corpus embeddings are skipped cleanly (0 stored BLOBs!)
    assert temp_db.get_embedding_count(ws.id) == 0

    # Query still gets two-stage semantic reranking on top FTS5 candidates!
    res = qa.answer_question(
        temp_db,
        ws.id,
        "What is the name of the application?",
        mode="ask",
        ollama_client=fake_ollama,
        model_name="phi3:mini",
    )
    assert res.status == "answered"
    assert res.hybrid_used is True
    assert res.hybrid_mode == "rerank"
    assert res.results[0].filename == "b.txt"

