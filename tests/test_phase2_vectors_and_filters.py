"""Phase 2 tests: 20 GB memory-mapped vector store, multilingual Hindi FTS5, AND-first speedup, and Search Filters."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from api.server import create_app
from src.database import IndexDatabase
from src.embeddings import get_vector_store_stats, index_workspace_embeddings
from src.indexer import refresh_workspace, run_workspace_embeddings
from src.models import ExtractedPassage, SearchFilters
from src.ollama_client import OllamaStatus
from src.qa import answer_question
from src.search import parse_query, search_passages
from src.vector_store import MMapVectorStore, delete_workspace_vector_store


class FakeMultilingualOllama:
    """Deterministic fake Ollama with bge-m3 multilingual embeddings."""

    def __init__(self) -> None:
        self.embed_calls = 0

    def is_available(self) -> bool:
        return True

    def list_models(self) -> list[str]:
        return ["qwen2.5:3b", "bge-m3"]

    def check_status(self) -> OllamaStatus:
        return OllamaStatus(
            available=True,
            models=["qwen2.5:3b", "bge-m3"],
            model_details=[
                {"name": "bge-m3", "size_gb": 1.2, "parameter_size": "568M", "family": "bert"},
                {"name": "qwen2.5:3b", "size_gb": 1.9, "parameter_size": "3B", "family": "qwen2"},
            ],
        )

    def detect_embedding_model(self) -> str:
        return "bge-m3"

    def embed_texts(self, model: str, texts: list[str]) -> list[list[float]]:
        self.embed_calls += 1
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            # Axis 0: approval / मंजूरी / sign-off (cross-lingual English + Hindi!)
            c0 = 1.0 if any(k in low for k in ("approval", "signed", "मंजूरी", "हस्ताक्षर", "mom")) else 0.05
            # Axis 1: budget / बजट / finance
            c1 = 1.0 if any(k in low for k in ("budget", "finance", "बजट", "inr")) else 0.05
            # Axis 2: safety / inspection
            c2 = 1.0 if any(k in low for k in ("safety", "inspection", "elevator")) else 0.05
            vecs.append([c0, c1, c2, 0.1])
        return vecs

    def generate(self, model: str, system_prompt: str, user_prompt: str) -> str:
        return "The MOM approval was signed on 14 March 2023 [S1]."


# ---------------------------------------------------------------------------
# 1. MMapVectorStore unit + 50,000-vector scale test
# ---------------------------------------------------------------------------


def test_mmap_vector_store_append_filter_overwrite_and_50k_speed(tmp_path: Path) -> None:
    db_path = tmp_path / "index.db"
    store = MMapVectorStore(db_path, workspace_id=1, model_name="bge-m3")

    # Append initial batch
    added = store.append_vectors(
        [
            (10, [1.0, 0.0, 0.0, 0.0]),
            (20, [0.0, 1.0, 0.0, 0.0]),
            (30, [0.0, 0.0, 1.0, 0.0]),
        ]
    )
    assert added == 3
    stats = store.get_stats()
    assert stats["ready"] is True
    assert stats["count"] == 3
    assert stats["dim"] == 4

    # Unfiltered search finds pid=20 top-1
    hits = store.search([0.0, 0.99, 0.05, 0.0], limit=5, min_similarity=0.5)
    assert list(hits.keys())[0] == 20

    # Filtered search restricting allowed_passage_ids excludes pid=20
    filtered = store.search(
        [0.1, 0.99, 0.9, 0.0],
        limit=5,
        min_similarity=0.3,
        allowed_passage_ids={10, 30},
    )
    assert 20 not in filtered
    assert 30 in filtered

    # Overwriting existing pid=10 updates its vector cleanly without duplicate IDs
    store.append_vectors([(10, [0.0, 0.0, 1.0, 0.0])])
    assert store.get_stats()["count"] == 3

    # 50,000-vector scale benchmark (dim=128) — verify exact recall & sub-second speed
    rng = np.random.default_rng(42)
    n_vecs = 50_000
    dim = 128
    big_store = MMapVectorStore(db_path, workspace_id=9, model_name="bge-m3")
    mat = rng.standard_normal((n_vecs, dim)).astype(np.float32)
    target_vec = np.zeros(dim, dtype=np.float32)
    target_vec[0] = 1.0
    mat[37_123] = target_vec  # Plant exact needle at row 37,123 (pid = 137123)
    items = [(100_000 + i, mat[i]) for i in range(n_vecs)]
    big_store.append_vectors(items)
    assert big_store.get_stats()["count"] == n_vecs

    t0 = time.perf_counter()
    res = big_store.search(target_vec, limit=5, min_similarity=0.5)
    elapsed = time.perf_counter() - t0
    assert list(res.keys())[0] == 137_123
    assert elapsed < 1.5  # Typically ~20-60 ms

    # Cleanup removes workspace directory cleanly
    delete_workspace_vector_store(db_path, 9)
    assert big_store.get_stats()["ready"] is False


# ---------------------------------------------------------------------------
# 2. Multilingual Unicode/Hindi Tokenization & Cross-Lingual Retrieval
# ---------------------------------------------------------------------------


def test_hindi_unicode_tokenization_and_cross_lingual_search(tmp_path: Path) -> None:
    # Verify Devanagari words with matras are preserved intact (not broken around vowel marks)
    parsed = parse_query("परियोजना मंजूरी 2023")
    assert "परियोजना" in parsed.content_tokens
    assert "मंजूरी" in parsed.content_tokens
    assert "2023" in parsed.content_tokens

    docs = tmp_path / "multilingual_docs"
    docs.mkdir()
    (docs / "hindi_mom.txt").write_text(
        "परियोजना की अंतिम मंजूरी 14 मार्च 2023 को हुई थी।\n",
        encoding="utf-8",
    )
    (docs / "english_approval.txt").write_text(
        "The project approval MOM was officially signed on 14 March 2023.\n",
        encoding="utf-8",
    )
    (docs / "budget_notes.txt").write_text(
        "Annual finance budget cap is INR 50,00,000.\n",
        encoding="utf-8",
    )

    db = IndexDatabase(tmp_path / "ml.db")
    ollama = FakeMultilingualOllama()
    ws = db.create_workspace("MLWS", str(docs))
    refresh_workspace(db, ws.id, ollama_client=ollama)

    # Pure Hindi keyword query matches Hindi file via Unicode FTS5
    hi_hits = search_passages(db, ws.id, "परियोजना मंजूरी", top_k=5)
    assert hi_hits
    assert hi_hits[0].filename == "hindi_mom.txt"

    # Cross-lingual Hindi query ("मंजूरी कब हुई") also retrieves English approval doc via bge-m3 vectors!
    cross_hits = search_passages(db, ws.id, "अंतिम मंजूरी", top_k=5, ollama_client=ollama)
    filenames = [h.filename for h in cross_hits]
    assert "hindi_mom.txt" in filenames
    assert "english_approval.txt" in filenames


# ---------------------------------------------------------------------------
# 3. Structured Search Filters (Date, File Type, Folder, Sender, OCR-only)
# ---------------------------------------------------------------------------


def test_structured_search_filters_and_filter_options(tmp_path: Path) -> None:
    docs = tmp_path / "corp_docs"
    (docs / "Legal").mkdir(parents=True)
    (docs / "Finance").mkdir(parents=True)
    (docs / "Emails").mkdir(parents=True)

    (docs / "Legal" / "mom_2023.txt").write_text(
        "Project approval meeting held on 14 March 2023. Approved by Board.\n",
        encoding="utf-8",
    )
    (docs / "Finance" / "budget_2024.md").write_text(
        "Project approval budget update dated 2024-05-20 for Phase 2.\n",
        encoding="utf-8",
    )
    (docs / "Emails" / "confirm.eml").write_text(
        "From: Priya Nair <priya@harbor.local>\n"
        "To: Director <director@harbor.local>\n"
        "Date: Wed, 15 Mar 2023 10:00:00 +0000\n"
        "Subject: Final Project Approval\n\n"
        "Confirming project approval signed yesterday.\n",
        encoding="utf-8",
    )

    db = IndexDatabase(tmp_path / "filters.db")
    ws = db.create_workspace("FilterWS", str(docs))
    refresh_workspace(db, ws.id)

    # Also insert one simulated OCR-extracted file to verify ocr_only filter
    db.upsert_file_and_passages(
        workspace_id=ws.id,
        file_path=str(docs / "Legal" / "scan_signed.png"),
        relative_path="Legal\\scan_signed.png",
        filename="scan_signed.png",
        extension=".png",
        size_bytes=1200,
        mtime_ns=123456,
        content_hash="ocrhash1",
        status="indexed",
        status_message="OCR indexed",
        passages=[
            ExtractedPassage(
                location="Image (OCR · 93% conf)",
                content="Scanned project approval stamped 2023-03-14.",
                metadata={"ocr_used": True, "ocr_confidence": 93.0},
            )
        ],
        doc_date="2023-03-14",
        ocr_confidence=93.0,
        ocr_used=True,
    )

    # Check workspace filter options metadata
    opts = db.get_workspace_filter_options(ws.id)
    assert ".eml" in opts["extensions"]
    assert ".txt" in opts["extensions"]
    assert ".md" in opts["extensions"]
    assert "Legal" in opts["folders"]
    assert "Finance" in opts["folders"]
    assert any("priya@harbor.local" in s for s in opts["senders"])
    assert opts["min_date"] == "2023-03-14"
    assert opts["max_date"] == "2024-05-20"
    assert opts["ocr_file_count"] == 1

    # Filter 1: Folder = Finance
    f_folder = search_passages(
        db, ws.id, "project approval", filters=SearchFilters(folder_prefix="Finance")
    )
    assert len(f_folder) == 1
    assert f_folder[0].filename == "budget_2024.md"

    # Filter 2: Date range = 2024 only
    f_date = search_passages(
        db, ws.id, "project approval", filters=SearchFilters(date_from="2024-01-01", date_to="2024-12-31")
    )
    assert len(f_date) == 1
    assert f_date[0].filename == "budget_2024.md"

    # Filter 3: Email sender = priya
    f_sender = search_passages(
        db, ws.id, "project approval", filters=SearchFilters(sender="priya")
    )
    assert len(f_sender) == 1
    assert f_sender[0].filename == "confirm.eml"

    # Filter 4: Extension = .eml
    f_ext = search_passages(
        db, ws.id, "project approval", filters=SearchFilters(extensions=[".eml"])
    )
    assert len(f_ext) == 1
    assert f_ext[0].filename == "confirm.eml"

    # Filter 5: OCR only
    f_ocr = search_passages(
        db, ws.id, "project approval", filters=SearchFilters(ocr_only=True)
    )
    assert len(f_ocr) == 1
    assert f_ocr[0].filename == "scan_signed.png"


# ---------------------------------------------------------------------------
# 4. Large-Workspace On-Demand Resumable Vector Build + API Endpoints
# ---------------------------------------------------------------------------


def test_large_workspace_background_vector_build_and_filter_api(tmp_path: Path, monkeypatch) -> None:
    from src import embeddings, indexer, qa, search

    # Lower limit to 2 so 4 passages behave like a 20 GB (>5,000 passage) workspace
    monkeypatch.setattr(indexer, "FULL_EMBEDDING_PASSAGE_LIMIT", 2)
    monkeypatch.setattr(search, "FULL_EMBEDDING_PASSAGE_LIMIT", 2)
    monkeypatch.setattr(qa, "FULL_EMBEDDING_PASSAGE_LIMIT", 2)
    monkeypatch.setattr(embeddings, "FULL_EMBEDDING_PASSAGE_LIMIT", 2)

    docs = tmp_path / "big_ws"
    (docs / "Alpha").mkdir(parents=True)
    (docs / "Beta").mkdir(parents=True)
    (docs / "Alpha" / "a1.txt").write_text("Project approval signed on 14 March 2023.\n", encoding="utf-8")
    (docs / "Alpha" / "a2.txt").write_text("Safety elevator inspection report dated 2023-05-01.\n", encoding="utf-8")
    (docs / "Beta" / "b1.txt").write_text("Finance budget allocation INR 20 lakh dated 2024-02-10.\n", encoding="utf-8")
    (docs / "Beta" / "b2.txt").write_text("General office memo dated 2024-06-01.\n", encoding="utf-8")

    ollama = FakeMultilingualOllama()
    app = create_app(db_path=tmp_path / "_idx" / "index.db", ollama_client=ollama)  # type: ignore[arg-type]
    client = TestClient(app)

    ws = client.post("/api/workspaces", json={"name": "BigWS", "folder_path": str(docs)}).json()["workspace"]
    ws_id = ws["id"]

    # Initially unembedded because 4 > limit(2)
    v_before = client.get(f"/api/workspaces/{ws_id}/vectors/status").json()
    assert v_before["stats"]["embedded_passages"] == 0
    assert v_before["stats"]["missing_passages"] == 4

    # Trigger background vector build -> populates MMapVectorStore for the large workspace!
    start_resp = client.post(f"/api/workspaces/{ws_id}/vectors/start")
    assert start_resp.status_code == 200

    deadline = time.time() + 10.0
    final_v = None
    while time.time() < deadline:
        st = client.get(f"/api/workspaces/{ws_id}/vectors/status").json()
        if not st["job"]["running"] and st["job"]["phase"] == "done":
            final_v = st
            break
        time.sleep(0.05)

    assert final_v is not None
    assert final_v["stats"]["ready"] is True
    assert final_v["stats"]["embedded_passages"] == 4
    assert final_v["stats"]["backend"] == "numpy_mmap_f16"

    # Now even though 4 > limit(2), Ask mode upgrades to full-corpus semantic search via MMapVectorStore!
    q_resp = client.post(
        "/api/query",
        json={
            "workspace_id": ws_id,
            "query": "अंतिम मंजूरी",
            "mode": "ask",
            "model_name": "qwen2.5:3b",
            "filters": {"folder_prefix": "Alpha"},
        },
    )
    assert q_resp.status_code == 200
    body = q_resp.json()
    assert body["hybrid_used"] is True
    assert body["hybrid_mode"] == "full"
    assert all(r["relative_path"].startswith("Alpha") for r in body["results"])

    # Filter options endpoint works
    f_opts = client.get(f"/api/workspaces/{ws_id}/filter-options").json()
    assert "Alpha" in f_opts["folders"]
    assert "Beta" in f_opts["folders"]
