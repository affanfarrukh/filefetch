"""Tests for exact identifier/phrase/filename search ranking and strict workspace isolation."""

from __future__ import annotations

from pathlib import Path

from src.database import IndexDatabase
from src.indexer import refresh_workspace
from src.search import search_passages


def test_exact_identifiers_rank_ahead_of_similar_terms(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    docs = tmp_path / "ident_docs"
    docs.mkdir()

    (docs / "near_matches.txt").write_text(
        "Archive references DOC-1040 and DOC-105.\n"
        "Informal shorthand DOC 104 appears in old notes.\n"
        "Audit table delivery_status_history tracks delivery status changes.\n",
        encoding="utf-8",
    )
    (docs / "exact_doc104.txt").write_text(
        "Approved specification DOC-104 is assigned to Priya Nair.\n",
        encoding="utf-8",
    )
    (docs / "exact_delivery_status.csv").write_text(
        "Document_ID,delivery_status,Owner\nDOC-104,ready_for_handover,Priya\n",
        encoding="utf-8",
    )

    ws = temp_db.create_workspace("Identifiers", str(docs))
    refresh_workspace(temp_db, ws.id)

    doc_hits = search_passages(temp_db, ws.id, "DOC-104")
    assert doc_hits
    assert doc_hits[0].filename in {"exact_doc104.txt", "exact_delivery_status.csv"}
    # Ensure exact DOC-104 matches rank strictly ahead of near_matches.txt (DOC-1040 / DOC 104)
    near_idx = next((i for i, h in enumerate(doc_hits) if h.filename == "near_matches.txt"), None)
    if near_idx is not None:
        assert near_idx > 0
        assert "DOC-104" in doc_hits[0].content

    status_hits = search_passages(temp_db, ws.id, "delivery_status")
    assert status_hits
    assert status_hits[0].filename == "exact_delivery_status.csv"


def test_exact_phrase_and_filename_search(temp_db: IndexDatabase, tmp_path: Path) -> None:
    docs = tmp_path / "phrase_docs"
    docs.mkdir()
    (docs / "alpha_brief.txt").write_text("The handover is on 15 June for Client Alpha.\n", encoding="utf-8")
    (docs / "beta_brief.txt").write_text("June report mentions 15 open tickets.\n", encoding="utf-8")

    ws = temp_db.create_workspace("Phrases", str(docs))
    refresh_workspace(temp_db, ws.id)

    phrase_hits = search_passages(temp_db, ws.id, '"15 June"')
    assert len(phrase_hits) == 1
    assert phrase_hits[0].filename == "alpha_brief.txt"

    file_hits = search_passages(temp_db, ws.id, "beta_brief.txt")
    assert file_hits
    assert file_hits[0].filename == "beta_brief.txt"


def test_workspace_isolation_with_identically_named_files(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    folder_a = tmp_path / "client_a"
    folder_b = tmp_path / "client_b"
    folder_a.mkdir()
    folder_b.mkdir()

    (folder_a / "project_brief.txt").write_text("Handover date is 15 June. Budget is $10,000.\n", encoding="utf-8")
    (folder_b / "project_brief.txt").write_text("Handover date is 30 September. Budget is $99,000.\n", encoding="utf-8")

    ws_a = temp_db.create_workspace("Client A", str(folder_a))
    ws_b = temp_db.create_workspace("Client B", str(folder_b))
    refresh_workspace(temp_db, ws_a.id)
    refresh_workspace(temp_db, ws_b.id)

    hits_a = search_passages(temp_db, ws_a.id, "handover date")
    hits_b = search_passages(temp_db, ws_b.id, "handover date")

    assert len(hits_a) == 1
    assert "15 June" in hits_a[0].content
    assert "30 September" not in hits_a[0].content

    assert len(hits_b) == 1
    assert "30 September" in hits_b[0].content
    assert "15 June" not in hits_b[0].content
