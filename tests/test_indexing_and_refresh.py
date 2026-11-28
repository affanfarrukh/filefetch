"""Tests for incremental refresh, duplicate prevention, stale-passage cleanup, and read-only safety."""

from __future__ import annotations

import hashlib
from pathlib import Path

from src.database import IndexDatabase
from src.indexer import refresh_workspace
from src.search import search_passages
from tests.conftest import make_docx, make_image_only_pdf


def test_refresh_add_edit_delete_and_idempotent_double_refresh(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    docs = tmp_path / "client_docs"
    docs.mkdir()
    sub = docs / "sub"
    sub.mkdir()

    f1 = docs / "brief.txt"
    f1.write_text("Initial handover date is 15 June.\n", encoding="utf-8")
    f2 = sub / "extra.md"
    f2.write_text("# Addendum\nLegacy code ZETA-99.\n", encoding="utf-8")

    ws = temp_db.create_workspace("RefreshTest", str(docs))
    s1 = refresh_workspace(temp_db, ws.id)
    assert s1.indexed == 2
    assert s1.removed == 0
    initial_count = temp_db.get_passage_count(ws.id)
    assert initial_count == 2

    # Edit f1, delete f2, add f3
    f1.write_text("Updated handover date is 29 June.\n", encoding="utf-8")
    f2.unlink()
    f3 = docs / "new_note.txt"
    f3.write_text("New milestone ALPHA-42 added.\n", encoding="utf-8")

    s2 = refresh_workspace(temp_db, ws.id)
    assert s2.removed == 1

    # Refresh a second time immediately: must be idempotent with zero duplicates
    count_after_first = temp_db.get_passage_count(ws.id)
    s3 = refresh_workspace(temp_db, ws.id)
    assert s3.unchanged == 2
    assert s3.removed == 0
    assert temp_db.get_passage_count(ws.id) == count_after_first

    # Stale content from edited & deleted files must not appear
    assert search_passages(temp_db, ws.id, '"15 June"') == []
    assert search_passages(temp_db, ws.id, "Initial") == []
    assert search_passages(temp_db, ws.id, "ZETA-99") == []

    # Current content must appear once without duplicates
    updated_hits = search_passages(temp_db, ws.id, "29 June")
    assert len(updated_hits) == 1
    assert "29 June" in updated_hits[0].content

    new_hits = search_passages(temp_db, ws.id, "ALPHA-42")
    assert len(new_hits) == 1


def test_changed_file_failing_to_index_removes_stale_passages(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    docs = tmp_path / "fail_cleanup"
    docs.mkdir()

    contract = docs / "contract.docx"
    make_docx(contract, sections=[("Terms", ["Unique clause OMEGA-777 applies."])])
    other = docs / "readme.txt"
    other.write_text("Healthy document remains searchable.\n", encoding="utf-8")

    ws = temp_db.create_workspace("FailCleanup", str(docs))
    refresh_workspace(temp_db, ws.id)

    assert len(search_passages(temp_db, ws.id, "OMEGA-777")) == 1

    # Now corrupt contract.docx and refresh
    contract.write_bytes(b"CORRUPTED_BYTES_NOT_A_DOCX")
    summary = refresh_workspace(temp_db, ws.id)
    assert summary.failed == 1

    # Stale passages from contract.docx must be completely purged from search!
    assert search_passages(temp_db, ws.id, "OMEGA-777") == []

    # Status must visibly show failed while other files remain searchable
    files_by_name = {f.filename: f for f in temp_db.list_files(ws.id)}
    assert files_by_name["contract.docx"].status == "failed"
    assert files_by_name["contract.docx"].passage_count == 0
    assert files_by_name["readme.txt"].status == "indexed"
    assert len(search_passages(temp_db, ws.id, "Healthy document")) == 1


def test_source_files_never_modified_and_index_stored_outside_source_folder(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    docs = tmp_path / "readonly_docs"
    docs.mkdir()
    sample = docs / "sample.txt"
    sample.write_text("Read-only integrity check.\n", encoding="utf-8")
    before_hash = hashlib.sha256(sample.read_bytes()).hexdigest()
    before_files = set(docs.rglob("*"))

    ws = temp_db.create_workspace("ReadOnly", str(docs))
    refresh_workspace(temp_db, ws.id)

    after_hash = hashlib.sha256(sample.read_bytes()).hexdigest()
    after_files = set(docs.rglob("*"))
    assert before_hash == after_hash
    assert before_files == after_files
    assert docs not in temp_db.db_path.parents


def test_image_only_pdf_and_corrupt_doc_do_not_block_other_files(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    docs = tmp_path / "mixed_folder"
    docs.mkdir()
    make_image_only_pdf(docs / "scanned.pdf")
    (docs / "broken.docx").write_bytes(b"corrupt")
    (docs / "unsupported.bin").write_bytes(b"\x00\x01\x02")
    (docs / "good.txt").write_text("Searchable target phrase: BRAVO-2026.\n", encoding="utf-8")

    ws = temp_db.create_workspace("Mixed", str(docs))
    summary = refresh_workspace(temp_db, ws.id)
    assert summary.indexed == 1
    assert summary.needs_ocr == 1
    assert summary.failed == 1
    assert summary.skipped == 1

    hits = search_passages(temp_db, ws.id, "BRAVO-2026")
    assert len(hits) == 1
    assert hits[0].filename == "good.txt"


def test_fast_rebuild_delete_preserves_surviving_workspaces_and_fts(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    keep_dir = tmp_path / "keep_docs"
    drop_dir = tmp_path / "drop_docs"
    keep_dir.mkdir()
    drop_dir.mkdir()
    (keep_dir / "keep.txt").write_text("Surviving secret token: KEEP-ALPHA-88.\n", encoding="utf-8")
    (drop_dir / "drop.txt").write_text("Removed token: DROP-OMEGA-99.\n", encoding="utf-8")

    ws_keep = temp_db.create_workspace("KeepWS", str(keep_dir))
    ws_drop = temp_db.create_workspace("DropWS", str(drop_dir))
    refresh_workspace(temp_db, ws_keep.id)
    refresh_workspace(temp_db, ws_drop.id)

    events: list[dict] = []
    ok = temp_db._rebuild_database_without_workspace(
        ws_drop.id,
        lambda phase, msg, pct, d, t: events.append({"phase": phase, "percent": pct}),
        1,
    )
    assert ok is True
    assert events[-1]["phase"] == "done"
    assert [w.name for w in temp_db.list_workspaces()] == ["KeepWS"]
    hits = search_passages(temp_db, ws_keep.id, "KEEP-ALPHA-88")
    assert len(hits) == 1
    assert hits[0].filename == "keep.txt"

