"""End-to-end verification of all 9 acceptance scenarios (mocked model & offline)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from src.config import UNVERIFIABLE_MESSAGE
from src.database import IndexDatabase
from src.indexer import refresh_workspace
from src.qa import answer_question
from src.search import search_passages
from src.windows_utils import open_original_file
from tests.conftest import MockOllamaClient, make_docx, make_image_only_pdf, make_xlsx


def test_acceptance_1_handover_question_with_citation(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    """Scenario 1: Project brief states handover is on 15 June -> cited answer."""
    docs = tmp_path / "s1"
    docs.mkdir()
    make_docx(
        docs / "project_brief.docx",
        sections=[("Timeline", ["The client handover is on 15 June."])],
    )
    ws = temp_db.create_workspace("S1", str(docs))
    refresh_workspace(temp_db, ws.id)

    mock = MockOllamaClient(lambda _m, _s, _u: "The handover is on 15 June [S1].")
    res = answer_question(
        temp_db, ws.id, "When is the handover?", mode="ask", ollama_client=mock, model_name="mock"
    )
    assert res.status == "answered"
    assert res.citations_valid is True
    assert "15 June" in (res.answer or "")
    assert res.cited_source_ids == ["S1"]
    assert res.results[0].filename == "project_brief.docx"


def test_acceptance_2_exact_identifier_ranking(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    """Scenario 2: Search DOC-104 and delivery_status -> exact matches rank ahead of similar terms."""
    docs = tmp_path / "s2"
    docs.mkdir()
    (docs / "similar.txt").write_text(
        "Legacy DOC-1040 archive and informal DOC 104 notes.\n"
        "Old delivery_status_history table and verbal delivery status update.\n",
        encoding="utf-8",
    )
    (docs / "exact_spec.txt").write_text(
        "Primary specification DOC-104 is finalized.\n", encoding="utf-8"
    )
    (docs / "tracker.csv").write_text(
        "Document_ID,delivery_status\nDOC-104,approved\n", encoding="utf-8"
    )

    ws = temp_db.create_workspace("S2", str(docs))
    refresh_workspace(temp_db, ws.id)

    res_doc = search_passages(temp_db, ws.id, "DOC-104")
    assert res_doc and res_doc[0].filename != "similar.txt"
    assert "DOC-104" in res_doc[0].content

    res_status = search_passages(temp_db, ws.id, "delivery_status")
    assert res_status and res_status[0].filename == "tracker.csv"


def test_acceptance_3_reported_workbook_value_citation_location(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    """Scenario 3: Retrieve a reported value from a workbook -> citation shows sheet, row range, and column header."""
    docs = tmp_path / "s3"
    docs.mkdir()
    make_xlsx(
        docs / "q2_budget.xlsx",
        {
            "Q2 Forecast": [
                ["Cost Center", "Owner", "Reported Amount (USD)"],
                ["Cloud Infrastructure Hosting", "A. Patel", 18500],
                ["Contingency Reserve", "P. Nair", 12000],
            ]
        },
    )
    ws = temp_db.create_workspace("S3", str(docs))
    refresh_workspace(temp_db, ws.id)

    mock = MockOllamaClient(
        lambda _m, _s, _u: "The reported Q2 Contingency Reserve amount is 12000 USD [S1]."
    )
    res = answer_question(
        temp_db,
        ws.id,
        "What is the reported Contingency Reserve amount in the Q2 budget?",
        mode="ask",
        ollama_client=mock,
        model_name="mock",
    )
    assert res.status == "answered"
    assert res.cited_source_ids == ["S1"]
    cited_card = res.results[0]
    assert 'Sheet "Q2 Forecast"' in cited_card.location
    assert "Rows 2-3" in cited_card.location
    assert "Reported Amount (USD)" in cited_card.location


def test_acceptance_4_disagreeing_sources_cited_separately(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    """Scenario 4: Add meeting notes with a different handover date -> both dates appear with separate citations."""
    docs = tmp_path / "s4"
    docs.mkdir()
    make_docx(
        docs / "project_brief.docx",
        sections=[("Timeline", ["The scheduled handover is on 15 June."])],
    )
    (docs / "meeting_notes.md").write_text(
        "# Steering Notes\nThe revised handover date proposed in the meeting is 22 June.\n",
        encoding="utf-8",
    )

    ws = temp_db.create_workspace("S4", str(docs))
    refresh_workspace(temp_db, ws.id)

    def disagree_model(_m: str, _s: str, user_prompt: str) -> str:
        # Verify BOTH files were retrieved and passed into the model prompt
        assert "15 June" in user_prompt
        assert "22 June" in user_prompt
        return "Sources disagree: the project brief lists 15 June [S1], while the meeting notes propose 22 June [S2]."

    res = answer_question(
        temp_db,
        ws.id,
        "When is the handover?",
        mode="ask",
        ollama_client=MockOllamaClient(disagree_model),
        model_name="mock",
    )
    assert res.status == "answered"
    assert "15 June" in (res.answer or "")
    assert "22 June" in (res.answer or "")
    assert set(res.cited_source_ids) == {"S1", "S2"}


def test_acceptance_5_absent_detail_and_full_table_total(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    """Scenario 5: Absent detail -> unverifiable; full-spreadsheet total -> refuses estimation."""
    docs = tmp_path / "s5"
    docs.mkdir()
    (docs / "brief.txt").write_text("The handover is on 15 June.\n", encoding="utf-8")
    ledger_rows: list[list[object]] = [["Expense_ID", "Category", "Amount (USD)"]]
    for i in range(1, 26):
        ledger_rows.append([f"EXP-{i}", "Ops", 300 + i * 25])
    make_xlsx(docs / "q2_budget.xlsx", {"Expense Ledger": ledger_rows})

    ws = temp_db.create_workspace("S5", str(docs))
    refresh_workspace(temp_db, ws.id)

    mock = MockOllamaClient(lambda _m, _s, _u: UNVERIFIABLE_MESSAGE)

    # Absent detail
    res_absent = answer_question(
        temp_db,
        ws.id,
        "What is the customs brokerage penalty percentage?",
        mode="ask",
        ollama_client=mock,
        model_name="mock",
    )
    assert res_absent.status == "unverifiable"
    assert res_absent.answer == UNVERIFIABLE_MESSAGE

    # Full-table total request
    res_calc = answer_question(
        temp_db,
        ws.id,
        "What is the total sum of all expenses across the entire Expense Ledger spreadsheet?",
        mode="ask",
        ollama_client=mock,
        model_name="mock",
    )
    assert res_calc.status == "calculation_outside_mvp"
    assert "q2_budget.xlsx" in (res_calc.answer or "")
    assert "Expense Ledger" in (res_calc.answer or "")


def test_acceptance_6_workspace_isolation_same_filenames(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    """Scenario 6: Two folders with identically named files -> switching workspace switches results and answer context."""
    dir_1 = tmp_path / "ws_one"
    dir_2 = tmp_path / "ws_two"
    dir_1.mkdir()
    dir_2.mkdir()
    (dir_1 / "brief.txt").write_text("The handover is on 15 June.\n", encoding="utf-8")
    (dir_2 / "brief.txt").write_text("The handover is on 04 November.\n", encoding="utf-8")

    ws1 = temp_db.create_workspace("Workspace One", str(dir_1))
    ws2 = temp_db.create_workspace("Workspace Two", str(dir_2))
    refresh_workspace(temp_db, ws1.id)
    refresh_workspace(temp_db, ws2.id)

    def echo_date(_m: str, _s: str, user_prompt: str) -> str:
        if "15 June" in user_prompt and "04 November" not in user_prompt:
            return "The handover is on 15 June [S1]."
        if "04 November" in user_prompt and "15 June" not in user_prompt:
            return "The handover is on 04 November [S1]."
        raise AssertionError("Cross-workspace contamination detected!")

    client = MockOllamaClient(echo_date)
    r1 = answer_question(temp_db, ws1.id, "When is the handover?", mode="ask", ollama_client=client, model_name="mock")
    r2 = answer_question(temp_db, ws2.id, "When is the handover?", mode="ask", ollama_client=client, model_name="mock")

    assert "15 June" in (r1.answer or "")
    assert "04 November" in (r2.answer or "")


def test_acceptance_7_add_edit_delete_refresh_twice(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    """Scenario 7: Add, edit, delete files, refresh twice -> current content, no stale or duplicate results."""
    docs = tmp_path / "s7"
    docs.mkdir()
    f_edit = docs / "brief.txt"
    f_del = docs / "old.txt"
    f_edit.write_text("Version 1 handover is 15 June.\n", encoding="utf-8")
    f_del.write_text("Obsolete vendor: OldCorp.\n", encoding="utf-8")

    ws = temp_db.create_workspace("S7", str(docs))
    refresh_workspace(temp_db, ws.id)

    # Modify, delete, add
    f_edit.write_text("Version 2 handover is 28 June.\n", encoding="utf-8")
    f_del.unlink()
    (docs / "added.txt").write_text("Added clause: NewPartner.\n", encoding="utf-8")

    # Refresh twice
    refresh_workspace(temp_db, ws.id)
    count1 = temp_db.get_passage_count(ws.id)
    s_second = refresh_workspace(temp_db, ws.id)
    count2 = temp_db.get_passage_count(ws.id)

    assert count1 == count2 == 2
    assert s_second.unchanged == 2
    assert search_passages(temp_db, ws.id, '"15 June"') == []
    assert search_passages(temp_db, ws.id, '"Version 1"') == []
    assert search_passages(temp_db, ws.id, "OldCorp") == []
    assert len(search_passages(temp_db, ws.id, "28 June")) == 1
    assert len(search_passages(temp_db, ws.id, "NewPartner")) == 1


def test_acceptance_8_image_only_pdf_and_corrupt_doc(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    """Scenario 8: Image-only PDF and corrupt document show statuses while other files remain searchable."""
    docs = tmp_path / "s8"
    docs.mkdir()
    make_image_only_pdf(docs / "scanned_addendum.pdf")
    (docs / "corrupt.docx").write_bytes(b"corrupt docx bytes")
    (docs / "valid.txt").write_text("Project sponsor is David Kim.\n", encoding="utf-8")

    ws = temp_db.create_workspace("S8", str(docs))
    refresh_workspace(temp_db, ws.id)

    statuses = {f.filename: f.status for f in temp_db.list_files(ws.id)}
    assert statuses["scanned_addendum.pdf"] == "needs_ocr"
    assert statuses["corrupt.docx"] == "failed"
    assert statuses["valid.txt"] == "indexed"

    hits = search_passages(temp_db, ws.id, "David Kim")
    assert len(hits) == 1
    assert hits[0].filename == "valid.txt"


def test_acceptance_9_without_ollama_search_excerpts_and_open_original(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    """Scenario 9: Run without Ollama -> search, excerpts, and opening originals remain available."""
    docs = tmp_path / "s9"
    docs.mkdir()
    brief = docs / "brief.txt"
    brief.write_text("The handover is on 15 June.\n", encoding="utf-8")

    ws = temp_db.create_workspace("S9", str(docs))
    refresh_workspace(temp_db, ws.id)

    res = answer_question(
        temp_db,
        ws.id,
        "handover",
        mode="ask",
        ollama_client=MockOllamaClient(available=False),
        model_name="",
    )
    assert res.status == "ollama_unavailable"
    assert len(res.results) == 1
    assert "15 June" in res.results[0].content

    # Verify open_original_file invokes Windows os.startfile safely without launching a window during pytest
    with patch("os.startfile") as mock_startfile:
        ok, msg = open_original_file(res.results[0].file_path, workspace_root=ws.folder_path)
        assert ok is True
        assert "brief.txt" in msg
        mock_startfile.assert_called_once_with(str(brief.resolve()))


def test_demo_docs_folder_end_to_end(temp_db: IndexDatabase) -> None:
    """Verify the bundled fictional demo_docs folder indexes and searches cleanly."""
    demo_dir = Path(__file__).resolve().parent.parent / "demo_docs"
    assert demo_dir.is_dir(), "demo_docs folder should exist"

    ws = temp_db.create_workspace("DemoFolder", str(demo_dir))
    summary = refresh_workspace(temp_db, ws.id)
    assert summary.indexed == 6
    assert summary.needs_ocr == 1
    assert summary.failed == 1

    statuses = {f.filename: f.status for f in temp_db.list_files(ws.id)}
    assert statuses["signed_addendum_scan.pdf"] == "needs_ocr"
    assert statuses["corrupt_contract.docx"] == "failed"

    # Both handover sources retrieved
    handover_hits = search_passages(temp_db, ws.id, "When is the handover?", diversify_files=True)
    hit_files = {h.filename for h in handover_hits}
    assert "project_brief.docx" in hit_files
    assert "meeting_notes.md" in hit_files

    # Exact identifier ranking
    doc_hits = search_passages(temp_db, ws.id, "DOC-104")
    assert doc_hits and "DOC-104" in doc_hits[0].content
    assert doc_hits[0].filename in {"project_brief.docx", "status_tracker.csv", "meeting_notes.md"}

    status_hits = search_passages(temp_db, ws.id, "delivery_status")
    assert status_hits and "delivery_status" in status_hits[0].content
    assert status_hits[0].filename in {"status_tracker.csv", "project_brief.docx", "meeting_notes.md"}

