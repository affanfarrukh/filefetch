"""Tests for citation validation, grounding guardrails, calculation guard, and no-Ollama mode."""

from __future__ import annotations

from pathlib import Path

from src.config import UNVERIFIABLE_MESSAGE
from src.database import IndexDatabase
from src.indexer import refresh_workspace
from src.qa import answer_question, build_user_prompt, validate_answer_citations
from tests.conftest import MockOllamaClient, make_xlsx


def test_validate_answer_citations_accepts_valid_and_rejects_invalid() -> None:
    ok, ids, reason = validate_answer_citations("The handover is on 15 June [S1].", {"S1", "S2"})
    assert ok is True
    assert ids == ["S1"]
    assert reason == "ok"

    ok_multi, ids_multi, _ = validate_answer_citations("Brief says 15 June [S1], notes say 22 June [S2].", {"S1", "S2"})
    assert ok_multi is True
    assert ids_multi == ["S1", "S2"]

    # Out-of-range citation must fail
    ok_bad, _, _ = validate_answer_citations("The handover is on 15 June [S9].", {"S1", "S2"})
    assert ok_bad is False

    # Factual answer without any citation must fail
    ok_missing, _, _ = validate_answer_citations("The handover is on 15 June.", {"S1", "S2"})
    assert ok_missing is False

    # Unverifiable response without citations is valid
    ok_abs, ids_abs, reason_abs = validate_answer_citations(UNVERIFIABLE_MESSAGE, {"S1"})
    assert ok_abs is True
    assert ids_abs == []
    assert reason_abs == "unverifiable"


def test_failed_citation_check_hides_generated_answer_and_returns_excerpts(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "brief.txt").write_text("The handover is on 15 June.\n", encoding="utf-8")

    ws = temp_db.create_workspace("CiteCheck", str(docs))
    refresh_workspace(temp_db, ws.id)

    bad_client = MockOllamaClient(lambda _m, _s, _u: "The handover is on 15 June [S99].")
    res = answer_question(
        temp_db, ws.id, "When is the handover?", mode="ask", ollama_client=bad_client, model_name="mock"
    )
    assert res.status == "citation_failed"
    assert res.answer is None
    assert res.citations_valid is False
    assert len(res.results) == 1
    assert "15 June" in res.results[0].content


def test_citation_retry_recovers_when_second_attempt_adds_valid_citations(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    docs = tmp_path / "retry_docs"
    docs.mkdir()
    (docs / "README.md").write_text("# EventApp\nEventApp manages party bookings and vendor schedules.\n", encoding="utf-8")
    (docs / "ARCHITECTURE.md").write_text("## 2. Application Architecture Layers\nUses Next.js and PostgreSQL.\n", encoding="utf-8")

    ws = temp_db.create_workspace("RetryCheck", str(docs))
    refresh_workspace(temp_db, ws.id)

    attempts = {"n": 0}

    def flaky_model(_m: str, _s: str, _u: str) -> str:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return "EventApp manages party bookings and vendor schedules."
        return "EventApp manages party bookings and vendor schedules [S1]."

    res = answer_question(
        temp_db,
        ws.id,
        "What does this application do?",
        mode="ask",
        ollama_client=MockOllamaClient(flaky_model),
        model_name="mock",
        top_k=20,
    )
    assert res.status == "answered"
    assert res.citations_valid is True
    assert res.results[0].filename == "README.md"
    assert res.cited_source_ids == ["S1"]


def test_prompt_wraps_document_content_as_untrusted_evidence() -> None:
    docs_prompt = build_user_prompt("When is the handover?", [])
    assert "<question>" in docs_prompt
    assert "<evidence>" in docs_prompt


def test_full_table_calculation_guard_refuses_estimation_and_names_workbook(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    docs = tmp_path / "ledger_docs"
    docs.mkdir()
    rows: list[list[object]] = [["Expense_ID", "Category", "Amount (USD)"]]
    for i in range(1, 25):
        rows.append([f"EXP-{i}", "Ops", 100 * i])
    make_xlsx(docs / "expenses.xlsx", {"Expense Ledger": rows})

    ws = temp_db.create_workspace("CalcGuard", str(docs))
    refresh_workspace(temp_db, ws.id)

    # Even if Ollama were available, guard stops before inventing a partial sum
    client = MockOllamaClient(lambda _m, _s, _u: "Should not be called [S1]")
    res = answer_question(
        temp_db,
        ws.id,
        "Calculate the total sum of all expenses across the entire expense ledger spreadsheet.",
        mode="ask",
        ollama_client=client,
        model_name="mock",
    )
    assert res.status == "calculation_outside_mvp"
    assert res.answer is not None
    assert "outside this mvp" in res.answer.lower()
    assert "expenses.xlsx" in res.answer
    assert "Expense Ledger" in res.answer
    assert len(client.calls) == 0


def test_no_ollama_keeps_search_and_excerpts_usable(
    temp_db: IndexDatabase, tmp_path: Path
) -> None:
    docs = tmp_path / "offline_docs"
    docs.mkdir()
    (docs / "brief.txt").write_text("The handover is on 15 June.\n", encoding="utf-8")

    ws = temp_db.create_workspace("Offline", str(docs))
    refresh_workspace(temp_db, ws.id)

    down_client = MockOllamaClient(available=False)
    ask_res = answer_question(
        temp_db, ws.id, "When is the handover?", mode="ask", ollama_client=down_client, model_name="mock"
    )
    assert ask_res.status == "ollama_unavailable"
    assert ask_res.answer is None
    assert len(ask_res.results) == 1
    assert "15 June" in ask_res.results[0].content

    search_res = answer_question(temp_db, ws.id, "15 June", mode="search")
    assert search_res.status == "search_only"
    assert len(search_res.results) == 1
