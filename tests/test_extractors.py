"""Unit tests for all document extractors and location preservation."""

from __future__ import annotations

from pathlib import Path

from src.extractors import extract_file
from tests.conftest import make_docx, make_image_only_pdf, make_text_pdf, make_xlsx


def test_extract_pdf_preserves_page_numbers(tmp_path: Path) -> None:
    pdf_path = tmp_path / "brief.pdf"
    make_text_pdf(
        pdf_path,
        [
            ["Project handover is scheduled for 15 June."],
            ["Escalation contact is David Kim."],
        ],
    )
    outcome = extract_file(pdf_path)
    assert outcome.status == "indexed"
    assert len(outcome.passages) == 2
    assert "Page 1" in outcome.passages[0].location
    assert "15 June" in outcome.passages[0].content
    assert "Page 2" in outcome.passages[1].location
    assert "David Kim" in outcome.passages[1].content


def test_extract_image_only_pdf_flagged_needs_ocr(tmp_path: Path) -> None:
    pdf_path = tmp_path / "scan.pdf"
    make_image_only_pdf(pdf_path)
    outcome = extract_file(pdf_path)
    assert outcome.status == "needs_ocr"
    assert outcome.passages == []
    assert "ocr" in outcome.message.lower()


def test_extract_docx_preserves_headings_paragraphs_and_tables(tmp_path: Path) -> None:
    docx_path = tmp_path / "spec.docx"
    make_docx(
        docx_path,
        sections=[
            ("Timeline", ["The handover is on 15 June."]),
        ],
        tables=[
            (
                "Deliverables",
                [
                    ["Code", "Owner", "delivery_status"],
                    ["DOC-104", "Priya Nair", "Approved"],
                ],
            )
        ],
    )
    outcome = extract_file(docx_path)
    assert outcome.status == "indexed"
    locations = [p.location for p in outcome.passages]
    contents = "\n".join(p.content for p in outcome.passages)

    assert any('Heading "Timeline"' in loc and "Paragraph" in loc for loc in locations)
    assert any('Heading "Deliverables"' in loc and "Table 1" in loc for loc in locations)
    assert "DOC-104" in contents
    assert "delivery_status: Approved" in contents


def test_extract_xlsx_preserves_sheet_row_range_and_headers(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "budget.xlsx"
    make_xlsx(
        xlsx_path,
        {
            "Q2 Forecast": [
                ["Cost Center", "Owner", "Reported Amount (USD)"],
                ["Cloud Hosting", "A. Patel", 18500],
                ["Contingency Reserve", "P. Nair", 12000],
            ]
        },
    )
    outcome = extract_file(xlsx_path)
    assert outcome.status == "indexed"
    assert len(outcome.passages) == 1
    p = outcome.passages[0]
    assert 'Sheet "Q2 Forecast"' in p.location
    assert "Rows 2-3" in p.location
    assert "Reported Amount (USD)" in p.location
    assert "Cost Center: Cloud Hosting" in p.content
    assert "Reported Amount (USD): 18500" in p.content


def test_extract_csv_preserves_line_range_and_headers(tmp_path: Path) -> None:
    csv_path = tmp_path / "tracker.csv"
    csv_path.write_text(
        "Document_ID,Owner,delivery_status\nDOC-104,Priya,ready\nDOC-105,Marcus,in_review\n",
        encoding="utf-8",
    )
    outcome = extract_file(csv_path)
    assert outcome.status == "indexed"
    assert len(outcome.passages) == 1
    p = outcome.passages[0]
    assert "Lines 2-3" in p.location
    assert "delivery_status" in p.location
    assert "Document_ID: DOC-104" in p.content


def test_extract_txt_and_markdown_preserve_line_ranges(tmp_path: Path) -> None:
    md_path = tmp_path / "notes.md"
    md_path.write_text("# Decisions\nLine two content.\n\n## Follow-up\nLine five content.\n", encoding="utf-8")
    md_out = extract_file(md_path)
    assert md_out.status == "indexed"
    assert any('Section "Decisions"' in p.location and "Lines 1-" in p.location for p in md_out.passages)
    assert any('Section "Follow-up"' in p.location and "Lines 4-" in p.location for p in md_out.passages)

    txt_path = tmp_path / "plain.txt"
    txt_path.write_text("First line\nSecond line\nThird line\n", encoding="utf-8")
    txt_out = extract_file(txt_path)
    assert txt_out.status == "indexed"
    assert "Lines 1-3" in txt_out.passages[0].location


def test_extract_corrupt_files_return_failed(tmp_path: Path) -> None:
    bad_docx = tmp_path / "corrupt.docx"
    bad_docx.write_bytes(b"not a valid zip file")
    out_docx = extract_file(bad_docx)
    assert out_docx.status == "failed"
    assert out_docx.passages == []

    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"%PDF-corrupt-garbage")
    out_pdf = extract_file(bad_pdf)
    assert out_pdf.status == "failed"
    assert out_pdf.passages == []
