"""Shared pytest fixtures and helpers."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Callable

import pytest
from docx import Document
from openpyxl import Workbook
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from src.database import IndexDatabase


class MockOllamaClient:
    """Deterministic fake LLM client for offline unit and acceptance tests."""

    def __init__(
        self,
        response_fn: Callable[[str, str, str], str] | None = None,
        *,
        available: bool = True,
        models: list[str] | None = None,
    ) -> None:
        self._available = available
        self._models = models if models is not None else ["mock-model"]
        self._response_fn = response_fn
        self.calls: list[dict[str, str]] = []

    def is_available(self) -> bool:
        return self._available

    def list_models(self) -> list[str]:
        return list(self._models)

    def generate(self, model: str, system_prompt: str, user_prompt: str) -> str:
        self.calls.append(
            {"model": model, "system_prompt": system_prompt, "user_prompt": user_prompt}
        )
        if not self._available:
            raise RuntimeError("Ollama unavailable")
        if self._response_fn is not None:
            return self._response_fn(model, system_prompt, user_prompt)
        return "I couldn’t verify this from the indexed files."


@pytest.fixture
def temp_db(tmp_path: Path) -> IndexDatabase:
    """Create a fresh SQLite FTS5 database completely outside any test doc folder."""
    db_dir = tmp_path / "_index_storage"
    return IndexDatabase(db_dir / "index.db")


def make_text_pdf(path: Path, pages: list[list[str]]) -> None:
    c = canvas.Canvas(str(path), pagesize=letter)
    for page_lines in pages:
        y = 740
        c.setFont("Helvetica", 11)
        for line in page_lines:
            c.drawString(50, y, line)
            y -= 20
        c.showPage()
    c.save()


def make_image_only_pdf(path: Path) -> None:
    img = Image.new("RGB", (400, 120), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), "SCANNED IMAGE ONLY", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    c = canvas.Canvas(str(path), pagesize=letter)
    c.drawImage(ImageReader(buf), 60, 500, width=320, height=96)
    c.showPage()
    c.save()


def make_docx(
    path: Path,
    *,
    sections: list[tuple[str | None, list[str]]],
    tables: list[tuple[str | None, list[list[str]]]] | None = None,
) -> None:
    doc = Document()
    for heading, paragraphs in sections:
        if heading:
            doc.add_heading(heading, level=1)
        for p in paragraphs:
            doc.add_paragraph(p)
    for heading, rows in tables or []:
        if heading:
            doc.add_heading(heading, level=2)
        tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
        for r_i, row in enumerate(rows):
            for c_i, val in enumerate(row):
                tbl.rows[r_i].cells[c_i].text = val
    doc.save(str(path))


def make_xlsx(path: Path, sheets: dict[str, list[list[object]]]) -> None:
    wb = Workbook()
    first = True
    for sheet_name, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet(title=sheet_name)
        ws.title = sheet_name
        first = False
        for row in rows:
            ws.append(row)
    wb.save(str(path))
    wb.close()
