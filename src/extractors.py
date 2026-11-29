"""Read-only document extractors preserving precise source locations."""

from __future__ import annotations

import csv
import email
import email.policy
from html.parser import HTMLParser
import io
import re
import threading
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from src.config import (
    IMAGE_EXTENSIONS,
    MAX_TABLE_ROWS_PER_CHUNK,
    MAX_TEXT_CHUNK_CHARS,
    PLAIN_TEXT_EXTENSIONS,
)
from src.models import ExtractedPassage, ExtractionOutcome

# PDFium C library is not thread-safe across concurrent document loads in-process
_PDFIUM_LOCK = threading.Lock()


def _read_text_with_fallback(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value).strip()
    return re.sub(r"\s+", " ", text)


def _chunk_text_segments(text: str, max_chars: int = MAX_TEXT_CHUNK_CHARS) -> list[str]:
    """Split a long block of text along paragraph/sentence boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_len = 0
            # Split long paragraph by lines or sentences
            lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
            buf = ""
            for ln in lines:
                if len(ln) > max_chars:
                    if buf:
                        chunks.append(buf)
                        buf = ""
                    for i in range(0, len(ln), max_chars):
                        chunks.append(ln[i : i + max_chars].strip())
                elif buf and len(buf) + 1 + len(ln) > max_chars:
                    chunks.append(buf)
                    buf = ln
                else:
                    buf = f"{buf}\n{ln}" if buf else ln
            if buf:
                chunks.append(buf)
            continue

        added_len = len(para) + (2 if current else 0)
        if current and current_len + added_len > max_chars:
            chunks.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += added_len

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _pdf_page_has_images(page: Any) -> bool:
    """Detect embedded images on a pypdf page safely."""
    try:
        if len(page.images) > 0:
            return True
    except Exception:
        pass
    try:
        resources = page.get("/Resources")
        if resources and "/XObject" in resources:
            xobjects = resources["/XObject"].get_object()
            for obj in xobjects.values():
                resolved = obj.get_object()
                if resolved.get("/Subtype") == "/Image":
                    return True
    except Exception:
        pass
    return False


def _extract_pdf_with_pypdfium2(path: Path) -> ExtractionOutcome:
    """Fast C++ PDFium text extraction (Apache 2.0 / BSD-3), ~10-20x faster than pypdf."""
    import pypdfium2 as pdfium

    with _PDFIUM_LOCK:
        doc = None
        try:
            doc = pdfium.PdfDocument(str(path))
            num_pages = len(doc)
            if num_pages == 0:
                return ExtractionOutcome(status="skipped", message="PDF has 0 pages.")

            passages: list[ExtractedPassage] = []
            has_images = False

            for page_idx in range(1, num_pages + 1):
                page = doc[page_idx - 1]
                textpage = None
                try:
                    textpage = page.get_textpage()
                    raw_text = textpage.get_text_range() or ""
                    text = re.sub(r"\r\n?", "\n", raw_text).strip()
                    if not text:
                        if not has_images:
                            try:
                                # FPDF_PAGEOBJ_IMAGE == 3 in PDFium
                                for obj in page.get_objects(filter=[3], max_depth=2):
                                    has_images = True
                                    break
                            except Exception:
                                pass
                        continue

                    parts = _chunk_text_segments(text)
                    for part_idx, chunk in enumerate(parts, start=1):
                        loc = (
                            f"Page {page_idx}"
                            if len(parts) == 1
                            else f"Page {page_idx} (Part {part_idx})"
                        )
                        passages.append(
                            ExtractedPassage(
                                location=loc,
                                content=chunk,
                                metadata={"page": page_idx, "total_pages": num_pages},
                            )
                        )
                finally:
                    if textpage is not None:
                        try:
                            textpage.close()
                        except Exception:
                            pass
                    try:
                        page.close()
                    except Exception:
                        pass

            if not passages:
                msg = (
                    "Image-only PDF (needs OCR — no extractable text found)."
                    if has_images
                    else "PDF contains no extractable text (needs OCR)."
                )
                return ExtractionOutcome(status="needs_ocr", passages=[], message=msg)

            return ExtractionOutcome(
                status="indexed",
                passages=passages,
                message=f"Indexed {len(passages)} passage(s) across {num_pages} page(s).",
            )
        except Exception as exc:
            err_lower = str(exc).lower()
            if "password" in err_lower or "security" in err_lower:
                return ExtractionOutcome(
                    status="failed",
                    passages=[],
                    message="Password-protected PDF cannot be indexed.",
                )
            return ExtractionOutcome(
                status="failed",
                passages=[],
                message=f"Failed to read PDF ({type(exc).__name__}: {exc})",
            )
        finally:
            if doc is not None:
                try:
                    doc.close()
                except Exception:
                    pass


def _extract_pdf_with_pypdf(path: Path) -> ExtractionOutcome:
    """Pure-Python pypdf fallback extractor."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
                if not decrypted:
                    return ExtractionOutcome(
                        status="failed",
                        message="Password-protected PDF cannot be indexed.",
                    )
            except Exception as exc:
                return ExtractionOutcome(
                    status="failed",
                    message=f"Encrypted PDF cannot be read: {exc}",
                )

        num_pages = len(reader.pages)
        if num_pages == 0:
            return ExtractionOutcome(status="skipped", message="PDF has 0 pages.")

        passages: list[ExtractedPassage] = []
        has_images = False

        for page_idx, page in enumerate(reader.pages, start=1):
            if _pdf_page_has_images(page):
                has_images = True
            raw_text = page.extract_text() or ""
            text = re.sub(r"\r\n?", "\n", raw_text).strip()
            if not text:
                continue

            parts = _chunk_text_segments(text)
            for part_idx, chunk in enumerate(parts, start=1):
                loc = f"Page {page_idx}" if len(parts) == 1 else f"Page {page_idx} (Part {part_idx})"
                passages.append(
                    ExtractedPassage(
                        location=loc,
                        content=chunk,
                        metadata={"page": page_idx, "total_pages": num_pages},
                    )
                )

        if not passages:
            msg = (
                "Image-only PDF (needs OCR — no extractable text found)."
                if has_images
                else "PDF contains no extractable text (needs OCR)."
            )
            return ExtractionOutcome(status="needs_ocr", passages=[], message=msg)

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) across {num_pages} page(s).",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read PDF ({type(exc).__name__}: {exc})",
        )


def extract_pdf(path: Path) -> ExtractionOutcome:
    """Extract text from a text-based PDF, preferring fast pypdfium2 with pypdf fallback."""
    try:
        import pypdfium2  # noqa: F401

        return _extract_pdf_with_pypdfium2(path)
    except ImportError:
        return _extract_pdf_with_pypdf(path)


def _format_docx_location(heading: str | None, detail: str) -> str:
    if heading:
        short_h = heading if len(heading) <= 60 else heading[:57] + "..."
        return f'Heading "{short_h}" — {detail}'
    return detail


def extract_docx(path: Path) -> ExtractionOutcome:
    """Extract paragraphs and tables from a DOCX file in body order, preserving headings."""
    from docx import Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        doc = Document(str(path))
        passages: list[ExtractedPassage] = []
        current_heading: str | None = None
        para_counter = 0
        table_counter = 0

        # Buffer consecutive body paragraphs under the same heading
        buf_texts: list[str] = []
        buf_start_para: int | None = None
        buf_end_para: int | None = None
        buf_heading: str | None = None
        buf_len = 0

        def flush_paragraph_buffer() -> None:
            nonlocal buf_texts, buf_start_para, buf_end_para, buf_heading, buf_len
            if not buf_texts or buf_start_para is None or buf_end_para is None:
                return
            detail = (
                f"Paragraph {buf_start_para}"
                if buf_start_para == buf_end_para
                else f"Paragraphs {buf_start_para}-{buf_end_para}"
            )
            passages.append(
                ExtractedPassage(
                    location=_format_docx_location(buf_heading, detail),
                    content="\n\n".join(buf_texts),
                    metadata={
                        "heading": buf_heading,
                        "paragraph_start": buf_start_para,
                        "paragraph_end": buf_end_para,
                    },
                )
            )
            buf_texts = []
            buf_start_para = None
            buf_end_para = None
            buf_heading = None
            buf_len = 0

        for child in doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                para = Paragraph(child, doc)
                text = para.text.strip()
                if not text:
                    continue
                para_counter += 1
                style_name = (para.style.name if para.style else "") or ""
                is_heading = style_name.lower().startswith("heading") or style_name.lower() == "title"

                if is_heading:
                    flush_paragraph_buffer()
                    current_heading = text
                    # Keep heading text in the next buffer so heading keywords are searchable too
                    buf_heading = current_heading
                    buf_start_para = para_counter
                    buf_end_para = para_counter
                    buf_texts = [text]
                    buf_len = len(text)
                    continue

                if buf_texts and (
                    buf_heading != current_heading
                    or buf_len + 2 + len(text) > MAX_TEXT_CHUNK_CHARS
                ):
                    flush_paragraph_buffer()

                if not buf_texts:
                    buf_heading = current_heading
                    buf_start_para = para_counter
                buf_end_para = para_counter
                buf_texts.append(text)
                buf_len += len(text) + (2 if len(buf_texts) > 1 else 0)

            elif isinstance(child, CT_Tbl):
                flush_paragraph_buffer()
                table_counter += 1
                table = Table(child, doc)
                rows_data: list[tuple[int, list[str]]] = []
                for row_idx, row in enumerate(table.rows, start=1):
                    cells = [_clean_cell(cell.text) for cell in row.cells]
                    if any(cells):
                        rows_data.append((row_idx, cells))

                if not rows_data:
                    continue

                headers: list[str] = []
                data_rows = rows_data
                if len(rows_data) >= 2:
                    first_row_cells = rows_data[0][1]
                    headers = [
                        c if c else f"Column {i + 1}" for i, c in enumerate(first_row_cells)
                    ]
                    data_rows = rows_data[1:]

                header_summary = ", ".join(headers) if headers else ""
                for start in range(0, len(data_rows), MAX_TABLE_ROWS_PER_CHUNK):
                    batch = data_rows[start : start + MAX_TABLE_ROWS_PER_CHUNK]
                    r_start = batch[0][0]
                    r_end = batch[-1][0]
                    row_label = f"Row {r_start}" if r_start == r_end else f"Rows {r_start}-{r_end}"
                    detail = f"Table {table_counter}, {row_label}"
                    if header_summary:
                        detail = f"{detail} (Columns: {header_summary})"

                    lines: list[str] = []
                    if header_summary:
                        lines.append(f"Table {table_counter} Columns: {header_summary}")
                    for r_num, cells in batch:
                        if headers:
                            pairs = [
                                f"{headers[i] if i < len(headers) else f'Column {i + 1}'}: {val}"
                                for i, val in enumerate(cells)
                                if val
                            ]
                            lines.append(f"Row {r_num}: " + " | ".join(pairs))
                        else:
                            lines.append(f"Row {r_num}: " + " | ".join(c for c in cells if c))

                    passages.append(
                        ExtractedPassage(
                            location=_format_docx_location(current_heading, detail),
                            content="\n".join(lines),
                            metadata={
                                "heading": current_heading,
                                "table": table_counter,
                                "row_start": r_start,
                                "row_end": r_end,
                                "headers": headers,
                                "is_tabular": True,
                            },
                        )
                    )

        flush_paragraph_buffer()

        if not passages:
            return ExtractionOutcome(status="skipped", message="Word document has no text content.")

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) from Word document.",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read DOCX ({type(exc).__name__}: {exc})",
        )


def _detect_header_row(rows: list[tuple[int, list[str]]]) -> tuple[list[str], list[tuple[int, list[str]]]]:
    """Identify the header row in a sheet or CSV table."""
    if not rows:
        return [], []
    if len(rows) == 1:
        return [], rows

    # Prefer the first row that contains at least one non-numeric text header
    for idx, (_row_num, cells) in enumerate(rows[:5]):
        non_empty = [c for c in cells if c]
        if not non_empty:
            continue
        text_like = sum(1 for c in non_empty if not re.fullmatch(r"[-+$€£¥,.\d%\s]+", c))
        if len(non_empty) >= 2 and text_like >= 1:
            max_cols = max(len(r[1]) for r in rows)
            headers = [
                cells[i] if i < len(cells) and cells[i] else f"Column {i + 1}"
                for i in range(max_cols)
            ]
            # Trim trailing default columns that are always empty across rows
            used_cols = max(
                (i + 1 for _, r in rows for i, val in enumerate(r) if val),
                default=len(headers),
            )
            return headers[:used_cols], rows[idx + 1 :]

    # Fallback: use the first non-empty row as headers
    first_cells = rows[0][1]
    headers = [c if c else f"Column {i + 1}" for i, c in enumerate(first_cells)]
    return headers, rows[1:]


def extract_xlsx(path: Path) -> ExtractionOutcome:
    """Extract sheets, row ranges, and column headers from an Excel workbook."""
    import openpyxl

    wb = None
    try:
        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        passages: list[ExtractedPassage] = []
        sheet_names = list(wb.sheetnames)

        for sheet_name in sheet_names:
            ws = wb[sheet_name]
            non_empty_rows: list[tuple[int, list[str]]] = []
            for row_num, raw_row in enumerate(ws.iter_rows(values_only=True), start=1):
                cleaned = [_clean_cell(v) for v in raw_row]
                # Strip trailing empty cells
                while cleaned and not cleaned[-1]:
                    cleaned.pop()
                if any(cleaned):
                    non_empty_rows.append((row_num, cleaned))

            if not non_empty_rows:
                continue

            headers, data_rows = _detect_header_row(non_empty_rows)
            if not data_rows:
                # Sheet only had a single row
                r_num, cells = non_empty_rows[0]
                passages.append(
                    ExtractedPassage(
                        location=f'Sheet "{sheet_name}", Row {r_num}',
                        content=f'Sheet "{sheet_name}" Row {r_num}: ' + " | ".join(c for c in cells if c),
                        metadata={
                            "sheet": sheet_name,
                            "row_start": r_num,
                            "row_end": r_num,
                            "headers": headers,
                            "total_data_rows": 1,
                            "is_tabular": True,
                        },
                    )
                )
                continue

            header_summary = ", ".join(headers)
            total_data_rows = len(data_rows)

            for start in range(0, total_data_rows, MAX_TABLE_ROWS_PER_CHUNK):
                batch = data_rows[start : start + MAX_TABLE_ROWS_PER_CHUNK]
                r_start = batch[0][0]
                r_end = batch[-1][0]
                row_range = f"Row {r_start}" if r_start == r_end else f"Rows {r_start}-{r_end}"
                loc = f'Sheet "{sheet_name}", {row_range} (Columns: {header_summary})'

                lines = [f'Sheet: {sheet_name} | Columns: {header_summary}']
                for r_num, cells in batch:
                    pairs = []
                    for i, val in enumerate(cells):
                        if val:
                            col_name = headers[i] if i < len(headers) else f"Column {i + 1}"
                            pairs.append(f"{col_name}: {val}")
                    if pairs:
                        lines.append(f"Row {r_num}: " + " | ".join(pairs))

                passages.append(
                    ExtractedPassage(
                        location=loc,
                        content="\n".join(lines),
                        metadata={
                            "sheet": sheet_name,
                            "row_start": r_start,
                            "row_end": r_end,
                            "headers": headers,
                            "total_data_rows": total_data_rows,
                            "is_tabular": True,
                        },
                    )
                )

        if not passages:
            return ExtractionOutcome(status="skipped", message="Excel workbook has no data rows.")

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) across {len(sheet_names)} sheet(s).",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read XLSX ({type(exc).__name__}: {exc})",
        )
    finally:
        if wb is not None:
            try:
                wb.close()
            except Exception:
                pass


def extract_csv(path: Path) -> ExtractionOutcome:
    """Extract CSV or TSV rows with column headers and line ranges using Python's csv module."""
    is_tsv = path.suffix.lower() == ".tsv"
    label = "TSV" if is_tsv else "CSV"
    try:
        text = _read_text_with_fallback(path)
        if not text.strip():
            return ExtractionOutcome(status="skipped", message=f"{label} file is empty.")

        if is_tsv:
            reader = csv.reader(io.StringIO(text, newline=""), delimiter="\t")
        else:
            sample = text[:4096]
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            except csv.Error:
                dialect = csv.excel
            reader = csv.reader(io.StringIO(text, newline=""), dialect)

        rows: list[tuple[int, list[str]]] = []
        for idx, raw_row in enumerate(reader, start=1):
            cleaned = [_clean_cell(c) for c in raw_row]
            if any(cleaned):
                rows.append((idx, cleaned))

        if not rows:
            return ExtractionOutcome(status="skipped", message=f"{label} file has no non-empty rows.")

        headers, data_rows = _detect_header_row(rows)
        passages: list[ExtractedPassage] = []

        if not data_rows:
            r_num, cells = rows[0]
            passages.append(
                ExtractedPassage(
                    location=f"Line {r_num}",
                    content=f"Line {r_num}: " + " | ".join(c for c in cells if c),
                    metadata={"line_start": r_num, "line_end": r_num, "headers": headers, "is_tabular": True},
                )
            )
        else:
            header_summary = ", ".join(headers)
            total_data_rows = len(data_rows)
            for start in range(0, total_data_rows, MAX_TABLE_ROWS_PER_CHUNK):
                batch = data_rows[start : start + MAX_TABLE_ROWS_PER_CHUNK]
                l_start = batch[0][0]
                l_end = batch[-1][0]
                line_label = f"Line {l_start}" if l_start == l_end else f"Lines {l_start}-{l_end}"
                loc = f"{line_label} (Columns: {header_summary})"

                lines = [f"Columns: {header_summary}"]
                for l_num, cells in batch:
                    pairs = [
                        f"{headers[i] if i < len(headers) else f'Column {i + 1}'}: {val}"
                        for i, val in enumerate(cells)
                        if val
                    ]
                    if pairs:
                        lines.append(f"Line {l_num}: " + " | ".join(pairs))

                passages.append(
                    ExtractedPassage(
                        location=loc,
                        content="\n".join(lines),
                        metadata={
                            "line_start": l_start,
                            "line_end": l_end,
                            "headers": headers,
                            "total_data_rows": total_data_rows,
                            "is_tabular": True,
                        },
                    )
                )

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) from {label}.",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read {label} ({type(exc).__name__}: {exc})",
        )


def extract_text_or_markdown(path: Path) -> ExtractionOutcome:
    """Extract TXT or Markdown files while preserving exact line ranges and headings."""
    try:
        text = _read_text_with_fallback(path)
        if not text.strip():
            return ExtractionOutcome(status="skipped", message="Text file is empty.")

        is_md = path.suffix.lower() in {".md", ".markdown"}
        raw_lines = text.splitlines()
        passages: list[ExtractedPassage] = []

        current_heading: str | None = None
        buf_lines: list[str] = []
        buf_start: int | None = None
        buf_end: int | None = None
        buf_heading: str | None = None
        buf_len = 0

        def flush_buf() -> None:
            nonlocal buf_lines, buf_start, buf_end, buf_heading, buf_len
            if not buf_lines or buf_start is None or buf_end is None:
                return
            content = "\n".join(buf_lines).strip()
            if content:
                line_range = f"Line {buf_start}" if buf_start == buf_end else f"Lines {buf_start}-{buf_end}"
                if is_md and buf_heading:
                    short_h = buf_heading if len(buf_heading) <= 60 else buf_heading[:57] + "..."
                    loc = f'Section "{short_h}" — {line_range}'
                else:
                    loc = line_range
                passages.append(
                    ExtractedPassage(
                        location=loc,
                        content=content,
                        metadata={
                            "line_start": buf_start,
                            "line_end": buf_end,
                            "heading": buf_heading,
                        },
                    )
                )
            buf_lines = []
            buf_start = None
            buf_end = None
            buf_heading = None
            buf_len = 0

        for line_no, raw_line in enumerate(raw_lines, start=1):
            stripped = raw_line.strip()
            if is_md and stripped.startswith("#"):
                heading_match = re.match(r"^#{1,6}\s+(.+)$", stripped)
                if heading_match:
                    flush_buf()
                    current_heading = heading_match.group(1).strip()
                    buf_heading = current_heading
                    buf_start = line_no
                    buf_end = line_no
                    buf_lines = [raw_line]
                    buf_len = len(raw_line)
                    continue

            if not stripped:
                # Paragraph break: flush if buffer is reasonably full
                if buf_lines and buf_len >= MAX_TEXT_CHUNK_CHARS // 2:
                    flush_buf()
                elif buf_lines:
                    buf_lines.append("")
                    buf_end = line_no
                    buf_len += 1
                continue

            if buf_lines and (buf_len + 1 + len(raw_line) > MAX_TEXT_CHUNK_CHARS):
                flush_buf()

            if not buf_lines:
                buf_heading = current_heading
                buf_start = line_no
            buf_end = line_no
            buf_lines.append(raw_line)
            buf_len += len(raw_line) + 1

        flush_buf()

        if not passages:
            return ExtractionOutcome(status="skipped", message="Text file has no extractable content.")

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s).",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read text file ({type(exc).__name__}: {exc})",
        )


def _collect_pptx_shapes(shapes: Any) -> list[Any]:
    """Flatten top-level and grouped shapes on a PowerPoint slide in order."""
    collected: list[Any] = []
    for shape in shapes:
        if getattr(shape, "shapes", None) is not None:
            try:
                collected.extend(_collect_pptx_shapes(shape.shapes))
                continue
            except Exception:
                pass
        collected.append(shape)
    return collected


def _format_slide_location(slide_num: int, title: str | None, extra: str | None = None) -> str:
    base = f"Slide {slide_num}"
    if title:
        short_t = title if len(title) <= 60 else title[:57] + "..."
        base = f'{base} — "{short_t}"'
    if extra:
        return f"{base}, {extra}"
    return base


def extract_pptx(path: Path) -> ExtractionOutcome:
    """Extract slide titles, text boxes, slide tables, and speaker notes from a PPTX deck."""
    from pptx import Presentation

    try:
        prs = Presentation(str(path))
        total_slides = len(prs.slides)
        if total_slides == 0:
            return ExtractionOutcome(status="skipped", message="Presentation has 0 slides.")

        passages: list[ExtractedPassage] = []

        for slide_idx, slide in enumerate(prs.slides, start=1):
            slide_title: str | None = None
            try:
                if slide.shapes.title and slide.shapes.title.text:
                    cleaned_title = re.sub(r"\s+", " ", slide.shapes.title.text).strip()
                    if cleaned_title:
                        slide_title = cleaned_title
            except Exception:
                slide_title = None

            text_blocks: list[str] = []
            if slide_title:
                text_blocks.append(slide_title)

            table_counter = 0
            all_shapes = _collect_pptx_shapes(slide.shapes)

            for shape in all_shapes:
                if getattr(shape, "has_table", False):
                    table_counter += 1
                    tbl = shape.table
                    rows_data: list[tuple[int, list[str]]] = []
                    for r_idx, row in enumerate(tbl.rows, start=1):
                        cells = [_clean_cell(cell.text) for cell in row.cells]
                        if any(cells):
                            rows_data.append((r_idx, cells))

                    if not rows_data:
                        continue

                    headers: list[str] = []
                    data_rows = rows_data
                    if len(rows_data) >= 2:
                        headers = [
                            c if c else f"Column {i + 1}" for i, c in enumerate(rows_data[0][1])
                        ]
                        data_rows = rows_data[1:]

                    header_summary = ", ".join(headers) if headers else ""
                    for start in range(0, len(data_rows), MAX_TABLE_ROWS_PER_CHUNK):
                        batch = data_rows[start : start + MAX_TABLE_ROWS_PER_CHUNK]
                        r_start = batch[0][0]
                        r_end = batch[-1][0]
                        row_label = f"Row {r_start}" if r_start == r_end else f"Rows {r_start}-{r_end}"
                        extra = f"Table {table_counter}, {row_label}"
                        if header_summary:
                            extra = f"{extra} (Columns: {header_summary})"

                        lines: list[str] = []
                        if header_summary:
                            lines.append(f"Slide {slide_idx} Table {table_counter} Columns: {header_summary}")
                        for r_num, cells in batch:
                            if headers:
                                pairs = [
                                    f"{headers[i] if i < len(headers) else f'Column {i + 1}'}: {val}"
                                    for i, val in enumerate(cells)
                                    if val
                                ]
                                lines.append(f"Row {r_num}: " + " | ".join(pairs))
                            else:
                                lines.append(f"Row {r_num}: " + " | ".join(c for c in cells if c))

                        passages.append(
                            ExtractedPassage(
                                location=_format_slide_location(slide_idx, slide_title, extra),
                                content="\n".join(lines),
                                metadata={
                                    "slide": slide_idx,
                                    "total_slides": total_slides,
                                    "title": slide_title,
                                    "table": table_counter,
                                    "row_start": r_start,
                                    "row_end": r_end,
                                    "headers": headers,
                                    "is_tabular": True,
                                },
                            )
                        )
                    continue

                if getattr(shape, "has_text_frame", False):
                    para_lines = [
                        p.text.strip() for p in shape.text_frame.paragraphs if p.text and p.text.strip()
                    ]
                    block = "\n".join(para_lines).strip()
                    if block and block != slide_title:
                        text_blocks.append(block)

            # Speaker notes
            notes_text = ""
            try:
                if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                    notes_text = slide.notes_slide.notes_text_frame.text.strip()
            except Exception:
                notes_text = ""

            slide_body = "\n\n".join(text_blocks).strip()
            if slide_body:
                chunks = _chunk_text_segments(slide_body)
                for part_idx, chunk in enumerate(chunks, start=1):
                    extra = f"Part {part_idx}" if len(chunks) > 1 else None
                    passages.append(
                        ExtractedPassage(
                            location=_format_slide_location(slide_idx, slide_title, extra),
                            content=chunk,
                            metadata={
                                "slide": slide_idx,
                                "total_slides": total_slides,
                                "title": slide_title,
                            },
                        )
                    )

            if notes_text:
                note_chunks = _chunk_text_segments(notes_text)
                for part_idx, chunk in enumerate(note_chunks, start=1):
                    extra = "Speaker Notes" if len(note_chunks) == 1 else f"Speaker Notes (Part {part_idx})"
                    passages.append(
                        ExtractedPassage(
                            location=_format_slide_location(slide_idx, slide_title, extra),
                            content=f"Speaker Notes:\n{chunk}",
                            metadata={
                                "slide": slide_idx,
                                "total_slides": total_slides,
                                "title": slide_title,
                                "is_notes": True,
                            },
                        )
                    )

        if not passages:
            return ExtractionOutcome(status="skipped", message="PowerPoint presentation has no text content.")

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) across {total_slides} slide(s).",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read PPTX ({type(exc).__name__}: {exc})",
        )


def _sheet_rows_to_passages(
    sheet_name: str,
    non_empty_rows: list[tuple[int, list[str]]],
) -> list[ExtractedPassage]:
    """Convert extracted non-empty spreadsheet rows into citation-ready tabular passages."""
    if not non_empty_rows:
        return []

    headers, data_rows = _detect_header_row(non_empty_rows)
    if not data_rows:
        r_num, cells = non_empty_rows[0]
        return [
            ExtractedPassage(
                location=f'Sheet "{sheet_name}", Row {r_num}',
                content=f'Sheet "{sheet_name}" Row {r_num}: ' + " | ".join(c for c in cells if c),
                metadata={
                    "sheet": sheet_name,
                    "row_start": r_num,
                    "row_end": r_num,
                    "headers": headers,
                    "total_data_rows": 1,
                    "is_tabular": True,
                },
            )
        ]

    passages: list[ExtractedPassage] = []
    header_summary = ", ".join(headers)
    total_data_rows = len(data_rows)

    for start in range(0, total_data_rows, MAX_TABLE_ROWS_PER_CHUNK):
        batch = data_rows[start : start + MAX_TABLE_ROWS_PER_CHUNK]
        r_start = batch[0][0]
        r_end = batch[-1][0]
        row_range = f"Row {r_start}" if r_start == r_end else f"Rows {r_start}-{r_end}"
        loc = f'Sheet "{sheet_name}", {row_range} (Columns: {header_summary})'

        lines = [f"Sheet: {sheet_name} | Columns: {header_summary}"]
        for r_num, cells in batch:
            pairs = []
            for i, val in enumerate(cells):
                if val:
                    col_name = headers[i] if i < len(headers) else f"Column {i + 1}"
                    pairs.append(f"{col_name}: {val}")
            if pairs:
                lines.append(f"Row {r_num}: " + " | ".join(pairs))

        passages.append(
            ExtractedPassage(
                location=loc,
                content="\n".join(lines),
                metadata={
                    "sheet": sheet_name,
                    "row_start": r_start,
                    "row_end": r_end,
                    "headers": headers,
                    "total_data_rows": total_data_rows,
                    "is_tabular": True,
                },
            )
        )

    return passages


def _open_xls_workbook_lenient(path: Path) -> Any:
    """Open an .xls workbook with xlrd while skipping broken NAME formula evaluation (thread-safe)."""
    import xlrd
    from xlrd.book import (
        SUPPORTED_VERSIONS,
        XL_WORKBOOK_GLOBALS,
        Book,
        XLRDError,
        biff_text_from_num,
    )

    class _LenientXlsBook(Book):
        def names_epilogue(self) -> None:
            self.name_and_scope_map = {}
            self.name_map = {}

    bk = _LenientXlsBook()
    sink = io.StringIO()
    try:
        bk.biff2_8_load(
            filename=str(path),
            logfile=sink,
            verbosity=0,
            use_mmap=True,
            formatting_info=False,
            on_demand=True,
            ragged_rows=False,
            ignore_workbook_corruption=True,
        )
        biff_version = bk.getbof(XL_WORKBOOK_GLOBALS)
        if not biff_version:
            raise XLRDError("Can't determine file's BIFF version")
        if biff_version not in SUPPORTED_VERSIONS:
            raise XLRDError(f"BIFF version {biff_text_from_num[biff_version]} is not supported")
        bk.biff_version = biff_version
        if biff_version <= 40:
            bk.on_demand = False
            bk.fake_globals_get_sheet()
        elif biff_version == 45:
            bk.on_demand = False
            bk.parse_globals()
        else:
            bk.parse_globals()
            bk._sheet_list = [None for _ in bk._sheet_names]
        bk.nsheets = len(bk._sheet_list)
        if not bk.on_demand:
            bk.release_resources()
        return bk
    except Exception:
        bk.release_resources()
        raise


def extract_xls(path: Path) -> ExtractionOutcome:
    """Extract sheets, row ranges, and column headers from a legacy Excel 97-2003 (.xls) workbook."""
    import xlrd
    from xlrd.formula import FormulaError

    # Handle .xlsx or HTML tables saved with a .xls extension
    try:
        head = path.read_bytes()[:256]
    except Exception as exc:
        return ExtractionOutcome(status="failed", passages=[], message=f"Cannot read XLS ({exc})")
    if not head.strip():
        return ExtractionOutcome(status="skipped", message="Legacy Excel workbook is empty.")
    if zipfile.is_zipfile(path):
        return extract_xlsx(path)
    head_low = head.lstrip()[:64].lower()
    if (
        head_low.startswith(b"<!doctype html")
        or head_low.startswith(b"<html")
        or head_low.startswith(b"<table")
        or b"<html" in head_low
    ):
        return extract_html(path)

    wb = None
    try:
        try:
            wb = xlrd.open_workbook(
                str(path),
                on_demand=True,
                ignore_workbook_corruption=True,
                logfile=io.StringIO(),
            )
        except FormulaError:
            wb = _open_xls_workbook_lenient(path)

        passages: list[ExtractedPassage] = []
        sheet_names = list(wb.sheet_names())

        for sheet_name in sheet_names:
            sheet = wb.sheet_by_name(sheet_name)
            non_empty_rows: list[tuple[int, list[str]]] = []

            for r_idx in range(sheet.nrows):
                cleaned: list[str] = []
                for c_idx in range(sheet.ncols):
                    cell = sheet.cell(r_idx, c_idx)
                    if cell.ctype in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK, xlrd.XL_CELL_ERROR):
                        cleaned.append("")
                    elif cell.ctype == xlrd.XL_CELL_BOOLEAN:
                        cleaned.append("TRUE" if cell.value else "FALSE")
                    elif cell.ctype == xlrd.XL_CELL_DATE:
                        try:
                            dt = xlrd.xldate_as_datetime(cell.value, wb.datemode)
                            if dt.hour == 0 and dt.minute == 0 and dt.second == 0:
                                cleaned.append(dt.strftime("%Y-%m-%d"))
                            else:
                                cleaned.append(dt.strftime("%Y-%m-%d %H:%M:%S"))
                        except Exception:
                            cleaned.append(_clean_cell(cell.value))
                    else:
                        cleaned.append(_clean_cell(cell.value))

                while cleaned and not cleaned[-1]:
                    cleaned.pop()
                if any(cleaned):
                    non_empty_rows.append((r_idx + 1, cleaned))

            try:
                wb.unload_sheet(sheet_name)
            except Exception:
                pass

            passages.extend(_sheet_rows_to_passages(sheet_name, non_empty_rows))

        if not passages:
            return ExtractionOutcome(status="skipped", message="Legacy Excel workbook has no data rows.")

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) across {len(sheet_names)} sheet(s).",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read XLS ({type(exc).__name__}: {exc})",
        )
    finally:
        if wb is not None:
            try:
                wb.release_resources()
            except Exception:
                pass


_HTML_SKIP_TAGS = frozenset({"script", "style", "noscript", "template", "svg"})
_HTML_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_HTML_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "main",
        "header",
        "footer",
        "aside",
        "nav",
        "li",
        "ul",
        "ol",
        "tr",
        "table",
        "blockquote",
        "pre",
        "br",
        "hr",
        "dt",
        "dd",
        "figcaption",
    }
)


class _HTMLSectionParser(HTMLParser):
    """Lightweight stdlib HTML text extractor preserving title, headings, and table rows."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: str = ""
        self.sections: list[tuple[str | None, list[str]]] = []
        self._skip_depth: int = 0
        self._in_title: bool = False
        self._in_heading: bool = False
        self._title_buf: list[str] = []
        self._heading_buf: list[str] = []
        self._current_heading: str | None = None
        self._current_line: list[str] = []
        self._current_blocks: list[str] = []
        self._in_cell: bool = False
        self._row_has_cell: bool = False

    def _flush_line(self) -> None:
        if not self._current_line:
            return
        line = re.sub(r"[ \t]+", " ", "".join(self._current_line)).strip()
        line = re.sub(r"\s*\|\s*", " | ", line).strip(" |")
        if line:
            self._current_blocks.append(line)
        self._current_line = []

    def _flush_section(self) -> None:
        self._flush_line()
        if self._current_blocks:
            self.sections.append((self._current_heading, list(self._current_blocks)))
            self._current_blocks = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _HTML_SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = True
            self._title_buf = []
            return
        if t in _HTML_HEADING_TAGS:
            self._flush_section()
            self._in_heading = True
            self._heading_buf = []
            return
        if t == "tr":
            self._flush_line()
            self._row_has_cell = False
        elif t in ("td", "th"):
            if self._row_has_cell and self._current_line:
                self._current_line.append(" | ")
            self._in_cell = True
            self._row_has_cell = True
        elif t in _HTML_BLOCK_TAGS:
            self._flush_line()

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _HTML_SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = False
            title_text = re.sub(r"\s+", " ", "".join(self._title_buf)).strip()
            if title_text and not self.title:
                self.title = title_text
            return
        if t in _HTML_HEADING_TAGS and self._in_heading:
            self._in_heading = False
            heading_text = re.sub(r"\s+", " ", "".join(self._heading_buf)).strip()
            if heading_text:
                self._current_heading = heading_text
                self._current_blocks.append(heading_text)
            return
        if t in ("td", "th"):
            self._in_cell = False
        elif t == "tr":
            self._flush_line()
            self._row_has_cell = False
        elif t in _HTML_BLOCK_TAGS:
            self._flush_line()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0 or not data:
            return
        if self._in_title:
            self._title_buf.append(data)
            return
        if self._in_heading:
            self._heading_buf.append(data)
            return
        self._current_line.append(data)

    def finalize(self) -> tuple[str, list[tuple[str | None, list[str]]]]:
        self._flush_section()
        return self.title, self.sections


def _extract_html_text_to_passages(html_text: str) -> tuple[str, list[ExtractedPassage]]:
    parser = _HTMLSectionParser()
    parser.feed(html_text)
    parser.close()
    title, sections = parser.finalize()

    passages: list[ExtractedPassage] = []
    part_counter = 0
    for heading, blocks in sections:
        body = "\n\n".join(blocks).strip()
        if not body:
            continue
        chunks = _chunk_text_segments(body)
        for idx, chunk in enumerate(chunks, start=1):
            part_counter += 1
            if heading:
                short_h = heading if len(heading) <= 60 else heading[:57] + "..."
                loc = f'Heading "{short_h}"' if len(chunks) == 1 else f'Heading "{short_h}" (Part {idx})'
            elif title:
                short_t = title if len(title) <= 60 else title[:57] + "..."
                loc = f'Title "{short_t}" — Section {part_counter}'
            else:
                loc = f"Section {part_counter}"
            passages.append(
                ExtractedPassage(
                    location=loc,
                    content=chunk,
                    metadata={"title": title or None, "heading": heading},
                )
            )
    return title, passages


def extract_html(path: Path) -> ExtractionOutcome:
    """Extract readable text, titles, headings, and tables from HTML/HTM files."""
    try:
        raw_text = _read_text_with_fallback(path)
        if not raw_text.strip():
            return ExtractionOutcome(status="skipped", message="HTML file is empty.")

        title, passages = _extract_html_text_to_passages(raw_text)
        if not passages:
            if title:
                passages.append(
                    ExtractedPassage(
                        location=f'Title "{title[:60]}"',
                        content=title,
                        metadata={"title": title},
                    )
                )
            else:
                return ExtractionOutcome(status="skipped", message="HTML file has no readable text content.")

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) from HTML.",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read HTML ({type(exc).__name__}: {exc})",
        )


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def extract_xml(path: Path) -> ExtractionOutcome:
    """Extract structured text content from XML documents safely (no external entity resolution)."""
    try:
        raw_text = _read_text_with_fallback(path)
        if not raw_text.strip():
            return ExtractionOutcome(status="skipped", message="XML file is empty.")

        root = ET.fromstring(raw_text)
        root_name = _local_name(root.tag)

        lines: list[str] = []

        def walk(elem: ET.Element) -> None:
            tag = _local_name(elem.tag)
            text = re.sub(r"\s+", " ", (elem.text or "")).strip()
            children = list(elem)
            if not children:
                if text:
                    lines.append(f"{tag}: {text}")
            else:
                if text:
                    lines.append(f"{tag}: {text}")
                for child in children:
                    walk(child)
                    tail = re.sub(r"\s+", " ", (child.tail or "")).strip()
                    if tail:
                        lines.append(tail)

        walk(root)
        combined = "\n".join(lines).strip()
        if not combined:
            return ExtractionOutcome(status="skipped", message="XML file contains no text content.")

        chunks = _chunk_text_segments(combined)
        passages = [
            ExtractedPassage(
                location=(
                    f"Element <{root_name}>"
                    if len(chunks) == 1
                    else f"Element <{root_name}> (Part {idx})"
                ),
                content=chunk,
                metadata={"root_element": root_name, "part": idx},
            )
            for idx, chunk in enumerate(chunks, start=1)
        ]

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) from XML.",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read XML ({type(exc).__name__}: {exc})",
        )


def extract_rtf(path: Path) -> ExtractionOutcome:
    """Extract clean text from Rich Text Format (.rtf) documents using striprtf."""
    from striprtf.striprtf import rtf_to_text

    try:
        raw_text = _read_text_with_fallback(path)
        stripped = raw_text.lstrip()
        if not stripped:
            return ExtractionOutcome(status="skipped", message="RTF file is empty.")
        if not stripped[:16].lower().startswith("{\\rtf"):
            return ExtractionOutcome(
                status="failed",
                passages=[],
                message="File is not a valid RTF document (missing {\\rtf header).",
            )

        plain = rtf_to_text(raw_text, errors="ignore")
        plain = re.sub(r"\r\n?", "\n", plain)
        plain = re.sub(r"\n{3,}", "\n\n", plain).strip()
        if not plain:
            return ExtractionOutcome(status="skipped", message="RTF document has no text content.")

        chunks = _chunk_text_segments(plain)
        passages = [
            ExtractedPassage(
                location=f"Section {idx}",
                content=chunk,
                metadata={"section": idx},
            )
            for idx, chunk in enumerate(chunks, start=1)
        ]
        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) from RTF.",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read RTF ({type(exc).__name__}: {exc})",
        )


def extract_eml(path: Path) -> ExtractionOutcome:
    """Extract headers, body text (plain or HTML fallback), and attachment names from .eml emails."""
    try:
        raw = path.read_bytes()
        if not raw.strip():
            return ExtractionOutcome(status="skipped", message="EML file is empty.")
        if b"\r\r\n" in raw:
            raw = raw.replace(b"\r\r\n", b"\r\n")

        msg = email.message_from_bytes(raw, policy=email.policy.default)

        def _hdr(name: str) -> str:
            val = msg.get(name)
            return re.sub(r"\s+", " ", str(val)).strip() if val is not None else ""

        subject = _hdr("Subject")
        sender = _hdr("From")
        recipient = _hdr("To")
        cc = _hdr("Cc")
        date_str = _hdr("Date")

        header_lines: list[str] = []
        if subject:
            header_lines.append(f"Subject: {subject}")
        if sender:
            header_lines.append(f"From: {sender}")
        if recipient:
            header_lines.append(f"To: {recipient}")
        if cc:
            header_lines.append(f"Cc: {cc}")
        if date_str:
            header_lines.append(f"Date: {date_str}")

        plain_parts: list[str] = []
        html_parts: list[str] = []
        attachments: list[str] = []

        if msg.is_multipart():
            for part in msg.walk():
                if part.is_multipart():
                    continue
                disposition = (part.get_content_disposition() or "").lower()
                fname = part.get_filename()
                if disposition == "attachment" or fname:
                    if fname:
                        attachments.append(str(fname).strip())
                    continue
                ctype = (part.get_content_type() or "").lower()
                if ctype not in ("text/plain", "text/html"):
                    continue
                try:
                    content = part.get_content()
                except Exception:
                    payload = part.get_payload(decode=True) or b""
                    charset = part.get_content_charset() or "utf-8"
                    try:
                        content = payload.decode(charset, errors="replace")
                    except LookupError:
                        content = payload.decode("utf-8", errors="replace")
                if not isinstance(content, str):
                    continue
                if ctype == "text/plain" and content.strip():
                    plain_parts.append(content.strip())
                elif ctype == "text/html" and content.strip():
                    html_parts.append(content.strip())
        else:
            ctype = (msg.get_content_type() or "text/plain").lower()
            try:
                content = msg.get_content()
            except Exception:
                payload = msg.get_payload(decode=True) or b""
                charset = msg.get_content_charset() or "utf-8"
                try:
                    content = payload.decode(charset, errors="replace")
                except LookupError:
                    content = payload.decode("utf-8", errors="replace")
            if isinstance(content, str) and content.strip():
                if ctype == "text/html":
                    html_parts.append(content.strip())
                else:
                    plain_parts.append(content.strip())

        body_text = "\n\n".join(plain_parts).strip()
        if not body_text and html_parts:
            extracted_html_blocks: list[str] = []
            for h in html_parts:
                _, h_passages = _extract_html_text_to_passages(h)
                extracted_html_blocks.extend(p.content for p in h_passages if p.content)
            body_text = "\n\n".join(extracted_html_blocks).strip()

        if attachments:
            header_lines.append("Attachments: " + ", ".join(dict.fromkeys(attachments)))

        full_sections: list[str] = []
        if header_lines:
            full_sections.append("\n".join(header_lines))
        if body_text:
            full_sections.append(re.sub(r"\r\n?", "\n", body_text))

        combined = "\n\n".join(full_sections).strip()
        if not combined:
            return ExtractionOutcome(status="skipped", message="Email file contains no readable text.")

        short_subj = subject if len(subject) <= 60 else subject[:57] + "..."
        base_loc = f'Email — "{short_subj}"' if short_subj else "Email"

        chunks = _chunk_text_segments(combined)
        passages = [
            ExtractedPassage(
                location=base_loc if len(chunks) == 1 else f"{base_loc} (Part {idx})",
                content=chunk,
                metadata={
                    "subject": subject or None,
                    "from": sender or None,
                    "to": recipient or None,
                    "date": date_str or None,
                },
            )
            for idx, chunk in enumerate(chunks, start=1)
        ]

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) from email.",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read EML ({type(exc).__name__}: {exc})",
        )


_MAX_ODF_CONTENT_BYTES = 100 * 1024 * 1024  # 100 MB zip-bomb safety cap


def _load_odf_content_root(path: Path) -> ET.Element:
    with zipfile.ZipFile(path, "r") as zf:
        try:
            info = zf.getinfo("content.xml")
        except KeyError as exc:
            raise ValueError("Missing content.xml inside OpenDocument archive.") from exc
        if info.file_size > _MAX_ODF_CONTENT_BYTES:
            raise ValueError("OpenDocument content.xml exceeds safety size limit.")
        xml_bytes = zf.read(info)
    return ET.fromstring(xml_bytes)


def _odf_attr(elem: ET.Element, local_attr: str) -> str | None:
    for k, v in elem.attrib.items():
        if _local_name(k) == local_attr:
            return v
    return None


def _odf_element_text(elem: ET.Element) -> str:
    """Collect text recursively from an ODF element, expanding spaces, tabs, and line breaks."""
    parts: list[str] = []

    def _collect(node: ET.Element) -> None:
        lname = _local_name(node.tag)
        if lname == "s":
            try:
                count = min(int(_odf_attr(node, "c") or "1"), 20)
            except ValueError:
                count = 1
            parts.append(" " * max(1, count))
        elif lname == "tab":
            parts.append("\t")
        elif lname == "line-break":
            parts.append("\n")
        else:
            if node.text:
                parts.append(node.text)
            for child in node:
                _collect(child)
                if child.tail:
                    parts.append(child.tail)

    _collect(elem)
    return re.sub(r"[ \t]+\n", "\n", "".join(parts)).strip()


def _extract_odf_table_rows(table_elem: ET.Element, max_repeat_rows: int = 500) -> list[tuple[int, list[str]]]:
    """Extract non-empty (1-based row_num, cells) from an ODF <table:table> element."""
    non_empty_rows: list[tuple[int, list[str]]] = []
    row_cursor = 1

    def _iter_rows(parent: ET.Element) -> list[ET.Element]:
        found: list[ET.Element] = []
        for child in parent:
            lname = _local_name(child.tag)
            if lname == "table-row":
                found.append(child)
            elif lname in ("table-header-rows", "table-row-group"):
                found.extend(_iter_rows(child))
        return found

    for row_elem in _iter_rows(table_elem):
        try:
            row_repeat = int(_odf_attr(row_elem, "number-rows-repeated") or "1")
        except ValueError:
            row_repeat = 1
        row_repeat = max(1, row_repeat)

        cells: list[str] = []
        for cell_elem in row_elem:
            cell_lname = _local_name(cell_elem.tag)
            if cell_lname not in ("table-cell", "covered-table-cell"):
                continue
            try:
                col_repeat = int(_odf_attr(cell_elem, "number-columns-repeated") or "1")
            except ValueError:
                col_repeat = 1
            col_repeat = max(1, col_repeat)

            cell_text = ""
            if cell_lname == "table-cell":
                para_texts = [
                    _odf_element_text(p)
                    for p in cell_elem
                    if _local_name(p.tag) in ("p", "h")
                ]
                cell_text = _clean_cell(" ".join(t for t in para_texts if t))
                if not cell_text:
                    cell_text = _clean_cell(_odf_element_text(cell_elem))

            if cell_text:
                cells.extend([cell_text] * min(col_repeat, 256))
            else:
                if col_repeat <= 256:
                    cells.extend([""] * col_repeat)
                else:
                    break

        while cells and not cells[-1]:
            cells.pop()

        if any(cells):
            for offset in range(min(row_repeat, max_repeat_rows)):
                non_empty_rows.append((row_cursor + offset, list(cells)))
        row_cursor += row_repeat

    return non_empty_rows


def extract_odt(path: Path) -> ExtractionOutcome:
    """Extract headings, paragraphs, lists, and tables from an OpenDocument Text (.odt) file."""
    try:
        root = _load_odf_content_root(path)
        body_text = None
        for elem in root.iter():
            if _local_name(elem.tag) == "text":
                body_text = elem
                break
        if body_text is None:
            return ExtractionOutcome(status="skipped", message="ODT document has no text body.")

        passages: list[ExtractedPassage] = []
        current_heading: str | None = None
        para_counter = 0
        table_counter = 0

        buf_texts: list[str] = []
        buf_start_para: int | None = None
        buf_end_para: int | None = None
        buf_heading: str | None = None
        buf_len = 0

        def flush_buf() -> None:
            nonlocal buf_texts, buf_start_para, buf_end_para, buf_heading, buf_len
            if not buf_texts or buf_start_para is None or buf_end_para is None:
                return
            detail = (
                f"Paragraph {buf_start_para}"
                if buf_start_para == buf_end_para
                else f"Paragraphs {buf_start_para}-{buf_end_para}"
            )
            passages.append(
                ExtractedPassage(
                    location=_format_docx_location(buf_heading, detail),
                    content="\n\n".join(buf_texts),
                    metadata={
                        "heading": buf_heading,
                        "paragraph_start": buf_start_para,
                        "paragraph_end": buf_end_para,
                    },
                )
            )
            buf_texts = []
            buf_start_para = None
            buf_end_para = None
            buf_heading = None
            buf_len = 0

        def add_paragraph(text: str) -> None:
            nonlocal para_counter, buf_start_para, buf_end_para, buf_heading, buf_len
            if not text:
                return
            para_counter += 1
            if buf_texts and (
                buf_heading != current_heading or buf_len + 2 + len(text) > MAX_TEXT_CHUNK_CHARS
            ):
                flush_buf()
            if not buf_texts:
                buf_heading = current_heading
                buf_start_para = para_counter
            buf_end_para = para_counter
            buf_texts.append(text)
            buf_len += len(text) + (2 if len(buf_texts) > 1 else 0)

        def walk_text_container(container: ET.Element) -> None:
            nonlocal current_heading, para_counter, table_counter, buf_heading, buf_start_para, buf_end_para, buf_texts, buf_len
            for child in container:
                lname = _local_name(child.tag)
                if lname == "h":
                    text = _odf_element_text(child)
                    if not text:
                        continue
                    flush_buf()
                    para_counter += 1
                    current_heading = text
                    buf_heading = current_heading
                    buf_start_para = para_counter
                    buf_end_para = para_counter
                    buf_texts = [text]
                    buf_len = len(text)
                elif lname == "p":
                    add_paragraph(_odf_element_text(child))
                elif lname in ("list", "list-item", "section"):
                    walk_text_container(child)
                elif lname == "table":
                    flush_buf()
                    table_counter += 1
                    rows_data = _extract_odf_table_rows(child)
                    if not rows_data:
                        continue
                    headers: list[str] = []
                    data_rows = rows_data
                    if len(rows_data) >= 2:
                        headers = [
                            c if c else f"Column {i + 1}" for i, c in enumerate(rows_data[0][1])
                        ]
                        data_rows = rows_data[1:]
                    header_summary = ", ".join(headers) if headers else ""
                    for start in range(0, len(data_rows), MAX_TABLE_ROWS_PER_CHUNK):
                        batch = data_rows[start : start + MAX_TABLE_ROWS_PER_CHUNK]
                        r_start = batch[0][0]
                        r_end = batch[-1][0]
                        row_label = f"Row {r_start}" if r_start == r_end else f"Rows {r_start}-{r_end}"
                        detail = f"Table {table_counter}, {row_label}"
                        if header_summary:
                            detail = f"{detail} (Columns: {header_summary})"
                        lines: list[str] = []
                        if header_summary:
                            lines.append(f"Table {table_counter} Columns: {header_summary}")
                        for r_num, cells in batch:
                            if headers:
                                pairs = [
                                    f"{headers[i] if i < len(headers) else f'Column {i + 1}'}: {val}"
                                    for i, val in enumerate(cells)
                                    if val
                                ]
                                lines.append(f"Row {r_num}: " + " | ".join(pairs))
                            else:
                                lines.append(f"Row {r_num}: " + " | ".join(c for c in cells if c))
                        passages.append(
                            ExtractedPassage(
                                location=_format_docx_location(current_heading, detail),
                                content="\n".join(lines),
                                metadata={
                                    "heading": current_heading,
                                    "table": table_counter,
                                    "row_start": r_start,
                                    "row_end": r_end,
                                    "headers": headers,
                                    "is_tabular": True,
                                },
                            )
                        )

        walk_text_container(body_text)
        flush_buf()

        if not passages:
            return ExtractionOutcome(status="skipped", message="ODT document has no text content.")

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) from ODT document.",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read ODT ({type(exc).__name__}: {exc})",
        )


def extract_ods(path: Path) -> ExtractionOutcome:
    """Extract sheets, row ranges, and column headers from an OpenDocument Spreadsheet (.ods)."""
    try:
        root = _load_odf_content_root(path)
        spreadsheet = None
        for elem in root.iter():
            if _local_name(elem.tag) == "spreadsheet":
                spreadsheet = elem
                break
        if spreadsheet is None:
            return ExtractionOutcome(status="skipped", message="ODS workbook has no spreadsheet body.")

        passages: list[ExtractedPassage] = []
        sheet_count = 0
        for child in spreadsheet:
            if _local_name(child.tag) != "table":
                continue
            sheet_count += 1
            sheet_name = _odf_attr(child, "name") or f"Sheet{sheet_count}"
            non_empty_rows = _extract_odf_table_rows(child)
            passages.extend(_sheet_rows_to_passages(sheet_name, non_empty_rows))

        if not passages:
            return ExtractionOutcome(status="skipped", message="ODS workbook has no data rows.")

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) across {sheet_count} sheet(s).",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read ODS ({type(exc).__name__}: {exc})",
        )


def extract_odp(path: Path) -> ExtractionOutcome:
    """Extract slides, titles, tables, and speaker notes from an OpenDocument Presentation (.odp)."""
    try:
        root = _load_odf_content_root(path)
        presentation = None
        for elem in root.iter():
            if _local_name(elem.tag) == "presentation":
                presentation = elem
                break
        if presentation is None:
            return ExtractionOutcome(status="skipped", message="ODP file has no presentation body.")

        pages = [child for child in presentation if _local_name(child.tag) == "page"]
        total_slides = len(pages)
        if total_slides == 0:
            return ExtractionOutcome(status="skipped", message="ODP presentation has 0 slides.")

        passages: list[ExtractedPassage] = []

        for slide_idx, page in enumerate(pages, start=1):
            slide_title: str | None = None
            text_blocks: list[str] = []
            notes_blocks: list[str] = []
            table_counter = 0

            for child in page:
                lname = _local_name(child.tag)
                if lname == "notes":
                    for p in child.iter():
                        if _local_name(p.tag) in ("p", "h"):
                            t = _odf_element_text(p)
                            if t:
                                notes_blocks.append(t)
                    continue

                if lname == "frame":
                    pres_class = (_odf_attr(child, "class") or "").lower()
                    frame_tables = [el for el in child if _local_name(el.tag) == "table"]
                    if frame_tables:
                        for tbl_elem in frame_tables:
                            table_counter += 1
                            rows_data = _extract_odf_table_rows(tbl_elem)
                            if not rows_data:
                                continue
                            headers: list[str] = []
                            data_rows = rows_data
                            if len(rows_data) >= 2:
                                headers = [
                                    c if c else f"Column {i + 1}"
                                    for i, c in enumerate(rows_data[0][1])
                                ]
                                data_rows = rows_data[1:]
                            header_summary = ", ".join(headers) if headers else ""
                            for start in range(0, len(data_rows), MAX_TABLE_ROWS_PER_CHUNK):
                                batch = data_rows[start : start + MAX_TABLE_ROWS_PER_CHUNK]
                                r_start = batch[0][0]
                                r_end = batch[-1][0]
                                row_label = (
                                    f"Row {r_start}"
                                    if r_start == r_end
                                    else f"Rows {r_start}-{r_end}"
                                )
                                extra = f"Table {table_counter}, {row_label}"
                                if header_summary:
                                    extra = f"{extra} (Columns: {header_summary})"
                                lines: list[str] = []
                                if header_summary:
                                    lines.append(
                                        f"Slide {slide_idx} Table {table_counter} Columns: {header_summary}"
                                    )
                                for r_num, cells in batch:
                                    if headers:
                                        pairs = [
                                            f"{headers[i] if i < len(headers) else f'Column {i + 1}'}: {val}"
                                            for i, val in enumerate(cells)
                                            if val
                                        ]
                                        lines.append(f"Row {r_num}: " + " | ".join(pairs))
                                    else:
                                        lines.append(
                                            f"Row {r_num}: " + " | ".join(c for c in cells if c)
                                        )
                                passages.append(
                                    ExtractedPassage(
                                        location=_format_slide_location(slide_idx, slide_title, extra),
                                        content="\n".join(lines),
                                        metadata={
                                            "slide": slide_idx,
                                            "total_slides": total_slides,
                                            "title": slide_title,
                                            "table": table_counter,
                                            "row_start": r_start,
                                            "row_end": r_end,
                                            "headers": headers,
                                            "is_tabular": True,
                                        },
                                    )
                                )
                        continue

                    para_lines = [
                        _odf_element_text(p)
                        for p in child.iter()
                        if _local_name(p.tag) in ("p", "h")
                    ]
                    block = "\n".join(t for t in para_lines if t).strip()
                    if not block:
                        continue
                    if pres_class == "title" and slide_title is None:
                        slide_title = re.sub(r"\s+", " ", block).strip()
                        text_blocks.insert(0, slide_title)
                    elif block != slide_title:
                        text_blocks.append(block)

            slide_body = "\n\n".join(text_blocks).strip()
            if slide_body:
                chunks = _chunk_text_segments(slide_body)
                for part_idx, chunk in enumerate(chunks, start=1):
                    extra = f"Part {part_idx}" if len(chunks) > 1 else None
                    passages.append(
                        ExtractedPassage(
                            location=_format_slide_location(slide_idx, slide_title, extra),
                            content=chunk,
                            metadata={
                                "slide": slide_idx,
                                "total_slides": total_slides,
                                "title": slide_title,
                            },
                        )
                    )

            notes_text = "\n\n".join(notes_blocks).strip()
            if notes_text:
                note_chunks = _chunk_text_segments(notes_text)
                for part_idx, chunk in enumerate(note_chunks, start=1):
                    extra = (
                        "Speaker Notes"
                        if len(note_chunks) == 1
                        else f"Speaker Notes (Part {part_idx})"
                    )
                    passages.append(
                        ExtractedPassage(
                            location=_format_slide_location(slide_idx, slide_title, extra),
                            content=f"Speaker Notes:\n{chunk}",
                            metadata={
                                "slide": slide_idx,
                                "total_slides": total_slides,
                                "title": slide_title,
                                "is_notes": True,
                            },
                        )
                    )

        if not passages:
            return ExtractionOutcome(status="skipped", message="ODP presentation has no text content.")

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) across {total_slides} slide(s).",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read ODP ({type(exc).__name__}: {exc})",
        )


import struct

# --- Legacy Office 97-2003 OLE2 Extractors (.ppt and .doc) ---

_PPT_RT_DOCUMENT = 0x03E8
_PPT_RT_SLIDE = 0x03EE
_PPT_RT_NOTES = 0x03F0
_PPT_RT_SLIDE_PERSIST_ATOM = 0x03F3
_PPT_RT_MAIN_MASTER = 0x03F8
_PPT_RT_USER_EDIT_ATOM = 0x0FF5
_PPT_RT_CURRENT_USER_ATOM = 0x0FF6
_PPT_RT_SLIDE_LIST_WITH_TEXT = 0x0FF0
_PPT_RT_TEXT_HEADER_ATOM = 0x0F9F
_PPT_RT_TEXT_CHARS_ATOM = 0x0FA0
_PPT_RT_TEXT_BYTES_ATOM = 0x0FA8
_PPT_RT_PERSIST_PTR_FULL = 0x1771
_PPT_RT_PERSIST_PTR_INCR = 0x1772
_PPT_RT_CRYPT_SESSION10 = 0x2F14
_PPT_ENCRYPTED_HEADER_TOKEN = 0xF3D1C4DF


def _clean_legacy_office_text(text: str) -> str:
    """Normalize line endings and remove stray non-printable control chars from OLE2 text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0b", "\n").replace("\x0c", "\n")
    text = re.sub(r"[\x00-\x08\x0e-\x1f\x7f\ufeff]", "", text)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _iter_ppt_records(data: bytes, start: int = 0, end: int | None = None):
    """Yield (rec_ver, rec_inst, rec_type, body_start, body_end) tuples from an MS-PPT record stream."""
    limit = len(data) if end is None else min(end, len(data))
    pos = start
    while pos + 8 <= limit:
        ver_inst, rec_type, rec_len = struct.unpack_from("<HHI", data, pos)
        if ver_inst == 0 and rec_type == 0 and rec_len == 0:
            break
        body_start = pos + 8
        body_end = body_start + rec_len
        if body_end > limit or rec_len < 0:
            break
        rec_ver = ver_inst & 0x0F
        rec_inst = (ver_inst >> 4) & 0x0FFF
        yield rec_ver, rec_inst, rec_type, body_start, body_end
        pos = body_end


def _collect_ppt_text_atoms(
    data: bytes,
    start: int,
    end: int,
    *,
    skip_masters: bool = True,
    max_depth: int = 16,
) -> list[tuple[int | None, str]]:
    """Collect (text_type, decoded_text) pairs recursively within an MS-PPT container."""
    if max_depth <= 0:
        return []
    results: list[tuple[int | None, str]] = []
    last_text_type: int | None = None

    for rec_ver, _rec_inst, rec_type, b_start, b_end in _iter_ppt_records(data, start, end):
        if skip_masters and rec_type == _PPT_RT_MAIN_MASTER:
            continue
        if rec_type == _PPT_RT_TEXT_HEADER_ATOM and (b_end - b_start) >= 4:
            last_text_type = struct.unpack_from("<I", data, b_start)[0]
        elif rec_type == _PPT_RT_TEXT_CHARS_ATOM:
            raw = data[b_start:b_end]
            if len(raw) % 2 == 1:
                raw = raw[:-1]
            decoded = _clean_legacy_office_text(raw.decode("utf-16-le", errors="replace"))
            if decoded:
                results.append((last_text_type, decoded))
            last_text_type = None
        elif rec_type == _PPT_RT_TEXT_BYTES_ATOM:
            decoded = _clean_legacy_office_text(data[b_start:b_end].decode("cp1252", errors="replace"))
            if decoded:
                results.append((last_text_type, decoded))
            last_text_type = None
        elif rec_ver == 0x0F:
            results.extend(
                _collect_ppt_text_atoms(
                    data,
                    b_start,
                    b_end,
                    skip_masters=skip_masters,
                    max_depth=max_depth - 1,
                )
            )
    return results


def _build_ppt_persist_directory(ppt_stream: bytes, current_user_stream: bytes | None) -> tuple[dict[int, int], int | None]:
    """Resolve latest-revision persist_id -> stream_offset map and document persist_id via UserEditAtom chain."""
    if not current_user_stream or len(current_user_stream) < 20:
        return {}, None

    offset_to_edit: int | None = None
    for _ver, _inst, rtype, b_start, b_end in _iter_ppt_records(current_user_stream):
        if rtype == _PPT_RT_CURRENT_USER_ATOM and (b_end - b_start) >= 16:
            header_token = struct.unpack_from("<I", current_user_stream, b_start + 4)[0]
            if header_token == _PPT_ENCRYPTED_HEADER_TOKEN:
                raise PermissionError("Password-protected PPT cannot be indexed.")
            offset_to_edit = struct.unpack_from("<I", current_user_stream, b_start + 8)[0]
            break

    if offset_to_edit is None or offset_to_edit + 8 > len(ppt_stream):
        return {}, None

    # Walk UserEditAtom chain from newest to oldest, then replay oldest -> newest so latest wins
    edit_chain: list[tuple[int, int]] = []  # (offsetPersistDirectory, docPersistIdRef)
    visited: set[int] = set()
    cur_off = offset_to_edit
    doc_persist_id: int | None = None

    while cur_off and cur_off not in visited and cur_off + 28 <= len(ppt_stream):
        visited.add(cur_off)
        _ver_inst, rtype, rlen = struct.unpack_from("<HHI", ppt_stream, cur_off)
        b_start = cur_off + 8
        if rtype != _PPT_RT_USER_EDIT_ATOM or b_start + rlen > len(ppt_stream) or rlen < 20:
            break
        offset_last_edit = struct.unpack_from("<I", ppt_stream, b_start + 8)[0]
        offset_persist_dir = struct.unpack_from("<I", ppt_stream, b_start + 12)[0]
        doc_ref = struct.unpack_from("<I", ppt_stream, b_start + 16)[0]
        if doc_persist_id is None and doc_ref:
            doc_persist_id = doc_ref
        edit_chain.append((offset_persist_dir, doc_ref))
        cur_off = offset_last_edit

    persist_map: dict[int, int] = {}
    for dir_off, _ in reversed(edit_chain):
        if dir_off + 8 > len(ppt_stream):
            continue
        _ver_inst, rtype, rlen = struct.unpack_from("<HHI", ppt_stream, dir_off)
        b_start = dir_off + 8
        b_end = b_start + rlen
        if rtype not in (_PPT_RT_PERSIST_PTR_FULL, _PPT_RT_PERSIST_PTR_INCR) or b_end > len(ppt_stream):
            continue
        pos = b_start
        while pos + 4 <= b_end:
            entry = struct.unpack_from("<I", ppt_stream, pos)[0]
            pos += 4
            base_id = entry & 0x000FFFFF
            count = (entry >> 20) & 0x0FFF
            if pos + count * 4 > b_end:
                break
            for i in range(count):
                obj_off = struct.unpack_from("<I", ppt_stream, pos)[0]
                pos += 4
                persist_map[base_id + i] = obj_off

    return persist_map, doc_persist_id


def _extract_ppt_slides_from_document_container(
    ppt_stream: bytes,
    doc_start: int,
    doc_end: int,
    persist_map: dict[int, int],
) -> tuple[list[tuple[str | None, list[str]]], list[list[str]]]:
    """Extract ordered slides [(title, blocks)] and notes [blocks] from an RT_Document container."""
    slides_by_persist: dict[int, tuple[str | None, list[str]]] = {}
    slide_order: list[int] = []
    notes_list: list[list[str]] = []

    for rec_ver, rec_inst, rec_type, b_start, b_end in _iter_ppt_records(ppt_stream, doc_start, doc_end):
        if rec_type != _PPT_RT_SLIDE_LIST_WITH_TEXT or rec_ver != 0x0F:
            continue
        if rec_inst == 1:
            # Master slides — skip template placeholders
            continue

        is_notes = rec_inst == 2
        current_pid: int | None = None
        current_title: str | None = None
        current_blocks: list[str] = []
        last_text_type: int | None = None

        def flush_current() -> None:
            nonlocal current_pid, current_title, current_blocks
            if is_notes:
                if current_blocks:
                    notes_list.append(list(current_blocks))
            elif current_pid is not None:
                if current_pid not in slides_by_persist:
                    slide_order.append(current_pid)
                    slides_by_persist[current_pid] = (current_title, list(current_blocks))
                else:
                    old_t, old_b = slides_by_persist[current_pid]
                    slides_by_persist[current_pid] = (old_t or current_title, old_b + list(current_blocks))
            current_pid = None
            current_title = None
            current_blocks = []

        for _cver, _cinst, ctype, cb_start, cb_end in _iter_ppt_records(ppt_stream, b_start, b_end):
            if ctype == _PPT_RT_SLIDE_PERSIST_ATOM and (cb_end - cb_start) >= 4:
                flush_current()
                current_pid = struct.unpack_from("<I", ppt_stream, cb_start)[0]
                last_text_type = None
            elif ctype == _PPT_RT_TEXT_HEADER_ATOM and (cb_end - cb_start) >= 4:
                last_text_type = struct.unpack_from("<I", ppt_stream, cb_start)[0]
            elif ctype == _PPT_RT_TEXT_CHARS_ATOM:
                raw = ppt_stream[cb_start:cb_end]
                if len(raw) % 2 == 1:
                    raw = raw[:-1]
                txt = _clean_legacy_office_text(raw.decode("utf-16-le", errors="replace"))
                if txt:
                    if not is_notes and last_text_type in (0, 6) and current_title is None:
                        current_title = re.sub(r"\s+", " ", txt).strip()
                    current_blocks.append(txt)
                last_text_type = None
            elif ctype == _PPT_RT_TEXT_BYTES_ATOM:
                txt = _clean_legacy_office_text(ppt_stream[cb_start:cb_end].decode("cp1252", errors="replace"))
                if txt:
                    if not is_notes and last_text_type in (0, 6) and current_title is None:
                        current_title = re.sub(r"\s+", " ", txt).strip()
                    current_blocks.append(txt)
                last_text_type = None

        flush_current()

    # Also collect shape textboxes stored directly inside each RT_Slide referenced by slide_order
    ordered_slides: list[tuple[str | None, list[str]]] = []
    for pid in slide_order:
        title, blocks = slides_by_persist[pid]
        seen = set(blocks)
        slide_off = persist_map.get(pid)
        if slide_off is not None and slide_off + 8 <= len(ppt_stream):
            sver_inst, stype, slen = struct.unpack_from("<HHI", ppt_stream, slide_off)
            if stype == _PPT_RT_SLIDE and (sver_inst & 0x0F) == 0x0F:
                extra_atoms = _collect_ppt_text_atoms(ppt_stream, slide_off + 8, slide_off + 8 + slen)
                for ttype, txt in extra_atoms:
                    if txt not in seen:
                        if ttype in (0, 6) and title is None:
                            title = re.sub(r"\s+", " ", txt).strip()
                        blocks.append(txt)
                        seen.add(txt)
        ordered_slides.append((title, blocks))

    return ordered_slides, notes_list


def extract_ppt(path: Path) -> ExtractionOutcome:
    """Extract slide text, titles, and speaker notes from legacy PowerPoint 97-2003 (.ppt) files."""
    import olefile

    # Handle .pptx files that were renamed to .ppt
    if zipfile.is_zipfile(path):
        return extract_pptx(path)

    if not olefile.isOleFile(str(path)):
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message="File is not a valid legacy PowerPoint (.ppt) document.",
        )

    ole = None
    try:
        ole = olefile.OleFileIO(str(path))
        if ole.exists("EncryptedSummary"):
            return ExtractionOutcome(
                status="failed",
                passages=[],
                message="Password-protected PPT cannot be indexed.",
            )
        if not ole.exists("PowerPoint Document"):
            return ExtractionOutcome(
                status="failed",
                passages=[],
                message="OLE2 file is missing the PowerPoint Document stream.",
            )

        ppt_stream = ole.openstream("PowerPoint Document").read()
        current_user_stream = (
            ole.openstream("Current User").read() if ole.exists("Current User") else None
        )

        # Quick encryption check on top-level records
        for _ver, _inst, rtype, _bs, _be in _iter_ppt_records(ppt_stream):
            if rtype == _PPT_RT_CRYPT_SESSION10:
                return ExtractionOutcome(
                    status="failed",
                    passages=[],
                    message="Password-protected PPT cannot be indexed.",
                )

        persist_map, doc_pid = _build_ppt_persist_directory(ppt_stream, current_user_stream)
        slides_data: list[tuple[str | None, list[str]]] = []
        notes_data: list[list[str]] = []

        if doc_pid is not None and doc_pid in persist_map:
            doc_off = persist_map[doc_pid]
            if doc_off + 8 <= len(ppt_stream):
                dver_inst, dtype, dlen = struct.unpack_from("<HHI", ppt_stream, doc_off)
                if dtype == _PPT_RT_DOCUMENT and (dver_inst & 0x0F) == 0x0F:
                    slides_data, notes_data = _extract_ppt_slides_from_document_container(
                        ppt_stream, doc_off + 8, doc_off + 8 + dlen, persist_map
                    )

        # Fallback: walk top-level RT_Document / RT_Slide / RT_Notes containers directly
        if not slides_data:
            fallback_slides: list[tuple[str | None, list[str]]] = []
            seen_blocks: set[str] = set()
            for rver, _rinst, rtype, b_start, b_end in _iter_ppt_records(ppt_stream):
                if rtype == _PPT_RT_MAIN_MASTER:
                    continue
                if rtype == _PPT_RT_DOCUMENT and rver == 0x0F:
                    doc_slides, doc_notes = _extract_ppt_slides_from_document_container(
                        ppt_stream, b_start, b_end, persist_map
                    )
                    if doc_slides:
                        fallback_slides = doc_slides  # later RT_Document supersedes earlier edit
                    if doc_notes:
                        notes_data = doc_notes
                elif rtype == _PPT_RT_SLIDE and rver == 0x0F:
                    atoms = _collect_ppt_text_atoms(ppt_stream, b_start, b_end)
                    title: str | None = None
                    blocks: list[str] = []
                    for ttype, txt in atoms:
                        if txt in seen_blocks:
                            continue
                        seen_blocks.add(txt)
                        if ttype in (0, 6) and title is None:
                            title = re.sub(r"\s+", " ", txt).strip()
                        blocks.append(txt)
                    if blocks:
                        fallback_slides.append((title, blocks))
                elif rtype == _PPT_RT_NOTES and rver == 0x0F:
                    atoms = _collect_ppt_text_atoms(ppt_stream, b_start, b_end)
                    nblocks = [txt for _, txt in atoms if txt not in seen_blocks]
                    seen_blocks.update(nblocks)
                    if nblocks:
                        notes_data.append(nblocks)
            slides_data = fallback_slides

        # Final fallback if unusual record layout had top-level text atoms
        if not slides_data:
            raw_atoms = _collect_ppt_text_atoms(ppt_stream, 0, len(ppt_stream), skip_masters=True)
            deduped: list[str] = []
            seen: set[str] = set()
            for _, txt in raw_atoms:
                if txt not in seen:
                    seen.add(txt)
                    deduped.append(txt)
            if deduped:
                slides_data = [(None, deduped)]

        passages: list[ExtractedPassage] = []
        total_slides = len(slides_data)

        for slide_idx, (slide_title, blocks) in enumerate(slides_data, start=1):
            body = "\n\n".join(blocks).strip()
            if not body:
                continue
            chunks = _chunk_text_segments(body)
            for part_idx, chunk in enumerate(chunks, start=1):
                extra = f"Part {part_idx}" if len(chunks) > 1 else None
                passages.append(
                    ExtractedPassage(
                        location=_format_slide_location(slide_idx, slide_title, extra),
                        content=chunk,
                        metadata={
                            "slide": slide_idx,
                            "total_slides": total_slides,
                            "title": slide_title,
                        },
                    )
                )

        for note_idx, nblocks in enumerate(notes_data, start=1):
            ntext = "\n\n".join(nblocks).strip()
            if not ntext:
                continue
            nchunks = _chunk_text_segments(ntext)
            for part_idx, chunk in enumerate(nchunks, start=1):
                extra = "Speaker Notes" if len(nchunks) == 1 else f"Speaker Notes (Part {part_idx})"
                passages.append(
                    ExtractedPassage(
                        location=_format_slide_location(note_idx, None, extra),
                        content=f"Speaker Notes:\n{chunk}",
                        metadata={"slide": note_idx, "is_notes": True},
                    )
                )

        if not passages:
            return ExtractionOutcome(
                status="skipped",
                message="Legacy PowerPoint (.ppt) presentation has no extractable text content.",
            )

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) across {max(1, total_slides)} slide(s).",
        )
    except PermissionError as exc:
        return ExtractionOutcome(status="failed", passages=[], message=str(exc))
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read PPT ({type(exc).__name__}: {exc})",
        )
    finally:
        if ole is not None:
            try:
                ole.close()
            except Exception:
                pass


def _clean_ms_doc_text(raw_text: str) -> str:
    """Strip Word field instructions (\x13..\x14..\x15), format table cells (\x07), and clean controls."""
    # Remove nested Word field instruction codes while preserving visible display text (\x14 .. \x15)
    out: list[str] = []
    # Stack entries: True = inside field instruction (skip), False = inside field visible result (emit)
    field_stack: list[bool] = []
    for ch in raw_text:
        if ch == "\x13":  # field begin
            field_stack.append(True)
        elif ch == "\x14":  # field separator -> visible result starts
            if field_stack:
                field_stack[-1] = False
        elif ch == "\x15":  # field end
            if field_stack:
                field_stack.pop()
        else:
            if not any(field_stack):
                out.append(ch)

    text = "".join(out)
    # Format Word binary table rows/cells: double \x07 ends a row, single \x07 separates cells
    text = text.replace("\x07\x07", "\n")
    text = text.replace("\x07", " | ")
    # Normalize breaks and remove remaining binary markers (\x01 picture, \x02 footnote ref, etc.)
    text = _clean_legacy_office_text(text)
    # Tidy table row pipes
    cleaned_lines: list[str] = []
    for ln in text.splitlines():
        stripped = ln.strip()
        if "|" in stripped:
            stripped = re.sub(r"\s*\|\s*", " | ", stripped).strip(" |")
        cleaned_lines.append(stripped)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip()


def _extract_ms_doc_piece_table_text(wd: bytes, table_stream: bytes) -> str:
    """Extract text from a Word 97-2003 OLE2 WordDocument + 0Table/1Table via FIB & PlcPcd."""
    if len(wd) < 64:
        return ""

    pos = 32  # End of FibBase
    if pos + 2 > len(wd):
        return ""
    csw = struct.unpack_from("<H", wd, pos)[0]
    pos += 2 + csw * 2

    if pos + 2 > len(wd):
        return ""
    cslw = struct.unpack_from("<H", wd, pos)[0]
    fib_rg_lw_off = pos + 2
    pos += 2 + cslw * 4
    if pos + 2 > len(wd) or cslw < 4:
        return ""

    ccp_text = struct.unpack_from("<I", wd, fib_rg_lw_off + 12)[0]
    ccp_ftn = struct.unpack_from("<I", wd, fib_rg_lw_off + 16)[0] if cslw > 4 else 0
    ccp_hdd = struct.unpack_from("<I", wd, fib_rg_lw_off + 20)[0] if cslw > 5 else 0
    ccp_atn = struct.unpack_from("<I", wd, fib_rg_lw_off + 28)[0] if cslw > 7 else 0
    ccp_edn = struct.unpack_from("<I", wd, fib_rg_lw_off + 32)[0] if cslw > 8 else 0
    ccp_txbx = struct.unpack_from("<I", wd, fib_rg_lw_off + 36)[0] if cslw > 9 else 0
    ccp_hdr_txbx = struct.unpack_from("<I", wd, fib_rg_lw_off + 40)[0] if cslw > 10 else 0

    cb_rg_fclcb = struct.unpack_from("<H", wd, pos)[0]
    fclcb_off = pos + 2
    if cb_rg_fclcb <= 33 or fclcb_off + 34 * 8 > len(wd):
        return ""

    fc_clx, lcb_clx = struct.unpack_from("<II", wd, fclcb_off + 33 * 8)
    if lcb_clx == 0 or fc_clx + lcb_clx > len(table_stream):
        return ""

    clx = table_stream[fc_clx : fc_clx + lcb_clx]
    cpos = 0
    # Skip optional Prc (0x01) entries
    while cpos < len(clx) and clx[cpos] == 0x01:
        if cpos + 3 > len(clx):
            return ""
        cb_grpprl = struct.unpack_from("<H", clx, cpos + 1)[0]
        cpos += 3 + cb_grpprl

    if cpos + 5 > len(clx) or clx[cpos] != 0x02:
        return ""

    pcdt_lcb = struct.unpack_from("<I", clx, cpos + 1)[0]
    plc_start = cpos + 5
    plc_end = min(len(clx), plc_start + pcdt_lcb)
    plc = clx[plc_start:plc_end]
    if len(plc) < 16:
        return ""

    n_pieces = (len(plc) - 4) // 12
    if n_pieces <= 0:
        return ""

    cps = struct.unpack_from(f"<{n_pieces + 1}I", plc, 0)
    pcd_base = (n_pieces + 1) * 4

    pieces_text: list[str] = []
    for i in range(n_pieces):
        char_len = cps[i + 1] - cps[i]
        if char_len <= 0:
            continue
        pcd_off = pcd_base + i * 8
        if pcd_off + 8 > len(plc):
            break
        fc_raw = struct.unpack_from("<I", plc, pcd_off + 2)[0]
        is_compressed = bool(fc_raw & 0x40000000)
        fc = fc_raw & 0x3FFFFFFF
        if is_compressed:
            byte_off = fc // 2
            raw_slice = wd[byte_off : byte_off + char_len]
            pieces_text.append(raw_slice.decode("cp1252", errors="replace"))
        else:
            byte_off = fc
            raw_slice = wd[byte_off : byte_off + char_len * 2]
            if len(raw_slice) % 2 == 1:
                raw_slice = raw_slice[:-1]
            pieces_text.append(raw_slice.decode("utf-16-le", errors="replace"))

    assembled = "".join(pieces_text)
    if ccp_text > 0:
        # Keep main body plus footnotes/comments/endnotes/textboxes (if present)
        extra_ccp = ccp_ftn + ccp_hdd + ccp_atn + ccp_edn + ccp_txbx + ccp_hdr_txbx
        limit = ccp_text + extra_ccp + (1 if extra_ccp > 0 else 0)
        return assembled[:limit]
    return assembled


def extract_doc(path: Path) -> ExtractionOutcome:
    """Extract text and tables from legacy Word 97-2003 (.doc) files (plus RTF/HTML/DOCX-as-.doc)."""
    import olefile

    try:
        head = path.read_bytes()[:512]
    except Exception as exc:
        return ExtractionOutcome(status="failed", passages=[], message=f"Cannot read DOC ({exc})")

    if not head.strip():
        return ExtractionOutcome(status="skipped", message="Word (.doc) file is empty.")

    head_stripped = head.lstrip()
    head_low = head_stripped[:64].lower()

    # Many real-world .doc files are actually RTF, HTML, or DOCX saved with a .doc extension
    if head_low.startswith(b"{\\rtf"):
        return extract_rtf(path)
    if zipfile.is_zipfile(path):
        return extract_docx(path)
    if (
        head_low.startswith(b"<!doctype html")
        or head_low.startswith(b"<html")
        or head_low.startswith(b"<head")
        or head_low.startswith(b"<meta")
        or b"<html" in head_low
    ):
        return extract_html(path)

    if not olefile.isOleFile(str(path)):
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message="File is not a valid legacy Word (.doc) document.",
        )

    ole = None
    try:
        ole = olefile.OleFileIO(str(path))
        if not ole.exists("WordDocument"):
            return ExtractionOutcome(
                status="failed",
                passages=[],
                message="OLE2 file is missing the WordDocument stream.",
            )

        wd = ole.openstream("WordDocument").read()
        if len(wd) < 32:
            return ExtractionOutcome(
                status="failed",
                passages=[],
                message="WordDocument stream is truncated or corrupt.",
            )

        w_ident, n_fib = struct.unpack_from("<HH", wd, 0)
        flags = struct.unpack_from("<H", wd, 10)[0]

        if flags & 0x0100:  # fEncrypted
            return ExtractionOutcome(
                status="failed",
                passages=[],
                message="Password-protected DOC cannot be indexed.",
            )

        raw_text = ""
        # Word 97-2003 (nFib >= 0x00C1): use Piece Table in 0Table / 1Table
        if n_fib >= 0x00C1:
            table_name = "1Table" if (flags & 0x0200) else "0Table"
            if ole.exists(table_name):
                table_stream = ole.openstream(table_name).read()
                raw_text = _extract_ms_doc_piece_table_text(wd, table_stream)

        # Fallback for Word 6.0 / 95 (nFib < 0x00C1) or simple flat text range
        if not raw_text and len(wd) >= 0x20:
            fc_min, fc_mac = struct.unpack_from("<II", wd, 0x18)
            if 0 < fc_min < fc_mac <= len(wd):
                raw_text = wd[fc_min:fc_mac].decode("cp1252", errors="replace")

        cleaned = _clean_ms_doc_text(raw_text)
        if not cleaned:
            return ExtractionOutcome(
                status="skipped",
                message="Legacy Word (.doc) document has no extractable text content.",
            )

        chunks = _chunk_text_segments(cleaned)
        passages = [
            ExtractedPassage(
                location=f"Section {idx}",
                content=chunk,
                metadata={"section": idx, "w_ident": hex(w_ident), "n_fib": hex(n_fib)},
            )
            for idx, chunk in enumerate(chunks, start=1)
        ]

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) from legacy Word (.doc) document.",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read DOC ({type(exc).__name__}: {exc})",
        )
    finally:
        if ole is not None:
            try:
                ole.close()
            except Exception:
                pass


def extract_image_stub(path: Path) -> ExtractionOutcome:
    """Validate an image file during fast-lane indexing and queue it for local offline OCR."""
    from PIL import Image

    try:
        if path.stat().st_size == 0:
            return ExtractionOutcome(status="skipped", passages=[], message="Image file is empty.")
        with Image.open(str(path)) as img:
            img.verify()
        return ExtractionOutcome(
            status="needs_ocr",
            passages=[],
            message="Image file queued for offline OCR.",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read image ({type(exc).__name__}: {exc})",
        )


def extract_file(path: Path) -> ExtractionOutcome:
    """Dispatch extraction by file extension without modifying the source file."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf(path)
    if ext == ".docx":
        return extract_docx(path)
    if ext == ".doc":
        return extract_doc(path)
    if ext == ".pptx":
        return extract_pptx(path)
    if ext == ".ppt":
        return extract_ppt(path)
    if ext == ".xlsx":
        return extract_xlsx(path)
    if ext == ".xls":
        return extract_xls(path)
    if ext in {".csv", ".tsv"}:
        return extract_csv(path)
    if ext in {".html", ".htm"}:
        return extract_html(path)
    if ext == ".xml":
        return extract_xml(path)
    if ext == ".rtf":
        return extract_rtf(path)
    if ext == ".eml":
        return extract_eml(path)
    if ext == ".msg":
        from src.pst_parser import extract_msg

        return extract_msg(path)
    if ext == ".pst":
        from src.pst_parser import extract_pst

        return extract_pst(path)
    if ext == ".odt":
        return extract_odt(path)
    if ext == ".ods":
        return extract_ods(path)
    if ext == ".odp":
        return extract_odp(path)
    if ext in IMAGE_EXTENSIONS:
        return extract_image_stub(path)
    if ext in PLAIN_TEXT_EXTENSIONS:
        return extract_text_or_markdown(path)
    return ExtractionOutcome(status="skipped", message=f"Unsupported file type ({ext or 'no extension'}).")
