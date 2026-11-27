"""Read-only document extractors preserving precise source locations."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any

from src.config import MAX_TABLE_ROWS_PER_CHUNK, MAX_TEXT_CHUNK_CHARS
from src.models import ExtractedPassage, ExtractionOutcome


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


def extract_pdf(path: Path) -> ExtractionOutcome:
    """Extract text from a text-based PDF, flagging image-only PDFs as needs_ocr."""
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
            # Normalize excessive blank lines while preserving readable structure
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
    """Extract CSV rows with column headers and line ranges using Python's csv module."""
    try:
        text = _read_text_with_fallback(path)
        if not text.strip():
            return ExtractionOutcome(status="skipped", message="CSV file is empty.")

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
            return ExtractionOutcome(status="skipped", message="CSV file has no non-empty rows.")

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
            message=f"Indexed {len(passages)} passage(s) from CSV.",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read CSV ({type(exc).__name__}: {exc})",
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


def extract_file(path: Path) -> ExtractionOutcome:
    """Dispatch extraction by file extension without modifying the source file."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf(path)
    if ext == ".docx":
        return extract_docx(path)
    if ext == ".xlsx":
        return extract_xlsx(path)
    if ext == ".csv":
        return extract_csv(path)
    if ext in {".txt", ".md", ".markdown"}:
        return extract_text_or_markdown(path)
    return ExtractionOutcome(status="skipped", message=f"Unsupported file type ({ext or 'no extension'}).")
