"""Read-only in-app preview renderer for PDF pages, images, emails, spreadsheets, and text."""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from typing import Any

from src.config import IMAGE_EXTENSIONS, is_subpath
from src.database import IndexDatabase

_PREVIEW_PDFIUM_LOCK = threading.Lock()


def validate_workspace_file(file_path: str, workspace_root: str) -> Path:
    """Resolve and strictly verify file_path lies inside workspace_root (read-only boundary)."""
    target = Path(file_path).expanduser().resolve()
    root = Path(workspace_root).expanduser().resolve()
    if not is_subpath(target, root):
        raise PermissionError("Requested file is outside the active workspace folder.")
    if not target.is_file():
        raise FileNotFoundError(f"File not found on disk: {target.name}")
    return target


def render_pdf_page_png(
    file_path: str,
    workspace_root: str,
    page: int = 1,
    *,
    dpi: int = 150,
) -> tuple[bytes, int, int]:
    """Render a 1-based PDF page to PNG bytes via pypdfium2. Returns (png_bytes, clamped_page, total_pages)."""
    import pypdfium2 as pdfium

    target = validate_workspace_file(file_path, workspace_root)
    if target.suffix.lower() != ".pdf":
        raise ValueError("Requested file is not a PDF.")

    with _PREVIEW_PDFIUM_LOCK:
        doc = None
        try:
            doc = pdfium.PdfDocument(str(target))
            total_pages = len(doc)
            if total_pages == 0:
                raise ValueError("PDF contains 0 pages.")
            clamped = max(1, min(int(page), total_pages))
            pdf_page = doc[clamped - 1]
            bitmap = None
            try:
                scale = max(72, min(dpi, 220)) / 72.0
                bitmap = pdf_page.render(scale=scale)
                pil_img = bitmap.to_pil()
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                return buf.getvalue(), clamped, total_pages
            finally:
                if bitmap is not None:
                    try:
                        bitmap.close()
                    except Exception:
                        pass
                try:
                    pdf_page.close()
                except Exception:
                    pass
        finally:
            if doc is not None:
                try:
                    doc.close()
                except Exception:
                    pass


def render_image_frame_png(
    file_path: str,
    workspace_root: str,
    page: int = 1,
    *,
    max_width: int = 1600,
) -> tuple[bytes, int, int]:
    """Render an image or multi-page TIFF frame to PNG bytes. Returns (png_bytes, clamped_page, total_frames)."""
    from PIL import Image, ImageOps, ImageSequence

    target = validate_workspace_file(file_path, workspace_root)
    if target.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError("Requested file is not a supported image.")

    with Image.open(str(target)) as img:
        frames = list(ImageSequence.Iterator(img))
        total = max(1, len(frames))
        clamped = max(1, min(int(page), total))
        frame = ImageOps.exif_transpose(frames[clamped - 1].copy())
        if frame.mode not in ("RGB", "RGBA", "L"):
            frame = frame.convert("RGB")
        w, h = frame.size
        if w > max_width and max_width > 0:
            new_h = max(1, int(h * (max_width / float(w))))
            frame = frame.resize((max_width, new_h))
        buf = io.BytesIO()
        frame.save(buf, format="PNG")
        return buf.getvalue(), clamped, total


def get_file_preview_payload(
    db: IndexDatabase,
    workspace_id: int,
    file_path: str,
    *,
    passage_id: int | None = None,
    page: int | None = None,
) -> dict[str, Any]:
    """Return structured in-app preview metadata + ordered indexed passages for a workspace file."""
    ws = db.get_workspace(workspace_id)
    if ws is None:
        raise ValueError("Workspace not found.")

    target = validate_workspace_file(file_path, ws.folder_path)
    ext = target.suffix.lower()

    with db.connect() as conn:
        file_row = conn.execute(
            """
            SELECT id, file_path, relative_path, filename, extension, status, status_message,
                   doc_date, email_sender, email_recipient, email_subject, email_timestamp,
                   ocr_confidence, ocr_used
            FROM files
            WHERE workspace_id = ? AND LOWER(file_path) = LOWER(?)
            LIMIT 1
            """,
            (workspace_id, str(target)),
        ).fetchone()

        passages: list[dict[str, Any]] = []
        if file_row is not None:
            p_rows = conn.execute(
                """
                SELECT id, chunk_index, location, content, metadata_json
                FROM passages
                WHERE workspace_id = ? AND file_id = ?
                ORDER BY chunk_index ASC
                LIMIT 250
                """,
                (workspace_id, int(file_row["id"])),
            ).fetchall()
            for r in p_rows:
                meta = json.loads(r["metadata_json"] or "{}")
                passages.append(
                    {
                        "passage_id": int(r["id"]),
                        "chunk_index": int(r["chunk_index"]),
                        "location": str(r["location"]),
                        "content": str(r["content"]),
                        "metadata": meta,
                        "highlighted": (passage_id is not None and int(r["id"]) == int(passage_id)),
                    }
                )

    total_pages = 1
    initial_page = page or 1
    if passage_id is not None and page is None:
        for p in passages:
            if p["passage_id"] == passage_id:
                p_num = p["metadata"].get("page")
                if isinstance(p_num, int) and p_num >= 1:
                    initial_page = p_num
                break

    if ext == ".pdf":
        import pypdfium2 as pdfium

        with _PREVIEW_PDFIUM_LOCK:
            doc = pdfium.PdfDocument(str(target))
            try:
                total_pages = max(1, len(doc))
            finally:
                doc.close()
        preview_kind = "pdf"
    elif ext in IMAGE_EXTENSIONS:
        from PIL import Image

        with Image.open(str(target)) as img:
            total_pages = max(1, getattr(img, "n_frames", 1))
        preview_kind = "image"
    elif ext in {".eml", ".msg", ".pst"}:
        preview_kind = "email"
    elif ext in {".xlsx", ".xls", ".csv", ".tsv", ".ods"}:
        preview_kind = "spreadsheet"
    else:
        preview_kind = "document"

    initial_page = max(1, min(initial_page, total_pages))

    return {
        "preview_kind": preview_kind,
        "file_path": str(target),
        "filename": target.name,
        "relative_path": str(file_row["relative_path"]) if file_row is not None else target.name,
        "extension": ext,
        "total_pages": total_pages,
        "initial_page": initial_page,
        "doc_date": file_row["doc_date"] if file_row is not None else None,
        "email_sender": file_row["email_sender"] if file_row is not None else None,
        "email_recipient": file_row["email_recipient"] if file_row is not None else None,
        "email_subject": file_row["email_subject"] if file_row is not None else None,
        "email_timestamp": file_row["email_timestamp"] if file_row is not None else None,
        "ocr_used": bool(file_row["ocr_used"]) if file_row is not None else False,
        "ocr_confidence": file_row["ocr_confidence"] if file_row is not None else None,
        "passages": passages,
    }
