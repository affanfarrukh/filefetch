"""Fast incremental recursive folder indexer with stat-first skip, parallel extraction, progress & cancel."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from src.config import (
    FULL_EMBEDDING_PASSAGE_LIMIT,
    IGNORED_DIR_NAMES,
    IMAGE_EXTENSIONS,
    RACY_MTIME_WINDOW_NS,
    SUPPORTED_EXTENSIONS,
)
from src.database import IndexDatabase
from src.embeddings import index_workspace_embeddings
from src.extractors import extract_file
from src.metadata_extractor import summarize_file_metadata
from src.models import ExtractionOutcome, IndexedFile, RefreshSummary
from src.ocr import extract_image_with_ocr, extract_pdf_with_ocr


def _norm_key(path_str: str) -> str:
    return os.path.normcase(os.path.abspath(path_str))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(262144)  # 256 KB buffer for faster large-file hashing
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_temporary_lock_file(filename: str) -> bool:
    return filename.startswith("~$") or filename.startswith(".~")


def scan_folder_files(root: Path) -> list[Path]:
    """Recursively collect files under root, ignoring system/VCS/cache directories."""
    discovered: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d
            for d in dirnames
            if d.lower() not in IGNORED_DIR_NAMES and not d.startswith(".")
        ]
        dirnames.sort(key=str.lower)
        filenames.sort(key=str.lower)
        for fname in filenames:
            if _is_temporary_lock_file(fname):
                continue
            discovered.append(Path(dirpath) / fname)
    return discovered


def _process_candidate_file(
    resolved: Path,
    rel_path: str,
    size_bytes: int,
    mtime_ns: int,
    existing: IndexedFile | None,
    force_full: bool,
) -> tuple[str, str | None, ExtractionOutcome | None]:
    """Worker-thread helper: hashes & extracts a new or potentially changed supported file."""
    try:
        content_hash = _sha256_file(resolved)
    except OSError as exc:
        return (
            "read_error",
            None,
            ExtractionOutcome(status="failed", passages=[], message=f"Cannot read file ({exc})"),
        )

    if (
        not force_full
        and existing is not None
        and existing.content_hash == content_hash
        and existing.size_bytes == size_bytes
        and existing.mtime_ns == mtime_ns
    ):
        return ("unchanged", content_hash, None)

    outcome = extract_file(resolved)
    return ("extracted", content_hash, outcome)


def refresh_workspace(
    db: IndexDatabase,
    workspace_id: int,
    *,
    ollama_client: Any = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    force_full: bool = False,
) -> RefreshSummary:
    """Refresh the index for a workspace with stat-first fast skip, parallel extraction, and cancel support."""
    ws = db.get_workspace(workspace_id)
    if ws is None:
        raise ValueError(f"Workspace {workspace_id} not found.")

    root = Path(ws.folder_path)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Workspace folder does not exist or is not a directory: {root}")

    root_resolved = root.resolve()
    summary = RefreshSummary(workspace_id=workspace_id)
    existing_files = db.list_files(workspace_id)
    existing_by_key: dict[str, IndexedFile] = {_norm_key(f.file_path): f for f in existing_files}

    def emit(phase: str, current_file: str = "", total_files: int = 0) -> None:
        if on_progress is None:
            return
        pct = round((summary.scanned / total_files) * 100.0, 1) if total_files > 0 else 0.0
        on_progress(
            {
                "workspace_id": workspace_id,
                "phase": phase,
                "scanned": summary.scanned,
                "total_files": total_files,
                "indexed": summary.indexed,
                "unchanged": summary.unchanged,
                "skipped": summary.skipped,
                "needs_ocr": summary.needs_ocr,
                "failed": summary.failed,
                "removed": summary.removed,
                "current_file": current_file,
                "percent": min(100.0, pct),
                "cancelled": summary.cancelled,
            }
        )

    emit("scanning", "", 0)
    discovered_paths = scan_folder_files(root)
    total_files = len(discovered_paths)
    seen_keys: set[str] = set()
    now_ns = time.time_ns()

    pending_extract: list[tuple[Path, str, str, str, int, int, IndexedFile | None]] = []

    def bump_existing_status(ex: IndexedFile) -> None:
        if ex.status == "indexed":
            summary.indexed += 1
        elif ex.status == "needs_ocr":
            summary.needs_ocr += 1
        elif ex.status == "skipped":
            summary.skipped += 1
        elif ex.status == "failed":
            summary.failed += 1

    # Phase 1: Fast filesystem stat pass (instant on 10 GB unchanged folders!)
    for file_path in discovered_paths:
        if cancel_event is not None and cancel_event.is_set():
            summary.cancelled = True
            emit("cancelled", "", total_files)
            return summary

        resolved = file_path.resolve()
        resolved_str = str(resolved)
        key = _norm_key(resolved_str)
        seen_keys.add(key)

        try:
            rel_path = str(resolved.relative_to(root_resolved))
        except ValueError:
            rel_path = resolved.name

        ext = resolved.suffix.lower()
        existing = existing_by_key.get(key)

        try:
            stat = resolved.stat()
            size_bytes = int(stat.st_size)
            mtime_ns = int(stat.st_mtime_ns)
        except OSError as exc:
            summary.scanned += 1
            summary.failed += 1
            msg = f"Cannot access file ({exc})"
            summary.errors.append(f"{rel_path}: {msg}")
            db.upsert_file_and_passages(
                workspace_id=workspace_id,
                file_path=resolved_str,
                relative_path=rel_path,
                filename=resolved.name,
                extension=ext,
                size_bytes=0,
                mtime_ns=0,
                content_hash=None,
                status="failed",
                status_message=msg,
                passages=[],
            )
            continue

        # Unsupported file types: record as skipped without reading file contents
        if ext not in SUPPORTED_EXTENSIONS:
            summary.scanned += 1
            if (
                not force_full
                and existing is not None
                and existing.status == "skipped"
                and existing.size_bytes == size_bytes
                and existing.mtime_ns == mtime_ns
            ):
                summary.unchanged += 1
                summary.skipped += 1
                continue

            db.upsert_file_and_passages(
                workspace_id=workspace_id,
                file_path=resolved_str,
                relative_path=rel_path,
                filename=resolved.name,
                extension=ext,
                size_bytes=size_bytes,
                mtime_ns=mtime_ns,
                content_hash=None,
                status="skipped",
                status_message=f"Unsupported file type ({ext or 'no extension'}).",
                passages=[],
            )
            summary.skipped += 1
            continue

        # Git-style stat-first skip: if size + mtime_ns match and file is older than 2s racy window,
        # skip hashing & extraction completely!
        is_racy = abs(now_ns - mtime_ns) < RACY_MTIME_WINDOW_NS
        if (
            not force_full
            and not is_racy
            and existing is not None
            and existing.size_bytes == size_bytes
            and existing.mtime_ns == mtime_ns
            and existing.content_hash is not None
        ):
            summary.scanned += 1
            summary.unchanged += 1
            bump_existing_status(existing)
            continue

        pending_extract.append((resolved, resolved_str, rel_path, ext, size_bytes, mtime_ns, existing))

    emit("indexing", "", total_files)

    # Phase 2: Parallel read-only extraction of new/changed files (capped workers to keep PC smooth),
    # with sequential SQLite writes on the main thread (zero DB lock contention).
    max_workers = min(4, max(2, (os.cpu_count() or 4) // 2))
    batch_size = 16

    if pending_extract:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for start in range(0, len(pending_extract), batch_size):
                if cancel_event is not None and cancel_event.is_set():
                    summary.cancelled = True
                    emit("cancelled", "", total_files)
                    return summary

                batch = pending_extract[start : start + batch_size]
                futures = [
                    (
                        item,
                        pool.submit(
                            _process_candidate_file,
                            item[0],
                            item[2],
                            item[4],
                            item[5],
                            item[6],
                            force_full,
                        ),
                    )
                    for item in batch
                ]

                for (resolved, resolved_str, rel_path, ext, size_bytes, mtime_ns, existing), fut in futures:
                    if cancel_event is not None and cancel_event.is_set():
                        summary.cancelled = True
                        emit("cancelled", rel_path, total_files)
                        return summary

                    kind, content_hash, outcome = fut.result()
                    summary.scanned += 1

                    if kind == "unchanged" and existing is not None:
                        summary.unchanged += 1
                        bump_existing_status(existing)
                    elif outcome is not None:
                        indexed_passages = outcome.passages if outcome.status == "indexed" else []
                        file_meta = (
                            summarize_file_metadata(indexed_passages)
                            if outcome.status == "indexed" and indexed_passages
                            else {}
                        )
                        db.upsert_file_and_passages(
                            workspace_id=workspace_id,
                            file_path=resolved_str,
                            relative_path=rel_path,
                            filename=resolved.name,
                            extension=ext,
                            size_bytes=size_bytes,
                            mtime_ns=mtime_ns,
                            content_hash=content_hash,
                            status=outcome.status,
                            status_message=outcome.message,
                            passages=indexed_passages,
                            doc_date=file_meta.get("doc_date"),
                            email_sender=file_meta.get("email_sender"),
                            email_recipient=file_meta.get("email_recipient"),
                            email_subject=file_meta.get("email_subject"),
                            email_timestamp=file_meta.get("email_timestamp"),
                            ocr_confidence=file_meta.get("ocr_confidence"),
                            ocr_used=bool(file_meta.get("ocr_used", False)),
                        )
                        if outcome.status == "indexed":
                            summary.indexed += 1
                        elif outcome.status == "needs_ocr":
                            summary.needs_ocr += 1
                        elif outcome.status == "skipped":
                            summary.skipped += 1
                        else:
                            summary.failed += 1
                            summary.errors.append(f"{rel_path}: {outcome.message}")

                    emit("indexing", rel_path, total_files)

    # Phase 3: Remove entries for deleted files (only when scan was not cancelled)
    for key, old_file in existing_by_key.items():
        if key not in seen_keys:
            db.delete_file(old_file.id)
            summary.removed += 1

    # Phase 4: Upfront full-corpus embeddings ONLY for workspaces <= FULL_EMBEDDING_PASSAGE_LIMIT.
    # Larger workspaces (e.g. 10 GB / 50k+ passages) finish FTS5 immediately and automatically use
    # fast two-stage semantic reranking at query time!
    if ollama_client is not None and not (cancel_event is not None and cancel_event.is_set()):
        total_passages = db.get_passage_count(workspace_id)
        if 0 < total_passages <= FULL_EMBEDDING_PASSAGE_LIMIT:
            emit("embedding", "Generating local search embeddings...", total_files)
            try:
                index_workspace_embeddings(db, workspace_id, ollama_client)
            except Exception:
                pass

    db.update_workspace_last_indexed(workspace_id)
    emit("done", "", total_files)
    return summary


def run_workspace_ocr(
    db: IndexDatabase,
    workspace_id: int,
    *,
    languages: list[str] | None = None,
    ollama_client: Any = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Resumable offline OCR queue for all needs_ocr PDFs and images in a workspace.

    Each file is committed to SQLite immediately upon completion so stopping or closing
    the app mid-batch resumes cleanly from the remaining needs_ocr files next time.
    """
    ws = db.get_workspace(workspace_id)
    if ws is None:
        raise ValueError(f"Workspace {workspace_id} not found.")

    queue = db.list_files_needing_ocr(workspace_id)
    total = len(queue)
    processed = 0
    indexed = 0
    skipped = 0
    failed = 0
    cancelled = False
    errors: list[str] = []

    def emit(
        phase: str,
        current_file: str = "",
        detail: str = "",
        done_count: int | None = None,
    ) -> None:
        if on_progress is None:
            return
        cur = processed if done_count is None else done_count
        pct = round((cur / total) * 100.0, 1) if total > 0 else 100.0
        on_progress(
            {
                "workspace_id": workspace_id,
                "phase": phase,
                "processed": cur,
                "total_files": total,
                "indexed": indexed,
                "skipped": skipped,
                "failed": failed,
                "current_file": current_file,
                "detail": detail,
                "percent": min(100.0, pct),
                "cancelled": cancelled,
            }
        )

    if total == 0:
        emit("done", "", "No files need OCR in this workspace.", 0)
        return {
            "workspace_id": workspace_id,
            "total_files": 0,
            "processed": 0,
            "indexed": 0,
            "skipped": 0,
            "failed": 0,
            "cancelled": False,
            "errors": [],
        }

    emit("running", "", f"Starting offline OCR for {total} file(s)...", 0)

    for rec in queue:
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            emit("cancelled", rec.relative_path, "OCR paused by user (progress saved).")
            break

        file_path = Path(rec.file_path)
        ext = rec.extension.lower()
        emit("running", rec.relative_path, f"Running offline OCR on {rec.filename}...")

        if not file_path.is_file():
            failed += 1
            processed += 1
            msg = "File not found on disk during OCR."
            errors.append(f"{rec.relative_path}: {msg}")
            db.upsert_file_and_passages(
                workspace_id=workspace_id,
                file_path=rec.file_path,
                relative_path=rec.relative_path,
                filename=rec.filename,
                extension=rec.extension,
                size_bytes=rec.size_bytes,
                mtime_ns=rec.mtime_ns,
                content_hash=rec.content_hash,
                status="failed",
                status_message=msg,
                passages=[],
            )
            emit("running", rec.relative_path, msg)
            continue

        if ext == ".pdf":
            def _on_page(page_num: int, total_pages: int) -> None:
                emit(
                    "running",
                    rec.relative_path,
                    f"OCR {rec.filename} — Page {page_num} of {total_pages}",
                )

            outcome = extract_pdf_with_ocr(file_path, languages=languages, on_page=_on_page)
        elif ext in IMAGE_EXTENSIONS:
            outcome = extract_image_with_ocr(file_path, languages=languages)
        else:
            skipped += 1
            processed += 1
            continue

        indexed_passages = outcome.passages if outcome.status == "indexed" else []
        file_meta = (
            summarize_file_metadata(indexed_passages)
            if outcome.status == "indexed" and indexed_passages
            else {}
        )

        # Refresh stat/hash from disk if readable so stat-first skip keeps OCR results on next refresh
        size_bytes = rec.size_bytes
        mtime_ns = rec.mtime_ns
        content_hash = rec.content_hash
        try:
            st = file_path.stat()
            size_bytes = int(st.st_size)
            mtime_ns = int(st.st_mtime_ns)
            if not content_hash:
                content_hash = _sha256_file(file_path)
        except OSError:
            pass

        db.upsert_file_and_passages(
            workspace_id=workspace_id,
            file_path=rec.file_path,
            relative_path=rec.relative_path,
            filename=rec.filename,
            extension=rec.extension,
            size_bytes=size_bytes,
            mtime_ns=mtime_ns,
            content_hash=content_hash,
            status=outcome.status,
            status_message=outcome.message,
            passages=indexed_passages,
            doc_date=file_meta.get("doc_date"),
            email_sender=file_meta.get("email_sender"),
            email_recipient=file_meta.get("email_recipient"),
            email_subject=file_meta.get("email_subject"),
            email_timestamp=file_meta.get("email_timestamp"),
            ocr_confidence=file_meta.get("ocr_confidence"),
            ocr_used=bool(file_meta.get("ocr_used", outcome.status == "indexed")),
        )

        processed += 1
        if outcome.status == "indexed":
            indexed += 1
        elif outcome.status in ("skipped", "needs_ocr"):
            skipped += 1
        else:
            failed += 1
            errors.append(f"{rec.relative_path}: {outcome.message}")

        emit("running", rec.relative_path, outcome.message)

    if not cancelled and indexed > 0 and ollama_client is not None:
        total_passages = db.get_passage_count(workspace_id)
        if 0 < total_passages <= FULL_EMBEDDING_PASSAGE_LIMIT:
            emit("embedding", "", "Updating local search embeddings for OCR text...")
            try:
                index_workspace_embeddings(db, workspace_id, ollama_client)
            except Exception:
                pass

    if not cancelled:
        db.update_workspace_last_indexed(workspace_id)
        emit(
            "done",
            "",
            f"OCR complete: {indexed} indexed, {skipped} skipped, {failed} failed.",
            processed,
        )

    return {
        "workspace_id": workspace_id,
        "total_files": total,
        "processed": processed,
        "indexed": indexed,
        "skipped": skipped,
        "failed": failed,
        "cancelled": cancelled,
        "errors": errors,
    }


def run_workspace_embeddings(
    db: IndexDatabase,
    workspace_id: int,
    ollama_client: Any,
    *,
    embed_model: str | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Resumable background builder for a workspace's memory-mapped semantic vector index."""
    ws = db.get_workspace(workspace_id)
    if ws is None:
        raise ValueError(f"Workspace {workspace_id} not found.")

    detect_fn = getattr(ollama_client, "detect_embedding_model", None)
    model = (embed_model or "").strip() or (detect_fn() if detect_fn else None)
    if not model:
        raise RuntimeError(
            "No local embedding model found in Ollama. Download bge-m3 (multilingual) or nomic-embed-text in Setup & Models."
        )

    embedded = index_workspace_embeddings(
        db,
        workspace_id,
        ollama_client,
        embed_model=model,
        on_progress=on_progress,
        cancel_event=cancel_event,
    )
    cancelled = bool(cancel_event is not None and cancel_event.is_set())
    return {
        "workspace_id": workspace_id,
        "model_name": model,
        "embedded": embedded,
        "total_passages": db.get_passage_count(workspace_id),
        "embedded_passages": db.get_embedding_count(workspace_id, model),
        "cancelled": cancelled,
    }
