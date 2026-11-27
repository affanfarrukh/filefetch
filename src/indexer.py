"""Incremental recursive folder indexer with failure-safe refresh."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from src.config import IGNORED_DIR_NAMES, SUPPORTED_EXTENSIONS
from src.database import IndexDatabase
from src.embeddings import index_workspace_embeddings
from src.extractors import extract_file
from src.models import IndexedFile, RefreshSummary


def _norm_key(path_str: str) -> str:
    return os.path.normcase(os.path.abspath(path_str))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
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


def refresh_workspace(
    db: IndexDatabase,
    workspace_id: int,
    *,
    ollama_client=None,
) -> RefreshSummary:
    """Refresh the index for a workspace: add new, update changed, remove deleted, clear failed."""
    ws = db.get_workspace(workspace_id)
    if ws is None:
        raise ValueError(f"Workspace {workspace_id} not found.")

    root = Path(ws.folder_path)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Workspace folder does not exist or is not a directory: {root}")

    summary = RefreshSummary(workspace_id=workspace_id)
    existing_files = db.list_files(workspace_id)
    existing_by_key: dict[str, IndexedFile] = {_norm_key(f.file_path): f for f in existing_files}

    discovered_paths = scan_folder_files(root)
    seen_keys: set[str] = set()

    for file_path in discovered_paths:
        summary.scanned += 1
        resolved = file_path.resolve()
        resolved_str = str(resolved)
        key = _norm_key(resolved_str)
        seen_keys.add(key)

        try:
            rel_path = str(resolved.relative_to(root.resolve()))
        except ValueError:
            rel_path = resolved.name

        ext = resolved.suffix.lower()
        existing = existing_by_key.get(key)

        try:
            stat = resolved.stat()
            size_bytes = int(stat.st_size)
            mtime_ns = int(stat.st_mtime_ns)
        except OSError as exc:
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

        # Unsupported file types: record as skipped without hashing large binaries
        if ext not in SUPPORTED_EXTENSIONS:
            if (
                existing is not None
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

        # Compute content hash so even fast same-timestamp edits are caught
        try:
            content_hash = _sha256_file(resolved)
        except OSError as exc:
            summary.failed += 1
            msg = f"Cannot read file ({exc})"
            summary.errors.append(f"{rel_path}: {msg}")
            db.upsert_file_and_passages(
                workspace_id=workspace_id,
                file_path=resolved_str,
                relative_path=rel_path,
                filename=resolved.name,
                extension=ext,
                size_bytes=size_bytes,
                mtime_ns=mtime_ns,
                content_hash=None,
                status="failed",
                status_message=msg,
                passages=[],
            )
            continue

        if (
            existing is not None
            and existing.content_hash == content_hash
            and existing.size_bytes == size_bytes
            and existing.mtime_ns == mtime_ns
        ):
            summary.unchanged += 1
            if existing.status == "indexed":
                summary.indexed += 1
            elif existing.status == "needs_ocr":
                summary.needs_ocr += 1
            elif existing.status == "skipped":
                summary.skipped += 1
            elif existing.status == "failed":
                summary.failed += 1
            continue

        # Extract new or modified file
        outcome = extract_file(resolved)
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
            passages=outcome.passages if outcome.status == "indexed" else [],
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

    # Remove entries for deleted files
    for key, old_file in existing_by_key.items():
        if key not in seen_keys:
            db.delete_file(old_file.id)
            summary.removed += 1

    # Optionally compute local vector embeddings for new/changed passages if an embedding model is installed
    if ollama_client is not None:
        try:
            index_workspace_embeddings(db, workspace_id, ollama_client)
        except Exception:
            pass

    db.update_workspace_last_indexed(workspace_id)
    return summary
