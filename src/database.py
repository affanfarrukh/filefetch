"""SQLite + FTS5 storage layer with strict workspace isolation."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.models import ExtractedPassage, IndexedFile, Workspace


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class IndexDatabase:
    """Manages workspaces, file tracking, passages, and dual FTS5 indexes."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workspaces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    folder_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_indexed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id INTEGER NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    file_path TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    extension TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    content_hash TEXT,
                    status TEXT NOT NULL,
                    status_message TEXT NOT NULL DEFAULT '',
                    passage_count INTEGER NOT NULL DEFAULT 0,
                    indexed_at TEXT NOT NULL,
                    UNIQUE(workspace_id, file_path)
                );

                CREATE INDEX IF NOT EXISTS idx_files_workspace ON files(workspace_id);
                CREATE INDEX IF NOT EXISTS idx_files_status ON files(workspace_id, status);

                CREATE TABLE IF NOT EXISTS passages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id INTEGER NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    location TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_passages_workspace ON passages(workspace_id);
                CREATE INDEX IF NOT EXISTS idx_passages_file ON passages(file_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
                    content,
                    filename,
                    relative_path,
                    location,
                    workspace_id UNINDEXED,
                    file_id UNINDEXED,
                    tokenize='unicode61'
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts_exact USING fts5(
                    content,
                    filename,
                    relative_path,
                    location,
                    workspace_id UNINDEXED,
                    file_id UNINDEXED,
                    tokenize="unicode61 tokenchars '-_.'"
                );

                CREATE TABLE IF NOT EXISTS passage_embeddings (
                    passage_id INTEGER PRIMARY KEY REFERENCES passages(id) ON DELETE CASCADE,
                    workspace_id INTEGER NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
                    model_name TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector_blob BLOB NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_embeddings_workspace_model
                    ON passage_embeddings(workspace_id, model_name);
                """
            )

    # --- Workspace CRUD ---

    def create_workspace(self, name: str, folder_path: str) -> Workspace:
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("Workspace name cannot be empty.")
        resolved = str(Path(folder_path).expanduser().resolve())
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO workspaces (name, folder_path, created_at)
                VALUES (?, ?, ?)
                """,
                (cleaned_name, resolved, now),
            )
            ws_id = int(cur.lastrowid)
        return Workspace(
            id=ws_id,
            name=cleaned_name,
            folder_path=resolved,
            created_at=now,
            last_indexed_at=None,
        )

    def list_workspaces(self) -> list[Workspace]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, name, folder_path, created_at, last_indexed_at FROM workspaces ORDER BY name COLLATE NOCASE"
            ).fetchall()
        return [
            Workspace(
                id=r["id"],
                name=r["name"],
                folder_path=r["folder_path"],
                created_at=r["created_at"],
                last_indexed_at=r["last_indexed_at"],
            )
            for r in rows
        ]

    def get_workspace(self, workspace_id: int) -> Workspace | None:
        with self.connect() as conn:
            r = conn.execute(
                "SELECT id, name, folder_path, created_at, last_indexed_at FROM workspaces WHERE id = ?",
                (workspace_id,),
            ).fetchone()
        if r is None:
            return None
        return Workspace(
            id=r["id"],
            name=r["name"],
            folder_path=r["folder_path"],
            created_at=r["created_at"],
            last_indexed_at=r["last_indexed_at"],
        )

    def update_workspace_last_indexed(self, workspace_id: int, timestamp: str | None = None) -> None:
        ts = timestamp or utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                "UPDATE workspaces SET last_indexed_at = ? WHERE id = ?",
                (ts, workspace_id),
            )

    def delete_workspace(self, workspace_id: int) -> None:
        with self.connect() as conn:
            # Remove FTS rows explicitly before cascading table deletes
            conn.execute("DELETE FROM passages_fts WHERE workspace_id = ?", (workspace_id,))
            conn.execute("DELETE FROM passages_fts_exact WHERE workspace_id = ?", (workspace_id,))
            conn.execute("DELETE FROM workspaces WHERE id = ?", (workspace_id,))

    # --- File and passage operations ---

    def list_files(self, workspace_id: int) -> list[IndexedFile]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, workspace_id, file_path, relative_path, filename, extension,
                       size_bytes, mtime_ns, content_hash, status, status_message,
                       passage_count, indexed_at
                FROM files
                WHERE workspace_id = ?
                ORDER BY relative_path COLLATE NOCASE
                """,
                (workspace_id,),
            ).fetchall()
        return [
            IndexedFile(
                id=r["id"],
                workspace_id=r["workspace_id"],
                file_path=r["file_path"],
                relative_path=r["relative_path"],
                filename=r["filename"],
                extension=r["extension"],
                size_bytes=r["size_bytes"],
                mtime_ns=r["mtime_ns"],
                content_hash=r["content_hash"],
                status=r["status"],
                status_message=r["status_message"],
                passage_count=r["passage_count"],
                indexed_at=r["indexed_at"],
            )
            for r in rows
        ]

    def get_workspace_status_counts(self, workspace_id: int) -> dict[str, int]:
        counts = {"indexed": 0, "skipped": 0, "needs_ocr": 0, "failed": 0, "total_files": 0, "total_passages": 0}
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt, COALESCE(SUM(passage_count), 0) AS pcnt FROM files WHERE workspace_id = ? GROUP BY status",
                (workspace_id,),
            ).fetchall()
        for r in rows:
            status = r["status"]
            cnt = int(r["cnt"])
            if status in counts:
                counts[status] = cnt
            counts["total_files"] += cnt
            counts["total_passages"] += int(r["pcnt"])
        return counts

    def delete_file(self, file_id: int) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM passages_fts WHERE file_id = ?", (file_id,))
            conn.execute("DELETE FROM passages_fts_exact WHERE file_id = ?", (file_id,))
            conn.execute("DELETE FROM passages WHERE file_id = ?", (file_id,))
            conn.execute("DELETE FROM files WHERE id = ?", (file_id,))

    def upsert_file_and_passages(
        self,
        *,
        workspace_id: int,
        file_path: str,
        relative_path: str,
        filename: str,
        extension: str,
        size_bytes: int,
        mtime_ns: int,
        content_hash: str | None,
        status: str,
        status_message: str,
        passages: list[ExtractedPassage],
    ) -> int:
        """Atomically replace a file's metadata and passages (clearing stale passages on failure)."""
        now = utc_now_iso()
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT id FROM files WHERE workspace_id = ? AND file_path = ?",
                (workspace_id, file_path),
            ).fetchone()

            if existing is not None:
                file_id = int(existing["id"])
                # Always remove previous passages and FTS entries first so stale content never persists
                conn.execute("DELETE FROM passages_fts WHERE file_id = ?", (file_id,))
                conn.execute("DELETE FROM passages_fts_exact WHERE file_id = ?", (file_id,))
                conn.execute("DELETE FROM passages WHERE file_id = ?", (file_id,))
                conn.execute(
                    """
                    UPDATE files
                    SET relative_path = ?, filename = ?, extension = ?,
                        size_bytes = ?, mtime_ns = ?, content_hash = ?,
                        status = ?, status_message = ?, passage_count = ?, indexed_at = ?
                    WHERE id = ?
                    """,
                    (
                        relative_path,
                        filename,
                        extension,
                        size_bytes,
                        mtime_ns,
                        content_hash,
                        status,
                        status_message,
                        len(passages),
                        now,
                        file_id,
                    ),
                )
            else:
                cur = conn.execute(
                    """
                    INSERT INTO files (
                        workspace_id, file_path, relative_path, filename, extension,
                        size_bytes, mtime_ns, content_hash, status, status_message,
                        passage_count, indexed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        workspace_id,
                        file_path,
                        relative_path,
                        filename,
                        extension,
                        size_bytes,
                        mtime_ns,
                        content_hash,
                        status,
                        status_message,
                        len(passages),
                        now,
                    ),
                )
                file_id = int(cur.lastrowid)

            if status == "indexed" and passages:
                for idx, passage in enumerate(passages):
                    meta_json = json.dumps(passage.metadata, ensure_ascii=False)
                    p_cur = conn.execute(
                        """
                        INSERT INTO passages (workspace_id, file_id, chunk_index, location, content, metadata_json)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (workspace_id, file_id, idx, passage.location, passage.content, meta_json),
                    )
                    passage_id = int(p_cur.lastrowid)
                    conn.execute(
                        """
                        INSERT INTO passages_fts (rowid, content, filename, relative_path, location, workspace_id, file_id)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (passage_id, passage.content, filename, relative_path, passage.location, workspace_id, file_id),
                    )
                    conn.execute(
                        """
                        INSERT INTO passages_fts_exact (rowid, content, filename, relative_path, location, workspace_id, file_id)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (passage_id, passage.content, filename, relative_path, passage.location, workspace_id, file_id),
                    )

            return file_id

    def get_tabular_files_summary(self, workspace_id: int) -> list[dict[str, Any]]:
        """Return indexed spreadsheets/CSVs and their sheets/headers for calculation guardrails."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT f.filename, f.relative_path, f.file_path, f.extension, p.metadata_json
                FROM passages p
                JOIN files f ON f.id = p.file_id
                WHERE p.workspace_id = ? AND f.extension IN ('.xlsx', '.csv') AND f.status = 'indexed'
                ORDER BY f.relative_path, p.chunk_index
                """,
                (workspace_id,),
            ).fetchall()

        by_file: dict[str, dict[str, Any]] = {}
        for r in rows:
            rel = r["relative_path"]
            meta = json.loads(r["metadata_json"] or "{}")
            entry = by_file.setdefault(
                rel,
                {
                    "filename": r["filename"],
                    "relative_path": rel,
                    "file_path": r["file_path"],
                    "extension": r["extension"],
                    "sheets": {},
                },
            )
            sheet = meta.get("sheet") or "(CSV)"
            sheet_info = entry["sheets"].setdefault(
                sheet,
                {"headers": meta.get("headers", []), "total_data_rows": meta.get("total_data_rows", 0)},
            )
            if meta.get("total_data_rows", 0) > sheet_info["total_data_rows"]:
                sheet_info["total_data_rows"] = meta["total_data_rows"]
            if meta.get("headers") and not sheet_info["headers"]:
                sheet_info["headers"] = meta["headers"]
        return list(by_file.values())

    def get_passage_count(self, workspace_id: int) -> int:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM passages WHERE workspace_id = ?", (workspace_id,)
            ).fetchone()
        return int(row["cnt"]) if row else 0

    # --- Local Embedding Storage (compact float32 BLOB, zero numpy required) ---

    def list_passages_missing_embeddings(
        self, workspace_id: int, model_name: str
    ) -> list[dict[str, Any]]:
        """Return indexed passages in workspace_id that lack an embedding for model_name."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT p.id AS passage_id, p.file_id, f.filename, p.location, p.content
                FROM passages p
                JOIN files f ON f.id = p.file_id
                LEFT JOIN passage_embeddings e
                    ON e.passage_id = p.id AND e.model_name = ?
                WHERE p.workspace_id = ? AND f.status = 'indexed' AND e.passage_id IS NULL
                ORDER BY p.id ASC
                """,
                (model_name, workspace_id),
            ).fetchall()
        return [dict(r) for r in rows]

    def upsert_passage_embeddings(
        self,
        workspace_id: int,
        model_name: str,
        items: list[tuple[int, int, int, bytes]],
    ) -> None:
        """Store (passage_id, file_id, dim, float32_bytes) embeddings atomically."""
        if not items:
            return
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO passage_embeddings (passage_id, workspace_id, file_id, model_name, dim, vector_blob)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(passage_id) DO UPDATE SET
                    model_name = excluded.model_name,
                    dim = excluded.dim,
                    vector_blob = excluded.vector_blob
                """,
                [
                    (pid, workspace_id, fid, model_name, dim, blob)
                    for pid, fid, dim, blob in items
                ],
            )

    def get_workspace_embeddings(
        self, workspace_id: int, model_name: str
    ) -> list[tuple[int, int, bytes]]:
        """Return (passage_id, dim, vector_blob) rows for workspace_id and model_name."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT passage_id, dim, vector_blob
                FROM passage_embeddings
                WHERE workspace_id = ? AND model_name = ?
                """,
                (workspace_id, model_name),
            ).fetchall()
        return [(int(r["passage_id"]), int(r["dim"]), bytes(r["vector_blob"])) for r in rows]

    def get_embedding_count(self, workspace_id: int, model_name: str | None = None) -> int:
        with self.connect() as conn:
            if model_name:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM passage_embeddings WHERE workspace_id = ? AND model_name = ?",
                    (workspace_id, model_name),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM passage_embeddings WHERE workspace_id = ?",
                    (workspace_id,),
                ).fetchone()
        return int(row["cnt"]) if row else 0
