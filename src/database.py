"""SQLite + FTS5 storage layer with strict workspace isolation."""

from __future__ import annotations

import gc
import json
import os
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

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

    def switch_db_path(self, new_db_path: Path) -> None:
        """Switch this IndexDatabase instance to a different index.db path cleanly."""
        self.db_path = Path(new_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def move_database_to(self, target_dir: Path, *, move_existing: bool = True) -> dict[str, Any]:
        """Move (or switch) index.db to target_dir, reclaiming space on the old drive."""
        old_db = self.db_path.resolve()
        dest_dir = Path(target_dir).expanduser().resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        new_db = (dest_dir / "index.db").resolve()

        if os.path.normcase(str(old_db)) == os.path.normcase(str(new_db)):
            return {"moved": False, "old_removed": False, "db_path": str(new_db)}

        # Flush WAL into main DB file before copying so everything is in a single self-contained file
        try:
            c = self.connect()
            try:
                c.isolation_level = None
                c.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            finally:
                c.close()
        except Exception:
            pass
        gc.collect()

        if move_existing and old_db.is_file():
            tmp_dest = dest_dir / "index.db.moving"
            if tmp_dest.exists():
                tmp_dest.unlink()
            shutil.copy2(old_db, tmp_dest)
            # Verify copied SQLite file opens cleanly before swapping
            verify_conn = sqlite3.connect(str(tmp_dest), timeout=15.0)
            try:
                res = verify_conn.execute("PRAGMA quick_check;").fetchone()
                if not res or str(res[0]).lower() != "ok":
                    raise RuntimeError(f"Copied index failed integrity check: {res}")
            finally:
                verify_conn.close()
            del verify_conn
            gc.collect()

            for suffix in ("", "-wal", "-shm"):
                p = Path(str(new_db) + suffix)
                if p.exists():
                    p.unlink()
            tmp_dest.replace(new_db)

        self.switch_db_path(new_db)

        old_removed = False
        if move_existing:
            gc.collect()
            removed_any = False
            for suffix in ("", "-wal", "-shm"):
                p = Path(str(old_db) + suffix)
                if p.exists():
                    try:
                        p.unlink()
                        removed_any = True
                    except OSError:
                        pass
            old_removed = removed_any and not old_db.exists()

        return {"moved": move_existing, "old_removed": old_removed, "db_path": str(new_db)}

    def _rebuild_database_without_workspace(
        self,
        excluded_workspace_id: int,
        emit: Callable[[str, str, float, int, int], None],
        total_removing_passages: int,
    ) -> bool:
        """Rebuild a compact clean DB containing only surviving workspaces (works even on low disk space)."""
        tmp_db_path = self.db_path.parent / f"{self.db_path.name}.rebuilding"
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(tmp_db_path) + suffix)
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    return False

        try:
            emit(
                "deleting_passages",
                "Rebuilding compact index with remaining workspaces...",
                15.0,
                0,
                total_removing_passages,
            )
            new_db = IndexDatabase(tmp_db_path)

            src_conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=30.0)
            src_conn.row_factory = sqlite3.Row
            dst_conn = new_db.connect()
            try:
                with dst_conn:
                    dst_conn.execute("PRAGMA foreign_keys = OFF;")
                    # 1. Surviving workspaces
                    ws_rows = src_conn.execute(
                        "SELECT id, name, folder_path, created_at, last_indexed_at "
                        "FROM workspaces WHERE id != ?",
                        (excluded_workspace_id,),
                    ).fetchall()
                    dst_conn.executemany(
                        "INSERT INTO workspaces (id, name, folder_path, created_at, last_indexed_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        [tuple(r) for r in ws_rows],
                    )
                    emit(
                        "deleting_passages",
                        f"Preserved {len(ws_rows)} remaining workspace(s)...",
                        30.0,
                        total_removing_passages // 3,
                        total_removing_passages,
                    )

                    # 2. Surviving files
                    file_rows = src_conn.execute(
                        "SELECT id, workspace_id, file_path, relative_path, filename, extension, "
                        "size_bytes, mtime_ns, content_hash, status, status_message, passage_count, indexed_at "
                        "FROM files WHERE workspace_id != ?",
                        (excluded_workspace_id,),
                    ).fetchall()
                    dst_conn.executemany(
                        "INSERT INTO files (id, workspace_id, file_path, relative_path, filename, extension, "
                        "size_bytes, mtime_ns, content_hash, status, status_message, passage_count, indexed_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [tuple(r) for r in file_rows],
                    )
                    emit(
                        "deleting_passages",
                        f"Copied {len(file_rows)} file record(s)...",
                        50.0,
                        (total_removing_passages * 2) // 3,
                        total_removing_passages,
                    )

                    # 3. Surviving passages + FTS5 indexes
                    file_meta = {
                        int(r["id"]): (str(r["filename"]), str(r["relative_path"]))
                        for r in file_rows
                    }
                    p_cur = src_conn.execute(
                        "SELECT id, workspace_id, file_id, chunk_index, location, content, metadata_json "
                        "FROM passages WHERE workspace_id != ?",
                        (excluded_workspace_id,),
                    )
                    while True:
                        batch = p_cur.fetchmany(2000)
                        if not batch:
                            break
                        dst_conn.executemany(
                            "INSERT INTO passages (id, workspace_id, file_id, chunk_index, location, content, metadata_json) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?)",
                            [tuple(r) for r in batch],
                        )
                        fts_rows = []
                        for r in batch:
                            fid = int(r["file_id"])
                            fname, rel = file_meta.get(fid, ("", ""))
                            fts_rows.append(
                                (int(r["id"]), r["content"], fname, rel, r["location"], int(r["workspace_id"]), fid)
                            )
                        dst_conn.executemany(
                            "INSERT INTO passages_fts (rowid, content, filename, relative_path, location, workspace_id, file_id) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?)",
                            fts_rows,
                        )
                        dst_conn.executemany(
                            "INSERT INTO passages_fts_exact (rowid, content, filename, relative_path, location, workspace_id, file_id) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?)",
                            fts_rows,
                        )

                    # 4. Surviving embeddings
                    emb_cur = src_conn.execute(
                        "SELECT passage_id, workspace_id, file_id, model_name, dim, vector_blob "
                        "FROM passage_embeddings WHERE workspace_id != ?",
                        (excluded_workspace_id,),
                    )
                    while True:
                        ebatch = emb_cur.fetchmany(2000)
                        if not ebatch:
                            break
                        dst_conn.executemany(
                            "INSERT INTO passage_embeddings (passage_id, workspace_id, file_id, model_name, dim, vector_blob) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            [tuple(r) for r in ebatch],
                        )
                    dst_conn.execute("PRAGMA foreign_keys = ON;")

                dst_conn.isolation_level = None
                dst_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            finally:
                src_conn.close()
                dst_conn.close()

            del src_conn, dst_conn, new_db
            gc.collect()

            emit(
                "reclaiming",
                "Swapping in compact index and reclaiming disk space...",
                90.0,
                total_removing_passages,
                total_removing_passages,
            )

            # Remove stale WAL/SHM on both old and temp DB, then swap atomically
            for suffix in ("-wal", "-shm"):
                for base_p in (self.db_path, tmp_db_path):
                    p = Path(str(base_p) + suffix)
                    if p.exists():
                        try:
                            p.unlink()
                        except OSError:
                            pass

            old_backup = self.db_path.parent / f"{self.db_path.name}.old"
            if old_backup.exists():
                try:
                    old_backup.unlink()
                except OSError:
                    pass

            # Replace old bloated DB with compact new DB
            self.db_path.replace(old_backup)
            try:
                tmp_db_path.replace(self.db_path)
            except OSError:
                # Roll back if rename failed
                old_backup.replace(self.db_path)
                return False

            try:
                old_backup.unlink()
            except OSError:
                pass

            emit(
                "done",
                "Workspace removed and disk space reclaimed.",
                100.0,
                total_removing_passages,
                total_removing_passages,
            )
            return True
        except Exception:
            for suffix in ("", "-wal", "-shm"):
                p = Path(str(tmp_db_path) + suffix)
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
            return False

    def delete_workspace(
        self,
        workspace_id: int,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        def emit(
            phase: str,
            message: str,
            percent: float,
            deleted_passages: int = 0,
            total_passages: int = 0,
        ) -> None:
            if on_progress is None:
                return
            on_progress(
                {
                    "phase": phase,
                    "message": message,
                    "percent": round(max(0.0, min(100.0, percent)), 1),
                    "deleted_passages": deleted_passages,
                    "total_passages": total_passages,
                }
            )

        # Check workspace counts & sizes up front
        check_conn = self.connect()
        try:
            total_ws = int(check_conn.execute("SELECT COUNT(*) FROM workspaces").fetchone()[0])
            exists = check_conn.execute("SELECT 1 FROM workspaces WHERE id = ?", (workspace_id,)).fetchone()
            if not exists:
                emit("done", "Workspace already removed.", 100.0, 0, 0)
                return
            total_passages = int(
                check_conn.execute(
                    "SELECT COUNT(*) FROM passages WHERE workspace_id = ?", (workspace_id,)
                ).fetchone()[0]
            )
            remaining_passages = int(
                check_conn.execute(
                    "SELECT COUNT(*) FROM passages WHERE workspace_id != ?", (workspace_id,)
                ).fetchone()[0]
            )
        finally:
            check_conn.close()
        del check_conn

        db_size_bytes = self.db_path.stat().st_size if self.db_path.is_file() else 0
        emit("preparing", "Preparing workspace removal...", 5.0, 0, total_passages)

        # Fast path 1: only workspace -> unlink and recreate DB instantly (0 extra disk space)
        if total_ws == 1:
            emit(
                "reclaiming",
                "Removing index database files and reclaiming disk space...",
                50.0,
                total_passages,
                total_passages,
            )
            gc.collect()
            for suffix in ("", "-wal", "-shm"):
                p = Path(str(self.db_path) + suffix)
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        break
            else:
                self._init_schema()
                emit(
                    "done",
                    "Workspace removed and disk space reclaimed.",
                    100.0,
                    total_passages,
                    total_passages,
                )
                return

        # Fast path 2: removing the bulk of a large DB -> rebuild compact DB with only surviving workspaces
        if (
            total_ws > 1
            and db_size_bytes > 20 * 1024 * 1024
            and (total_passages >= remaining_passages or remaining_passages < 50_000)
        ):
            if self._rebuild_database_without_workspace(workspace_id, emit, total_passages):
                return

        # Fallback: delete FTS + passage rows in small 1,000-row chunks with WAL checkpoints
        chunk_size = 1000
        deleted_passages = 0
        while True:
            chunk_conn = self.connect()
            try:
                with chunk_conn:
                    ids = [
                        int(r[0])
                        for r in chunk_conn.execute(
                            "SELECT id FROM passages WHERE workspace_id = ? LIMIT ?",
                            (workspace_id, chunk_size),
                        ).fetchall()
                    ]
                    if not ids:
                        break
                    placeholders = ",".join("?" for _ in ids)
                    chunk_conn.execute(f"DELETE FROM passages_fts WHERE rowid IN ({placeholders})", ids)
                    chunk_conn.execute(f"DELETE FROM passages_fts_exact WHERE rowid IN ({placeholders})", ids)
                    chunk_conn.execute(f"DELETE FROM passages WHERE id IN ({placeholders})", ids)
            finally:
                chunk_conn.close()

            deleted_passages += len(ids)
            ratio = min(1.0, deleted_passages / max(1, total_passages))
            emit(
                "deleting_passages",
                f"Removing indexed passages ({deleted_passages:,} / {total_passages:,})...",
                5.0 + 75.0 * ratio,
                deleted_passages,
                total_passages,
            )

            try:
                c = self.connect()
                try:
                    c.isolation_level = None
                    c.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                finally:
                    c.close()
            except Exception:
                pass

        emit(
            "deleting_metadata",
            "Removing workspace and file records...",
            85.0,
            deleted_passages,
            total_passages,
        )
        ws_conn = self.connect()
        try:
            with ws_conn:
                ws_conn.execute("DELETE FROM workspaces WHERE id = ?", (workspace_id,))
        finally:
            ws_conn.close()

        # Reclaim disk space safely only when there is sufficient free space for VACUUM
        emit(
            "reclaiming",
            "Compacting index and reclaiming disk space...",
            92.0,
            deleted_passages,
            total_passages,
        )
        try:
            conn = self.connect()
            try:
                conn.isolation_level = None
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                cur_size = self.db_path.stat().st_size if self.db_path.is_file() else 0
                free_bytes = shutil.disk_usage(self.db_path.parent).free
                if cur_size > 20 * 1024 * 1024 and free_bytes > (cur_size * 1.25 + 100 * 1024 * 1024):
                    conn.execute("VACUUM;")
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            finally:
                conn.close()
        except Exception:
            pass

        emit(
            "done",
            "Workspace removed and disk space reclaimed.",
            100.0,
            deleted_passages,
            total_passages,
        )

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
                WHERE p.workspace_id = ?
                  AND f.extension IN ('.xlsx', '.xls', '.csv', '.tsv', '.ods')
                  AND f.status = 'indexed'
                GROUP BY f.id, COALESCE(json_extract(p.metadata_json, '$.sheet'), '(CSV)')
                ORDER BY f.relative_path
                LIMIT 60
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
