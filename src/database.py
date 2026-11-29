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

from src.models import ChatMessage, ChatSession, ExtractedPassage, IndexedFile, SearchFilters, Workspace
from src.vector_store import delete_workspace_vector_store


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
                    doc_date TEXT,
                    email_sender TEXT,
                    email_recipient TEXT,
                    email_subject TEXT,
                    email_timestamp TEXT,
                    ocr_confidence REAL,
                    ocr_used INTEGER NOT NULL DEFAULT 0,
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

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id INTEGER NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chat_sessions_workspace
                    ON chat_sessions(workspace_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'ask',
                    status TEXT,
                    answer_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chat_messages_session
                    ON chat_messages(session_id, id ASC);
                """
            )
            # Safe additive migrations for existing v1.x databases
            existing_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(files)").fetchall()
            }
            migrations = (
                ("doc_date", "TEXT"),
                ("email_sender", "TEXT"),
                ("email_recipient", "TEXT"),
                ("email_subject", "TEXT"),
                ("email_timestamp", "TEXT"),
                ("ocr_confidence", "REAL"),
                ("ocr_used", "INTEGER NOT NULL DEFAULT 0"),
            )
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE files ADD COLUMN {col_name} {col_def};")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_files_doc_date ON files(workspace_id, doc_date);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_files_email_sender ON files(workspace_id, email_sender);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_files_ocr_used ON files(workspace_id, ocr_used);")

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
                        "size_bytes, mtime_ns, content_hash, status, status_message, passage_count, indexed_at, "
                        "doc_date, email_sender, email_recipient, email_subject, email_timestamp, "
                        "ocr_confidence, ocr_used "
                        "FROM files WHERE workspace_id != ?",
                        (excluded_workspace_id,),
                    ).fetchall()
                    dst_conn.executemany(
                        "INSERT INTO files (id, workspace_id, file_path, relative_path, filename, extension, "
                        "size_bytes, mtime_ns, content_hash, status, status_message, passage_count, indexed_at, "
                        "doc_date, email_sender, email_recipient, email_subject, email_timestamp, "
                        "ocr_confidence, ocr_used) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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

                    # 5. Surviving chat sessions & messages (if tables existed)
                    try:
                        sess_rows = src_conn.execute(
                            "SELECT id, workspace_id, title, created_at, updated_at "
                            "FROM chat_sessions WHERE workspace_id != ?",
                            (excluded_workspace_id,),
                        ).fetchall()
                        if sess_rows:
                            dst_conn.executemany(
                                "INSERT INTO chat_sessions (id, workspace_id, title, created_at, updated_at) "
                                "VALUES (?, ?, ?, ?, ?)",
                                [tuple(r) for r in sess_rows],
                            )
                            s_ids = [int(r["id"]) for r in sess_rows]
                            s_ph = ",".join("?" for _ in s_ids)
                            msg_rows = src_conn.execute(
                                f"SELECT id, session_id, role, content, mode, status, answer_json, created_at "
                                f"FROM chat_messages WHERE session_id IN ({s_ph})",
                                s_ids,
                            ).fetchall()
                            if msg_rows:
                                dst_conn.executemany(
                                    "INSERT INTO chat_messages (id, session_id, role, content, mode, status, answer_json, created_at) "
                                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                    [tuple(r) for r in msg_rows],
                                )
                    except sqlite3.OperationalError:
                        pass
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
        # Always reclaim on-disk memory-mapped vector files for this workspace
        delete_workspace_vector_store(self.db_path, workspace_id)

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

    def _row_to_indexed_file(self, r: sqlite3.Row) -> IndexedFile:
        return IndexedFile(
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
            doc_date=r["doc_date"],
            email_sender=r["email_sender"],
            email_recipient=r["email_recipient"],
            email_subject=r["email_subject"],
            email_timestamp=r["email_timestamp"],
            ocr_confidence=r["ocr_confidence"],
            ocr_used=bool(r["ocr_used"]),
        )

    def list_files(self, workspace_id: int) -> list[IndexedFile]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, workspace_id, file_path, relative_path, filename, extension,
                       size_bytes, mtime_ns, content_hash, status, status_message,
                       passage_count, indexed_at, doc_date, email_sender, email_recipient,
                       email_subject, email_timestamp, ocr_confidence, ocr_used
                FROM files
                WHERE workspace_id = ?
                ORDER BY relative_path COLLATE NOCASE
                """,
                (workspace_id,),
            ).fetchall()
        return [self._row_to_indexed_file(r) for r in rows]

    def list_files_needing_ocr(self, workspace_id: int) -> list[IndexedFile]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, workspace_id, file_path, relative_path, filename, extension,
                       size_bytes, mtime_ns, content_hash, status, status_message,
                       passage_count, indexed_at, doc_date, email_sender, email_recipient,
                       email_subject, email_timestamp, ocr_confidence, ocr_used
                FROM files
                WHERE workspace_id = ? AND status = 'needs_ocr'
                ORDER BY relative_path COLLATE NOCASE
                """,
                (workspace_id,),
            ).fetchall()
        return [self._row_to_indexed_file(r) for r in rows]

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
        doc_date: str | None = None,
        email_sender: str | None = None,
        email_recipient: str | None = None,
        email_subject: str | None = None,
        email_timestamp: str | None = None,
        ocr_confidence: float | None = None,
        ocr_used: bool = False,
    ) -> int:
        """Atomically replace a file's metadata and passages (clearing stale passages on failure)."""
        now = utc_now_iso()
        ocr_used_int = 1 if ocr_used else 0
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
                        status = ?, status_message = ?, passage_count = ?, indexed_at = ?,
                        doc_date = ?, email_sender = ?, email_recipient = ?,
                        email_subject = ?, email_timestamp = ?, ocr_confidence = ?, ocr_used = ?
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
                        doc_date,
                        email_sender,
                        email_recipient,
                        email_subject,
                        email_timestamp,
                        ocr_confidence,
                        ocr_used_int,
                        file_id,
                    ),
                )
            else:
                cur = conn.execute(
                    """
                    INSERT INTO files (
                        workspace_id, file_path, relative_path, filename, extension,
                        size_bytes, mtime_ns, content_hash, status, status_message,
                        passage_count, indexed_at, doc_date, email_sender, email_recipient,
                        email_subject, email_timestamp, ocr_confidence, ocr_used
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        doc_date,
                        email_sender,
                        email_recipient,
                        email_subject,
                        email_timestamp,
                        ocr_confidence,
                        ocr_used_int,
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

    # --- Structured Search Filter Queries (Phase 2) ---

    def get_workspace_filter_options(self, workspace_id: int) -> dict[str, Any]:
        """Return available extensions, top-level folders, email senders, date bounds, and OCR count."""
        with self.connect() as conn:
            ext_rows = conn.execute(
                """
                SELECT DISTINCT extension
                FROM files
                WHERE workspace_id = ? AND status = 'indexed'
                ORDER BY extension ASC
                """,
                (workspace_id,),
            ).fetchall()
            rel_rows = conn.execute(
                """
                SELECT relative_path
                FROM files
                WHERE workspace_id = ? AND status = 'indexed'
                """,
                (workspace_id,),
            ).fetchall()
            sender_rows = conn.execute(
                """
                SELECT email_sender, COUNT(*) AS cnt
                FROM files
                WHERE workspace_id = ? AND status = 'indexed'
                  AND email_sender IS NOT NULL AND TRIM(email_sender) != ''
                GROUP BY email_sender
                ORDER BY cnt DESC, email_sender COLLATE NOCASE ASC
                LIMIT 40
                """,
                (workspace_id,),
            ).fetchall()
            date_row = conn.execute(
                """
                SELECT
                    MIN(COALESCE(doc_date, substr(email_timestamp, 1, 10))) AS min_date,
                    MAX(COALESCE(doc_date, substr(email_timestamp, 1, 10))) AS max_date,
                    SUM(CASE WHEN ocr_used = 1 THEN 1 ELSE 0 END) AS ocr_count
                FROM files
                WHERE workspace_id = ? AND status = 'indexed'
                """,
                (workspace_id,),
            ).fetchone()

        folders_set: set[str] = set()
        for r in rel_rows:
            rel = str(r["relative_path"] or "").replace("\\", "/")
            if "/" in rel:
                parts = rel.split("/")
                if parts[0]:
                    folders_set.add(parts[0])
                if len(parts) >= 3 and parts[1]:
                    folders_set.add(f"{parts[0]}/{parts[1]}")

        return {
            "extensions": [str(r["extension"]) for r in ext_rows if r["extension"]],
            "folders": sorted(folders_set, key=str.lower)[:60],
            "senders": [str(r["email_sender"]) for r in sender_rows],
            "min_date": date_row["min_date"] if date_row else None,
            "max_date": date_row["max_date"] if date_row else None,
            "ocr_file_count": int(date_row["ocr_count"] or 0) if date_row else 0,
        }

    def list_filtered_passage_ids(
        self, workspace_id: int, filters: SearchFilters
    ) -> set[int]:
        """Return all passage IDs in workspace_id matching structured SearchFilters."""
        clauses: list[str] = ["f.workspace_id = ?", "f.status = 'indexed'"]
        params: list[Any] = [workspace_id]

        if filters.date_from and filters.date_from.strip():
            clauses.append("COALESCE(f.doc_date, substr(f.email_timestamp, 1, 10)) >= ?")
            params.append(filters.date_from.strip()[:10])
        if filters.date_to and filters.date_to.strip():
            clauses.append("COALESCE(f.doc_date, substr(f.email_timestamp, 1, 10)) <= ?")
            params.append(filters.date_to.strip()[:10])
        if filters.extensions:
            clean_exts = [
                (e.strip().lower() if e.strip().startswith(".") else f".{e.strip().lower()}")
                for e in filters.extensions
                if e.strip()
            ]
            if clean_exts:
                ph = ",".join("?" for _ in clean_exts)
                clauses.append(f"LOWER(f.extension) IN ({ph})")
                params.extend(clean_exts)
        if filters.folder_prefix and filters.folder_prefix.strip():
            pref = filters.folder_prefix.strip().replace("\\", "/").strip("/")
            if pref:
                clauses.append(
                    "(REPLACE(LOWER(f.relative_path), '\\', '/') = LOWER(?) "
                    "OR REPLACE(LOWER(f.relative_path), '\\', '/') LIKE LOWER(?))"
                )
                params.extend([pref, f"{pref}/%"])
        if filters.sender and filters.sender.strip():
            pat = f"%{filters.sender.strip()}%"
            clauses.append(
                "(LOWER(COALESCE(f.email_sender, '')) LIKE LOWER(?) "
                "OR LOWER(COALESCE(f.email_recipient, '')) LIKE LOWER(?) "
                "OR LOWER(COALESCE(f.email_subject, '')) LIKE LOWER(?))"
            )
            params.extend([pat, pat, pat])
        if filters.ocr_only:
            clauses.append("f.ocr_used = 1")

        where_sql = " AND ".join(clauses)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT p.id
                FROM passages p
                JOIN files f ON f.id = p.file_id
                WHERE {where_sql}
                """,
                params,
            ).fetchall()
        return {int(r["id"]) for r in rows}

    # --- Persistent Multi-Turn Chat Sessions & History (Phase 3) ---

    def create_chat_session(self, workspace_id: int, title: str = "New Chat") -> ChatSession:
        cleaned = (title or "New Chat").strip()[:120] or "New Chat"
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_sessions (workspace_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (workspace_id, cleaned, now, now),
            )
            sid = int(cur.lastrowid)
        return ChatSession(
            id=sid,
            workspace_id=workspace_id,
            title=cleaned,
            created_at=now,
            updated_at=now,
            message_count=0,
        )

    def list_chat_sessions(self, workspace_id: int, limit: int = 50) -> list[ChatSession]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT s.id, s.workspace_id, s.title, s.created_at, s.updated_at,
                       COUNT(m.id) AS message_count
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON m.session_id = s.id
                WHERE s.workspace_id = ?
                GROUP BY s.id
                ORDER BY s.updated_at DESC, s.id DESC
                LIMIT ?
                """,
                (workspace_id, limit),
            ).fetchall()
        return [
            ChatSession(
                id=int(r["id"]),
                workspace_id=int(r["workspace_id"]),
                title=str(r["title"]),
                created_at=str(r["created_at"]),
                updated_at=str(r["updated_at"]),
                message_count=int(r["message_count"]),
            )
            for r in rows
        ]

    def get_chat_session(self, session_id: int) -> ChatSession | None:
        with self.connect() as conn:
            r = conn.execute(
                """
                SELECT s.id, s.workspace_id, s.title, s.created_at, s.updated_at,
                       COUNT(m.id) AS message_count
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON m.session_id = s.id
                WHERE s.id = ?
                GROUP BY s.id
                """,
                (session_id,),
            ).fetchone()
        if r is None:
            return None
        return ChatSession(
            id=int(r["id"]),
            workspace_id=int(r["workspace_id"]),
            title=str(r["title"]),
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
            message_count=int(r["message_count"]),
        )

    def rename_chat_session(self, session_id: int, title: str) -> None:
        cleaned = (title or "New Chat").strip()[:120] or "New Chat"
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE id = ?",
                (cleaned, now, session_id),
            )

    def delete_chat_session(self, session_id: int) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))

    def append_chat_message(
        self,
        session_id: int,
        role: str,
        content: str,
        *,
        mode: str = "ask",
        status: str | None = None,
        answer_payload: dict[str, Any] | None = None,
    ) -> ChatMessage:
        now = utc_now_iso()
        payload_json = json.dumps(answer_payload, ensure_ascii=False) if answer_payload is not None else None
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_messages (session_id, role, content, mode, status, answer_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, role, content, mode, status, payload_json, now),
            )
            mid = int(cur.lastrowid)
            conn.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )
        return ChatMessage(
            id=mid,
            session_id=session_id,
            role=role,
            content=content,
            mode=mode,
            status=status,
            answer_payload=answer_payload,
            created_at=now,
        )

    def list_chat_messages(self, session_id: int, limit: int = 120) -> list[ChatMessage]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, role, content, mode, status, answer_json, created_at
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        out: list[ChatMessage] = []
        for r in rows:
            raw_json = r["answer_json"]
            payload = None
            if raw_json:
                try:
                    payload = json.loads(raw_json)
                except Exception:
                    payload = None
            out.append(
                ChatMessage(
                    id=int(r["id"]),
                    session_id=int(r["session_id"]),
                    role=str(r["role"]),
                    content=str(r["content"]),
                    mode=str(r["mode"]),
                    status=r["status"],
                    answer_payload=payload,
                    created_at=str(r["created_at"]),
                )
            )
        return out

    # --- Main Dashboard Metrics (Phase 5) ---

    def get_workspace_dashboard_stats(self, workspace_id: int) -> dict[str, Any]:
        """Return rich dashboard metrics: files, folders, storage, OCR status, format breakdown, and errors."""
        ws = self.get_workspace(workspace_id)
        if ws is None:
            raise ValueError(f"Workspace {workspace_id} not found.")

        counts = self.get_workspace_status_counts(workspace_id)
        with self.connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN status = 'indexed' THEN size_bytes ELSE 0 END), 0) AS indexed_bytes,
                    COALESCE(SUM(size_bytes), 0) AS total_bytes,
                    SUM(CASE WHEN status = 'indexed' AND ocr_used = 1 THEN 1 ELSE 0 END) AS ocr_done,
                    AVG(CASE WHEN status = 'indexed' AND ocr_used = 1 AND ocr_confidence IS NOT NULL THEN ocr_confidence END) AS avg_ocr_conf,
                    SUM(CASE WHEN status = 'indexed' AND ocr_used = 1 AND ocr_confidence IS NOT NULL AND ocr_confidence < 75.0 THEN 1 ELSE 0 END) AS low_ocr_cnt,
                    MIN(COALESCE(doc_date, substr(email_timestamp, 1, 10))) AS earliest_date,
                    MAX(COALESCE(doc_date, substr(email_timestamp, 1, 10))) AS latest_date
                FROM files
                WHERE workspace_id = ?
                """,
                (workspace_id,),
            ).fetchone()

            ext_rows = conn.execute(
                """
                SELECT LOWER(extension) AS ext,
                       COUNT(*) AS file_count,
                       COALESCE(SUM(size_bytes), 0) AS bytes,
                       COALESCE(SUM(passage_count), 0) AS passages
                FROM files
                WHERE workspace_id = ? AND status = 'indexed'
                GROUP BY LOWER(extension)
                ORDER BY file_count DESC, bytes DESC
                LIMIT 15
                """,
                (workspace_id,),
            ).fetchall()

            rel_rows = conn.execute(
                "SELECT relative_path FROM files WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchall()

            err_rows = conn.execute(
                """
                SELECT id, relative_path, filename, extension, status, status_message, indexed_at
                FROM files
                WHERE workspace_id = ? AND status IN ('failed', 'skipped', 'needs_ocr')
                ORDER BY
                    CASE status WHEN 'failed' THEN 0 WHEN 'needs_ocr' THEN 1 ELSE 2 END,
                    relative_path COLLATE NOCASE ASC
                LIMIT 40
                """,
                (workspace_id,),
            ).fetchall()

            chat_cnt_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM chat_sessions WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchone()

        folders: set[str] = set()
        for r in rel_rows:
            rel = str(r["relative_path"] or "").replace("\\", "/")
            if "/" in rel:
                parent = rel.rsplit("/", 1)[0]
                folders.add(parent)
            else:
                folders.add(".")

        indexed_bytes = int(agg["indexed_bytes"] or 0) if agg else 0
        total_bytes = int(agg["total_bytes"] or 0) if agg else 0
        avg_ocr = round(float(agg["avg_ocr_conf"]), 1) if (agg and agg["avg_ocr_conf"] is not None) else None

        return {
            "workspace": {
                "id": ws.id,
                "name": ws.name,
                "folder_path": ws.folder_path,
                "last_indexed_at": ws.last_indexed_at,
                "folder_exists": Path(ws.folder_path).is_dir(),
            },
            "counts": counts,
            "total_folders_scanned": len(folders),
            "indexed_storage_bytes": indexed_bytes,
            "indexed_storage_mb": round(indexed_bytes / (1024 ** 2), 2),
            "indexed_storage_gb": round(indexed_bytes / (1024 ** 3), 3),
            "total_storage_bytes": total_bytes,
            "total_storage_mb": round(total_bytes / (1024 ** 2), 2),
            "ocr_completed_files": int(agg["ocr_done"] or 0) if agg else 0,
            "avg_ocr_confidence": avg_ocr,
            "low_ocr_confidence_files": int(agg["low_ocr_cnt"] or 0) if agg else 0,
            "earliest_doc_date": agg["earliest_date"] if agg else None,
            "latest_doc_date": agg["latest_date"] if agg else None,
            "chat_sessions_count": int(chat_cnt_row["cnt"] or 0) if chat_cnt_row else 0,
            "by_extension": [
                {
                    "extension": str(r["ext"] or "(none)"),
                    "file_count": int(r["file_count"]),
                    "size_mb": round(int(r["bytes"]) / (1024 ** 2), 2),
                    "passages": int(r["passages"]),
                }
                for r in ext_rows
            ],
            "issues": [
                {
                    "id": int(r["id"]),
                    "relative_path": str(r["relative_path"]),
                    "filename": str(r["filename"]),
                    "extension": str(r["extension"]),
                    "status": str(r["status"]),
                    "status_message": str(r["status_message"]),
                    "indexed_at": str(r["indexed_at"]),
                }
                for r in err_rows
            ],
        }
