"""Lightweight local background folder watcher for automatic incremental workspace sync."""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.config import SUPPORTED_EXTENSIONS
from src.database import IndexDatabase
from src.indexer import scan_folder_files


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def detect_workspace_folder_changes(db: IndexDatabase, workspace_id: int) -> dict[str, int]:
    """Fast stat-only diff between disk and SQLite index (zero file content reads)."""
    ws = db.get_workspace(workspace_id)
    if ws is None:
        return {"added": 0, "modified": 0, "removed": 0, "total_changes": 0}
    root = Path(ws.folder_path)
    if not root.is_dir():
        return {"added": 0, "modified": 0, "removed": 0, "total_changes": 0}

    existing_by_key: dict[str, tuple[int, int]] = {
        os.path.normcase(os.path.abspath(f.file_path)): (int(f.size_bytes), int(f.mtime_ns))
        for f in db.list_files(workspace_id)
    }

    added = 0
    modified = 0
    seen: set[str] = set()
    for p in scan_folder_files(root):
        try:
            resolved = p.resolve()
            key = os.path.normcase(os.path.abspath(str(resolved)))
            seen.add(key)
            st = resolved.stat()
            size_b = int(st.st_size)
            mtime_ns = int(st.st_mtime_ns)
        except OSError:
            continue

        prev = existing_by_key.get(key)
        if prev is None:
            if resolved.suffix.lower() in SUPPORTED_EXTENSIONS:
                added += 1
        elif prev[0] != size_b or prev[1] != mtime_ns:
            if resolved.suffix.lower() in SUPPORTED_EXTENSIONS:
                modified += 1

    removed = sum(1 for k in existing_by_key if k not in seen)
    total = added + modified + removed
    return {"added": added, "modified": modified, "removed": removed, "total_changes": total}


class WorkspaceAutoSyncManager:
    """Daemon thread manager that watches enabled workspaces and triggers incremental refresh on change."""

    def __init__(
        self,
        db: IndexDatabase,
        trigger_refresh_fn: Callable[[int], Any],
        is_busy_fn: Callable[[], bool] | None = None,
    ) -> None:
        self._db = db
        self._trigger_refresh = trigger_refresh_fn
        self._is_busy = is_busy_fn or (lambda: False)
        self._lock = threading.Lock()
        self._configs: dict[int, dict[str, Any]] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _ensure_thread_running(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="FileFetchAutoSync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def configure(
        self,
        workspace_id: int,
        *,
        enabled: bool,
        interval_seconds: int = 30,
    ) -> dict[str, Any]:
        clamped_interval = max(5, min(int(interval_seconds), 3600))
        with self._lock:
            cur = self._configs.get(
                workspace_id,
                {
                    "workspace_id": workspace_id,
                    "enabled": False,
                    "interval_seconds": clamped_interval,
                    "last_check_at": None,
                    "last_auto_sync_at": None,
                    "last_changes_detected": 0,
                    "last_error": None,
                    "_next_check_mono": 0.0,
                },
            )
            cur["enabled"] = bool(enabled)
            cur["interval_seconds"] = clamped_interval
            cur["last_error"] = None
            cur["_next_check_mono"] = time.monotonic() + clamped_interval
            self._configs[workspace_id] = cur

        if enabled:
            self._ensure_thread_running()
        return self.get_status(workspace_id)

    def remove_workspace(self, workspace_id: int) -> None:
        with self._lock:
            self._configs.pop(workspace_id, None)

    def get_status(self, workspace_id: int) -> dict[str, Any]:
        with self._lock:
            cur = self._configs.get(workspace_id)
            if cur is None:
                return {
                    "workspace_id": workspace_id,
                    "enabled": False,
                    "interval_seconds": 30,
                    "last_check_at": None,
                    "last_auto_sync_at": None,
                    "last_changes_detected": 0,
                    "last_error": None,
                }
            return {k: v for k, v in cur.items() if not k.startswith("_")}

    def check_now(self, workspace_id: int) -> dict[str, Any]:
        """Run an immediate stat diff check and trigger incremental refresh if changes exist."""
        now_iso = _utc_iso()
        try:
            diff = detect_workspace_folder_changes(self._db, workspace_id)
            total_changes = int(diff["total_changes"])
            triggered = False
            if total_changes > 0 and not self._is_busy():
                self._trigger_refresh(workspace_id)
                triggered = True
            with self._lock:
                cur = self._configs.setdefault(
                    workspace_id,
                    {
                        "workspace_id": workspace_id,
                        "enabled": False,
                        "interval_seconds": 30,
                        "last_check_at": None,
                        "last_auto_sync_at": None,
                        "last_changes_detected": 0,
                        "last_error": None,
                        "_next_check_mono": 0.0,
                    },
                )
                cur["last_check_at"] = now_iso
                cur["last_changes_detected"] = total_changes
                cur["last_error"] = None
                if triggered:
                    cur["last_auto_sync_at"] = now_iso
                cur["_next_check_mono"] = time.monotonic() + int(cur["interval_seconds"])
            return {**self.get_status(workspace_id), "diff": diff, "triggered": triggered}
        except Exception as exc:
            with self._lock:
                cur = self._configs.get(workspace_id)
                if cur is not None:
                    cur["last_check_at"] = now_iso
                    cur["last_error"] = str(exc)
            return {**self.get_status(workspace_id), "diff": None, "triggered": False, "error": str(exc)}

    def _loop(self) -> None:
        while not self._stop_event.wait(timeout=2.0):
            now_mono = time.monotonic()
            due_ids: list[int] = []
            with self._lock:
                for ws_id, cfg in list(self._configs.items()):
                    if cfg.get("enabled") and now_mono >= float(cfg.get("_next_check_mono", 0.0)):
                        due_ids.append(ws_id)

            for ws_id in due_ids:
                if self._stop_event.is_set():
                    break
                if self._db.get_workspace(ws_id) is None:
                    self.remove_workspace(ws_id)
                    continue
                if self._is_busy():
                    continue
                self.check_now(ws_id)
