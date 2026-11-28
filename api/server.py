"""FastAPI local server powering the FileFetch desktop UI."""

from __future__ import annotations

import json
import os
import queue
import shutil
import string
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    APP_NAME,
    DEFAULT_OLLAMA_URL,
    DEFAULT_TOP_K,
    get_configured_index_dir,
    get_configured_ollama_dir,
    get_data_dir,
    get_db_path,
    get_default_app_data_dir,
    get_effective_ollama_models_dir,
    is_subpath,
    save_configured_index_dir,
    save_configured_ollama_dir,
    save_configured_ollama_models_dir,
)
from src.database import IndexDatabase
from src.indexer import refresh_workspace
from src.ollama_client import OllamaClient
from src.qa import answer_question, answer_question_stream
from src.windows_utils import (
    find_ollama_executable,
    get_system_memory_gb,
    install_ollama_windows,
    install_ollama_windows_stream,
    normalize_folder_input,
    open_original_file,
    pick_folder_dialog,
    set_windows_user_env,
    start_ollama_service,
)

RECOMMENDED_MODELS: list[dict[str, Any]] = [
    {
        "name": "phi3:mini",
        "label": "Phi-3 Mini (3.8B)",
        "kind": "chat",
        "approx_size_gb": 2.2,
        "min_ram_gb": 8.0,
        "min_free_ram_gb": 3.0,
        "recommended_default": True,
        "description": "Fast, compact local chat model that runs smoothly on 8 GB+ Windows PCs.",
    },
    {
        "name": "nomic-embed-text",
        "label": "Nomic Embed Text (Hybrid Search)",
        "kind": "embedding",
        "approx_size_gb": 0.27,
        "min_ram_gb": 4.0,
        "min_free_ram_gb": 0.5,
        "recommended_default": True,
        "description": "Tiny local embedding model that upgrades FTS5 keyword search to Hybrid Semantic Search.",
    },
    {
        "name": "gemma4:e2b",
        "label": "Gemma 4 E2B (5.1B)",
        "kind": "chat",
        "approx_size_gb": 7.2,
        "min_ram_gb": 16.0,
        "min_free_ram_gb": 6.5,
        "recommended_default": False,
        "description": "Higher-capacity local chat model for PCs with 16 GB+ RAM (requires ~6.5 GB free memory).",
    },
]


def _is_embedding_model_name(name: str) -> bool:
    low = name.lower()
    return "embed" in low or "minilm" in low or "bge-" in low


class CreateWorkspaceRequest(BaseModel):
    name: str = Field(default="")
    folder_path: str = Field(min_length=1)


class QueryRequest(BaseModel):
    workspace_id: int
    query: str
    mode: str = Field(default="ask", pattern="^(ask|search)$")
    model_name: str = Field(default="")
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)


class OpenFileRequest(BaseModel):
    workspace_id: int
    file_path: str


class PickFolderRequest(BaseModel):
    initial_dir: str | None = None


class PullModelRequest(BaseModel):
    model: str = Field(min_length=1)


class StartRefreshRequest(BaseModel):
    force_full: bool = False


class MoveStorageRequest(BaseModel):
    target_dir: str = Field(min_length=1)
    move_existing: bool = True


class InstallOllamaRequest(BaseModel):
    ollama_dir: str | None = None
    models_dir: str | None = None


class UpdateAIStorageRequest(BaseModel):
    ollama_dir: str | None = None
    models_dir: str | None = None


class BackgroundIndexManager:
    """Tracks per-workspace background indexing jobs with live progress and cancel support."""

    def __init__(self, db: IndexDatabase, ollama_client: OllamaClient) -> None:
        self._db = db
        self._client = ollama_client
        self._lock = threading.Lock()
        self._jobs: dict[int, dict[str, Any]] = {}
        self._cancel_events: dict[int, threading.Event] = {}

    def start(self, workspace_id: int, *, force_full: bool = False) -> dict[str, Any]:
        with self._lock:
            existing = self._jobs.get(workspace_id)
            if existing and existing.get("running"):
                return dict(existing)

            cancel_ev = threading.Event()
            self._cancel_events[workspace_id] = cancel_ev
            job_state: dict[str, Any] = {
                "workspace_id": workspace_id,
                "running": True,
                "phase": "scanning",
                "scanned": 0,
                "total_files": 0,
                "indexed": 0,
                "unchanged": 0,
                "skipped": 0,
                "needs_ocr": 0,
                "failed": 0,
                "removed": 0,
                "current_file": "",
                "percent": 0.0,
                "cancelled": False,
                "error": None,
                "summary": None,
            }
            self._jobs[workspace_id] = job_state

        def worker() -> None:
            def on_progress(snap: dict[str, Any]) -> None:
                with self._lock:
                    cur = self._jobs.get(workspace_id)
                    if cur is not None:
                        cur.update(snap)

            try:
                summary = refresh_workspace(
                    self._db,
                    workspace_id,
                    ollama_client=self._client,
                    on_progress=on_progress,
                    cancel_event=cancel_ev,
                    force_full=force_full,
                )
                with self._lock:
                    cur = self._jobs.get(workspace_id)
                    if cur is not None:
                        cur["running"] = False
                        cur["cancelled"] = summary.cancelled
                        cur["phase"] = "cancelled" if summary.cancelled else "done"
                        cur["percent"] = cur.get("percent", 100.0) if summary.cancelled else 100.0
                        cur["summary"] = asdict(summary)
            except Exception as exc:
                with self._lock:
                    cur = self._jobs.get(workspace_id)
                    if cur is not None:
                        cur["running"] = False
                        cur["phase"] = "error"
                        cur["error"] = str(exc)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        return self.get_status(workspace_id)

    def cancel(self, workspace_id: int) -> dict[str, Any]:
        with self._lock:
            ev = self._cancel_events.get(workspace_id)
            if ev is not None:
                ev.set()
            cur = self._jobs.get(workspace_id)
            if cur is not None and cur.get("running"):
                cur["phase"] = "cancelling"
        return self.get_status(workspace_id)

    def has_running_jobs(self) -> bool:
        with self._lock:
            return any(bool(j.get("running")) for j in self._jobs.values())

    def get_status(self, workspace_id: int) -> dict[str, Any]:
        with self._lock:
            cur = self._jobs.get(workspace_id)
            if cur is not None:
                return dict(cur)
        return {
            "workspace_id": workspace_id,
            "running": False,
            "phase": "idle",
            "scanned": 0,
            "total_files": 0,
            "indexed": 0,
            "unchanged": 0,
            "skipped": 0,
            "needs_ocr": 0,
            "failed": 0,
            "removed": 0,
            "current_file": "",
            "percent": 0.0,
            "cancelled": False,
            "error": None,
            "summary": None,
        }


def create_app(
    *,
    db_path: Path | None = None,
    ollama_client: OllamaClient | None = None,
    frontend_dist_dir: Path | None = None,
) -> FastAPI:
    """Create a localhost-only FastAPI application instance."""
    app = FastAPI(title=APP_NAME, version="1.3.0", docs_url=None, redoc_url=None)

    # Allow Vite dev server during local development only (strictly localhost origins)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:8000",
            "http://localhost:8000",
        ],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    resolved_db_path = Path(db_path) if db_path is not None else get_db_path()
    db = IndexDatabase(resolved_db_path)
    client = ollama_client if ollama_client is not None else OllamaClient(base_url=DEFAULT_OLLAMA_URL)
    index_manager = BackgroundIndexManager(db, client)

    app.state.db = db
    app.state.ollama_client = client
    app.state.index_manager = index_manager

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "app": APP_NAME, "db_path": str(db.db_path)}

    # --- Workspaces ---

    @app.get("/api/workspaces")
    def list_workspaces() -> dict[str, Any]:
        items = []
        for ws in db.list_workspaces():
            counts = db.get_workspace_status_counts(ws.id)
            items.append(
                {
                    **asdict(ws),
                    "folder_exists": Path(ws.folder_path).is_dir(),
                    "counts": counts,
                }
            )
        return {"workspaces": items}

    @app.post("/api/workspaces")
    def create_workspace(payload: CreateWorkspaceRequest) -> dict[str, Any]:
        folder = normalize_folder_input(payload.folder_path)
        if folder is None:
            raise HTTPException(
                status_code=400,
                detail="Folder path does not exist or is not a valid directory.",
            )
        name_clean = payload.name.strip() or folder.name or str(folder)
        try:
            ws = db.create_workspace(name_clean, str(folder))
        except Exception as exc:
            if "unique" in str(exc).lower():
                raise HTTPException(
                    status_code=409,
                    detail=f'A workspace named "{name_clean}" already exists. Select it from the Workspace dropdown or choose a different name.',
                ) from exc
            raise HTTPException(status_code=400, detail=f"Could not create workspace: {exc}") from exc

        try:
            summary = refresh_workspace(db, ws.id, ollama_client=client)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc

        refreshed_ws = db.get_workspace(ws.id) or ws
        return {
            "workspace": {
                **asdict(refreshed_ws),
                "folder_exists": folder.is_dir(),
                "counts": db.get_workspace_status_counts(ws.id),
            },
            "refresh_summary": asdict(summary),
        }

    @app.get("/api/workspaces/{workspace_id}/files")
    def list_workspace_files(workspace_id: int) -> dict[str, Any]:
        ws = db.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Workspace not found.")
        files = [asdict(f) for f in db.list_files(workspace_id)]
        counts = db.get_workspace_status_counts(workspace_id)
        return {"workspace": asdict(ws), "counts": counts, "files": files}

    @app.post("/api/workspaces/{workspace_id}/refresh")
    def refresh_ws(workspace_id: int) -> dict[str, Any]:
        ws = db.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Workspace not found.")
        try:
            summary = refresh_workspace(db, workspace_id, ollama_client=client)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Refresh failed: {exc}") from exc

        updated_ws = db.get_workspace(workspace_id) or ws
        return {
            "workspace": {
                **asdict(updated_ws),
                "folder_exists": Path(updated_ws.folder_path).is_dir(),
                "counts": db.get_workspace_status_counts(workspace_id),
            },
            "refresh_summary": asdict(summary),
            "files": [asdict(f) for f in db.list_files(workspace_id)],
        }

    @app.post("/api/workspaces/create-async")
    def create_workspace_async(payload: CreateWorkspaceRequest) -> dict[str, Any]:
        folder = normalize_folder_input(payload.folder_path)
        if folder is None:
            raise HTTPException(
                status_code=400,
                detail="Folder path does not exist or is not a valid directory.",
            )
        name_clean = payload.name.strip() or folder.name or str(folder)
        try:
            ws = db.create_workspace(name_clean, str(folder))
        except Exception as exc:
            if "unique" in str(exc).lower():
                raise HTTPException(
                    status_code=409,
                    detail=f'A workspace named "{name_clean}" already exists. Select it from the Workspace dropdown or choose a different name.',
                ) from exc
            raise HTTPException(status_code=400, detail=f"Could not create workspace: {exc}") from exc

        job = index_manager.start(ws.id, force_full=False)
        return {
            "workspace": {
                **asdict(ws),
                "folder_exists": folder.is_dir(),
                "counts": db.get_workspace_status_counts(ws.id),
            },
            "job": job,
        }

    @app.post("/api/workspaces/{workspace_id}/refresh/start")
    def start_refresh_async(
        workspace_id: int, payload: StartRefreshRequest | None = None
    ) -> dict[str, Any]:
        ws = db.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Workspace not found.")
        force = bool(payload.force_full) if payload is not None else False
        job = index_manager.start(workspace_id, force_full=force)
        return {"job": job}

    @app.post("/api/workspaces/{workspace_id}/refresh/cancel")
    def cancel_refresh_async(workspace_id: int) -> dict[str, Any]:
        ws = db.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Workspace not found.")
        return {"job": index_manager.cancel(workspace_id)}

    @app.get("/api/workspaces/{workspace_id}/index-status")
    def get_index_status(workspace_id: int) -> dict[str, Any]:
        ws = db.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Workspace not found.")
        return {
            "job": index_manager.get_status(workspace_id),
            "workspace": {
                **asdict(ws),
                "folder_exists": Path(ws.folder_path).is_dir(),
                "counts": db.get_workspace_status_counts(workspace_id),
            },
        }

    @app.delete("/api/workspaces/{workspace_id}")
    def delete_ws(workspace_id: int) -> dict[str, Any]:
        ws = db.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Workspace not found.")
        db.delete_workspace(workspace_id)
        return {"deleted": True, "workspace_id": workspace_id}

    @app.post("/api/workspaces/{workspace_id}/delete-stream")
    def delete_ws_stream(workspace_id: int) -> StreamingResponse:
        ws = db.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Workspace not found.")

        def event_stream():
            q: queue.Queue[dict[str, Any] | None] = queue.Queue()

            def on_progress(ev: dict[str, Any]) -> None:
                q.put(ev)

            def worker() -> None:
                try:
                    db.delete_workspace(workspace_id, on_progress=on_progress)
                except Exception as exc:
                    q.put(
                        {
                            "phase": "error",
                            "message": str(exc),
                            "percent": 0.0,
                            "deleted_passages": 0,
                            "total_passages": 0,
                            "error": str(exc),
                        }
                    )
                finally:
                    q.put(None)

            thread = threading.Thread(target=worker, daemon=True)
            thread.start()

            while True:
                try:
                    item = q.get(timeout=0.5)
                except queue.Empty:
                    if not thread.is_alive():
                        break
                    yield ": keep-alive\n\n"
                    continue
                if item is None:
                    break
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # --- Search & Grounded Q&A ---

    @app.post("/api/query")
    def run_query(payload: QueryRequest) -> dict[str, Any]:
        ws = db.get_workspace(payload.workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Workspace not found.")

        result = answer_question(
            db,
            payload.workspace_id,
            payload.query,
            mode=payload.mode,
            ollama_client=client,
            model_name=payload.model_name,
            top_k=payload.top_k,
        )
        return asdict(result)

    @app.post("/api/query/stream")
    def run_query_stream(payload: QueryRequest) -> StreamingResponse:
        ws = db.get_workspace(payload.workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Workspace not found.")

        def event_stream():
            try:
                for event in answer_question_stream(
                    db,
                    payload.workspace_id,
                    payload.query,
                    mode=payload.mode,
                    ollama_client=client,
                    model_name=payload.model_name,
                    top_k=payload.top_k,
                ):
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # --- Windows Native Actions ---

    @app.post("/api/open-file")
    def open_file(payload: OpenFileRequest) -> dict[str, Any]:
        ws = db.get_workspace(payload.workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Workspace not found.")
        ok, message = open_original_file(payload.file_path, workspace_root=ws.folder_path)
        if not ok:
            raise HTTPException(status_code=400, detail=message)
        return {"ok": True, "message": message}

    @app.post("/api/pick-folder")
    def pick_folder(payload: PickFolderRequest) -> dict[str, Any]:
        chosen, err = pick_folder_dialog(payload.initial_dir)
        return {"folder_path": chosen, "error": err}

    # --- Index Storage Location ---

    def _list_available_drives() -> list[dict[str, Any]]:
        drives: list[dict[str, Any]] = []
        if os.name == "nt":
            for letter in string.ascii_uppercase:
                root = Path(f"{letter}:\\")
                if not root.exists():
                    continue
                try:
                    usage = shutil.disk_usage(root)
                    drives.append(
                        {
                            "drive": f"{letter}:\\",
                            "suggested_path": f"{letter}:\\FileFetchData",
                            "free_gb": round(usage.free / (1024 ** 3), 2),
                            "total_gb": round(usage.total / (1024 ** 3), 1),
                        }
                    )
                except OSError:
                    continue
        else:
            try:
                usage = shutil.disk_usage(Path.home())
                drives.append(
                    {
                        "drive": str(Path.home()),
                        "suggested_path": str(Path.home() / "FileFetchData"),
                        "free_gb": round(usage.free / (1024 ** 3), 2),
                        "total_gb": round(usage.total / (1024 ** 3), 1),
                    }
                )
            except OSError:
                pass
        return drives

    def _build_storage_status() -> dict[str, Any]:
        cur_dir = db.db_path.parent.resolve()
        db_bytes = 0
        for suf in ("", "-wal", "-shm"):
            p = Path(str(db.db_path) + suf)
            if p.is_file():
                try:
                    db_bytes += p.stat().st_size
                except OSError:
                    pass
        try:
            usage = shutil.disk_usage(cur_dir)
            free_gb = round(usage.free / (1024 ** 3), 2)
            total_gb = round(usage.total / (1024 ** 3), 1)
        except OSError:
            free_gb = 0.0
            total_gb = 0.0

        default_dir = get_default_app_data_dir().resolve()
        is_custom = os.path.normcase(str(cur_dir)) != os.path.normcase(str(default_dir))
        return {
            "index_dir": str(cur_dir),
            "db_path": str(db.db_path.resolve()),
            "db_size_mb": round(db_bytes / (1024 ** 2), 2),
            "free_space_gb": free_gb,
            "total_space_gb": total_gb,
            "low_disk_space": free_gb < 2.0,
            "is_custom_location": is_custom,
            "drives": _list_available_drives(),
        }

    @app.get("/api/storage/status")
    def storage_status() -> dict[str, Any]:
        return _build_storage_status()

    @app.post("/api/storage/move")
    def move_storage(payload: MoveStorageRequest) -> dict[str, Any]:
        if index_manager.has_running_jobs():
            raise HTTPException(
                status_code=409,
                detail="Stop active indexing before moving the index storage folder.",
            )

        raw_target = payload.target_dir.strip().strip('"').strip("'")
        if not raw_target:
            raise HTTPException(status_code=400, detail="Please enter or select a destination folder.")

        try:
            target_path = Path(raw_target).expanduser().resolve()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid destination path: {exc}") from exc

        # Never allow storing index.db inside any user source workspace folder (read-only guarantee)
        for ws in db.list_workspaces():
            ws_root = Path(ws.folder_path)
            if is_subpath(target_path, ws_root):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f'Index storage folder cannot be inside workspace folder "{ws.name}" '
                        f"({ws.folder_path}). Choose a separate folder (e.g., D:\\FileFetchData)."
                    ),
                )

        try:
            target_path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Cannot create or write to destination folder: {exc}",
            ) from exc

        # Verify enough free disk space on target drive before moving
        if payload.move_existing and db.db_path.is_file():
            needed = db.db_path.stat().st_size + 50 * 1024 * 1024
            try:
                free_dest = shutil.disk_usage(target_path).free
                if free_dest < needed:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Not enough free space on destination drive "
                            f"({round(free_dest / (1024 ** 3), 2)} GB free, need at least "
                            f"{round(needed / (1024 ** 3), 2)} GB)."
                        ),
                    )
            except HTTPException:
                raise
            except OSError:
                pass

        try:
            move_info = db.move_database_to(target_path, move_existing=payload.move_existing)
            # Only persist to user settings.json when running normally (not in isolated db_path unit tests)
            if db_path is None:
                save_configured_index_dir(target_path)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Could not move index: {exc}") from exc

        msg = (
            f"Index moved to {target_path} and space reclaimed on previous drive."
            if move_info.get("old_removed")
            else f"Index storage folder set to {target_path}."
        )
        return {"ok": True, "message": msg, "storage": _build_storage_status()}

    # --- Ollama Status, Setup & Model Manager ---

    def _plan_path() -> Path:
        local_plan = db.db_path.parent / "setup_plan.json"
        if local_plan.is_file() or db_path is not None:
            return local_plan
        return get_default_app_data_dir() / "setup_plan.json"

    def _read_setup_plan() -> dict[str, Any] | None:
        p = _plan_path()
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                out: dict[str, Any] = {
                    "install_ollama": bool(data.get("install_ollama", False)),
                    "models": [str(m).strip() for m in (data.get("models") or []) if str(m).strip()],
                    "pending": bool(data.get("pending", False)),
                }
                if data.get("ollama_dir"):
                    out["ollama_dir"] = str(data["ollama_dir"]).strip()
                if data.get("ollama_models_dir"):
                    out["ollama_models_dir"] = str(data["ollama_models_dir"]).strip()
                return out
        except Exception:
            return None
        return None

    def _default_ollama_install_dir() -> Path:
        if os.name == "nt":
            local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
            base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
            return (base / "Programs" / "Ollama").resolve()
        return (Path.home() / ".local" / "bin").resolve()

    def _effective_ollama_install_dir(ollama_exe: str | None) -> str:
        if ollama_exe:
            return str(Path(ollama_exe).resolve().parent)
        configured = get_configured_ollama_dir()
        if configured is not None:
            return str(configured)
        return str(_default_ollama_install_dir())

    @app.get("/api/setup/status")
    def setup_status() -> dict[str, Any]:
        ollama_exe = find_ollama_executable()
        status = client.check_status()
        total_ram_gb, avail_ram_gb = get_system_memory_gb()
        installed_set = set(status.models)
        installed_base_set = {m.split(":")[0].lower() for m in status.models}
        chat_models = [m for m in status.models if not _is_embedding_model_name(m)]
        chat_details = [d for d in status.model_details if not _is_embedding_model_name(d["name"])]
        detect_embed = getattr(client, "detect_embedding_model", None)
        active_embed = detect_embed() if (detect_embed and status.available) else None
        plan = _read_setup_plan()

        models_dir_path = get_effective_ollama_models_dir()
        try:
            probe_dir = models_dir_path if models_dir_path.exists() else models_dir_path.parent
            while not probe_dir.exists() and probe_dir.parent != probe_dir:
                probe_dir = probe_dir.parent
            models_free_gb = round(shutil.disk_usage(probe_dir).free / (1024 ** 3), 2)
        except OSError:
            models_free_gb = 0.0

        recommended = []
        for item in RECOMMENDED_MODELS:
            fits_ram = (
                total_ram_gb == 0.0
                or (total_ram_gb >= item["min_ram_gb"] and avail_ram_gb >= item["min_free_ram_gb"])
            )
            is_inst = (
                item["name"] in installed_set
                or item["name"].lower() in installed_base_set
            )
            recommended.append(
                {
                    **item,
                    "installed": is_inst,
                    "fits_current_ram": fits_ram,
                }
            )

        has_pending_plan = bool(plan and plan.get("pending") and (plan.get("models") or plan.get("install_ollama")))
        return {
            "ollama_installed": bool(ollama_exe) or status.available,
            "ollama_executable": ollama_exe,
            "ollama_install_dir": _effective_ollama_install_dir(ollama_exe),
            "ollama_models_dir": str(models_dir_path),
            "ollama_models_free_gb": models_free_gb,
            "ollama_running": status.available,
            "ollama_error": status.error,
            "installed_models": chat_models,
            "all_installed_models": status.models,
            "model_details": chat_details,
            "embedding_model": active_embed,
            "hybrid_search_ready": bool(active_embed),
            "system_ram_gb": total_ram_gb,
            "available_ram_gb": avail_ram_gb,
            "recommended_models": recommended,
            "pending_plan": plan if has_pending_plan else None,
            "needs_first_run_setup": has_pending_plan or (not status.available) or (len(chat_models) == 0),
        }

    @app.post("/api/setup/ai-storage")
    def update_ai_storage(payload: UpdateAIStorageRequest) -> dict[str, Any]:
        clean_ollama = (payload.ollama_dir or "").strip().strip('"').strip("'")
        clean_models = (payload.models_dir or "").strip().strip('"').strip("'")
        if not clean_ollama and not clean_models:
            raise HTTPException(status_code=400, detail="Provide an Ollama folder or AI models folder.")

        notes: list[str] = []
        chosen_ollama_dir = _effective_ollama_install_dir(find_ollama_executable())
        chosen_models_dir = str(get_effective_ollama_models_dir())

        if clean_ollama:
            try:
                p_ol = Path(clean_ollama).expanduser().resolve()
                p_ol.mkdir(parents=True, exist_ok=True)
                chosen_ollama_dir = str(p_ol)
                if db_path is None:
                    save_configured_ollama_dir(p_ol)
                notes.append(f"Ollama install folder set to {p_ol}")
            except OSError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid Ollama folder: {exc}") from exc

        if clean_models:
            try:
                p_mod = Path(clean_models).expanduser().resolve()
                p_mod.mkdir(parents=True, exist_ok=True)
                chosen_models_dir = str(p_mod)
                if db_path is None:
                    save_configured_ollama_models_dir(p_mod)
                    set_windows_user_env("OLLAMA_MODELS", str(p_mod))
                notes.append(f"AI models folder (OLLAMA_MODELS) set to {p_mod}")
            except OSError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid AI models folder: {exc}") from exc

        restart_hint = (
            " Restart Ollama (quit from the Windows tray and click Start Ollama) so newly downloaded models save there."
            if (clean_models and client.is_available())
            else ""
        )
        return {
            "ok": True,
            "message": "; ".join(notes) + "." + restart_hint,
            "ollama_install_dir": chosen_ollama_dir,
            "ollama_models_dir": chosen_models_dir,
        }

    @app.post("/api/setup/clear-plan")
    def clear_setup_plan() -> dict[str, Any]:
        p = _plan_path()
        if p.is_file():
            try:
                existing = _read_setup_plan() or {}
                existing["pending"] = False
                p.write_text(json.dumps(existing, indent=2), encoding="utf-8")
            except OSError:
                pass
        return {"ok": True}

    @app.post("/api/setup/start-ollama")
    def start_ollama() -> dict[str, Any]:
        if client.is_available():
            return {"ok": True, "message": "Ollama is already running."}
        ok, msg = start_ollama_service()
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        # Wait briefly for localhost:11434 to bind
        for _ in range(16):
            if client.is_available():
                return {"ok": True, "message": "Ollama is now running on localhost."}
            time.sleep(0.5)
        return {"ok": True, "message": "Started Ollama service; click Check in a moment if not ready yet."}

    @app.post("/api/setup/install-ollama")
    def install_ollama(payload: InstallOllamaRequest | None = None) -> dict[str, Any]:
        ol_dir = Path(payload.ollama_dir.strip()) if (payload and payload.ollama_dir and payload.ollama_dir.strip()) else None
        mod_dir = Path(payload.models_dir.strip()) if (payload and payload.models_dir and payload.models_dir.strip()) else None
        ok, msg = install_ollama_windows(install_dir=ol_dir, models_dir=mod_dir)
        if not ok:
            raise HTTPException(status_code=500, detail=msg)
        # Try starting immediately after installation
        start_ollama_service()
        for _ in range(16):
            if client.is_available():
                break
            time.sleep(0.5)
        return {"ok": True, "message": msg, "ollama_running": client.is_available()}

    @app.post("/api/setup/install-ollama-stream")
    def install_ollama_stream(payload: InstallOllamaRequest | None = None) -> StreamingResponse:
        ol_dir = (
            Path(payload.ollama_dir.strip().strip('"').strip("'"))
            if (payload and payload.ollama_dir and payload.ollama_dir.strip())
            else None
        )
        mod_dir = (
            Path(payload.models_dir.strip().strip('"').strip("'"))
            if (payload and payload.models_dir and payload.models_dir.strip())
            else None
        )

        def event_stream():
            q: queue.Queue[dict[str, Any] | None] = queue.Queue()

            def worker() -> None:
                try:
                    for ev in install_ollama_windows_stream(
                        install_dir=ol_dir, models_dir=mod_dir
                    ):
                        if ev.get("phase") == "done":
                            q.put(
                                {
                                    "phase": "starting",
                                    "status": "Waiting for local Ollama service on 127.0.0.1:11434...",
                                    "percent": 98.0,
                                }
                            )
                            for _ in range(20):
                                if client.is_available():
                                    break
                                time.sleep(0.5)
                            q.put(
                                {
                                    "phase": "done",
                                    "status": (
                                        "Ollama installed and running locally."
                                        if client.is_available()
                                        else "Ollama installed. Click Start Ollama if not yet running."
                                    ),
                                    "percent": 100.0,
                                }
                            )
                        else:
                            q.put(ev)
                except Exception as exc:
                    q.put({"phase": "error", "error": str(exc)})
                finally:
                    q.put(None)

            thread = threading.Thread(target=worker, daemon=True)
            thread.start()

            while True:
                try:
                    item = q.get(timeout=0.5)
                except queue.Empty:
                    if not thread.is_alive():
                        break
                    yield ": keep-alive\n\n"
                    continue
                if item is None:
                    break
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/setup/pull-model")
    def pull_model(payload: PullModelRequest) -> StreamingResponse:
        model_name = payload.model.strip()

        def event_stream():
            try:
                if not client.is_available():
                    start_ollama_service()
                    for _ in range(12):
                        if client.is_available():
                            break
                        time.sleep(0.5)
                if not client.is_available():
                    yield f"data: {json.dumps({'error': 'Ollama is not running on localhost:11434.'})}\n\n"
                    return

                # Skip download immediately if model is already installed locally
                already_installed = set(client.list_models())
                already_base = {m.split(":")[0].lower() for m in already_installed}
                if model_name in already_installed or (":" not in model_name and model_name.lower() in already_base):
                    yield f"data: {json.dumps({'status': 'already_installed', 'completed': 0, 'total': 0, 'percent': 100.0})}\n\n"
                    return

                for ev in client.pull_model_stream(model_name):
                    yield f"data: {json.dumps(ev)}\n\n"
                yield f"data: {json.dumps({'status': 'done', 'percent': 100.0})}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # --- Serve Built React Frontend (for production desktop & single-server mode) ---

    dist_dir = (
        Path(frontend_dist_dir)
        if frontend_dist_dir is not None
        else Path(__file__).resolve().parent.parent / "frontend" / "dist"
    )
    if dist_dir.is_dir():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            candidate = dist_dir / full_path
            if full_path and candidate.is_file():
                return FileResponse(str(candidate))
            index_file = dist_dir / "index.html"
            if index_file.is_file():
                return FileResponse(str(index_file))
            raise HTTPException(status_code=404, detail="Frontend build not found.")

    return app


app = create_app()
