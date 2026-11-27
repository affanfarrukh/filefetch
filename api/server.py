"""FastAPI local server powering the FileFetch desktop UI."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import APP_NAME, DEFAULT_OLLAMA_URL, DEFAULT_TOP_K, get_data_dir, get_db_path
from src.database import IndexDatabase
from src.indexer import refresh_workspace
from src.ollama_client import OllamaClient
from src.qa import answer_question, answer_question_stream
from src.windows_utils import (
    find_ollama_executable,
    get_system_memory_gb,
    install_ollama_windows,
    normalize_folder_input,
    open_original_file,
    pick_folder_dialog,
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


def create_app(
    *,
    db_path: Path | None = None,
    ollama_client: OllamaClient | None = None,
    frontend_dist_dir: Path | None = None,
) -> FastAPI:
    """Create a localhost-only FastAPI application instance."""
    app = FastAPI(title=APP_NAME, version="1.0.0", docs_url=None, redoc_url=None)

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

    app.state.db = db
    app.state.ollama_client = client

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

    @app.delete("/api/workspaces/{workspace_id}")
    def delete_ws(workspace_id: int) -> dict[str, Any]:
        ws = db.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Workspace not found.")
        db.delete_workspace(workspace_id)
        return {"deleted": True, "workspace_id": workspace_id}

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

    # --- Ollama Status, Setup & Model Manager ---

    def _plan_path() -> Path:
        return db.db_path.parent / "setup_plan.json"

    def _read_setup_plan() -> dict[str, Any] | None:
        p = _plan_path()
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {
                    "install_ollama": bool(data.get("install_ollama", False)),
                    "models": [str(m).strip() for m in (data.get("models") or []) if str(m).strip()],
                    "pending": bool(data.get("pending", False)),
                }
        except Exception:
            return None
        return None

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
    def install_ollama() -> dict[str, Any]:
        ok, msg = install_ollama_windows()
        if not ok:
            raise HTTPException(status_code=500, detail=msg)
        # Try starting immediately after installation
        start_ollama_service()
        for _ in range(16):
            if client.is_available():
                break
            time.sleep(0.5)
        return {"ok": True, "message": msg, "ollama_running": client.is_available()}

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
