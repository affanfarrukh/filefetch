"""FastAPI backend tests for the React + FastAPI + pywebview desktop app."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.server import create_app
from src.config import UNVERIFIABLE_MESSAGE
from tests.conftest import MockOllamaClient, make_docx, make_xlsx


def _make_client(tmp_path: Path, mock_llm: MockOllamaClient | None = None) -> TestClient:
    db_path = tmp_path / "_api_index" / "index.db"
    llm = mock_llm if mock_llm is not None else MockOllamaClient(available=False)
    app = create_app(db_path=db_path, ollama_client=llm)  # type: ignore[arg-type]
    return TestClient(app)


def test_api_health_and_setup_status(tmp_path: Path) -> None:
    mock_llm = MockOllamaClient(available=True, models=["phi3:mini"])
    # Add check_status helper matching OllamaClient interface
    from src.ollama_client import OllamaStatus

    mock_llm.check_status = lambda: OllamaStatus(  # type: ignore[attr-defined]
        available=True,
        models=["phi3:mini"],
        model_details=[{"name": "phi3:mini", "size_gb": 2.03, "parameter_size": "3.8B", "family": "phi3"}],
    )
    client = _make_client(tmp_path, mock_llm)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_setup = client.get("/api/setup/status")
    assert r_setup.status_code == 200
    data = r_setup.json()
    assert data["ollama_running"] is True
    assert "phi3:mini" in data["installed_models"]
    assert any(m["name"] == "phi3:mini" and m["installed"] is True for m in data["recommended_models"])
    assert any(m["name"] == "gemma4:e2b" for m in data["recommended_models"])


def test_api_workspace_lifecycle_search_ask_and_open_file(tmp_path: Path) -> None:
    docs = tmp_path / "client_folder"
    docs.mkdir()
    make_docx(
        docs / "project_brief.docx",
        sections=[("Timeline", ["The client handover is on 15 June. Reference DOC-104."])],
    )
    make_xlsx(
        docs / "budget.xlsx",
        {
            "Q2 Forecast": [
                ["Cost Center", "Reported Amount (USD)"],
                ["Cloud Hosting", 18500],
            ]
        },
    )

    from src.ollama_client import OllamaStatus

    mock_llm = MockOllamaClient(
        lambda _m, _s, _u: "The handover is scheduled for 15 June [S1].",
        available=True,
        models=["phi3:mini"],
    )
    mock_llm.check_status = lambda: OllamaStatus(available=True, models=["phi3:mini"])  # type: ignore[attr-defined]
    client = _make_client(tmp_path, mock_llm)

    # Create workspace (even with Windows "Copy as path" quotes!)
    r_create = client.post(
        "/api/workspaces",
        json={"name": "Client Alpha", "folder_path": f'"{docs}"'},
    )
    assert r_create.status_code == 200
    ws = r_create.json()["workspace"]
    ws_id = ws["id"]
    assert ws["counts"]["indexed"] == 2

    # Duplicate workspace name returns friendly 409 message instead of raw SQLite constraint text
    r_dup = client.post("/api/workspaces", json={"name": "Client Alpha", "folder_path": str(docs)})
    assert r_dup.status_code == 409
    assert "already exists" in r_dup.json()["detail"].lower()
    assert "unique constraint" not in r_dup.json()["detail"].lower()

    # List workspaces
    r_list = client.get("/api/workspaces")
    assert r_list.status_code == 200
    assert len(r_list.json()["workspaces"]) == 1

    # Search mode
    r_search = client.post(
        "/api/query",
        json={"workspace_id": ws_id, "query": "DOC-104", "mode": "search", "top_k": 6},
    )
    assert r_search.status_code == 200
    s_data = r_search.json()
    assert s_data["status"] == "search_only"
    assert s_data["results"][0]["filename"] == "project_brief.docx"

    # Ask mode with verified citation
    r_ask = client.post(
        "/api/query",
        json={
            "workspace_id": ws_id,
            "query": "When is the handover?",
            "mode": "ask",
            "model_name": "phi3:mini",
            "top_k": 6,
        },
    )
    assert r_ask.status_code == 200
    a_data = r_ask.json()
    assert a_data["status"] == "answered"
    assert a_data["citations_valid"] is True
    assert a_data["cited_source_ids"] == ["S1"]

    # Absent detail -> unverifiable
    r_abs = client.post(
        "/api/query",
        json={
            "workspace_id": ws_id,
            "query": "What is the submarine maintenance fee?",
            "mode": "ask",
            "model_name": "phi3:mini",
            "top_k": 6,
        },
    )
    assert r_abs.status_code == 200
    assert r_abs.json()["answer"] == UNVERIFIABLE_MESSAGE

    # Open original file (valid path succeeds, outside-workspace path blocked)
    brief_path = str((docs / "project_brief.docx").resolve())
    with patch("os.startfile") as mock_start:
        r_open = client.post("/api/open-file", json={"workspace_id": ws_id, "file_path": brief_path})
        assert r_open.status_code == 200
        mock_start.assert_called_once_with(brief_path)

    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    r_blocked = client.post("/api/open-file", json={"workspace_id": ws_id, "file_path": str(outside)})
    assert r_blocked.status_code == 400

    # Refresh & Delete workspace
    r_ref = client.post(f"/api/workspaces/{ws_id}/refresh")
    assert r_ref.status_code == 200
    assert r_ref.json()["refresh_summary"]["unchanged"] == 2

    r_del = client.delete(f"/api/workspaces/{ws_id}")
    assert r_del.status_code == 200
    assert client.get("/api/workspaces").json()["workspaces"] == []


def test_api_setup_plan_and_already_installed_model_skip(tmp_path: Path) -> None:
    import json
    from src.ollama_client import OllamaStatus

    db_dir = tmp_path / "_plan_index"
    db_dir.mkdir(parents=True, exist_ok=True)
    plan_file = db_dir / "setup_plan.json"
    plan_file.write_text(
        json.dumps({"install_ollama": True, "models": ["phi3:mini"], "pending": True}),
        encoding="utf-8",
    )

    mock_llm = MockOllamaClient(available=True, models=["phi3:mini"])
    mock_llm.check_status = lambda: OllamaStatus(  # type: ignore[attr-defined]
        available=True,
        models=["phi3:mini"],
        model_details=[{"name": "phi3:mini", "size_gb": 2.03, "parameter_size": "3.8B", "family": "phi3"}],
    )
    app = create_app(db_path=db_dir / "index.db", ollama_client=mock_llm)  # type: ignore[arg-type]
    client = TestClient(app)

    # Setup status surfaces pending plan written by Inno Setup
    st = client.get("/api/setup/status").json()
    assert st["pending_plan"] == {"install_ollama": True, "models": ["phi3:mini"], "pending": True}

    # Pulling an already-installed model immediately yields already_installed (0 bytes downloaded)
    r_pull = client.post("/api/setup/pull-model", json={"model": "phi3:mini"})
    assert r_pull.status_code == 200
    assert '"status": "already_installed"' in r_pull.text

    # Clearing plan marks pending=False
    assert client.post("/api/setup/clear-plan").status_code == 200
    st_after = client.get("/api/setup/status").json()
    assert st_after["pending_plan"] is None


def test_api_delete_workspace_stream_reports_progress(tmp_path: Path) -> None:
    import json

    dir1 = tmp_path / "ws_one"
    dir2 = tmp_path / "ws_two"
    dir1.mkdir()
    dir2.mkdir()
    (dir1 / "a.txt").write_text("Workspace one document alpha.\n", encoding="utf-8")
    (dir2 / "b.txt").write_text("Workspace two document beta.\n", encoding="utf-8")

    client = _make_client(tmp_path)
    ws1 = client.post("/api/workspaces", json={"name": "WS1", "folder_path": str(dir1)}).json()["workspace"]
    ws2 = client.post("/api/workspaces", json={"name": "WS2", "folder_path": str(dir2)}).json()["workspace"]

    # Multi-workspace removal streams chunked passage deletion + metadata + reclaiming + done
    r_stream1 = client.post(f"/api/workspaces/{ws1['id']}/delete-stream")
    assert r_stream1.status_code == 200
    events1 = [
        json.loads(line[5:].strip())
        for line in r_stream1.text.splitlines()
        if line.startswith("data:")
    ]
    phases1 = [e["phase"] for e in events1]
    assert "preparing" in phases1
    assert "deleting_passages" in phases1
    assert "reclaiming" in phases1
    assert phases1[-1] == "done"
    assert events1[-1]["percent"] == 100.0
    assert len(client.get("/api/workspaces").json()["workspaces"]) == 1

    # Last-workspace removal streams fast reclaim + done
    r_stream2 = client.post(f"/api/workspaces/{ws2['id']}/delete-stream")
    assert r_stream2.status_code == 200
    events2 = [
        json.loads(line[5:].strip())
        for line in r_stream2.text.splitlines()
        if line.startswith("data:")
    ]
    phases2 = [e["phase"] for e in events2]
    assert "preparing" in phases2
    assert "reclaiming" in phases2
    assert "deleting_passages" not in phases2
    assert phases2[-1] == "done"
    assert events2[-1]["percent"] == 100.0
    assert client.get("/api/workspaces").json()["workspaces"] == []


def test_api_storage_status_and_move_index_folder(tmp_path: Path) -> None:
    docs = tmp_path / "source_docs"
    docs.mkdir()
    (docs / "note.txt").write_text("Storage move verification token: DELTA-909.\n", encoding="utf-8")

    client = _make_client(tmp_path)
    ws = client.post("/api/workspaces", json={"name": "MoveWS", "folder_path": str(docs)}).json()["workspace"]

    r_st = client.get("/api/storage/status")
    assert r_st.status_code == 200
    st = r_st.json()
    assert st["db_size_mb"] >= 0
    assert isinstance(st["drives"], list)

    # Moving into a workspace's own source folder is rejected (read-only guarantee)
    r_bad = client.post("/api/storage/move", json={"target_dir": str(docs / "sub"), "move_existing": True})
    assert r_bad.status_code == 400
    assert "cannot be inside workspace" in r_bad.json()["detail"].lower()

    # Moving to a separate directory preserves workspace & searchable passages and removes old DB
    old_db = Path(st["db_path"])
    new_dir = tmp_path / "custom_index_drive"
    r_move = client.post("/api/storage/move", json={"target_dir": str(new_dir), "move_existing": True})
    assert r_move.status_code == 200
    moved_st = r_move.json()["storage"]
    assert Path(moved_st["index_dir"]).resolve() == new_dir.resolve()
    assert (new_dir / "index.db").is_file()
    assert not old_db.exists()

    # Search continues working seamlessly after live move
    r_q = client.post(
        "/api/query",
        json={"workspace_id": ws["id"], "query": "DELTA-909", "mode": "search", "top_k": 5},
    )
    assert r_q.status_code == 200
    assert len(r_q.json()["results"]) == 1
    assert "DELTA-909" in r_q.json()["results"][0]["content"]


def test_api_install_ollama_stream_reports_progress(tmp_path: Path) -> None:
    import json

    mock_llm = MockOllamaClient(available=True, models=[])
    client = _make_client(tmp_path, mock_llm)

    fake_events = [
        {"phase": "downloading", "status": "Downloading Ollama installer...", "completed": 512, "total": 1024, "percent": 50.0},
        {"phase": "installing", "status": "Installing Ollama silently...", "completed": 1024, "total": 1024, "percent": 92.0},
        {"phase": "done", "status": "Ollama installed and ready.", "percent": 100.0},
    ]

    with patch("api.server.install_ollama_windows_stream", return_value=iter(fake_events)) as mock_inst:
        r = client.post(
            "/api/setup/install-ollama-stream",
            json={"ollama_dir": str(tmp_path / "custom_ollama"), "models_dir": str(tmp_path / "custom_models")},
        )

    assert r.status_code == 200
    assert mock_inst.call_args.kwargs["install_dir"] == (tmp_path / "custom_ollama")
    assert mock_inst.call_args.kwargs["models_dir"] == (tmp_path / "custom_models")
    events = [
        json.loads(line[5:].strip())
        for line in r.text.splitlines()
        if line.startswith("data:")
    ]
    phases = [e.get("phase") for e in events]
    assert "downloading" in phases
    assert "installing" in phases
    assert phases[-1] == "done"
    assert events[-1]["percent"] == 100.0

    # AI storage endpoint validates & creates target folders cleanly
    r_ai = client.post(
        "/api/setup/ai-storage",
        json={"ollama_dir": str(tmp_path / "ol_dir"), "models_dir": str(tmp_path / "mod_dir")},
    )
    assert r_ai.status_code == 200
    assert (tmp_path / "ol_dir").is_dir()
    assert (tmp_path / "mod_dir").is_dir()




