"""Phase 5 tests: Main Dashboard metrics, automatic background sync watcher, scrypt password lock, and atomic backup/restore."""

from __future__ import annotations

import time
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from api.server import create_app
from src.backup import create_local_backup, list_local_backups, restore_local_backup
from src.database import IndexDatabase
from src.indexer import refresh_workspace
from src.security import LocalSecurityManager
from src.watcher import detect_workspace_folder_changes
from tests.conftest import MockOllamaClient


def test_dashboard_metrics_and_auto_sync_detects_new_file(tmp_path: Path) -> None:
    docs = tmp_path / "workspace_docs"
    (docs / "SubA").mkdir(parents=True)
    (docs / "SubB").mkdir(parents=True)
    (docs / "SubA" / "plan.txt").write_text("Project initiated on 2023-01-15.\n", encoding="utf-8")
    (docs / "SubB" / "notes.md").write_text("# Notes\nFollow-up on 2023-03-10.\n", encoding="utf-8")
    (docs / "SubB" / "unsupported.bin").write_bytes(b"\x00\x01\x02\x03")

    app = create_app(db_path=tmp_path / "_idx" / "index.db", ollama_client=MockOllamaClient(available=False))  # type: ignore[arg-type]
    client = TestClient(app)

    ws_id = client.post("/api/workspaces", json={"name": "DashWS", "folder_path": str(docs)}).json()["workspace"]["id"]

    # Dashboard metrics
    dash = client.get(f"/api/workspaces/{ws_id}/dashboard")
    assert dash.status_code == 200
    body = dash.json()
    assert body["counts"]["indexed"] == 2
    assert body["counts"]["skipped"] == 1
    assert body["total_folders_scanned"] == 2
    assert body["indexed_storage_bytes"] > 0
    assert body["earliest_doc_date"] == "2023-01-15"
    assert body["latest_doc_date"] == "2023-03-10"
    assert any(i["filename"] == "unsupported.bin" and i["status"] == "skipped" for i in body["issues"])

    # Enable auto-sync & confirm 0 changes initially
    cfg = client.post(f"/api/workspaces/{ws_id}/auto-sync", json={"enabled": True, "interval_seconds": 60})
    assert cfg.status_code == 200
    assert cfg.json()["enabled"] is True

    chk0 = client.post(f"/api/workspaces/{ws_id}/auto-sync/check-now").json()
    assert chk0["triggered"] is False
    assert chk0["diff"]["total_changes"] == 0

    # Add a new document on disk -> check-now detects added=1 and automatically starts incremental refresh!
    (docs / "SubA" / "added_later.txt").write_text("Approved on 2023-04-05.\n", encoding="utf-8")
    chk1 = client.post(f"/api/workspaces/{ws_id}/auto-sync/check-now").json()
    assert chk1["triggered"] is True
    assert chk1["diff"]["added"] == 1

    # Wait briefly for triggered background refresh to finish
    deadline = time.time() + 10.0
    while time.time() < deadline:
        st = client.get(f"/api/workspaces/{ws_id}/index-status").json()
        if not st["job"]["running"]:
            break
        time.sleep(0.05)

    dash_after = client.get(f"/api/workspaces/{ws_id}/dashboard").json()
    assert dash_after["counts"]["indexed"] == 3
    app.state.auto_sync_manager.stop()


def test_local_password_lock_middleware_and_unlock_flow(tmp_path: Path) -> None:
    docs = tmp_path / "private_docs"
    docs.mkdir()
    (docs / "secret.txt").write_text("Confidential board minutes dated 2023-03-14.\n", encoding="utf-8")

    app = create_app(db_path=tmp_path / "_idx" / "index.db", ollama_client=MockOllamaClient(available=False))  # type: ignore[arg-type]
    client = TestClient(app)

    # Initially unlocked (no password set)
    assert client.get("/api/security/status").json()["password_enabled"] is False
    assert client.get("/api/workspaces").status_code == 200

    # Set password -> returns valid session token
    set_resp = client.post("/api/security/set-password", json={"new_password": "my-secret-pass"})
    assert set_resp.status_code == 200
    token = set_resp.json()["token"]
    assert token

    # Without token -> HTTP 423 Locked on protected API endpoints!
    locked_resp = client.get("/api/workspaces")
    assert locked_resp.status_code == 423

    # With valid token -> succeeds!
    ok_resp = client.get("/api/workspaces", headers={"X-FileFetch-Token": token})
    assert ok_resp.status_code == 200

    # Lock immediately -> invalidates previous token
    assert client.post("/api/security/lock", headers={"X-FileFetch-Token": token}).status_code == 200
    assert client.get("/api/workspaces", headers={"X-FileFetch-Token": token}).status_code == 423

    # Wrong password -> HTTP 403
    assert client.post("/api/security/unlock", json={"password": "wrong"}).status_code == 403

    # Correct password -> new valid token
    unlock_resp = client.post("/api/security/unlock", json={"password": "my-secret-pass"})
    assert unlock_resp.status_code == 200
    new_token = unlock_resp.json()["token"]
    assert client.get("/api/workspaces", headers={"X-FileFetch-Token": new_token}).status_code == 200

    # Disable lock cleanly
    dis_resp = client.post(
        "/api/security/disable",
        json={"current_password": "my-secret-pass"},
        headers={"X-FileFetch-Token": new_token},
    )
    assert dis_resp.status_code == 200
    assert client.get("/api/workspaces").status_code == 200


def test_atomic_backup_export_restore_and_tamper_detection(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "record.txt").write_text("Important project approval signed 2023-03-14.\n", encoding="utf-8")

    backups_dir = tmp_path / "my_backups"
    app = create_app(db_path=tmp_path / "_idx" / "index.db", ollama_client=MockOllamaClient(available=False))  # type: ignore[arg-type]
    client = TestClient(app)

    ws_id = client.post("/api/workspaces", json={"name": "BackupWS", "folder_path": str(docs)}).json()["workspace"]["id"]

    # Export local backup
    exp = client.post("/api/backup/export", json={"target_dir": str(backups_dir)})
    assert exp.status_code == 200
    bkp_path = Path(exp.json()["backup_path"])
    assert bkp_path.is_file()

    # Listed via /api/backup/list
    listed = client.get("/api/backup/list", params={"folder": str(backups_dir)}).json()
    assert len(listed["backups"]) == 1
    assert listed["backups"][0]["workspace_count"] == 1

    # Delete workspace from live index
    assert client.delete(f"/api/workspaces/{ws_id}").status_code == 200
    assert client.get("/api/workspaces").json()["workspaces"] == []

    # Restore from backup -> workspace & searchable passages come back 100% intact!
    rest = client.post("/api/backup/restore", json={"backup_path": str(bkp_path)})
    assert rest.status_code == 200
    assert rest.json()["workspace_count"] == 1
    ws_list = client.get("/api/workspaces").json()["workspaces"]
    assert len(ws_list) == 1
    assert ws_list[0]["name"] == "BackupWS"
    assert ws_list[0]["counts"]["indexed"] == 1

    # Tampered archive checksum MUST be rejected cleanly (HTTP 400)
    tampered = backups_dir / "tampered.zip"
    with zipfile.ZipFile(bkp_path, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
        for name in zin.namelist():
            data = zin.read(name)
            if name == "index.db":
                data = data[:-10] + b"CORRUPTED!"
            zout.writestr(name, data)

    bad_rest = client.post("/api/backup/restore", json={"backup_path": str(tampered)})
    assert bad_rest.status_code == 400
    assert "checksum" in bad_rest.json()["detail"].lower()
