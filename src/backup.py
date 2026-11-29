"""Atomic local backup and integrity-verified restore for FileFetch knowledge bases."""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
import sqlite3
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.database import IndexDatabase


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(262144)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def create_local_backup(
    db: IndexDatabase,
    target_dir: Path,
    *,
    filename: str | None = None,
) -> dict[str, Any]:
    """Create an atomic, checksum-verified local .zip backup of index.db and memory-mapped vectors."""
    dest_dir = Path(target_dir).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%d_%H%M%S")
    clean_name = (filename or f"FileFetch-Backup-{stamp}.zip").strip()
    if not clean_name.lower().endswith(".zip"):
        clean_name += ".zip"
    # Prevent path traversal in custom filenames
    clean_name = Path(clean_name).name
    out_zip = dest_dir / clean_name

    tmp_root = Path(tempfile.mkdtemp(prefix="filefetch_backup_"))
    try:
        snapshot_db = tmp_root / "index.db"
        # Use SQLite's online backup API for an atomic, WAL-consistent snapshot
        src_conn = db.connect()
        dst_conn = sqlite3.connect(str(snapshot_db), timeout=30.0)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()
        del src_conn, dst_conn

        db_sha = _sha256_file(snapshot_db)
        workspaces = db.list_workspaces()

        manifest: dict[str, Any] = {
            "app": "FileFetch",
            "format_version": 1,
            "created_at": now.replace(microsecond=0).isoformat(),
            "workspace_count": len(workspaces),
            "workspaces": [{"id": w.id, "name": w.name, "folder_path": w.folder_path} for w in workspaces],
            "checksums": {"index.db": db_sha},
        }

        vectors_dir = db.db_path.resolve().parent / "vectors"
        vector_files: list[tuple[Path, str]] = []
        if vectors_dir.is_dir():
            for vf in sorted(vectors_dir.rglob("*")):
                if vf.is_file():
                    rel_arc = "vectors/" + vf.relative_to(vectors_dir).as_posix()
                    manifest["checksums"][rel_arc] = _sha256_file(vf)
                    vector_files.append((vf, rel_arc))

        tmp_zip = dest_dir / f"{clean_name}.part"
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.write(snapshot_db, arcname="index.db")
            for vf, rel_arc in vector_files:
                zf.write(vf, arcname=rel_arc)
            zf.writestr("backup_manifest.json", json.dumps(manifest, indent=2))

        if out_zip.exists():
            out_zip.unlink()
        tmp_zip.replace(out_zip)

        size_bytes = out_zip.stat().st_size
        return {
            "ok": True,
            "backup_path": str(out_zip),
            "filename": out_zip.name,
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024 ** 2), 2),
            "manifest": manifest,
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def list_local_backups(folder: Path) -> list[dict[str, Any]]:
    """List verified FileFetch backup .zip archives in folder (newest first)."""
    d = Path(folder).expanduser().resolve()
    if not d.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(d.glob("*.zip"), key=lambda x: x.stat().st_mtime, reverse=True)[:30]:
        try:
            with zipfile.ZipFile(p, "r") as zf:
                if "backup_manifest.json" not in zf.namelist():
                    continue
                manifest = json.loads(zf.read("backup_manifest.json").decode("utf-8"))
                if manifest.get("app") != "FileFetch":
                    continue
            st = p.stat()
            out.append(
                {
                    "backup_path": str(p),
                    "filename": p.name,
                    "size_mb": round(st.st_size / (1024 ** 2), 2),
                    "created_at": manifest.get("created_at"),
                    "workspace_count": int(manifest.get("workspace_count", 0)),
                }
            )
        except Exception:
            continue
    return out


def restore_local_backup(db: IndexDatabase, backup_path: Path) -> dict[str, Any]:
    """Verify checksums & SQLite integrity, then atomically restore index.db and vectors/."""
    archive = Path(backup_path).expanduser().resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"Backup archive not found: {archive}")

    tmp_root = Path(tempfile.mkdtemp(prefix="filefetch_restore_"))
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            names = zf.namelist()
            if "backup_manifest.json" not in names or "index.db" not in names:
                raise ValueError("Archive is not a valid FileFetch backup (missing manifest or index.db).")
            manifest = json.loads(zf.read("backup_manifest.json").decode("utf-8"))
            if manifest.get("app") != "FileFetch":
                raise ValueError("Archive manifest is not from FileFetch.")

            # Extract safely (prevent Zip Slip)
            for member in names:
                if member.startswith("/") or ".." in Path(member).parts:
                    raise ValueError(f"Unsafe path inside backup archive: {member}")
                zf.extract(member, path=tmp_root)

        extracted_db = tmp_root / "index.db"
        expected_checksums = manifest.get("checksums") or {}
        if "index.db" in expected_checksums:
            actual_sha = _sha256_file(extracted_db)
            if actual_sha != expected_checksums["index.db"]:
                raise ValueError("Backup integrity check failed: index.db checksum mismatch.")

        # Verify SQLite quick_check before replacing live database
        v_conn = sqlite3.connect(str(extracted_db), timeout=15.0)
        try:
            chk = v_conn.execute("PRAGMA quick_check;").fetchone()
            if not chk or str(chk[0]).lower() != "ok":
                raise ValueError(f"Backup SQLite integrity check failed: {chk}")
        finally:
            v_conn.close()
        del v_conn
        gc.collect()

        # Verify any vector file checksums
        extracted_vectors = tmp_root / "vectors"
        for rel_arc, exp_sha in expected_checksums.items():
            if rel_arc.startswith("vectors/"):
                cand = tmp_root / rel_arc
                if not cand.is_file() or _sha256_file(cand) != exp_sha:
                    raise ValueError(f"Backup integrity check failed for {rel_arc}.")

        # Flush live DB WAL and prepare atomic swap
        try:
            c = db.connect()
            try:
                c.isolation_level = None
                c.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            finally:
                c.close()
        except Exception:
            pass
        gc.collect()

        target_db = db.db_path.resolve()
        target_db.parent.mkdir(parents=True, exist_ok=True)
        for suf in ("-wal", "-shm"):
            p = Path(str(target_db) + suf)
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

        pre_bak = target_db.parent / "index.db.pre_restore"
        if pre_bak.exists():
            try:
                pre_bak.unlink()
            except OSError:
                pass
        if target_db.exists():
            shutil.copy2(target_db, pre_bak)

        staged = target_db.parent / "index.db.restoring"
        shutil.copy2(extracted_db, staged)
        staged.replace(target_db)

        # Restore vectors directory cleanly
        live_vectors = target_db.parent / "vectors"
        if live_vectors.exists():
            shutil.rmtree(live_vectors, ignore_errors=True)
        if extracted_vectors.is_dir():
            shutil.copytree(extracted_vectors, live_vectors)

        # Ensure schema migrations are up to date on restored DB
        db.switch_db_path(target_db)
        restored_ws = db.list_workspaces()

        return {
            "ok": True,
            "restored_from": str(archive),
            "workspace_count": len(restored_ws),
            "backup_created_at": manifest.get("created_at"),
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
