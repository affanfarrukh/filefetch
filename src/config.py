"""Application configuration and privacy-safe paths."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

APP_NAME = "FileFetch"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_EMBEDDING_MODELS: tuple[str, ...] = (
    "nomic-embed-text",
    "nomic-embed-text:latest",
    "all-minilm",
    "all-minilm:latest",
    "mxbai-embed-large",
    "mxbai-embed-large:latest",
    "bge-m3",
    "snowflake-arctic-embed",
)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".docx", ".xlsx", ".csv", ".txt", ".md", ".markdown"}
)

IGNORED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".venv",
        "venv",
        "node_modules",
        ".mypy_cache",
        ".pytest_cache",
        "$recycle.bin",
        "system volume information",
    }
)

UNVERIFIABLE_MESSAGE = "I couldn’t verify this from the indexed files."

# Passage chunking limits
MAX_TEXT_CHUNK_CHARS = 900
MAX_TABLE_ROWS_PER_CHUNK = 10
DEFAULT_TOP_K = 6


def get_data_dir() -> Path:
    """Return the index storage directory, always outside user source folders."""
    override = (
        os.environ.get("FILEFETCH_DATA_DIR", "").strip()
        or os.environ.get("LOCAL_DOC_QA_DATA_DIR", "").strip()
    )
    if override:
        data_dir = Path(override).expanduser().resolve()
        data_dir.mkdir(parents=True, exist_ok=True)
        return data_dir

    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
    else:
        base = Path.home() / ".local" / "share"

    data_dir = base / "FileFetch"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Seamless one-time migration if a previous LocalDocumentQA index exists
    new_db = data_dir / "index.db"
    legacy_db = base / "LocalDocumentQA" / "index.db"
    if not new_db.exists() and legacy_db.is_file():
        import shutil

        try:
            shutil.copy2(legacy_db, new_db)
        except OSError:
            pass

    return data_dir


def get_db_path() -> Path:
    """Return the path to the SQLite FTS5 index database."""
    return get_data_dir() / "index.db"


def validate_localhost_url(url: str) -> str:
    """Ensure any configured Ollama URL strictly targets localhost."""
    cleaned = (url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in ALLOWED_LOCAL_HOSTS:
        raise ValueError(
            f"Only localhost Ollama URLs are permitted for privacy (got: {url!r})."
        )
    return cleaned


def is_subpath(child: Path, parent: Path) -> bool:
    """Return True if child is inside or equal to parent (case-insensitive on Windows)."""
    try:
        child_norm = os.path.normcase(str(child.resolve()))
        parent_norm = os.path.normcase(str(parent.resolve()))
        return os.path.commonpath([child_norm, parent_norm]) == parent_norm
    except ValueError:
        return False
