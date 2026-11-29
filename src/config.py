"""Application configuration and privacy-safe paths."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

APP_NAME = "FileFetch"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_EMBEDDING_MODELS: tuple[str, ...] = (
    "bge-m3",
    "bge-m3:latest",
    "nomic-embed-text",
    "nomic-embed-text:latest",
    "mxbai-embed-large",
    "mxbai-embed-large:latest",
    "all-minilm",
    "all-minilm:latest",
    "snowflake-arctic-embed",
)

PLAIN_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".log",
        ".text",
        ".json",
        ".yaml",
        ".yml",
        ".ini",
        ".cfg",
        ".rst",
    }
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".tif",
        ".tiff",
        ".bmp",
        ".webp",
    }
)

EMAIL_EXTENSIONS: frozenset[str] = frozenset({".eml", ".msg", ".pst"})

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".docx",
        ".doc",
        ".pptx",
        ".ppt",
        ".xlsx",
        ".xls",
        ".csv",
        ".tsv",
        ".html",
        ".htm",
        ".xml",
        ".rtf",
        ".odt",
        ".ods",
        ".odp",
        *EMAIL_EXTENSIONS,
        *IMAGE_EXTENSIONS,
        *PLAIN_TEXT_EXTENSIONS,
    }
)

OCR_LANGUAGE_CATALOG: tuple[dict[str, str], ...] = (
    {"code": "eng", "label": "English"},
    {"code": "hin", "label": "Hindi (हिन्दी)"},
    {"code": "mar", "label": "Marathi (मराठी)"},
    {"code": "ben", "label": "Bengali (বাংলা)"},
    {"code": "tam", "label": "Tamil (தமிழ்)"},
    {"code": "tel", "label": "Telugu (తెలుగు)"},
    {"code": "guj", "label": "Gujarati (ગુજરાતી)"},
    {"code": "kan", "label": "Kannada (ಕನ್ನಡ)"},
    {"code": "mal", "label": "Malayalam (മലയാളം)"},
    {"code": "pan", "label": "Punjabi (ਪੰਜਾਬੀ)"},
    {"code": "urd", "label": "Urdu (اردو)"},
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

# Large-folder scalability thresholds (v1.1+)
FULL_EMBEDDING_PASSAGE_LIMIT = 5000
RERANK_CANDIDATE_LIMIT = 15
RACY_MTIME_WINDOW_NS = 2_000_000_000  # 2 seconds (git-style racy timestamp safety)


def get_default_app_data_dir() -> Path:
    """Return the default per-user app data directory (used for settings.json and setup_plan.json)."""
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
    else:
        base = Path.home() / ".local" / "share"

    data_dir = base / "FileFetch"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def get_settings_path() -> Path:
    """Return the small settings.json pointer file path."""
    return get_default_app_data_dir() / "settings.json"


def _read_settings_dict() -> dict[str, object]:
    import json

    settings_file = get_settings_path()
    if not settings_file.is_file():
        return {}
    try:
        raw = json.loads(settings_file.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _write_settings_dict(updates: dict[str, object]) -> dict[str, object]:
    import json

    settings_file = get_settings_path()
    payload = _read_settings_dict()
    for k, v in updates.items():
        if v is None or v == "":
            payload.pop(k, None)
        else:
            payload[k] = v
    settings_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _read_configured_dir(key: str, *, create: bool = True) -> Path | None:
    raw = _read_settings_dict()
    val = str(raw.get(key, "")).strip()
    if not val:
        return None
    try:
        target = Path(val).expanduser().resolve()
        if create:
            target.mkdir(parents=True, exist_ok=True)
        return target
    except Exception:
        return None


def get_configured_index_dir() -> Path | None:
    """Read custom index_dir from settings.json if configured and accessible."""
    return _read_configured_dir("index_dir", create=True)


def save_configured_index_dir(folder: Path) -> Path:
    """Persist a custom index storage folder in settings.json."""
    resolved = Path(folder).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    _write_settings_dict({"index_dir": str(resolved)})
    return resolved


def get_configured_ollama_dir() -> Path | None:
    """Read custom Ollama installation folder from settings.json if set."""
    return _read_configured_dir("ollama_dir", create=False)


def save_configured_ollama_dir(folder: Path) -> Path:
    """Persist custom Ollama installation folder in settings.json."""
    resolved = Path(folder).expanduser().resolve()
    _write_settings_dict({"ollama_dir": str(resolved)})
    return resolved


def get_configured_ollama_models_dir() -> Path | None:
    """Read custom Ollama models folder (OLLAMA_MODELS) from settings.json if set."""
    return _read_configured_dir("ollama_models_dir", create=False)


def save_configured_ollama_models_dir(folder: Path) -> Path:
    """Persist custom Ollama models folder (OLLAMA_MODELS) in settings.json."""
    resolved = Path(folder).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    _write_settings_dict({"ollama_models_dir": str(resolved)})
    return resolved


def get_effective_ollama_models_dir() -> Path:
    """Return the active Ollama models directory (settings.json > OLLAMA_MODELS env > default)."""
    configured = get_configured_ollama_models_dir()
    if configured is not None:
        return configured
    env_dir = os.environ.get("OLLAMA_MODELS", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".ollama" / "models").resolve()


def get_tessdata_dir() -> Path:
    """Return local directory storing Tesseract .traineddata language packs."""
    d = get_data_dir() / "tessdata"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_configured_ocr_languages() -> list[str]:
    """Return user-selected Tesseract OCR language codes (defaults to English + Hindi)."""
    raw = _read_settings_dict().get("ocr_languages")
    if isinstance(raw, list):
        cleaned = [str(x).strip().lower() for x in raw if str(x).strip()]
        if cleaned:
            return cleaned
    return ["eng", "hin"]


def save_configured_ocr_languages(languages: list[str]) -> list[str]:
    """Persist selected OCR language codes in settings.json."""
    valid = {item["code"] for item in OCR_LANGUAGE_CATALOG}
    cleaned = [c.strip().lower() for c in languages if c.strip().lower() in valid]
    if not cleaned:
        cleaned = ["eng"]
    _write_settings_dict({"ocr_languages": cleaned})
    return cleaned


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

    configured = get_configured_index_dir()
    if configured is not None:
        return configured

    data_dir = get_default_app_data_dir()

    # Seamless one-time migration if a previous LocalDocumentQA index exists
    new_db = data_dir / "index.db"
    legacy_db = data_dir.parent / "LocalDocumentQA" / "index.db"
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
