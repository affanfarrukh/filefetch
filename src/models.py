"""Data models for FileFetch."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Workspace:
    id: int
    name: str
    folder_path: str
    created_at: str
    last_indexed_at: str | None = None


@dataclass(slots=True)
class ExtractedPassage:
    location: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExtractionOutcome:
    status: str  # "indexed", "skipped", "needs_ocr", "failed"
    passages: list[ExtractedPassage] = field(default_factory=list)
    message: str = ""


@dataclass(slots=True)
class IndexedFile:
    id: int
    workspace_id: int
    file_path: str
    relative_path: str
    filename: str
    extension: str
    size_bytes: int
    mtime_ns: int
    content_hash: str | None
    status: str  # "indexed", "skipped", "needs_ocr", "failed"
    status_message: str
    passage_count: int
    indexed_at: str
    doc_date: str | None = None
    email_sender: str | None = None
    email_recipient: str | None = None
    email_subject: str | None = None
    email_timestamp: str | None = None
    ocr_confidence: float | None = None
    ocr_used: bool = False


@dataclass(slots=True)
class RefreshSummary:
    workspace_id: int
    scanned: int = 0
    indexed: int = 0
    unchanged: int = 0
    skipped: int = 0
    needs_ocr: int = 0
    failed: int = 0
    removed: int = 0
    cancelled: bool = False
    errors: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SearchFilters:
    """Optional structured filters applied strictly within the active workspace."""

    date_from: str | None = None  # YYYY-MM-DD inclusive
    date_to: str | None = None  # YYYY-MM-DD inclusive
    extensions: list[str] | None = None  # e.g. [".pdf", ".msg", ".pst"]
    folder_prefix: str | None = None  # subfolder prefix inside workspace relative_path
    sender: str | None = None  # substring match on email_sender / recipient / subject
    ocr_only: bool = False

    def is_active(self) -> bool:
        return bool(
            (self.date_from and self.date_from.strip())
            or (self.date_to and self.date_to.strip())
            or (self.extensions and len(self.extensions) > 0)
            or (self.folder_prefix and self.folder_prefix.strip())
            or (self.sender and self.sender.strip())
            or self.ocr_only
        )


@dataclass(slots=True)
class SearchResult:
    passage_id: int
    source_id: str  # e.g., "S1"
    workspace_id: int
    file_id: int
    file_path: str
    relative_path: str
    filename: str
    extension: str
    location: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AnswerResult:
    mode: str  # "ask" or "search"
    status: str  # "answered", "unverifiable", "calculation_outside_mvp", "citation_failed", "ollama_unavailable", "search_only", "no_evidence"
    answer: str | None
    citations_valid: bool
    cited_source_ids: list[str] = field(default_factory=list)
    results: list[SearchResult] = field(default_factory=list)
    notice: str | None = None
    hybrid_used: bool = False
    hybrid_mode: str = "fts5"  # "full", "rerank", or "fts5"
    embedding_model: str | None = None
    confidence: str | None = None  # "high", "medium", "low", "unverified"
    confidence_reason: str | None = None
    rewritten_query: str | None = None


@dataclass(slots=True)
class ChatSession:
    id: int
    workspace_id: int
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


@dataclass(slots=True)
class ChatMessage:
    id: int
    session_id: int
    role: str  # "user" or "assistant"
    content: str
    mode: str = "ask"
    status: str | None = None
    answer_payload: dict[str, Any] | None = None
    created_at: str = ""
