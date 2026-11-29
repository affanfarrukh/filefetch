"""Lightweight local metadata, date, email, and entity extraction (zero external dependencies)."""

from __future__ import annotations

import email.utils
import re
from datetime import datetime
from typing import Any

from src.models import ExtractedPassage

_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

# ISO: 2023-03-14
_ISO_DATE_RE = re.compile(r"\b((?:19|20)\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])\b")
# DMY numeric: 14/03/2023 or 14-03-2023
_DMY_NUM_RE = re.compile(r"\b(0?[1-9]|[12]\d|3[01])[-/.](0?[1-9]|1[0-2])[-/.]((?:19|20)\d{2})\b")
# Day Month Year: 14 March 2023 or 14th Mar, 2023
_DMY_WORD_RE = re.compile(
    r"\b(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+"
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"[\s,]+((?:19|20)\d{2})\b",
    flags=re.IGNORECASE,
)
# Month Day, Year: March 14, 2023
_MDY_WORD_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?,\s*((?:19|20)\d{2})\b",
    flags=re.IGNORECASE,
)

_REF_CODE_RE = re.compile(r"\b[A-Z]{2,8}[-_]\d{2,6}(?:[-_][A-Z0-9]{1,6})?\b")
_EMAIL_ADDR_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_DECISION_ACTION_RE = re.compile(
    r"\b(approved\s+by|signed\s+(?:on|by)|final\s+approval|decision\s*:|action\s+item|resolved\s+that|mom\s+signed|minutes\s+of\s+(?:the\s+)?meeting)\b",
    flags=re.IGNORECASE,
)


def _valid_iso_date(year: int, month: int, day: int) -> str | None:
    try:
        dt = datetime(year, month, day)
        return dt.strftime("%Y-%m-%d")
    except ValueError:
        return None


def extract_mentioned_dates(text: str, *, limit: int = 12) -> list[str]:
    """Extract normalized YYYY-MM-DD dates mentioned inside text (distinct from file mtime)."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()

    def _add(iso: str | None) -> None:
        if iso and iso not in seen and len(found) < limit:
            seen.add(iso)
            found.append(iso)

    for m in _ISO_DATE_RE.finditer(text):
        _add(_valid_iso_date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
    for m in _DMY_WORD_RE.finditer(text):
        mon = _MONTH_MAP.get(m.group(2).lower())
        if mon:
            _add(_valid_iso_date(int(m.group(3)), mon, int(m.group(1))))
    for m in _MDY_WORD_RE.finditer(text):
        mon = _MONTH_MAP.get(m.group(1).lower())
        if mon:
            _add(_valid_iso_date(int(m.group(3)), mon, int(m.group(2))))
    for m in _DMY_NUM_RE.finditer(text):
        _add(_valid_iso_date(int(m.group(3)), int(m.group(2)), int(m.group(1))))

    return found


def normalize_email_date(raw_date: str | None) -> str | None:
    """Normalize an RFC 2822 or ISO email Date header into YYYY-MM-DD HH:MM:SS (UTC/local)."""
    val = (raw_date or "").strip()
    if not val:
        return None
    try:
        dt = email.utils.parsedate_to_datetime(val)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        pass
    dates = extract_mentioned_dates(val, limit=1)
    return dates[0] if dates else val[:32]


def extract_passage_entities(text: str) -> dict[str, Any]:
    """Extract lightweight dates, reference codes, emails, and decision/action signals."""
    sample = text[:4000]
    dates = extract_mentioned_dates(sample, limit=8)
    refs = list(dict.fromkeys(_REF_CODE_RE.findall(sample)))[:10]
    emails = list(dict.fromkeys(_EMAIL_ADDR_RE.findall(sample)))[:8]
    has_decision = bool(_DECISION_ACTION_RE.search(sample))

    out: dict[str, Any] = {}
    if dates:
        out["mentioned_dates"] = dates
    if refs:
        out["reference_codes"] = refs
    if emails:
        out["mentioned_emails"] = emails
    if has_decision:
        out["has_decision_or_action"] = True
    return out


def summarize_file_metadata(passages: list[ExtractedPassage]) -> dict[str, Any]:
    """Derive file-level structured metadata from extracted passages (keeping dates distinct)."""
    doc_date: str | None = None
    email_sender: str | None = None
    email_recipient: str | None = None
    email_subject: str | None = None
    email_timestamp: str | None = None
    ocr_confidences: list[float] = []
    ocr_used = False

    for p in passages:
        meta = p.metadata
        if not email_sender and meta.get("from"):
            email_sender = str(meta["from"]).strip()[:200]
        if not email_recipient and meta.get("to"):
            email_recipient = str(meta["to"]).strip()[:200]
        if not email_subject and meta.get("subject"):
            email_subject = str(meta["subject"]).strip()[:240]
        if not email_timestamp and meta.get("date"):
            email_timestamp = normalize_email_date(str(meta["date"]))

        if meta.get("ocr_used"):
            ocr_used = True
        if meta.get("ocr_confidence") is not None:
            try:
                ocr_confidences.append(float(meta["ocr_confidence"]))
            except (TypeError, ValueError):
                pass

        # Enrich passage metadata with lightweight dates/codes if not already present
        if "mentioned_dates" not in meta:
            ent = extract_passage_entities(p.content)
            for k, v in ent.items():
                meta.setdefault(k, v)

        if doc_date is None:
            m_dates = meta.get("mentioned_dates")
            if isinstance(m_dates, list) and m_dates:
                doc_date = str(m_dates[0])

    if doc_date is None and email_timestamp:
        doc_date = email_timestamp[:10]

    avg_ocr_conf = (
        round(sum(ocr_confidences) / len(ocr_confidences), 1) if ocr_confidences else None
    )

    return {
        "doc_date": doc_date,
        "email_sender": email_sender,
        "email_recipient": email_recipient,
        "email_subject": email_subject,
        "email_timestamp": email_timestamp,
        "ocr_confidence": avg_ocr_conf,
        "ocr_used": ocr_used,
    }
