"""Cross-document intelligence: timelines, document comparison, contradictions, duplicates, and decisions.

100% local and offline. Structured analysis runs deterministically without requiring
Ollama, and optionally enriches two-document comparisons with a grounded local LLM summary.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

from src.database import IndexDatabase
from src.metadata_extractor import extract_mentioned_dates, extract_passage_entities
from src.models import SearchFilters
from src.search import search_passages

_AMOUNT_RE = re.compile(
    r"(?:(?:INR|Rs\.?|USD|EUR|GBP|₹|\$|€|£)\s*[\d,]+(?:\.\d+)?(?:\s*(?:lakh|lakhs|crore|crores|million|billion|k|m|b))?|"
    r"\b[\d,]+(?:\.\d+)?\s*(?:lakh|lakhs|crore|crores|INR|USD|EUR|GBP|%)\b)",
    flags=re.IGNORECASE,
)

_APPROVAL_RE = re.compile(
    r"\b(approved\s+by|final\s+approval|officially\s+signed|signed\s+(?:on|by)|sanctioned\s+by|mom\s+signed|resolution\s+passed|authorized\s+by)\b",
    flags=re.IGNORECASE,
)
_DECISION_RE = re.compile(
    r"\b(decision\s*:|resolved\s+that|decided\s+(?:to|that)|agreed\s+(?:to|that)|concluded\s+that|board\s+resolution|finalized)\b",
    flags=re.IGNORECASE,
)
_ACTION_RE = re.compile(
    r"\b(action\s+item|action\s*:|to\s+be\s+completed\s+by|assigned\s+to|responsible\s*:|deadline\s*:|follow[- ]?up\s*:|deliverable|commitment|must\s+submit|due\s+(?:on|by))\b",
    flags=re.IGNORECASE,
)
_MEETING_RE = re.compile(
    r"\b(minutes\s+of\s+(?:the\s+)?meeting|mom\b|meeting\s+(?:conducted|held|scheduled)|attendees\s*:|agenda\s*:|review\s+meeting)\b",
    flags=re.IGNORECASE,
)
_ACTOR_RE = re.compile(
    r"\b(?:approved\s+by|signed\s+by|sanctioned\s+by|assigned\s+to|authorized\s+by|chaired\s+by|owner\s*:)\s+([A-Z][A-Za-z0-9.&' -]{1,48})",
    flags=re.IGNORECASE,
)
_EMAIL_PREFIX_RE = re.compile(r"^(?:\s*(?:re|fw|fwd)\s*:\s*)+", flags=re.IGNORECASE)
_VERSION_SUFFIX_RE = re.compile(
    r"(?:[_\-\s]+(?:v\d+(?:\.\d+)?|rev\d+|final|draft|copy|signed|updated|\d{4}[-_]?\d{2}[-_]?\d{2}))+$",
    flags=re.IGNORECASE,
)


def _best_sentence_for_pattern(text: str, needle: str | None = None, max_len: int = 280) -> str:
    """Extract a clean compact snippet centered around needle (or the opening lines)."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if len(clean) <= max_len:
        return clean
    if needle:
        idx = clean.lower().find(needle.lower())
        if idx >= 0:
            start = max(0, idx - 90)
            end = min(len(clean), idx + max_len - 90)
            prefix = "..." if start > 0 else ""
            suffix = "..." if end < len(clean) else ""
            return f"{prefix}{clean[start:end].strip()}{suffix}"
    return clean[: max_len - 3].rstrip() + "..."


def _classify_event_type(content: str, extension: str) -> str:
    if _APPROVAL_RE.search(content):
        return "approval"
    if _DECISION_RE.search(content):
        return "decision"
    if _MEETING_RE.search(content):
        return "meeting"
    if extension.lower() in {".eml", ".msg", ".pst"}:
        return "email"
    if _ACTION_RE.search(content):
        return "action_item"
    return "document"


def _normalize_amount_token(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.strip())


# ---------------------------------------------------------------------------
# 1. Chronological Timeline Reconstruction
# ---------------------------------------------------------------------------


def build_workspace_timeline(
    db: IndexDatabase,
    workspace_id: int,
    *,
    topic: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 80,
) -> dict[str, Any]:
    """Reconstruct a chronological event timeline across emails, MOMs, PDFs, spreadsheets, and scans."""
    cleaned_topic = (topic or "").strip()
    events: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str]] = set()

    def _add_passage_events(
        *,
        passage_id: int,
        file_id: int,
        file_path: str,
        relative_path: str,
        filename: str,
        extension: str,
        location: str,
        content: str,
        meta: dict[str, Any],
        doc_date: str | None,
        email_sender: str | None,
        email_subject: str | None,
        email_timestamp: str | None,
        ocr_used: bool,
        ocr_confidence: float | None,
    ) -> None:
        mentioned = meta.get("mentioned_dates")
        if not isinstance(mentioned, list):
            mentioned = extract_mentioned_dates(content, limit=4)

        candidate_dates: list[tuple[str, str]] = []
        for d in mentioned[:3]:
            if isinstance(d, str) and len(d) >= 10:
                candidate_dates.append((d[:10], "passage_date"))
        if not candidate_dates and email_timestamp and len(email_timestamp) >= 10:
            candidate_dates.append((email_timestamp[:10], "email_timestamp"))
        if not candidate_dates and doc_date and len(doc_date) >= 10:
            candidate_dates.append((doc_date[:10], "doc_date"))

        ev_type = _classify_event_type(content, extension)
        for iso_date, date_src in candidate_dates:
            if date_from and iso_date < date_from[:10]:
                continue
            if date_to and iso_date > date_to[:10]:
                continue
            dedup_key = (iso_date, file_id, location)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            events.append(
                {
                    "event_date": iso_date,
                    "date_source": date_src,
                    "event_type": ev_type,
                    "snippet": _best_sentence_for_pattern(content, iso_date if date_src == "passage_date" else None),
                    "passage_id": passage_id,
                    "file_id": file_id,
                    "file_path": file_path,
                    "relative_path": relative_path,
                    "filename": filename,
                    "extension": extension,
                    "location": location,
                    "page": meta.get("page"),
                    "email_sender": email_sender or meta.get("from"),
                    "email_subject": email_subject or meta.get("subject"),
                    "email_timestamp": email_timestamp or meta.get("date"),
                    "ocr_used": bool(ocr_used or meta.get("ocr_used")),
                    "ocr_confidence": ocr_confidence if ocr_confidence is not None else meta.get("ocr_confidence"),
                }
            )

    if cleaned_topic:
        filters = SearchFilters(date_from=date_from, date_to=date_to) if (date_from or date_to) else None
        hits = search_passages(
            db,
            workspace_id,
            cleaned_topic,
            top_k=max(30, min(limit, 80)),
            diversify_files=False,
            filters=filters,
        )
        file_meta_map: dict[int, dict[str, Any]] = {}
        if hits:
            fids = sorted({h.file_id for h in hits})
            ph = ",".join("?" for _ in fids)
            with db.connect() as conn:
                f_rows = conn.execute(
                    f"""
                    SELECT id, doc_date, email_sender, email_subject, email_timestamp, ocr_used, ocr_confidence
                    FROM files
                    WHERE workspace_id = ? AND id IN ({ph})
                    """,
                    [workspace_id, *fids],
                ).fetchall()
            for fr in f_rows:
                file_meta_map[int(fr["id"])] = dict(fr)

        for h in hits:
            fm = file_meta_map.get(h.file_id, {})
            _add_passage_events(
                passage_id=h.passage_id,
                file_id=h.file_id,
                file_path=h.file_path,
                relative_path=h.relative_path,
                filename=h.filename,
                extension=h.extension,
                location=h.location,
                content=h.content,
                meta=h.metadata,
                doc_date=fm.get("doc_date"),
                email_sender=fm.get("email_sender"),
                email_subject=fm.get("email_subject"),
                email_timestamp=fm.get("email_timestamp"),
                ocr_used=bool(fm.get("ocr_used", False)),
                ocr_confidence=fm.get("ocr_confidence"),
            )
    else:
        clauses = [
            "f.workspace_id = ?",
            "f.status = 'indexed'",
            "(f.doc_date IS NOT NULL OR f.email_timestamp IS NOT NULL OR p.metadata_json LIKE '%mentioned_dates%')",
        ]
        params: list[Any] = [workspace_id]
        if date_from:
            clauses.append("COALESCE(f.doc_date, substr(f.email_timestamp, 1, 10)) >= ?")
            params.append(date_from[:10])
        if date_to:
            clauses.append("COALESCE(f.doc_date, substr(f.email_timestamp, 1, 10)) <= ?")
            params.append(date_to[:10])

        with db.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT p.id AS passage_id, p.file_id, p.location, p.content, p.metadata_json,
                       f.file_path, f.relative_path, f.filename, f.extension,
                       f.doc_date, f.email_sender, f.email_subject, f.email_timestamp,
                       f.ocr_used, f.ocr_confidence
                FROM passages p
                JOIN files f ON f.id = p.file_id
                WHERE {' AND '.join(clauses)}
                ORDER BY COALESCE(f.doc_date, substr(f.email_timestamp, 1, 10)) ASC, p.id ASC
                LIMIT ?
                """,
                [*params, max(limit * 3, 200)],
            ).fetchall()

        for r in rows:
            meta = json.loads(r["metadata_json"] or "{}")
            _add_passage_events(
                passage_id=int(r["passage_id"]),
                file_id=int(r["file_id"]),
                file_path=str(r["file_path"]),
                relative_path=str(r["relative_path"]),
                filename=str(r["filename"]),
                extension=str(r["extension"]),
                location=str(r["location"]),
                content=str(r["content"]),
                meta=meta,
                doc_date=r["doc_date"],
                email_sender=r["email_sender"],
                email_subject=r["email_subject"],
                email_timestamp=r["email_timestamp"],
                ocr_used=bool(r["ocr_used"]),
                ocr_confidence=r["ocr_confidence"],
            )

    events.sort(key=lambda e: (e["event_date"], e["relative_path"].lower(), e["passage_id"]))
    trimmed = events[:limit]
    distinct_files = len({e["file_id"] for e in trimmed})

    return {
        "workspace_id": workspace_id,
        "topic": cleaned_topic or None,
        "total_events": len(trimmed),
        "distinct_files": distinct_files,
        "earliest_date": trimmed[0]["event_date"] if trimmed else None,
        "latest_date": trimmed[-1]["event_date"] if trimmed else None,
        "events": trimmed,
    }


# ---------------------------------------------------------------------------
# 2. Two-Document Comparison & Discrepancy / Contradiction Detection
# ---------------------------------------------------------------------------


def _load_file_passages(db: IndexDatabase, workspace_id: int, file_id: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with db.connect() as conn:
        f_row = conn.execute(
            """
            SELECT id, file_path, relative_path, filename, extension, status, passage_count,
                   doc_date, email_sender, email_recipient, email_subject, email_timestamp,
                   ocr_used, ocr_confidence
            FROM files
            WHERE workspace_id = ? AND id = ?
            """,
            (workspace_id, file_id),
        ).fetchone()
        if f_row is None:
            raise ValueError(f"File {file_id} not found in workspace {workspace_id}.")

        p_rows = conn.execute(
            """
            SELECT id, chunk_index, location, content, metadata_json
            FROM passages
            WHERE workspace_id = ? AND file_id = ?
            ORDER BY chunk_index ASC
            LIMIT 120
            """,
            (workspace_id, file_id),
        ).fetchall()

    passages = [
        {
            "passage_id": int(r["id"]),
            "chunk_index": int(r["chunk_index"]),
            "location": str(r["location"]),
            "content": str(r["content"]),
            "metadata": json.loads(r["metadata_json"] or "{}"),
        }
        for r in p_rows
    ]
    return dict(f_row), passages


def _extract_file_facts(file_info: dict[str, Any], passages: list[dict[str, Any]]) -> dict[str, Any]:
    dates_loc: dict[str, str] = {}
    amounts_loc: dict[str, str] = {}
    refs_loc: dict[str, str] = {}
    emails_loc: dict[str, str] = {}
    decisions: list[dict[str, Any]] = []

    if file_info.get("email_timestamp"):
        d = str(file_info["email_timestamp"])[:10]
        dates_loc.setdefault(d, "Email header")
    if file_info.get("doc_date"):
        dates_loc.setdefault(str(file_info["doc_date"])[:10], "Document metadata")

    for p in passages:
        loc = p["location"]
        txt = p["content"]
        ent = extract_passage_entities(txt)
        for d in ent.get("mentioned_dates", []):
            dates_loc.setdefault(d, loc)
        for ref in ent.get("reference_codes", []):
            refs_loc.setdefault(ref, loc)
        for em in ent.get("mentioned_emails", []):
            emails_loc.setdefault(em.lower(), loc)
        for m in _AMOUNT_RE.finditer(txt):
            amt = _normalize_amount_token(m.group(0))
            amounts_loc.setdefault(amt, loc)
        if _APPROVAL_RE.search(txt) or _DECISION_RE.search(txt) or _ACTION_RE.search(txt):
            decisions.append(
                {
                    "passage_id": p["passage_id"],
                    "location": loc,
                    "excerpt": _best_sentence_for_pattern(txt, max_len=240),
                }
            )

    return {
        "dates": dates_loc,
        "amounts": amounts_loc,
        "reference_codes": refs_loc,
        "emails": emails_loc,
        "decisions": decisions[:12],
    }


def compare_workspace_files(
    db: IndexDatabase,
    workspace_id: int,
    file_id_a: int,
    file_id_b: int,
    *,
    focus_topic: str | None = None,
    ollama_client: Any = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Compare two indexed files, surface date/amount/reference discrepancies, and optionally synthesize via Ollama."""
    if file_id_a == file_id_b:
        raise ValueError("Select two different files to compare.")

    info_a, passages_a = _load_file_passages(db, workspace_id, file_id_a)
    info_b, passages_b = _load_file_passages(db, workspace_id, file_id_b)

    facts_a = _extract_file_facts(info_a, passages_a)
    facts_b = _extract_file_facts(info_b, passages_b)

    discrepancies: list[dict[str, Any]] = []

    # 1. Date comparison
    dates_a = set(facts_a["dates"].keys())
    dates_b = set(facts_b["dates"].keys())
    shared_dates = sorted(dates_a & dates_b)
    only_a_dates = sorted(dates_a - dates_b)
    only_b_dates = sorted(dates_b - dates_a)
    if only_a_dates or only_b_dates:
        discrepancies.append(
            {
                "category": "date",
                "severity": "high" if (only_a_dates and only_b_dates) else "medium",
                "summary": (
                    "Different dates appear across the two documents."
                    if (only_a_dates and only_b_dates)
                    else "Dates mentioned in one document do not appear in the other."
                ),
                "only_in_a": [{"value": d, "location": facts_a["dates"][d]} for d in only_a_dates[:8]],
                "only_in_b": [{"value": d, "location": facts_b["dates"][d]} for d in only_b_dates[:8]],
                "shared": shared_dates[:8],
            }
        )

    # 2. Monetary amounts & numeric figures comparison
    amts_a = set(facts_a["amounts"].keys())
    amts_b = set(facts_b["amounts"].keys())
    shared_amts = sorted(amts_a & amts_b)
    only_a_amts = sorted(amts_a - amts_b)
    only_b_amts = sorted(amts_b - amts_a)
    if only_a_amts or only_b_amts:
        discrepancies.append(
            {
                "category": "amount",
                "severity": "high" if (only_a_amts and only_b_amts) else "medium",
                "summary": (
                    "Different monetary figures or percentages are reported between the two files."
                    if (only_a_amts and only_b_amts)
                    else "Figures appear in one document that are absent in the other."
                ),
                "only_in_a": [{"value": a, "location": facts_a["amounts"][a]} for a in only_a_amts[:8]],
                "only_in_b": [{"value": a, "location": facts_b["amounts"][a]} for a in only_b_amts[:8]],
                "shared": shared_amts[:8],
            }
        )

    # 3. Reference codes comparison
    refs_a = set(facts_a["reference_codes"].keys())
    refs_b = set(facts_b["reference_codes"].keys())
    shared_refs = sorted(refs_a & refs_b)
    only_a_refs = sorted(refs_a - refs_b)
    only_b_refs = sorted(refs_b - refs_a)
    if only_a_refs or only_b_refs:
        discrepancies.append(
            {
                "category": "reference",
                "severity": "low",
                "summary": "Reference codes differ or are unique to one document.",
                "only_in_a": [{"value": r, "location": facts_a["reference_codes"][r]} for r in only_a_refs[:8]],
                "only_in_b": [{"value": r, "location": facts_b["reference_codes"][r]} for r in only_b_refs[:8]],
                "shared": shared_refs[:8],
            }
        )

    # Compute Jaccard token similarity across both documents for quick relatedness score
    tok_re = re.compile(r"[A-Za-z0-9\u0900-\u0D7F]{3,}")
    words_a = {w.lower() for p in passages_a[:30] for w in tok_re.findall(p["content"])}
    words_b = {w.lower() for p in passages_b[:30] for w in tok_re.findall(p["content"])}
    union_n = len(words_a | words_b)
    overlap_pct = round((len(words_a & words_b) / union_n) * 100.0, 1) if union_n > 0 else 0.0

    # Optional grounded local AI comparison summary (when Ollama + model are ready)
    ai_summary: str | None = None
    if ollama_client is not None and (model_name or "").strip() and ollama_client.is_available():
        def _pick_sample(plist: list[dict[str, Any]], tag: str) -> str:
            chosen = plist[:3]
            if focus_topic and focus_topic.strip():
                ft = focus_topic.strip().lower()
                matched = [p for p in plist if ft in p["content"].lower()]
                if matched:
                    chosen = matched[:3]
            return "\n\n".join(
                f"[{tag}{i}] ({p['location']}): {p['content'][:750]}"
                for i, p in enumerate(chosen, start=1)
            )

        block_a = _pick_sample(passages_a, "A")
        block_b = _pick_sample(passages_b, "B")
        topic_line = f"Focus specifically on: {focus_topic.strip()}\n" if (focus_topic and focus_topic.strip()) else ""
        sys_p = (
            "You are FileFetch, a strict local document comparison analyst. "
            "Compare ONLY the two provided document excerpts (Document A [A#] and Document B [B#]). "
            "List key agreements and any discrepancies/contradictions concisely with [A#]/[B#] citations. "
            "Never invent details."
        )
        usr_p = (
            f"{topic_line}"
            f"Document A ({info_a['filename']}):\n{block_a}\n\n"
            f"Document B ({info_b['filename']}):\n{block_b}\n\n"
            "Summarize key agreements and discrepancies clearly in 3-5 bullet points with [A#] and [B#] citations."
        )
        try:
            ai_summary = ollama_client.generate(model_name.strip(), sys_p, usr_p).strip() or None
        except Exception:
            ai_summary = None

    return {
        "workspace_id": workspace_id,
        "focus_topic": (focus_topic or "").strip() or None,
        "file_a": {
            "id": int(info_a["id"]),
            "filename": str(info_a["filename"]),
            "relative_path": str(info_a["relative_path"]),
            "file_path": str(info_a["file_path"]),
            "extension": str(info_a["extension"]),
            "doc_date": info_a["doc_date"],
            "email_timestamp": info_a["email_timestamp"],
            "passage_count": int(info_a["passage_count"]),
            "dates": sorted(dates_a)[:12],
            "amounts": sorted(amts_a)[:12],
            "reference_codes": sorted(refs_a)[:12],
            "decisions": facts_a["decisions"][:5],
        },
        "file_b": {
            "id": int(info_b["id"]),
            "filename": str(info_b["filename"]),
            "relative_path": str(info_b["relative_path"]),
            "file_path": str(info_b["file_path"]),
            "extension": str(info_b["extension"]),
            "doc_date": info_b["doc_date"],
            "email_timestamp": info_b["email_timestamp"],
            "passage_count": int(info_b["passage_count"]),
            "dates": sorted(dates_b)[:12],
            "amounts": sorted(amts_b)[:12],
            "reference_codes": sorted(refs_b)[:12],
            "decisions": facts_b["decisions"][:5],
        },
        "lexical_overlap_percent": overlap_pct,
        "shared_dates": shared_dates[:12],
        "shared_amounts": shared_amts[:12],
        "shared_reference_codes": shared_refs[:12],
        "discrepancies": discrepancies,
        "ai_summary": ai_summary,
    }


# ---------------------------------------------------------------------------
# 3. Exact Duplicate Detection & Related Cross-Document Record Grouping
# ---------------------------------------------------------------------------


def find_duplicate_and_related_files(
    db: IndexDatabase, workspace_id: int
) -> dict[str, Any]:
    """Identify exact duplicate files (same SHA-256) and related cross-document clusters."""
    with db.connect() as conn:
        f_rows = conn.execute(
            """
            SELECT id, file_path, relative_path, filename, extension, size_bytes,
                   content_hash, status, doc_date, email_subject, email_timestamp
            FROM files
            WHERE workspace_id = ? AND status = 'indexed'
            ORDER BY relative_path COLLATE NOCASE
            """,
            (workspace_id,),
        ).fetchall()

        p_rows = conn.execute(
            """
            SELECT file_id, metadata_json
            FROM passages
            WHERE workspace_id = ? AND metadata_json LIKE '%reference_codes%'
            """,
            (workspace_id,),
        ).fetchall()

    files_by_id: dict[int, dict[str, Any]] = {}
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_stem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in f_rows:
        item = {
            "id": int(r["id"]),
            "file_path": str(r["file_path"]),
            "relative_path": str(r["relative_path"]),
            "filename": str(r["filename"]),
            "extension": str(r["extension"]),
            "size_bytes": int(r["size_bytes"]),
            "doc_date": r["doc_date"],
            "email_subject": r["email_subject"],
            "email_timestamp": r["email_timestamp"],
        }
        files_by_id[item["id"]] = item

        ch = r["content_hash"]
        if ch:
            by_hash[str(ch)].append(item)

        stem = item["filename"].rsplit(".", 1)[0]
        norm_stem = _VERSION_SUFFIX_RE.sub("", stem).strip(" _-").lower()
        if len(norm_stem) >= 4:
            by_stem[norm_stem].append(item)

        subj = (r["email_subject"] or "").strip()
        if subj:
            norm_subj = _EMAIL_PREFIX_RE.sub("", subj).strip().lower()
            if len(norm_subj) >= 4:
                by_subject[norm_subj].append(item)

    # Exact duplicate groups
    exact_duplicates: list[dict[str, Any]] = []
    reclaimable_bytes = 0
    for ch, grp in by_hash.items():
        if len(grp) > 1:
            size_each = grp[0]["size_bytes"]
            reclaimable_bytes += size_each * (len(grp) - 1)
            exact_duplicates.append(
                {
                    "content_hash": ch[:12],
                    "count": len(grp),
                    "size_bytes": size_each,
                    "files": grp,
                }
            )
    exact_duplicates.sort(key=lambda g: (-g["size_bytes"] * g["count"], -g["count"]))

    # Reference-code linked clusters (e.g., email + MOM PDF + Excel sheet sharing DOC-104)
    by_ref: dict[str, set[int]] = defaultdict(set)
    for pr in p_rows:
        fid = int(pr["file_id"])
        if fid not in files_by_id:
            continue
        try:
            meta = json.loads(pr["metadata_json"] or "{}")
            for code in meta.get("reference_codes") or []:
                if isinstance(code, str) and len(code) >= 4:
                    by_ref[code.upper()].add(fid)
        except Exception:
            continue

    related_clusters: list[dict[str, Any]] = []
    seen_cluster_sigs: set[tuple[int, ...]] = set()

    def _add_cluster(label: str, reason: str, file_list: list[dict[str, Any]]) -> None:
        uniq = {f["id"]: f for f in file_list}
        if len(uniq) < 2:
            return
        sig = tuple(sorted(uniq.keys()))
        if sig in seen_cluster_sigs:
            return
        seen_cluster_sigs.add(sig)
        related_clusters.append(
            {
                "label": label,
                "reason": reason,
                "count": len(uniq),
                "files": sorted(uniq.values(), key=lambda x: x["relative_path"].lower()),
            }
        )

    for ref_code, fids in sorted(by_ref.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(fids) >= 2:
            _add_cluster(
                f"Reference {ref_code}",
                f"Shared reference code ({ref_code}) across multiple records",
                [files_by_id[fid] for fid in fids],
            )

    for norm_subj, grp in sorted(by_subject.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(grp) >= 2:
            display = grp[0]["email_subject"] or norm_subj
            _add_cluster(
                f'Email Thread: "{display[:60]}"',
                "Shared email conversation subject",
                grp,
            )

    for norm_stem, grp in sorted(by_stem.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(grp) >= 2:
            _add_cluster(
                f'Related versions: "{norm_stem}"',
                "Similar base filename / document revisions or formats",
                grp,
            )

    return {
        "workspace_id": workspace_id,
        "exact_duplicate_groups": exact_duplicates[:50],
        "duplicate_file_count": sum(g["count"] - 1 for g in exact_duplicates),
        "reclaimable_mb": round(reclaimable_bytes / (1024 ** 2), 2),
        "related_clusters": related_clusters[:50],
    }


# ---------------------------------------------------------------------------
# 4. Decisions, Approvals, Meetings & Action-Item Extraction
# ---------------------------------------------------------------------------


def extract_decisions_and_actions(
    db: IndexDatabase,
    workspace_id: int,
    *,
    topic: str | None = None,
    limit: int = 80,
) -> dict[str, Any]:
    """Extract documented approvals, decisions, meeting minutes, and action items with full traceability."""
    cleaned_topic = (topic or "").strip()
    candidates: list[dict[str, Any]] = []

    if cleaned_topic:
        hits = search_passages(
            db,
            workspace_id,
            cleaned_topic,
            top_k=max(30, min(limit, 80)),
            diversify_files=False,
        )
        for h in hits:
            candidates.append(
                {
                    "passage_id": h.passage_id,
                    "file_id": h.file_id,
                    "file_path": h.file_path,
                    "relative_path": h.relative_path,
                    "filename": h.filename,
                    "extension": h.extension,
                    "location": h.location,
                    "content": h.content,
                    "metadata": h.metadata,
                    "doc_date": None,
                    "email_timestamp": h.metadata.get("date"),
                }
            )
    else:
        with db.connect() as conn:
            rows = conn.execute(
                """
                SELECT p.id AS passage_id, p.file_id, p.location, p.content, p.metadata_json,
                       f.file_path, f.relative_path, f.filename, f.extension,
                       f.doc_date, f.email_timestamp
                FROM passages p
                JOIN files f ON f.id = p.file_id
                WHERE f.workspace_id = ? AND f.status = 'indexed'
                  AND (
                      p.metadata_json LIKE '%has_decision_or_action%'
                      OR LOWER(p.content) LIKE '%approved%'
                      OR LOWER(p.content) LIKE '%signed%'
                      OR LOWER(p.content) LIKE '%decision%'
                      OR LOWER(p.content) LIKE '%action item%'
                      OR LOWER(p.content) LIKE '%resolved%'
                      OR LOWER(p.content) LIKE '%minutes of%'
                  )
                ORDER BY COALESCE(f.doc_date, substr(f.email_timestamp, 1, 10), '9999-99-99') DESC, p.id ASC
                LIMIT ?
                """,
                (workspace_id, max(limit * 3, 240)),
            ).fetchall()
        for r in rows:
            candidates.append(
                {
                    "passage_id": int(r["passage_id"]),
                    "file_id": int(r["file_id"]),
                    "file_path": str(r["file_path"]),
                    "relative_path": str(r["relative_path"]),
                    "filename": str(r["filename"]),
                    "extension": str(r["extension"]),
                    "location": str(r["location"]),
                    "content": str(r["content"]),
                    "metadata": json.loads(r["metadata_json"] or "{}"),
                    "doc_date": r["doc_date"],
                    "email_timestamp": r["email_timestamp"],
                }
            )

    items: list[dict[str, Any]] = []
    counts = {"approval": 0, "decision": 0, "action_item": 0, "meeting": 0}

    for cand in candidates:
        txt = cand["content"]
        kind: str | None = None
        match_text: str | None = None
        for label, rx in (
            ("approval", _APPROVAL_RE),
            ("action_item", _ACTION_RE),
            ("decision", _DECISION_RE),
            ("meeting", _MEETING_RE),
        ):
            m = rx.search(txt)
            if m:
                kind = label
                match_text = m.group(0)
                break
        if kind is None:
            continue

        actor_m = _ACTOR_RE.search(txt)
        actor = actor_m.group(1).strip(" .,;:") if actor_m else None
        dates = cand["metadata"].get("mentioned_dates")
        if not isinstance(dates, list):
            dates = extract_mentioned_dates(txt, limit=2)
        item_date = (
            dates[0]
            if dates
            else (
                str(cand["email_timestamp"])[:10]
                if cand.get("email_timestamp")
                else cand.get("doc_date")
            )
        )

        counts[kind] += 1
        items.append(
            {
                "kind": kind,
                "date": item_date,
                "actor": actor,
                "excerpt": _best_sentence_for_pattern(txt, match_text, max_len=280),
                "passage_id": cand["passage_id"],
                "file_id": cand["file_id"],
                "file_path": cand["file_path"],
                "relative_path": cand["relative_path"],
                "filename": cand["filename"],
                "extension": cand["extension"],
                "location": cand["location"],
                "page": cand["metadata"].get("page"),
            }
        )
        if len(items) >= limit:
            break

    return {
        "workspace_id": workspace_id,
        "topic": cleaned_topic or None,
        "total": len(items),
        "counts": counts,
        "items": items,
    }
