"""SQLite FTS5 search with exact identifier, phrase, filename, and diversity ranking."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable

from src.config import DEFAULT_TOP_K, FULL_EMBEDDING_PASSAGE_LIMIT, RERANK_CANDIDATE_LIMIT
from src.database import IndexDatabase
from src.embeddings import rerank_candidates_semantically, semantic_search_passages
from src.models import SearchFilters, SearchResult
from src.vector_store import MMapVectorStore

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "across", "after", "again", "all", "am", "an", "and",
        "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
        "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
        "down", "during", "each", "entire", "every", "few", "for", "from", "further",
        "get", "give", "had", "has", "have", "having", "he", "her", "here", "hers",
        "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just",
        "me", "more", "most", "my", "no", "nor", "not", "now", "of", "off", "on",
        "once", "only", "or", "other", "our", "out", "over", "own", "please", "same",
        "she", "should", "show", "so", "some", "such", "tell", "than", "that", "the",
        "their", "them", "then", "there", "these", "they", "this", "those", "through",
        "to", "too", "under", "until", "up", "us", "very", "was", "we", "were", "what",
        "when", "where", "which", "while", "who", "whom", "whole", "why", "will", "with",
        "would", "you", "your",
    }
)

_WORD_CHAR = r"[\w\u0900-\u0D7F\u0600-\u06FF]"
_TOKEN_RE = re.compile(rf"{_WORD_CHAR}+(?:[-_.]{_WORD_CHAR}+)*", flags=re.UNICODE)
_IDENTIFIER_RE = re.compile(r"(?:[-_.]|\d)")
_OVERVIEW_QUERY_RE = re.compile(
    r"\b(summarize|summary|overview|what\s+does\s+this|what\s+is\s+this\s+(?:app|application|project|folder|workspace|repo|system|product)|describe\s+this|tell\s+me\s+about\s+this)\b",
    flags=re.IGNORECASE,
)
_OVERVIEW_FILENAME_HINTS = (
    "readme", "overview", "summary", "brief", "about", "intro", "architecture", "index", "spec", "prd"
)


@dataclass(slots=True)
class ParsedQuery:
    raw: str
    phrases: list[str]
    all_tokens: list[str]
    content_tokens: list[str]
    identifier_tokens: list[str]
    subword_tokens: list[str]


def parse_query(query: str) -> ParsedQuery:
    raw = query.strip()
    phrases = [p.strip() for p in re.findall(r'"([^"]+)"', raw) if p.strip()]
    remainder = re.sub(r'"[^"]*"', " ", raw)

    all_tokens: list[str] = []
    seen_lower: set[str] = set()
    for match in _TOKEN_RE.findall(remainder):
        low = match.lower()
        if low not in seen_lower:
            seen_lower.add(low)
            all_tokens.append(match)

    # Include tokens from phrases too for coverage & fallback
    for phrase in phrases:
        for match in _TOKEN_RE.findall(phrase):
            low = match.lower()
            if low not in seen_lower:
                seen_lower.add(low)
                all_tokens.append(match)

    content_tokens = [
        t for t in all_tokens if t.lower() not in STOPWORDS or bool(_IDENTIFIER_RE.search(t))
    ]
    if not content_tokens:
        content_tokens = list(all_tokens)

    identifier_tokens = [
        t for t in content_tokens if ("-" in t or "_" in t or "." in t or (any(c.isdigit() for c in t) and any(c.isalpha() for c in t)))
    ]

    subword_tokens: list[str] = []
    seen_sub: set[str] = set()
    for tok in content_tokens:
        for part in re.split(r"[-_.]+", tok):
            p_low = part.lower()
            if p_low and p_low not in STOPWORDS and p_low not in seen_sub:
                seen_sub.add(p_low)
                subword_tokens.append(part)
    if not subword_tokens:
        subword_tokens = list(content_tokens)

    return ParsedQuery(
        raw=raw,
        phrases=phrases,
        all_tokens=all_tokens,
        content_tokens=content_tokens,
        identifier_tokens=identifier_tokens,
        subword_tokens=subword_tokens,
    )


def _fts_quote(term: str) -> str:
    escaped = term.replace('"', '""')
    return f'"{escaped}"'


def _run_fts_query(
    db: IndexDatabase,
    table_name: str,
    fts_expr: str,
    workspace_id: int,
    limit: int,
) -> dict[int, float]:
    """Run an FTS5 MATCH query strictly scoped to workspace_id. Returns passage_id -> bm25 score."""
    if not fts_expr.strip():
        return {}
    sql = f"""
        SELECT rowid AS passage_id, bm25({table_name}, 1.0, 2.5, 1.5, 1.2) AS rank_score
        FROM {table_name}
        WHERE {table_name} MATCH ? AND workspace_id = ?
        ORDER BY rank_score ASC
        LIMIT ?
    """
    scores: dict[int, float] = {}
    try:
        with db.connect() as conn:
            rows = conn.execute(sql, (fts_expr, workspace_id, limit)).fetchall()
        for r in rows:
            # SQLite FTS5 bm25() returns more negative values for better matches
            pid = int(r["passage_id"])
            val = -float(r["rank_score"])
            scores[pid] = max(val, 0.01)
    except Exception:
        return {}
    return scores


def _whole_token_present(text: str, token: str) -> bool:
    pattern = rf"(?<![A-Za-z0-9_-]){re.escape(token)}(?![A-Za-z0-9_-])"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def _token_present_loose(text: str, token: str) -> bool:
    if any(ch in token for ch in "-_."):
        return _whole_token_present(text, token)
    pattern = rf"\b{re.escape(token)}\b"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def search_passages(
    db: IndexDatabase,
    workspace_id: int,
    query: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    diversify_files: bool = False,
    max_per_file_first_pass: int = 2,
    ollama_client: Any = None,
    embed_model: str | None = None,
    on_status: Callable[[str], None] | None = None,
    filters: SearchFilters | None = None,
) -> list[SearchResult]:
    """Search passages strictly within workspace_id using Hybrid FTS5 + memory-mapped vectors + filters."""
    parsed = parse_query(query)
    if not parsed.content_tokens and not parsed.phrases:
        return []
    if on_status is not None:
        on_status("Searching indexed files for matching passages...")

    allowed_ids: set[int] | None = None
    if filters is not None and filters.is_active():
        allowed_ids = db.list_filtered_passage_ids(workspace_id, filters)
        if not allowed_ids:
            return []

    candidate_limit = max(top_k * 16, 120) if allowed_ids is not None else max(top_k * 8, 40)
    exact_scores: dict[int, float] = {}
    std_scores: dict[int, float] = {}

    def _matched_count(scores_map: dict[int, float]) -> int:
        if allowed_ids is None:
            return len(scores_map)
        return sum(1 for pid in scores_map if pid in allowed_ids)

    # 1. Exact FTS5 table — AND-first for 20 GB speed; only fall back to OR when AND has too few hits
    exact_parts: list[str] = [_fts_quote(p) for p in parsed.phrases]
    exact_parts.extend(_fts_quote(t) for t in parsed.content_tokens)

    if exact_parts:
        if len(exact_parts) > 1:
            for pid, sc in _run_fts_query(
                db, "passages_fts_exact", " AND ".join(exact_parts), workspace_id, candidate_limit
            ).items():
                exact_scores[pid] = max(exact_scores.get(pid, 0.0), sc * 2.0 + 5.0)
        if len(exact_parts) == 1 or _matched_count(exact_scores) < top_k * 2:
            for pid, sc in _run_fts_query(
                db, "passages_fts_exact", " OR ".join(exact_parts), workspace_id, candidate_limit
            ).items():
                exact_scores[pid] = max(exact_scores.get(pid, 0.0), sc)

    # 2. Standard FTS5 table (natural language, Unicode/Indic words, split subwords) — AND-first
    std_parts: list[str] = [_fts_quote(p) for p in parsed.phrases]
    std_parts.extend(_fts_quote(t) for t in parsed.subword_tokens)
    if std_parts:
        if len(std_parts) > 1:
            for pid, sc in _run_fts_query(
                db, "passages_fts", " AND ".join(std_parts), workspace_id, candidate_limit
            ).items():
                std_scores[pid] = max(std_scores.get(pid, 0.0), sc * 1.6 + 3.0)
        combined_so_far = set(exact_scores.keys()) | set(std_scores.keys())
        hit_cnt = (
            len(combined_so_far)
            if allowed_ids is None
            else sum(1 for pid in combined_so_far if pid in allowed_ids)
        )
        if len(std_parts) == 1 or hit_cnt < top_k * 3:
            for pid, sc in _run_fts_query(
                db, "passages_fts", " OR ".join(std_parts), workspace_id, candidate_limit
            ).items():
                std_scores[pid] = max(std_scores.get(pid, 0.0), sc)

    candidate_ids: set[int] = set(exact_scores.keys()) | set(std_scores.keys())
    overview_boosts: dict[int, float] = {}

    # 2b. For broad overview/summary questions (e.g., "What does this application do?"),
    # include opening passages of overview/README/brief documents in this workspace.
    if diversify_files and _OVERVIEW_QUERY_RE.search(parsed.raw):
        with db.connect() as conn:
            ov_rows = conn.execute(
                """
                SELECT p.id, p.chunk_index, f.filename, f.relative_path
                FROM passages p
                JOIN files f ON f.id = p.file_id
                WHERE p.workspace_id = ? AND p.chunk_index <= 1 AND f.status = 'indexed'
                ORDER BY p.chunk_index ASC, LENGTH(f.relative_path) ASC
                LIMIT 30
                """,
                (workspace_id,),
            ).fetchall()
        for r in ov_rows:
            pid = int(r["id"])
            fname_low = r["filename"].lower()
            rel_low = r["relative_path"].lower()
            is_top_level = ("\\" not in rel_low and "/" not in rel_low)
            boost = 4.0
            if any(hint in fname_low for hint in _OVERVIEW_FILENAME_HINTS):
                boost = 44.0 if "readme" in fname_low else 22.0
                if is_top_level:
                    boost += 8.0
                if int(r["chunk_index"]) == 0:
                    boost += 8.0
            elif is_top_level and int(r["chunk_index"]) == 0:
                boost = 10.0
            candidate_ids.add(pid)
            overview_boosts[pid] = boost

    # 3. Direct filename / path LIKE fallback within workspace_id (fast: scans tiny files table only;
    # full-text content is already indexed by passages_fts_exact / passages_fts).
    like_terms = list(parsed.phrases) + list(parsed.identifier_tokens)
    if not like_terms and len(parsed.raw) <= 80 and "." in parsed.raw:
        like_terms.append(parsed.raw)

    if like_terms:
        with db.connect() as conn:
            matched_file_ids: list[int] = []
            for term in like_terms[:6]:
                pat = f"%{term}%"
                f_rows = conn.execute(
                    """
                    SELECT id
                    FROM files
                    WHERE workspace_id = ?
                      AND status = 'indexed'
                      AND (
                          LOWER(filename) LIKE LOWER(?)
                          OR LOWER(relative_path) LIKE LOWER(?)
                      )
                    LIMIT 15
                    """,
                    (workspace_id, pat, pat),
                ).fetchall()
                for fr in f_rows:
                    fid = int(fr["id"])
                    if fid not in matched_file_ids:
                        matched_file_ids.append(fid)

            if matched_file_ids:
                f_ph = ",".join("?" for _ in matched_file_ids)
                p_rows = conn.execute(
                    f"""
                    SELECT id
                    FROM passages
                    WHERE workspace_id = ? AND file_id IN ({f_ph}) AND chunk_index < 3
                    LIMIT ?
                    """,
                    [workspace_id, *matched_file_ids, candidate_limit],
                ).fetchall()
                for r in p_rows:
                    candidate_ids.add(int(r["id"]))

    # 3b. Optional local semantic vector retrieval (strictly scoped to workspace_id).
    # Uses full-corpus MMapVectorStore whenever populated (even for 20 GB workspaces!) or
    # when workspace <= FULL_EMBEDDING_PASSAGE_LIMIT; otherwise uses fast two-stage reranking.
    semantic_scores: dict[int, float] = {}
    use_two_stage_rerank = False
    if ollama_client is not None:
        resolved_embed_model = (embed_model or "").strip()
        if not resolved_embed_model:
            detect_fn = getattr(ollama_client, "detect_embedding_model", None)
            if detect_fn is not None:
                try:
                    resolved_embed_model = detect_fn() or ""
                except Exception:
                    resolved_embed_model = ""

        mmap_ready = bool(
            resolved_embed_model
            and MMapVectorStore(db.db_path, workspace_id, resolved_embed_model).get_stats()["ready"]
        )
        ws_passage_count = db.get_passage_count(workspace_id)
        if mmap_ready or ws_passage_count <= FULL_EMBEDDING_PASSAGE_LIMIT:
            sem_map, _used_embed = semantic_search_passages(
                db,
                workspace_id,
                parsed.raw,
                ollama_client,
                embed_model=resolved_embed_model or None,
                limit=candidate_limit,
                allowed_passage_ids=allowed_ids,
            )
            semantic_scores = sem_map
            candidate_ids.update(semantic_scores.keys())
        else:
            use_two_stage_rerank = True

    if allowed_ids is not None:
        candidate_ids &= allowed_ids

    if not candidate_ids:
        return []

    # Fetch candidate passage details strictly within workspace_id
    placeholders = ",".join("?" for _ in candidate_ids)
    with db.connect() as conn:
        rows = conn.execute(
            f"""
            SELECT p.id AS passage_id, p.workspace_id, p.file_id, p.location, p.content, p.metadata_json,
                   f.file_path, f.relative_path, f.filename, f.extension
            FROM passages p
            JOIN files f ON f.id = p.file_id
            WHERE p.workspace_id = ? AND p.id IN ({placeholders})
            """,
            [workspace_id, *sorted(candidate_ids)],
        ).fetchall()

    scored_items: list[tuple[float, dict[str, Any]]] = []
    raw_stripped = parsed.raw.strip('"').strip()

    for r in rows:
        pid = int(r["passage_id"])
        content = r["content"]
        filename = r["filename"]
        rel_path = r["relative_path"]
        location = r["location"]
        combined = f"{filename}\n{rel_path}\n{location}\n{content}"

        # Enforce quoted phrases strictly when the user supplied quoted phrases
        if parsed.phrases:
            if not all(phrase.lower() in combined.lower() for phrase in parsed.phrases):
                continue

        sem_sim = semantic_scores.get(pid, 0.0)
        sem_boost = (sem_sim - 0.30) * 32.0 if sem_sim >= 0.35 else 0.0

        score = (
            exact_scores.get(pid, 0.0) * 1.5
            + std_scores.get(pid, 0.0)
            + overview_boosts.get(pid, 0.0)
            + sem_boost
        )

        # Boost exact quoted phrases
        for phrase in parsed.phrases:
            if phrase.lower() in content.lower():
                score += 35.0
            elif phrase.lower() in combined.lower():
                score += 25.0

        # Boost exact whole-token identifier matches (e.g., DOC-104, delivery_status)
        for ident in parsed.identifier_tokens:
            if _whole_token_present(content, ident):
                score += 30.0
            elif _whole_token_present(f"{filename} {rel_path} {location}", ident):
                score += 24.0
            elif ident.lower() in combined.lower():
                # Substring match (e.g., DOC-1040 or delivery_status_history) gets a much smaller boost
                score += 4.0

        # Boost exact filename match
        for tok in parsed.content_tokens:
            low_tok = tok.lower()
            if low_tok == filename.lower() or low_tok == rel_path.lower():
                score += 28.0
            elif low_tok == filename.rsplit(".", 1)[0].lower():
                score += 18.0

        # Boost exact full-query match when short
        if len(raw_stripped) >= 3 and len(raw_stripped) <= 60:
            if _whole_token_present(content, raw_stripped):
                score += 20.0
            elif raw_stripped.lower() in content.lower():
                score += 8.0

        # Multi-term coverage boost across content tokens
        if parsed.content_tokens:
            matched_tokens = sum(1 for t in parsed.content_tokens if _token_present_loose(combined, t))
            coverage = matched_tokens / len(parsed.content_tokens)
            score += coverage * 12.0

        meta = json.loads(r["metadata_json"] or "{}")
        scored_items.append(
            (
                score,
                {
                    "passage_id": pid,
                    "workspace_id": int(r["workspace_id"]),
                    "file_id": int(r["file_id"]),
                    "file_path": r["file_path"],
                    "relative_path": rel_path,
                    "filename": filename,
                    "extension": r["extension"],
                    "location": location,
                    "content": content,
                    "score": round(score, 4),
                    "metadata": meta,
                },
            )
        )

    if not scored_items:
        return []

    scored_items.sort(key=lambda pair: (-pair[0], pair[1]["relative_path"].lower(), pair[1]["passage_id"]))

    # Stage 2 semantic reranking for large workspaces (> FULL_EMBEDDING_PASSAGE_LIMIT passages)
    if use_two_stage_rerank and ollama_client is not None and len(scored_items) > 1:
        top_for_rerank = [item for _sc, item in scored_items[:RERANK_CANDIDATE_LIMIT]]
        if on_status is not None:
            seen_names: list[str] = []
            for cand in top_for_rerank:
                fn = str(cand.get("filename", "")).strip()
                if fn and fn not in seen_names:
                    seen_names.append(fn)
            if len(seen_names) > 2:
                files_label = f"{seen_names[0]}, {seen_names[1]} +{len(seen_names) - 2} more"
            else:
                files_label = ", ".join(seen_names) if seen_names else "matched files"
            m_label = f" ({embed_model})" if embed_model else ""
            on_status(f"Ranking {len(top_for_rerank)} matches across {files_label}{m_label}...")
        rerank_map, _used_model = rerank_candidates_semantically(
            parsed.raw,
            top_for_rerank,
            ollama_client,
            embed_model=embed_model,
        )
        if rerank_map:
            boosted: list[tuple[float, dict[str, Any]]] = []
            for base_sc, item in scored_items:
                sim = rerank_map.get(int(item["passage_id"]), 0.0)
                add = (sim - 0.30) * 32.0 if sim >= 0.35 else 0.0
                new_sc = round(base_sc + add, 4)
                item["score"] = new_sc
                boosted.append((new_sc, item))
            boosted.sort(key=lambda pair: (-pair[0], pair[1]["relative_path"].lower(), pair[1]["passage_id"]))
            scored_items = boosted

    if diversify_files:
        selected: list[dict[str, Any]] = []
        overflow: list[dict[str, Any]] = []
        per_file_counts: dict[int, int] = {}
        for _sc, item in scored_items:
            fid = item["file_id"]
            if per_file_counts.get(fid, 0) < max_per_file_first_pass:
                selected.append(item)
                per_file_counts[fid] = per_file_counts.get(fid, 0) + 1
            else:
                overflow.append(item)
            if len(selected) >= top_k:
                break
        if len(selected) < top_k:
            selected.extend(overflow[: top_k - len(selected)])
        chosen = selected[:top_k]
    else:
        chosen = [item for _sc, item in scored_items[:top_k]]

    results: list[SearchResult] = []
    for idx, item in enumerate(chosen, start=1):
        results.append(
            SearchResult(
                passage_id=item["passage_id"],
                source_id=f"S{idx}",
                workspace_id=item["workspace_id"],
                file_id=item["file_id"],
                file_path=item["file_path"],
                relative_path=item["relative_path"],
                filename=item["filename"],
                extension=item["extension"],
                location=item["location"],
                content=item["content"],
                score=item["score"],
                metadata=item["metadata"],
            )
        )
    return results
