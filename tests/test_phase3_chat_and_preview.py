"""Phase 3 tests: Multi-turn chat persistence, follow-up query rewriting, confidence scoring, and in-app PDF/Email preview."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from api.server import create_app
from src.database import IndexDatabase
from src.indexer import refresh_workspace
from src.models import SearchResult
from src.preview import render_image_frame_png, render_pdf_page_png
from src.qa import assess_evidence_quality, rewrite_followup_query
from tests.conftest import MockOllamaClient, make_text_pdf


# ---------------------------------------------------------------------------
# 1. Follow-up query rewriting & deterministic evidence quality assessment
# ---------------------------------------------------------------------------


def test_followup_query_rewriting_english_hindi_and_standalone() -> None:
    history = [
        {"role": "user", "content": "When was the Harbor Tower approval MOM signed?"},
        {"role": "assistant", "content": "It was signed on 14 March 2023 [S1]."},
    ]

    # English pronoun follow-up merges key anchors from previous turn
    rewritten_en = rewrite_followup_query("Who approved it?", history)
    assert rewritten_en is not None
    assert "Harbor" in rewritten_en
    assert "MOM" in rewritten_en

    # Hindi pronoun follow-up merges prior context
    rewritten_hi = rewrite_followup_query("उसमें किसने हस्ताक्षर किए?", history)
    assert rewritten_hi is not None
    assert "Harbor" in rewritten_hi

    # Hinglish pronoun follow-up merges prior context
    rewritten_hinglish = rewrite_followup_query("usme budget kitna tha?", history)
    assert rewritten_hinglish is not None
    assert "Harbor" in rewritten_hinglish

    # Standalone question with concrete topic is NOT altered
    standalone = rewrite_followup_query("What is the elevator inspection schedule for Building C?", history)
    assert standalone is None


def test_assess_evidence_quality_high_low_ocr_conflict_and_unverified() -> None:
    s1 = SearchResult(
        passage_id=1, source_id="S1", workspace_id=1, file_id=1,
        file_path="D:/docs/a.pdf", relative_path="a.pdf", filename="a.pdf",
        extension=".pdf", location="Page 4", content="Signed 14 March 2023", score=28.0, metadata={},
    )
    s2 = SearchResult(
        passage_id=2, source_id="S2", workspace_id=1, file_id=2,
        file_path="D:/docs/b.eml", relative_path="b.eml", filename="b.eml",
        extension=".eml", location="Email", content="Confirmed 15 March 2023", score=22.0, metadata={},
    )
    s_low_ocr = SearchResult(
        passage_id=3, source_id="S3", workspace_id=1, file_id=3,
        file_path="D:/docs/scan.png", relative_path="scan.png", filename="scan.png",
        extension=".png", location="Image (OCR · Low confidence 61%)", content="Signed 14 Mar",
        score=20.0, metadata={"ocr_used": True, "ocr_confidence": 61.0, "low_ocr_confidence": True},
    )

    # Corroborated across 2 independent files -> high
    conf_hi, reason_hi = assess_evidence_quality("answered", [s1, s2], ["S1", "S2"], "Signed 14 March [S1] and confirmed [S2].")
    assert conf_hi == "high"
    assert "2" in reason_hi

    # Cited low-confidence OCR -> low + warning
    conf_low, reason_low = assess_evidence_quality("answered", [s1, s_low_ocr], ["S3"], "Signed 14 Mar [S3].")
    assert conf_low == "low"
    assert "scan.png" in reason_low

    # Conflict wording across 2 files -> medium
    conf_conf, _ = assess_evidence_quality(
        "answered", [s1, s2], ["S1", "S2"], "The two records conflict: one says 14 March [S1] whereas the other says 15 March [S2]."
    )
    assert conf_conf == "medium"

    # Unverifiable -> unverified
    conf_unv, _ = assess_evidence_quality("unverifiable", [], [])
    assert conf_unv == "unverified"


# ---------------------------------------------------------------------------
# 2. Persistent Multi-Turn Chat History & Follow-Up API Integration
# ---------------------------------------------------------------------------


def test_multiturn_chat_session_persistence_and_followup_api(tmp_path: Path) -> None:
    docs = tmp_path / "project_docs"
    docs.mkdir()
    (docs / "Approval_MOM.txt").write_text(
        "Harbor Tower Project MOM was officially signed on 14 March 2023. "
        "The proposal was approved by Director Rajesh Mehta.\n",
        encoding="utf-8",
    )
    (docs / "Other_Note.txt").write_text(
        "Cafeteria menu updated for Friday.\n",
        encoding="utf-8",
    )

    def fake_llm(_model: str, _sys: str, user_prompt: str) -> str:
        if "approved" in user_prompt.lower():
            return "The Harbor Tower proposal was approved by Director Rajesh Mehta [S1]."
        return "The Harbor Tower MOM was signed on 14 March 2023 [S1]."

    mock_llm = MockOllamaClient(fake_llm, available=True, models=["qwen2.5:3b"])
    app = create_app(db_path=tmp_path / "_idx" / "index.db", ollama_client=mock_llm)  # type: ignore[arg-type]
    client = TestClient(app)

    ws_id = client.post("/api/workspaces", json={"name": "ChatWS", "folder_path": str(docs)}).json()["workspace"]["id"]

    # Create a new chat session
    sess = client.post(f"/api/workspaces/{ws_id}/chats", json={"title": "New Chat"}).json()["session"]
    sess_id = sess["id"]

    # Turn 1: standalone question -> auto-titles session and persists user + assistant messages
    r1 = client.post(
        "/api/query",
        json={
            "workspace_id": ws_id,
            "query": "When was the Harbor Tower MOM signed?",
            "mode": "ask",
            "model_name": "qwen2.5:3b",
            "session_id": sess_id,
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "answered"
    assert d1["confidence"] in ("high", "medium")

    # Turn 2: pronominal follow-up ("Who approved it?") — does NOT mention "Harbor Tower" or "MOM"!
    # Backend loads Turn 1 from SQLite, rewrites query to include Harbor Tower MOM, and retrieves Approval_MOM.txt!
    r2 = client.post(
        "/api/query",
        json={
            "workspace_id": ws_id,
            "query": "Who approved it?",
            "mode": "ask",
            "model_name": "qwen2.5:3b",
            "session_id": sess_id,
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "answered"
    assert d2["rewritten_query"] is not None
    assert "Harbor" in d2["rewritten_query"]
    assert "Rajesh Mehta" in (d2["answer"] or "")

    # Verify session was auto-titled and all 4 messages (2 user + 2 assistant) persisted
    detail = client.get(f"/api/chats/{sess_id}").json()
    assert detail["session"]["title"] != "New Chat"
    assert "Harbor Tower" in detail["session"]["title"]
    assert len(detail["messages"]) == 4
    assert detail["messages"][0]["role"] == "user"
    assert detail["messages"][3]["answer_payload"]["rewritten_query"] is not None

    # Rename & delete work cleanly
    renamed = client.patch(f"/api/chats/{sess_id}", json={"title": "Harbor Audit"}).json()
    assert renamed["session"]["title"] == "Harbor Audit"
    assert client.delete(f"/api/chats/{sess_id}").status_code == 200
    assert client.get(f"/api/workspaces/{ws_id}/chats").json()["sessions"] == []


# ---------------------------------------------------------------------------
# 3. In-App PDF-at-Page, Image, Email Preview & Read-Only Path Security
# ---------------------------------------------------------------------------


def test_in_app_pdf_page_image_email_preview_and_security(tmp_path: Path) -> None:
    docs = tmp_path / "preview_docs"
    docs.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("Top secret outside workspace", encoding="utf-8")

    # 2-page PDF
    pdf_path = docs / "Approval_MOM.pdf"
    make_text_pdf(pdf_path, [["Page one cover overview."], ["Page two final approval signed 14 March 2023."]])

    # PNG image
    img_path = docs / "stamp.png"
    im = Image.new("RGB", (300, 120), color="white")
    ImageDraw.Draw(im).text((20, 40), "APPROVED", fill="black")
    im.save(img_path, format="PNG")

    # EML email
    eml_path = docs / "confirm.eml"
    eml_path.write_text(
        "From: Director <dir@harbor.local>\n"
        "To: Ops <ops@harbor.local>\n"
        "Date: Wed, 15 Mar 2023 09:00:00 +0000\n"
        "Subject: Signed Confirmation\n\n"
        "Please find attached confirmation.\n",
        encoding="utf-8",
    )

    app = create_app(db_path=tmp_path / "_idx" / "index.db", ollama_client=MockOllamaClient(available=False))  # type: ignore[arg-type]
    client = TestClient(app)

    ws_id = client.post("/api/workspaces", json={"name": "PrevWS", "folder_path": str(docs)}).json()["workspace"]["id"]

    # 1. Structured preview of PDF jumps straight to Page 2 when passage_id is on Page 2
    search_hits = client.post(
        "/api/query",
        json={"workspace_id": ws_id, "query": "final approval signed", "mode": "search"},
    ).json()["results"]
    assert search_hits
    page2_passage_id = search_hits[0]["passage_id"]

    prev_pdf = client.get(
        f"/api/workspaces/{ws_id}/preview/file",
        params={"file_path": str(pdf_path), "passage_id": page2_passage_id},
    )
    assert prev_pdf.status_code == 200
    pdf_meta = prev_pdf.json()
    assert pdf_meta["preview_kind"] == "pdf"
    assert pdf_meta["total_pages"] == 2
    assert pdf_meta["initial_page"] == 2
    assert any(p["highlighted"] and p["passage_id"] == page2_passage_id for p in pdf_meta["passages"])

    # 2. Render Page 2 of PDF as PNG bytes
    png_resp = client.get(
        f"/api/workspaces/{ws_id}/preview/pdf-page",
        params={"file_path": str(pdf_path), "page": 2},
    )
    assert png_resp.status_code == 200
    assert png_resp.headers["content-type"] == "image/png"
    assert png_resp.headers["x-page"] == "2"
    assert png_resp.headers["x-total-pages"] == "2"
    assert png_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

    # 3. Render PNG image preview
    img_resp = client.get(
        f"/api/workspaces/{ws_id}/preview/image",
        params={"file_path": str(img_path), "page": 1},
    )
    assert img_resp.status_code == 200
    assert img_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

    # 4. Email preview includes parsed headers
    prev_eml = client.get(
        f"/api/workspaces/{ws_id}/preview/file",
        params={"file_path": str(eml_path)},
    ).json()
    assert prev_eml["preview_kind"] == "email"
    assert prev_eml["email_subject"] == "Signed Confirmation"
    assert "dir@harbor.local" in (prev_eml["email_sender"] or "")

    # 5. Security boundary: path outside workspace MUST be forbidden (HTTP 403)
    sec_resp = client.get(
        f"/api/workspaces/{ws_id}/preview/file",
        params={"file_path": str(outside)},
    )
    assert sec_resp.status_code == 403
