"""Phase 4 tests: Cross-document timelines, file comparison & discrepancies, duplicate/related clusters, and decisions/actions."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api.server import create_app
from src.database import IndexDatabase
from src.indexer import refresh_workspace
from src.intelligence import (
    build_workspace_timeline,
    compare_workspace_files,
    extract_decisions_and_actions,
    find_duplicate_and_related_files,
)
from tests.conftest import MockOllamaClient


def _seed_project_corpus(root: Path) -> None:
    (root / "Meetings").mkdir(parents=True, exist_ok=True)
    (root / "Emails").mkdir(parents=True, exist_ok=True)
    (root / "Reports").mkdir(parents=True, exist_ok=True)
    (root / "Copies").mkdir(parents=True, exist_ok=True)

    # 1. Early kick-off MOM (2023-01-10)
    (root / "Meetings" / "Harbor_Kickoff_MOM.txt").write_text(
        "Minutes of Meeting conducted on 10 January 2023 for Harbor Tower (Ref DOC-505).\n"
        "Action item: Structural team assigned to Meera Rao to submit load report by 2023-02-01.\n",
        encoding="utf-8",
    )

    # 2. Approval MOM (2023-03-14)
    mom_text = (
        "Harbor Tower Final Approval MOM signed on 14 March 2023 under Ref DOC-505.\n"
        "Approved by Director Rajesh Mehta with budget cap INR 45,00,000.\n"
    )
    (root / "Meetings" / "Approval_MOM_v1.txt").write_text(mom_text, encoding="utf-8")
    # Exact byte-identical duplicate in Copies/
    (root / "Copies" / "Approval_MOM_copy.txt").write_text(mom_text, encoding="utf-8")

    # 3. Revised Report with conflicting date & budget figure (2023-03-22, INR 52,00,000)
    (root / "Reports" / "Approval_MOM_v2.txt").write_text(
        "Harbor Tower Revised Approval Summary dated 22 March 2023 under Ref DOC-505.\n"
        "Decision: Revised budget ceiling set to INR 52,00,000 and handover shifted to 2023-06-30.\n",
        encoding="utf-8",
    )

    # 4. Two emails in the same subject thread
    (root / "Emails" / "01_confirm.eml").write_text(
        "From: Priya Nair <priya@harbor.local>\n"
        "To: Director <director@harbor.local>\n"
        "Date: Wed, 15 Mar 2023 09:30:00 +0000\n"
        "Subject: Harbor Tower Approval Confirmation\n\n"
        "Confirming Ref DOC-505 was signed on 14 March 2023.\n",
        encoding="utf-8",
    )
    (root / "Emails" / "02_reply.eml").write_text(
        "From: Director <director@harbor.local>\n"
        "To: Priya Nair <priya@harbor.local>\n"
        "Date: Thu, 16 Mar 2023 11:00:00 +0000\n"
        "Subject: Re: Harbor Tower Approval Confirmation\n\n"
        "Acknowledged. Proceed with vendor onboarding.\n",
        encoding="utf-8",
    )


def test_cross_document_timeline_comparison_duplicates_and_decisions(tmp_path: Path) -> None:
    docs = tmp_path / "harbor_project"
    _seed_project_corpus(docs)

    db = IndexDatabase(tmp_path / "intel.db")
    ws = db.create_workspace("HarborIntel", str(docs))
    refresh_workspace(db, ws.id)

    # 1. Chronological timeline across emails, MOMs, and reports
    tl = build_workspace_timeline(db, ws.id, topic="Harbor Tower")
    assert tl["total_events"] >= 4
    assert tl["distinct_files"] >= 3
    assert tl["earliest_date"] == "2023-01-10"
    assert tl["latest_date"] == "2023-06-30"
    dates_seq = [ev["event_date"] for ev in tl["events"]]
    assert dates_seq == sorted(dates_seq)

    # 2. Two-document comparison catches conflicting dates & monetary figures
    files_by_name = {f.filename: f for f in db.list_files(ws.id)}
    f_v1 = files_by_name["Approval_MOM_v1.txt"]
    f_v2 = files_by_name["Approval_MOM_v2.txt"]

    mock_llm = MockOllamaClient(
        lambda _m, _s, _u: "- Both cite DOC-505 [A1][B1].\n- Budget differs: INR 45,00,000 [A1] vs INR 52,00,000 [B1].",
        available=True,
        models=["qwen2.5:3b"],
    )
    cmp_res = compare_workspace_files(
        db, ws.id, f_v1.id, f_v2.id, focus_topic="budget", ollama_client=mock_llm, model_name="qwen2.5:3b"
    )
    cats = {d["category"]: d for d in cmp_res["discrepancies"]}
    assert "date" in cats
    assert "amount" in cats
    assert cats["amount"]["severity"] == "high"
    assert any("45,00,000" in x["value"] for x in cats["amount"]["only_in_a"])
    assert any("52,00,000" in x["value"] for x in cats["amount"]["only_in_b"])
    assert "DOC-505" in cmp_res["shared_reference_codes"]
    assert cmp_res["ai_summary"] is not None

    # 3. Exact duplicates + related clusters (DOC-505, email thread, versioned filenames)
    dups = find_duplicate_and_related_files(db, ws.id)
    assert len(dups["exact_duplicate_groups"]) == 1
    assert dups["duplicate_file_count"] == 1
    dup_names = {f["filename"] for f in dups["exact_duplicate_groups"][0]["files"]}
    assert dup_names == {"Approval_MOM_v1.txt", "Approval_MOM_copy.txt"}

    cluster_labels = [c["label"] for c in dups["related_clusters"]]
    assert any("DOC-505" in lbl for lbl in cluster_labels)
    assert any("Email Thread" in lbl for lbl in cluster_labels)

    # 4. Decisions, Approvals & Action-Item extraction
    dec = extract_decisions_and_actions(db, ws.id, topic="Harbor Tower")
    assert dec["counts"]["approval"] >= 1
    assert dec["counts"]["action_item"] >= 1
    assert any("Rajesh Mehta" in (it.get("actor") or "") for it in dec["items"])


def test_intelligence_api_endpoints_end_to_end(tmp_path: Path) -> None:
    docs = tmp_path / "api_intel_docs"
    _seed_project_corpus(docs)

    app = create_app(db_path=tmp_path / "_idx" / "index.db", ollama_client=MockOllamaClient(available=False))  # type: ignore[arg-type]
    client = TestClient(app)

    ws_id = client.post("/api/workspaces", json={"name": "IntelApiWS", "folder_path": str(docs)}).json()["workspace"]["id"]
    files = client.get(f"/api/workspaces/{ws_id}/files").json()["files"]
    by_name = {f["filename"]: f["id"] for f in files}

    r_tl = client.get(f"/api/workspaces/{ws_id}/intelligence/timeline", params={"topic": "Harbor Tower"})
    assert r_tl.status_code == 200
    assert r_tl.json()["earliest_date"] == "2023-01-10"

    r_cmp = client.post(
        f"/api/workspaces/{ws_id}/intelligence/compare",
        json={"file_id_a": by_name["Approval_MOM_v1.txt"], "file_id_b": by_name["Approval_MOM_v2.txt"]},
    )
    assert r_cmp.status_code == 200
    assert len(r_cmp.json()["discrepancies"]) >= 2

    r_dup = client.get(f"/api/workspaces/{ws_id}/intelligence/duplicates")
    assert r_dup.status_code == 200
    assert r_dup.json()["duplicate_file_count"] == 1

    r_dec = client.get(f"/api/workspaces/{ws_id}/intelligence/decisions", params={"topic": "Harbor Tower"})
    assert r_dec.status_code == 200
    assert r_dec.json()["total"] >= 2
