"""Generate realistic fictional demo documents in ./demo_docs/ for testing & exploration.

This script is strictly for creating sample fictional test files. The application itself
contains no project-specific logic and works with any user-selected folder.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from docx import Document
from openpyxl import Workbook
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


def create_project_brief_docx(path: Path) -> None:
    doc = Document()
    doc.add_heading("Northwind Portal Modernization — Project Brief", level=1)
    doc.add_paragraph(
        "Client: Northwind Logistics Ltd. Engagement Reference: DOC-104. "
        "This brief summarizes the approved project scope, timeline, and key deliverables."
    )
    doc.add_heading("Timeline and Handover", level=2)
    doc.add_paragraph(
        "The scheduled client handover is on 15 June. Final user acceptance sign-off must be "
        "completed two business days prior to handover."
    )
    doc.add_paragraph(
        "Primary delivery contact: Priya Nair (Delivery Lead). Weekly checkpoints occur every Thursday at 10:00."
    )
    doc.add_heading("Key Deliverables Table", level=2)
    table = doc.add_table(rows=4, cols=4)
    headers = ["Reference", "Deliverable", "Owner", "delivery_status"]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    rows = [
        ["DOC-104", "Customer Portal Cutover Plan", "Priya Nair", "Approved"],
        ["DOC-105", "Warehouse API Specification", "Marcus Vance", "In Review"],
        ["DOC-106", "Operator Training Pack", "Elena Rossi", "Scheduled"],
    ]
    for r_idx, row_vals in enumerate(rows, start=1):
        for c_idx, val in enumerate(row_vals):
            table.rows[r_idx].cells[c_idx].text = val
    doc.save(str(path))


def create_client_schedule_pdf(path: Path) -> None:
    c = canvas.Canvas(str(path), pagesize=letter)
    # Page 1
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 740, "Northwind Portal — Implementation Schedule")
    c.setFont("Helvetica", 11)
    c.drawString(50, 710, "Document Series: DOC-1040 (Archive Reference) and DOC-105.")
    c.drawString(50, 690, "Phase 1 Discovery completed on 10 April with full stakeholder alignment.")
    c.drawString(50, 670, "Phase 2 Integration testing runs through 28 May across staging nodes.")
    c.drawString(50, 650, "General delivery status updates are published every Friday afternoon.")
    c.showPage()
    # Page 2
    c.setFont("Helvetica-Bold", 13)
    c.drawString(50, 740, "Page 2 — Risk Register & Escalation")
    c.setFont("Helvetica", 11)
    c.drawString(50, 710, "Escalation Contact: David Kim (Client Sponsor).")
    c.drawString(50, 690, "Approved Change Freeze Window: 08 June to 14 June.")
    c.drawString(50, 670, "Related archive identifier: DOC-1040-REV2 (superseded legacy schedule).")
    c.showPage()
    c.save()


def create_budget_xlsx(path: Path) -> None:
    wb = Workbook()

    # Sheet 1: Reported budget figures
    ws1 = wb.active
    ws1.title = "Q2 Forecast"
    ws1.append(["Cost Center", "Owner", "Quarter", "Reported Amount (USD)", "Status"])
    ws1.append(["Cloud Infrastructure Hosting", "A. Patel", "Q2", 18500, "Approved"])
    ws1.append(["Security Penetration Test", "M. Vance", "Q2", 9200, "Approved"])
    ws1.append(["Training Workshops", "E. Rossi", "Q2", 4800, "Planned"])
    ws1.append(["Contingency Reserve", "P. Nair", "Q2", 12000, "Approved"])
    ws1.append(["Third-Party Data Connectors", "D. Kim", "Q2", 6400, "Pending"])

    # Sheet 2: Multi-row ledger WITHOUT a precomputed total row (for Acceptance Test #5)
    ws2 = wb.create_sheet(title="Expense Ledger")
    ws2.append(["Expense_ID", "Category", "Vendor", "Date", "Amount (USD)"])
    vendors = [
        ("Travel", "RailLink"),
        ("Software", "CloudMetrics"),
        ("Hardware", "WorkstationPro"),
        ("Hosting", "NorthCloud"),
        ("Consulting", "AuditWorks"),
    ]
    for i in range(1, 26):
        cat, vendor = vendors[(i - 1) % len(vendors)]
        ws2.append([f"EXP-{200 + i}", cat, vendor, f"2026-05-{((i - 1) % 28) + 1:02d}", 350 + (i * 45)])

    wb.save(str(path))
    wb.close()


def create_status_tracker_csv(path: Path) -> None:
    rows = [
        ["Document_ID", "Title", "Owner", "delivery_status", "Last_Updated"],
        ["DOC-104", "Customer Portal Cutover Plan", "Priya Nair", "ready_for_handover", "2026-05-20"],
        ["DOC-105", "Warehouse API Specification", "Marcus Vance", "in_review", "2026-05-19"],
        ["DOC-1040", "Legacy Migration Archive", "Ops Team", "archived", "2026-03-02"],
        ["DOC-107", "Support Runbook", "Elena Rossi", "draft", "2026-05-21"],
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerows(rows)


def create_meeting_notes_md(path: Path) -> None:
    content = """# Steering Committee Meeting Notes — 25 May

## Attendance
- Priya Nair (Delivery Lead)
- David Kim (Client Sponsor)
- Elena Rossi (Training Lead)

## Schedule Update
During the steering committee call, the client sponsor proposed moving the handover to **22 June**
to accommodate the warehouse inventory audit. Formal contract sign-off on the revised date is still
pending legal confirmation.

## Action Items
- Confirm whether `DOC-104` reflects the 15 June baseline or the proposed 22 June revision.
- Verify `delivery_status` column in `status_tracker.csv` before Friday's checkpoint.
"""
    path.write_text(content, encoding="utf-8")


def create_glossary_txt(path: Path) -> None:
    content = """Project Terms and Field Definitions
===================================

1. delivery_status_history: Audit log table storing previous status transitions.
2. delivery status (informal): Verbal update shared during standup meetings.
3. DOC 104 (informal note): Informal shorthand sometimes typed without a hyphen in emails.
4. SLA Response Target: Priority-1 production incidents require acknowledgement within 30 minutes.
5. Support Desk Hours: Monday to Friday, 08:00 to 18:00 local time.
"""
    path.write_text(content, encoding="utf-8")


def create_image_only_pdf(path: Path) -> None:
    """Create a valid PDF whose page contains only an embedded raster image (no selectable text)."""
    img = Image.new("RGB", (600, 200), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 590, 190], outline=(31, 78, 121), width=3)
    draw.text((30, 80), "SCANNED ADDENDUM - IMAGE ONLY (NO TEXT LAYER)", fill=(26, 32, 44))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    c = canvas.Canvas(str(path), pagesize=letter)
    c.drawImage(ImageReader(buf), 60, 500, width=480, height=160)
    c.showPage()
    c.save()


def create_corrupt_docx(path: Path) -> None:
    path.write_bytes(b"NOT_A_VALID_ZIP_OR_DOCX_ARCHIVE_CORRUPTED_BYTES_1234567890")


def generate_demo_folder(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "finance").mkdir(exist_ok=True)
    (target_dir / "operations").mkdir(exist_ok=True)
    (target_dir / "notes").mkdir(exist_ok=True)
    (target_dir / "scans").mkdir(exist_ok=True)
    (target_dir / "broken").mkdir(exist_ok=True)

    create_project_brief_docx(target_dir / "project_brief.docx")
    create_client_schedule_pdf(target_dir / "client_schedule.pdf")
    create_budget_xlsx(target_dir / "finance" / "q2_budget.xlsx")
    create_status_tracker_csv(target_dir / "operations" / "status_tracker.csv")
    create_meeting_notes_md(target_dir / "notes" / "meeting_notes.md")
    create_glossary_txt(target_dir / "notes" / "readme_glossary.txt")
    create_image_only_pdf(target_dir / "scans" / "signed_addendum_scan.pdf")
    create_corrupt_docx(target_dir / "broken" / "corrupt_contract.docx")


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "demo_docs"
    generate_demo_folder(out_dir)
    print(f"Generated demo documents in: {out_dir}")
