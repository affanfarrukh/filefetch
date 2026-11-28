"""Unit tests for all document extractors and location preservation."""

from __future__ import annotations

from pathlib import Path

from src.extractors import extract_file
from tests.conftest import make_docx, make_image_only_pdf, make_text_pdf, make_xlsx


def test_extract_pdf_preserves_page_numbers(tmp_path: Path) -> None:
    pdf_path = tmp_path / "brief.pdf"
    make_text_pdf(
        pdf_path,
        [
            ["Project handover is scheduled for 15 June."],
            ["Escalation contact is David Kim."],
        ],
    )
    outcome = extract_file(pdf_path)
    assert outcome.status == "indexed"
    assert len(outcome.passages) == 2
    assert "Page 1" in outcome.passages[0].location
    assert "15 June" in outcome.passages[0].content
    assert "Page 2" in outcome.passages[1].location
    assert "David Kim" in outcome.passages[1].content


def test_extract_image_only_pdf_flagged_needs_ocr(tmp_path: Path) -> None:
    pdf_path = tmp_path / "scan.pdf"
    make_image_only_pdf(pdf_path)
    outcome = extract_file(pdf_path)
    assert outcome.status == "needs_ocr"
    assert outcome.passages == []
    assert "ocr" in outcome.message.lower()


def test_extract_docx_preserves_headings_paragraphs_and_tables(tmp_path: Path) -> None:
    docx_path = tmp_path / "spec.docx"
    make_docx(
        docx_path,
        sections=[
            ("Timeline", ["The handover is on 15 June."]),
        ],
        tables=[
            (
                "Deliverables",
                [
                    ["Code", "Owner", "delivery_status"],
                    ["DOC-104", "Priya Nair", "Approved"],
                ],
            )
        ],
    )
    outcome = extract_file(docx_path)
    assert outcome.status == "indexed"
    locations = [p.location for p in outcome.passages]
    contents = "\n".join(p.content for p in outcome.passages)

    assert any('Heading "Timeline"' in loc and "Paragraph" in loc for loc in locations)
    assert any('Heading "Deliverables"' in loc and "Table 1" in loc for loc in locations)
    assert "DOC-104" in contents
    assert "delivery_status: Approved" in contents


def test_extract_xlsx_preserves_sheet_row_range_and_headers(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "budget.xlsx"
    make_xlsx(
        xlsx_path,
        {
            "Q2 Forecast": [
                ["Cost Center", "Owner", "Reported Amount (USD)"],
                ["Cloud Hosting", "A. Patel", 18500],
                ["Contingency Reserve", "P. Nair", 12000],
            ]
        },
    )
    outcome = extract_file(xlsx_path)
    assert outcome.status == "indexed"
    assert len(outcome.passages) == 1
    p = outcome.passages[0]
    assert 'Sheet "Q2 Forecast"' in p.location
    assert "Rows 2-3" in p.location
    assert "Reported Amount (USD)" in p.location
    assert "Cost Center: Cloud Hosting" in p.content
    assert "Reported Amount (USD): 18500" in p.content


def test_extract_csv_preserves_line_range_and_headers(tmp_path: Path) -> None:
    csv_path = tmp_path / "tracker.csv"
    csv_path.write_text(
        "Document_ID,Owner,delivery_status\nDOC-104,Priya,ready\nDOC-105,Marcus,in_review\n",
        encoding="utf-8",
    )
    outcome = extract_file(csv_path)
    assert outcome.status == "indexed"
    assert len(outcome.passages) == 1
    p = outcome.passages[0]
    assert "Lines 2-3" in p.location
    assert "delivery_status" in p.location
    assert "Document_ID: DOC-104" in p.content


def test_extract_txt_and_markdown_preserve_line_ranges(tmp_path: Path) -> None:
    md_path = tmp_path / "notes.md"
    md_path.write_text("# Decisions\nLine two content.\n\n## Follow-up\nLine five content.\n", encoding="utf-8")
    md_out = extract_file(md_path)
    assert md_out.status == "indexed"
    assert any('Section "Decisions"' in p.location and "Lines 1-" in p.location for p in md_out.passages)
    assert any('Section "Follow-up"' in p.location and "Lines 4-" in p.location for p in md_out.passages)

    txt_path = tmp_path / "plain.txt"
    txt_path.write_text("First line\nSecond line\nThird line\n", encoding="utf-8")
    txt_out = extract_file(txt_path)
    assert txt_out.status == "indexed"
    assert "Lines 1-3" in txt_out.passages[0].location


def test_extract_corrupt_files_return_failed(tmp_path: Path) -> None:
    bad_docx = tmp_path / "corrupt.docx"
    bad_docx.write_bytes(b"not a valid zip file")
    out_docx = extract_file(bad_docx)
    assert out_docx.status == "failed"
    assert out_docx.passages == []

    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"%PDF-corrupt-garbage")
    out_pdf = extract_file(bad_pdf)
    assert out_pdf.status == "failed"
    assert out_pdf.passages == []

    bad_pptx = tmp_path / "corrupt.pptx"
    bad_pptx.write_bytes(b"not a valid pptx archive")
    out_pptx = extract_file(bad_pptx)
    assert out_pptx.status == "failed"
    assert out_pptx.passages == []


def test_extract_pptx_preserves_slides_tables_and_speaker_notes(tmp_path: Path) -> None:
    from pptx import Presentation
    from pptx.util import Inches

    pptx_path = tmp_path / "roadmap.pptx"
    prs = Presentation()

    # Slide 1: Title + bullet body + speaker notes
    slide1 = prs.slides.add_slide(prs.slide_layouts[1])
    slide1.shapes.title.text = "Q2 Roadmap"
    slide1.placeholders[1].text = "Handover target is 15 June.\nReference code: DOC-104."
    slide1.notes_slide.notes_text_frame.text = "Remind client sponsor about change freeze on 08 June."

    # Slide 2: Title + table
    slide2 = prs.slides.add_slide(prs.slide_layouts[5])
    slide2.shapes.title.text = "Budget Summary"
    tbl_shape = slide2.shapes.add_table(2, 3, Inches(0.5), Inches(1.5), Inches(8.0), Inches(1.5))
    tbl = tbl_shape.table
    headers = ["Item", "Owner", "Amount"]
    vals = ["Cloud Hosting", "A. Patel", "$18,500"]
    for i, h in enumerate(headers):
        tbl.cell(0, i).text = h
    for i, v in enumerate(vals):
        tbl.cell(1, i).text = v

    prs.save(str(pptx_path))

    outcome = extract_file(pptx_path)
    assert outcome.status == "indexed"
    locations = [p.location for p in outcome.passages]
    contents = "\n".join(p.content for p in outcome.passages)

    assert any('Slide 1 — "Q2 Roadmap"' in loc for loc in locations)
    assert any("Speaker Notes" in loc and "Slide 1" in loc for loc in locations)
    assert any('Slide 2 — "Budget Summary"' in loc and "Table 1" in loc for loc in locations)
    assert "15 June" in contents
    assert "DOC-104" in contents
    assert "change freeze on 08 June" in contents
    assert "Item: Cloud Hosting" in contents
    assert "Amount: $18,500" in contents


def _make_minimal_biff4_xls(path: Path, rows: list[list[str | float]]) -> None:
    """Write a genuine minimal BIFF4 .xls worksheet readable by xlrd without external writers."""
    import struct

    def rec(opcode: int, payload: bytes) -> bytes:
        return struct.pack("<HH", opcode, len(payload)) + payload

    buf = bytearray()
    # BIFF4 BOF (0x0409): vers=0x0000, dt=0x0010 (worksheet), rupBuild=0
    buf.extend(rec(0x0409, struct.pack("<HHH", 0x0000, 0x0010, 0x0000)))
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            if isinstance(val, (int, float)):
                # NUMBER (0x0203): row, col, ixfe, float64
                buf.extend(rec(0x0203, struct.pack("<HHHd", r_idx, c_idx, 0, float(val))))
            else:
                encoded = str(val).encode("latin-1")
                # LABEL (0x0204): row, col, ixfe, cch + bytes
                buf.extend(rec(0x0204, struct.pack("<HHHH", r_idx, c_idx, 0, len(encoded)) + encoded))
    # EOF (0x000A)
    buf.extend(rec(0x000A, b""))
    path.write_bytes(bytes(buf))


def _make_odf_zip(path: Path, content_xml: str) -> None:
    import zipfile

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("content.xml", content_xml.encode("utf-8"))


def test_extract_xls_preserves_sheet_rows_and_headers(tmp_path: Path) -> None:
    xls_path = tmp_path / "legacy_budget.xls"
    _make_minimal_biff4_xls(
        xls_path,
        [
            ["Cost Center", "Owner", "Amount"],
            ["Legacy Hosting", "A. Patel", 9400],
            ["Reserve", "P. Nair", 4500],
        ],
    )
    outcome = extract_file(xls_path)
    assert outcome.status == "indexed"
    assert len(outcome.passages) == 1
    p = outcome.passages[0]
    assert 'Sheet "' in p.location
    assert "Rows 2-3" in p.location
    assert "Cost Center: Legacy Hosting" in p.content
    assert "Amount: 9400" in p.content

    bad_xls = tmp_path / "corrupt.xls"
    bad_xls.write_bytes(b"not a valid xls workbook")
    assert extract_file(bad_xls).status == "failed"


def test_extract_html_strips_scripts_and_preserves_headings_and_tables(tmp_path: Path) -> None:
    html_path = tmp_path / "portal.html"
    html_path.write_text(
        """<!doctype html>
        <html>
          <head>
            <title>Project Portal</title>
            <style>body { color: red; }</style>
            <script>var secret_js = "DO_NOT_INDEX_SCRIPT";</script>
          </head>
          <body>
            <h1>Release Schedule</h1>
            <p>Final handover target is 15 June for DOC-104.</p>
            <table>
              <tr><th>Milestone</th><th>Status</th></tr>
              <tr><td>UAT Sign-off</td><td>Approved</td></tr>
            </table>
          </body>
        </html>""",
        encoding="utf-8",
    )
    outcome = extract_file(html_path)
    assert outcome.status == "indexed"
    combined = "\n".join(p.content for p in outcome.passages)
    locations = [p.location for p in outcome.passages]
    assert any('Heading "Release Schedule"' in loc for loc in locations)
    assert "15 June" in combined
    assert "UAT Sign-off | Approved" in combined
    assert "DO_NOT_INDEX_SCRIPT" not in combined
    assert "color: red" not in combined


def test_extract_xml_and_corrupt_xml(tmp_path: Path) -> None:
    xml_path = tmp_path / "manifest.xml"
    xml_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<project><code_id>DOC-104</code_id><owner>Priya Nair</owner></project>",
        encoding="utf-8",
    )
    outcome = extract_file(xml_path)
    assert outcome.status == "indexed"
    assert "Element <project>" in outcome.passages[0].location
    assert "code_id: DOC-104" in outcome.passages[0].content
    assert "owner: Priya Nair" in outcome.passages[0].content

    bad_xml = tmp_path / "broken.xml"
    bad_xml.write_text("<project><unclosed>", encoding="utf-8")
    assert extract_file(bad_xml).status == "failed"


def test_extract_rtf_and_corrupt_rtf(tmp_path: Path) -> None:
    rtf_path = tmp_path / "memo.rtf"
    rtf_path.write_text(
        r"{\rtf1\ansi\deff0 {\b Handover Memo}\par Approved date is 15 June for DOC-104.}",
        encoding="utf-8",
    )
    outcome = extract_file(rtf_path)
    assert outcome.status == "indexed"
    assert "15 June" in outcome.passages[0].content
    assert "DOC-104" in outcome.passages[0].content

    bad_rtf = tmp_path / "corrupt.rtf"
    bad_rtf.write_bytes(b"plain garbage without rtf header")
    assert extract_file(bad_rtf).status == "failed"


def test_extract_eml_headers_body_html_fallback_and_attachments(tmp_path: Path) -> None:
    eml_path = tmp_path / "handover_update.eml"
    eml_path.write_bytes(
        (
            "From: Priya Nair <priya@example.com>\r\n"
            "To: David Kim <david@example.com>\r\n"
            "Date: Thu, 04 Jun 2026 09:30:00 +0000\r\n"
            "Subject: Handover Confirmation DOC-104\r\n"
            "MIME-Version: 1.0\r\n"
            'Content-Type: multipart/mixed; boundary="BOUND"\r\n'
            "\r\n"
            "--BOUND\r\n"
            "Content-Type: text/html; charset=utf-8\r\n"
            "\r\n"
            "<html><body><p>Confirming handover on <b>15 June</b>.</p></body></html>\r\n"
            "--BOUND\r\n"
            'Content-Disposition: attachment; filename="checklist.pdf"\r\n'
            "Content-Type: application/pdf\r\n"
            "\r\n"
            "%PDF-1.4\r\n"
            "--BOUND--\r\n"
        ).encode("utf-8")
    )
    outcome = extract_file(eml_path)
    assert outcome.status == "indexed"
    p = outcome.passages[0]
    assert 'Email — "Handover Confirmation DOC-104"' in p.location
    assert "From: Priya Nair <priya@example.com>" in p.content
    assert "Confirming handover on 15 June." in p.content
    assert "Attachments: checklist.pdf" in p.content


def test_extract_tsv_and_plain_text_variants(tmp_path: Path) -> None:
    tsv_path = tmp_path / "items.tsv"
    tsv_path.write_text("Code\tOwner\tStatus\nDOC-104\tPriya\tReady\n", encoding="utf-8")
    tsv_out = extract_file(tsv_path)
    assert tsv_out.status == "indexed"
    assert "Code: DOC-104" in tsv_out.passages[0].content
    assert "Status: Ready" in tsv_out.passages[0].content

    for fname, body in [
        ("service.log", "2026-06-04 INFO Deployed release DOC-104\n"),
        ("readme.text", "Plain text extension check.\n"),
        ("config.json", '{"release": "DOC-104", "handover": "15 June"}\n'),
        ("pipeline.yaml", "release: DOC-104\nhandover: 15 June\n"),
        ("settings.yml", "env: offline\n"),
        ("app.ini", "[core]\nmode = local\n"),
        ("guide.rst", "Title\n=====\nLocal search guide.\n"),
    ]:
        fpath = tmp_path / fname
        fpath.write_text(body, encoding="utf-8")
        res = extract_file(fpath)
        assert res.status == "indexed", f"Failed to index {fname}: {res.message}"
        assert res.passages


def test_extract_opendocument_odt_ods_odp(tmp_path: Path) -> None:
    # .odt
    odt_path = tmp_path / "brief.odt"
    _make_odf_zip(
        odt_path,
        """<?xml version="1.0" encoding="UTF-8"?>
        <office:document-content
          xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
          xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
          xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
          <office:body>
            <office:text>
              <text:h text:outline-level="1">Handover Plan</text:h>
              <text:p>Client handover is scheduled for 15 June.</text:p>
              <table:table table:name="Summary">
                <table:table-row>
                  <table:table-cell><text:p>Code</text:p></table:table-cell>
                  <table:table-cell><text:p>Owner</text:p></table:table-cell>
                </table:table-row>
                <table:table-row>
                  <table:table-cell><text:p>DOC-104</text:p></table:table-cell>
                  <table:table-cell><text:p>Priya Nair</text:p></table:table-cell>
                </table:table-row>
              </table:table>
            </office:text>
          </office:body>
        </office:document-content>""",
    )
    odt_out = extract_file(odt_path)
    assert odt_out.status == "indexed"
    odt_locs = [p.location for p in odt_out.passages]
    odt_text = "\n".join(p.content for p in odt_out.passages)
    assert any('Heading "Handover Plan"' in loc for loc in odt_locs)
    assert any("Table 1" in loc for loc in odt_locs)
    assert "15 June" in odt_text
    assert "Code: DOC-104" in odt_text

    # .ods
    ods_path = tmp_path / "budget.ods"
    _make_odf_zip(
        ods_path,
        """<?xml version="1.0" encoding="UTF-8"?>
        <office:document-content
          xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
          xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
          xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
          <office:body>
            <office:spreadsheet>
              <table:table table:name="Q2 Forecast">
                <table:table-row>
                  <table:table-cell><text:p>Item</text:p></table:table-cell>
                  <table:table-cell><text:p>Amount</text:p></table:table-cell>
                </table:table-row>
                <table:table-row>
                  <table:table-cell><text:p>Hosting</text:p></table:table-cell>
                  <table:table-cell><text:p>18500</text:p></table:table-cell>
                </table:table-row>
              </table:table>
            </office:spreadsheet>
          </office:body>
        </office:document-content>""",
    )
    ods_out = extract_file(ods_path)
    assert ods_out.status == "indexed"
    assert 'Sheet "Q2 Forecast"' in ods_out.passages[0].location
    assert "Item: Hosting | Amount: 18500" in ods_out.passages[0].content

    # .odp
    odp_path = tmp_path / "deck.odp"
    _make_odf_zip(
        odp_path,
        """<?xml version="1.0" encoding="UTF-8"?>
        <office:document-content
          xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
          xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
          xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0"
          xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
          <office:body>
            <office:presentation>
              <draw:page draw:name="page1">
                <draw:frame presentation:class="title">
                  <draw:text-box><text:p>Q2 Roadmap</text:p></draw:text-box>
                </draw:frame>
                <draw:frame presentation:class="outline">
                  <draw:text-box><text:p>Target date: 15 June</text:p></draw:text-box>
                </draw:frame>
                <presentation:notes>
                  <draw:frame>
                    <draw:text-box><text:p>Mention change freeze on 08 June.</text:p></draw:text-box>
                  </draw:frame>
                </presentation:notes>
              </draw:page>
            </office:presentation>
          </office:body>
        </office:document-content>""",
    )
    odp_out = extract_file(odp_path)
    assert odp_out.status == "indexed"
    odp_locs = [p.location for p in odp_out.passages]
    odp_text = "\n".join(p.content for p in odp_out.passages)
    assert any('Slide 1 — "Q2 Roadmap"' in loc for loc in odp_locs)
    assert any("Speaker Notes" in loc for loc in odp_locs)
    assert "Target date: 15 June" in odp_text
    assert "change freeze on 08 June" in odp_text

    # Corrupt ODF fails cleanly
    bad_odt = tmp_path / "corrupt.odt"
    bad_odt.write_bytes(b"not a zip archive")
    assert extract_file(bad_odt).status == "failed"


def _make_minimal_ole2(path: Path, streams: dict[str, bytes]) -> None:
    """Write a minimal spec-valid OLE2 (CFB v3, 512-byte sectors) container readable by olefile."""
    import struct

    sector_size = 512
    # Pad each stream to >= 4096 bytes so all streams live in standard FAT sectors (no mini-FAT needed)
    stream_entries: list[tuple[str, bytes, int]] = []  # (name, padded_bytes, logical_len)
    for name, raw in streams.items():
        logical_len = len(raw)
        min_bytes = max(4096, ((logical_len + sector_size - 1) // sector_size) * sector_size)
        padded = raw + b"\x00" * (min_bytes - logical_len)
        stream_entries.append((name, padded, logical_len))

    # Sector 0 = FAT, Sector 1 = Directory (supports up to 3 streams + Root Entry = 4 x 128B = 512B)
    fat: list[int] = [0xFFFFFFFD, 0xFFFFFFFE]  # FATSECT, ENDOFCHAIN(Dir)
    data_sectors = bytearray()
    start_sectors: list[int] = []
    next_sector = 2

    for _name, padded, _logical_len in stream_entries:
        n_sec = len(padded) // sector_size
        start_sectors.append(next_sector)
        for i in range(n_sec):
            fat.append(0xFFFFFFFE if i == n_sec - 1 else next_sector + i + 1)
        data_sectors.extend(padded)
        next_sector += n_sec

    assert len(fat) <= 128, "Test helper supports up to 128 sectors"
    while len(fat) < 128:
        fat.append(0xFFFFFFFF)  # FREESECT
    fat_sector = struct.pack("<128I", *fat)

    def _dir_entry(
        name: str,
        obj_type: int,
        left_sib: int,
        right_sib: int,
        child_id: int,
        start_sec: int,
        stream_size: int,
    ) -> bytes:
        name_u16 = (name + "\x00").encode("utf-16-le")
        name_field = name_u16.ljust(64, b"\x00")[:64]
        return (
            name_field
            + struct.pack(
                "<HBBIII16sIQQII",
                len(name_u16),
                obj_type,
                1,  # color = black
                left_sib,
                right_sib,
                child_id,
                b"\x00" * 16,  # CLSID
                0,  # state bits
                0,  # ctime
                0,  # mtime
                start_sec,
                stream_size,
            )
            + b"\x00" * 4  # high 32-bits of size (v3=0)
        )

    dir_sector = bytearray()
    # Entry 0: Root Entry (child = 1)
    dir_sector.extend(_dir_entry("Root Entry", 5, 0xFFFFFFFF, 0xFFFFFFFF, 1, 0xFFFFFFFE, 0))
    # Build simple right-linked binary tree for streams 1..N (use padded >= 4096B so olefile uses regular FAT)
    for idx, (name, padded, _logical_len) in enumerate(stream_entries, start=1):
        right_sib = idx + 1 if idx < len(stream_entries) else 0xFFFFFFFF
        dir_sector.extend(
            _dir_entry(name, 2, 0xFFFFFFFF, right_sib, 0xFFFFFFFF, start_sectors[idx - 1], len(padded))
        )
    while len(dir_sector) < sector_size:
        dir_sector.extend(b"\x00" * 128)

    # 512-byte CFB v3 header
    difat = [0] + [0xFFFFFFFF] * 108
    header = (
        b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1"
        + b"\x00" * 16  # CLSID
        + struct.pack(
            "<HHHHHH",
            0x003E,  # minor version
            0x0003,  # major version (v3)
            0xFFFE,  # little-endian
            9,  # 512-byte sectors
            6,  # 64-byte mini sectors
            0,  # reserved
        )
        + b"\x00" * 4  # reserved
        + struct.pack(
            "<IIIIIIII",
            0,  # num dir sectors (v3=0)
            1,  # num FAT sectors
            1,  # first dir sector
            0,  # tx signature
            4096,  # mini stream cutoff
            0xFFFFFFFE,  # first mini FAT sector
            0,  # num mini FAT sectors
            0xFFFFFFFE,  # first DIFAT sector
        )
        + struct.pack("<I", 0)  # num DIFAT sectors
        + struct.pack("<109I", *difat)
    )
    assert len(header) == 512
    path.write_bytes(header + fat_sector + bytes(dir_sector) + bytes(data_sectors))


def test_extract_legacy_ppt_preserves_slides_titles_notes_and_handles_errors(tmp_path: Path) -> None:
    import struct

    def ppt_rec(ver: int, inst: int, rtype: int, body: bytes) -> bytes:
        return struct.pack("<HHI", ((inst & 0x0FFF) << 4) | (ver & 0x0F), rtype, len(body)) + body

    # Slide 1 + Slide 2 inside RT_SlideListWithText (instance 0 = slides)
    slide1_persist = ppt_rec(0, 0, 0x03F3, struct.pack("<IIIII", 256, 0, 0, 1, 0))
    slide1_title_hdr = ppt_rec(0, 0, 0x0F9F, struct.pack("<I", 0))  # Title
    slide1_title_txt = ppt_rec(0, 0, 0x0FA0, "Q2 Legacy Roadmap".encode("utf-16-le"))
    slide1_body_hdr = ppt_rec(0, 0, 0x0F9F, struct.pack("<I", 1))  # Body
    slide1_body_txt = ppt_rec(0, 0, 0x0FA8, b"Handover target is 15 June.\rReference: DOC-104.")

    slide2_persist = ppt_rec(0, 0, 0x03F3, struct.pack("<IIIII", 257, 0, 0, 2, 0))
    slide2_body_txt = ppt_rec(0, 0, 0x0FA0, "Escalation contact: David Kim.".encode("utf-16-le"))

    slides_list = ppt_rec(
        0x0F,
        0,
        0x0FF0,
        slide1_persist
        + slide1_title_hdr
        + slide1_title_txt
        + slide1_body_hdr
        + slide1_body_txt
        + slide2_persist
        + slide2_body_txt,
    )
    # Master placeholder list (instance 1) should be skipped!
    master_list = ppt_rec(
        0x0F,
        1,
        0x0FF0,
        ppt_rec(0, 0, 0x0FA8, b"Click to edit Master title style"),
    )
    # Notes list (instance 2)
    notes_list = ppt_rec(
        0x0F,
        2,
        0x0FF0,
        ppt_rec(0, 0, 0x03F3, struct.pack("<IIIII", 258, 0, 0, 1, 0))
        + ppt_rec(0, 0, 0x0FA8, b"Remind sponsor about change freeze on 08 June."),
    )
    doc_container = ppt_rec(0x0F, 0, 0x03E8, master_list + slides_list + notes_list)

    ppt_path = tmp_path / "legacy_deck.ppt"
    _make_minimal_ole2(ppt_path, {"PowerPoint Document": doc_container})

    outcome = extract_file(ppt_path)
    assert outcome.status == "indexed"
    locs = [p.location for p in outcome.passages]
    combined = "\n".join(p.content for p in outcome.passages)
    assert any('Slide 1 — "Q2 Legacy Roadmap"' in loc for loc in locs)
    assert any("Slide 2" in loc for loc in locs)
    assert any("Speaker Notes" in loc for loc in locs)
    assert "15 June" in combined
    assert "DOC-104" in combined
    assert "David Kim" in combined
    assert "change freeze on 08 June" in combined
    assert "Click to edit Master title style" not in combined

    # Corrupt .ppt fails cleanly
    bad_ppt = tmp_path / "corrupt.ppt"
    bad_ppt.write_bytes(b"not a valid ppt binary")
    assert extract_file(bad_ppt).status == "failed"


def test_extract_legacy_doc_piece_table_tables_fields_and_fallbacks(tmp_path: Path) -> None:
    import struct

    # Build a spec-valid Word 97-2003 FIB + 1Table PlcPcd with compressed cp1252 + UTF-16LE pieces,
    # a Word hyperlink field (\x13..\x14..\x15), and a Word table row (\x07).
    piece1_str = "Legacy handover is on 15 June.\r\x13 HYPERLINK \"http://x\" \x14DOC-104 Spec\x15\r"
    piece2_str = "Item\x07Amount\x07\x07Hosting\x0718500\x07\x07"
    p1_bytes = piece1_str.encode("cp1252")
    p2_bytes = piece2_str.encode("utf-16-le")

    text_offset_1 = 512
    text_offset_2 = text_offset_1 + len(p1_bytes)
    if text_offset_2 % 2 == 1:
        text_offset_2 += 1

    # Build Clx in 1Table: Pcdt (0x02) + lcb + aCP[0..2] + aPcd[0..1]
    cp0 = 0
    cp1 = len(piece1_str)
    cp2 = cp1 + len(piece2_str)
    # Pcd: 2-byte flags + 4-byte fc + 2-byte prm
    fc1 = (text_offset_1 * 2) | 0x40000000  # compressed cp1252
    fc2 = text_offset_2  # uncompressed UTF-16LE
    pcd1 = struct.pack("<HIH", 0, fc1, 0)
    pcd2 = struct.pack("<HIH", 0, fc2, 0)
    plc_pcd = struct.pack("<III", cp0, cp1, cp2) + pcd1 + pcd2
    table_stream = struct.pack("<BI", 0x02, len(plc_pcd)) + plc_pcd

    # Build WordDocument FIB: FibBase (32B) + csw(14) + cslw(22) + cbRgFcLcb(93)
    wd = bytearray(text_offset_2 + len(p2_bytes) + 16)
    struct.pack_into("<HH", wd, 0, 0xA5EC, 0x00C1)  # wIdent, nFib (Word 97)
    struct.pack_into("<H", wd, 10, 0x0200)  # flags: fWhichTblStm = 1Table, not encrypted
    struct.pack_into("<H", wd, 32, 14)  # csw
    cslw_pos = 32 + 2 + 14 * 2  # 62
    struct.pack_into("<H", wd, cslw_pos, 22)  # cslw
    struct.pack_into("<I", wd, cslw_pos + 2 + 12, cp2)  # ccpText
    fclcb_count_pos = cslw_pos + 2 + 22 * 4  # 152
    struct.pack_into("<H", wd, fclcb_count_pos, 93)  # cbRgFcLcb
    struct.pack_into("<II", wd, fclcb_count_pos + 2 + 33 * 8, 0, len(table_stream))  # fcClx, lcbClx

    wd[text_offset_1 : text_offset_1 + len(p1_bytes)] = p1_bytes
    wd[text_offset_2 : text_offset_2 + len(p2_bytes)] = p2_bytes

    doc_path = tmp_path / "legacy_contract.doc"
    _make_minimal_ole2(doc_path, {"WordDocument": bytes(wd), "1Table": table_stream})

    outcome = extract_file(doc_path)
    assert outcome.status == "indexed"
    combined = "\n".join(p.content for p in outcome.passages)
    assert "Legacy handover is on 15 June." in combined
    assert "DOC-104 Spec" in combined
    assert "HYPERLINK" not in combined
    assert "Item | Amount" in combined
    assert "Hosting | 18500" in combined

    # RTF saved with a .doc extension works transparently
    rtf_as_doc = tmp_path / "rtf_disguised.doc"
    rtf_as_doc.write_text(r"{\rtf1\ansi Approved clause ZETA-55.}", encoding="utf-8")
    rtf_out = extract_file(rtf_as_doc)
    assert rtf_out.status == "indexed"
    assert "ZETA-55" in rtf_out.passages[0].content

    # Password-protected .doc fails cleanly
    enc_wd = bytearray(wd)
    struct.pack_into("<H", enc_wd, 10, 0x0300)  # fEncrypted | fWhichTblStm
    enc_doc = tmp_path / "locked.doc"
    _make_minimal_ole2(enc_doc, {"WordDocument": bytes(enc_wd), "1Table": table_stream})
    enc_out = extract_file(enc_doc)
    assert enc_out.status == "failed"
    assert "password-protected" in enc_out.message.lower()

    # Corrupt .doc fails cleanly
    bad_doc = tmp_path / "corrupt.doc"
    bad_doc.write_bytes(b"random corrupt bytes")
    assert extract_file(bad_doc).status == "failed"



